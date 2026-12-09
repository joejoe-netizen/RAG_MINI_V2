"""
gestor.py
GestorPerfil: esquema SQLite, migraciones, preguntas, respuestas, hechos y
cache de embeddings.

MIGRACION (idempotente, conserva todas las respuestas)
======================================================
SQLite no admite ADD COLUMN IF NOT EXISTS: antes de cada ALTER TABLE se
consulta PRAGMA table_info. Abrir dos veces la misma base no cambia nada.

  preguntas  + declaracion      (ya existia en la version 1 revisada)
             + origen           'catalogo' | 'modelo'
             + motivo           tema de conversacion que origino la pregunta
             + estado           'activa' | 'descartada'
             + embedding        vector de bge-m3 del texto (F1)
             + pospuesta_hasta  fecha hasta la que no se vuelve a preguntar
                                (D11, opcion 'saltar'). Es una columna aparte
                                de 'ultima_vez' porque reutilizar esta
                                aplicaria el enfriamiento de 30 dias y no el
                                de RAG_SALTAR_DIAS.
  respuestas + valor_normalizado  JSON con el valor estructurado (D8)
             + confirmada         1 si el usuario acepto la interpretacion
  hechos            (nueva) datos declarados en la conversacion (F1)
  hechos_historial  (nueva) valores reemplazados de cada hecho
  cache_embeddings  (nueva) vectores de declaraciones por hash de texto (M9)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from perfil.catalogo import (ETIQUETAS_CATEGORIA, FACETAS, PREGUNTAS_INICIALES,
                             RENOMBRES_PREGUNTAS)
from perfil.formato import interpretar

# Respaldo para filas sin declaracion. Tercera persona, como las plantillas:
# el texto de la pregunta no debe llegar nunca al modelo.
DECLARACION_RESPALDO = "Preferencia del usuario ({categoria}): {respuesta}"


def aplicar_declaracion(plantilla: str, respuesta: str) -> str:
    """
    Sustituye {respuesta} en la plantilla.

    Con replace y no con str.format: una declaracion guardada podria contener
    llaves sueltas y format fallaria con KeyError.
    """
    if "{respuesta}" in plantilla:
        return plantilla.replace("{respuesta}", respuesta)
    return f"{plantilla.rstrip(': ')}: {respuesta}"


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


def vector_a_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="float32").tobytes()


def blob_a_vector(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype="float32")


class GestorPerfil:
    """Acceso al perfil del usuario en SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._crear_tablas()
        self._migrar_esquema()
        self._migrar_textos()
        self._sembrar_preguntas()

    # ========================================================
    # ESQUEMA Y MIGRACIONES
    # ========================================================

    def _crear_tablas(self) -> None:
        """Tablas con el esquema de la version 1; las columnas nuevas las anade la migracion."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS preguntas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                texto TEXT NOT NULL UNIQUE,
                categoria TEXT NOT NULL,
                veces_preguntada INTEGER NOT NULL DEFAULT 0,
                ultima_vez TEXT,
                declaracion TEXT
            );
            CREATE TABLE IF NOT EXISTS respuestas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pregunta_id INTEGER NOT NULL,
                respuesta TEXT NOT NULL,
                fecha TEXT NOT NULL,
                FOREIGN KEY (pregunta_id) REFERENCES preguntas(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS hechos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clave TEXT NOT NULL UNIQUE,
                categoria TEXT NOT NULL,
                valor TEXT NOT NULL,
                evidencia TEXT,
                origen TEXT NOT NULL DEFAULT 'conversacion',
                estado TEXT NOT NULL DEFAULT 'pendiente',
                fecha TEXT NOT NULL,
                embedding BLOB
            );
            CREATE TABLE IF NOT EXISTS hechos_historial (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clave TEXT NOT NULL,
                valor TEXT NOT NULL,
                evidencia TEXT,
                fecha_original TEXT,
                fecha_reemplazo TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cache_embeddings (
                sha TEXT NOT NULL,
                modelo TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (sha, modelo)
            );
        """)
        self.conn.commit()

    def columnas(self, tabla: str) -> Set[str]:
        return {fila["name"] for fila in self.conn.execute(f"PRAGMA table_info({tabla})")}

    def _migrar_esquema(self) -> None:
        """Anade las columnas que falten. Idempotente."""
        nuevas = {
            "preguntas": [
                ("declaracion", "TEXT"),
                ("origen", "TEXT NOT NULL DEFAULT 'catalogo'"),
                ("motivo", "TEXT"),
                ("estado", "TEXT NOT NULL DEFAULT 'activa'"),
                ("embedding", "BLOB"),
                ("pospuesta_hasta", "TEXT"),
            ],
            "respuestas": [
                ("valor_normalizado", "TEXT"),
                ("confirmada", "INTEGER NOT NULL DEFAULT 0"),
            ],
        }
        for tabla, columnas in nuevas.items():
            existentes = self.columnas(tabla)
            for nombre, tipo in columnas:
                if nombre not in existentes:
                    self.conn.execute(f"ALTER TABLE {tabla} ADD COLUMN {nombre} {tipo}")
        self.conn.commit()

    def _migrar_textos(self) -> None:
        """
        Corrige el texto de las preguntas renombradas conservando su id. Si
        existieran las dos filas, las respuestas pasan a la nueva y la antigua
        se elimina (cambiar 'texto' a secas fallaria por UNIQUE).
        """
        for antiguo, nuevo in RENOMBRES_PREGUNTAS:
            vieja = self.conn.execute("SELECT id FROM preguntas WHERE texto = ?",
                                      (antiguo,)).fetchone()
            if vieja is None:
                continue
            actual = self.conn.execute("SELECT id FROM preguntas WHERE texto = ?",
                                       (nuevo,)).fetchone()
            if actual is None:
                # El texto cambia: el embedding guardado ya no le corresponde.
                self.conn.execute("UPDATE preguntas SET texto = ?, embedding = NULL WHERE id = ?",
                                  (nuevo, vieja["id"]))
            else:
                self.conn.execute("UPDATE respuestas SET pregunta_id = ? WHERE pregunta_id = ?",
                                  (actual["id"], vieja["id"]))
                self.conn.execute("DELETE FROM preguntas WHERE id = ?", (vieja["id"],))
        self.conn.commit()

    def _sembrar_preguntas(self) -> None:
        """
        Inserta las preguntas del catalogo que falten y actualiza su categoria
        y declaracion. El UPDATE hace falta ademas del INSERT: una base
        anterior ya tiene las filas y INSERT OR IGNORE no las tocaria.
        """
        for categoria, texto, declaracion in PREGUNTAS_INICIALES:
            self.conn.execute(
                "INSERT OR IGNORE INTO preguntas (texto, categoria, declaracion, origen) "
                "VALUES (?, ?, ?, 'catalogo')", (texto, categoria, declaracion))
            self.conn.execute("UPDATE preguntas SET categoria = ?, declaracion = ? WHERE texto = ?",
                              (categoria, declaracion, texto))
        self.conn.commit()

    # ========================================================
    # PREGUNTAS
    # ========================================================

    @staticmethod
    def _pregunta(fila: sqlite3.Row) -> Dict[str, Any]:
        return {"id": fila["id"], "texto": fila["texto"], "categoria": fila["categoria"],
                "origen": fila["origen"], "motivo": fila["motivo"],
                "declaracion": fila["declaracion"], "faceta": FACETAS.get(fila["texto"])}

    def obtener_pregunta_pendiente(self, cooldown_dias: int = 30,
                                   excluir: Optional[Set[int]] = None,
                                   origen: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Pregunta que conviene hacer ahora, o None.

        1) Las que nunca se han respondido ni pospuesto.
        2) Las respondidas hace mas del enfriamiento (cooldown_dias).
        Nunca las descartadas ('nunca') ni las pospuestas ('saltar') cuyo
        plazo no ha vencido. 'origen' limita a 'catalogo' o 'modelo'.
        """
        excluir = excluir or set()
        ahora = _ahora()
        filtro = "estado = 'activa' AND (pospuesta_hasta IS NULL OR pospuesta_hasta <= ?)"
        parametros: List[Any] = [ahora]
        if origen:
            filtro += " AND origen = ?"
            parametros.append(origen)

        filas = self.conn.execute(
            f"SELECT * FROM preguntas WHERE ultima_vez IS NULL AND {filtro} ORDER BY RANDOM()",
            parametros).fetchall()
        for fila in filas:
            if fila["id"] not in excluir:
                return self._pregunta(fila)

        limite = (datetime.now() - timedelta(days=cooldown_dias)).isoformat(timespec="seconds")
        filas = self.conn.execute(
            f"SELECT * FROM preguntas WHERE ultima_vez IS NOT NULL AND ultima_vez < ? AND {filtro} "
            "ORDER BY ultima_vez ASC", [limite] + parametros).fetchall()
        for fila in filas:
            if fila["id"] not in excluir:
                return self._pregunta(fila)
        return None

    def pregunta_por_id(self, pregunta_id: int) -> Optional[Dict[str, Any]]:
        fila = self.conn.execute("SELECT * FROM preguntas WHERE id = ?", (pregunta_id,)).fetchone()
        return self._pregunta(fila) if fila else None

    def contar_pendientes_modelo(self) -> int:
        """Preguntas propuestas por el modelo, activas y aun sin hacer ni posponer."""
        return self.conn.execute(
            "SELECT COUNT(*) FROM preguntas WHERE origen = 'modelo' AND estado = 'activa' "
            "AND ultima_vez IS NULL AND (pospuesta_hasta IS NULL OR pospuesta_hasta <= ?)",
            (_ahora(),)).fetchone()[0]

    def registrar_pregunta(self, pregunta_id: int) -> None:
        """Marca una pregunta como respondida ahora."""
        self.conn.execute(
            "UPDATE preguntas SET veces_preguntada = veces_preguntada + 1, ultima_vez = ?, "
            "pospuesta_hasta = NULL WHERE id = ?", (_ahora(), pregunta_id))
        self.conn.commit()

    def posponer(self, pregunta_id: int, dias: int) -> None:
        """Opcion 'saltar': no se vuelve a preguntar hasta dentro de 'dias'."""
        hasta = (datetime.now() + timedelta(days=dias)).isoformat(timespec="seconds")
        self.conn.execute("UPDATE preguntas SET pospuesta_hasta = ? WHERE id = ?",
                          (hasta, pregunta_id))
        self.conn.commit()

    def descartar(self, pregunta_id: int) -> None:
        """Opcion 'nunca': la pregunta no se vuelve a hacer."""
        self.conn.execute("UPDATE preguntas SET estado = 'descartada' WHERE id = ?", (pregunta_id,))
        self.conn.commit()

    def agregar_pregunta(self, categoria: str, texto: str, declaracion: str = "",
                         origen: str = "catalogo", motivo: str = "",
                         embedding: Optional[np.ndarray] = None) -> Optional[int]:
        """Anade una pregunta. Devuelve su id, o None si ya existia el texto."""
        cursor = self.conn.execute(
            "INSERT OR IGNORE INTO preguntas (texto, categoria, declaracion, origen, motivo, "
            "embedding) VALUES (?, ?, ?, ?, ?, ?)",
            (texto, categoria, declaracion or None, origen, motivo or None,
             vector_a_blob(embedding) if embedding is not None else None))
        self.conn.commit()
        return cursor.lastrowid if cursor.rowcount else None

    def listar_preguntas(self, incluir_descartadas: bool = True) -> List[Dict[str, Any]]:
        consulta = "SELECT * FROM preguntas"
        if not incluir_descartadas:
            consulta += " WHERE estado = 'activa'"
        return [self._pregunta(f) for f in self.conn.execute(consulta + " ORDER BY id")]

    def embeddings_preguntas(self) -> Dict[int, Optional[np.ndarray]]:
        return {f["id"]: blob_a_vector(f["embedding"])
                for f in self.conn.execute("SELECT id, embedding FROM preguntas")}

    def guardar_embedding_pregunta(self, pregunta_id: int, vector: np.ndarray) -> None:
        self.conn.execute("UPDATE preguntas SET embedding = ? WHERE id = ?",
                          (vector_a_blob(vector), pregunta_id))
        self.conn.commit()

    # ========================================================
    # RESPUESTAS
    # ========================================================

    def guardar_respuesta(self, pregunta_id: int, respuesta: str,
                          valor_normalizado: Any = None, confirmada: bool = False) -> None:
        self.conn.execute(
            "INSERT INTO respuestas (pregunta_id, respuesta, fecha, valor_normalizado, confirmada) "
            "VALUES (?, ?, ?, ?, ?)",
            (pregunta_id, respuesta, _ahora(),
             None if valor_normalizado is None else json.dumps(valor_normalizado,
                                                               ensure_ascii=False),
             1 if confirmada else 0))
        self.conn.commit()

    def respuestas_actuales(self) -> List[sqlite3.Row]:
        """
        La respuesta mas reciente de cada pregunta. Regla de SQLite: con un
        unico MAX(), las columnas sueltas provienen de la fila del maximo.
        """
        return self.conn.execute("""
            SELECT p.id, p.categoria, p.texto, p.declaracion, p.origen, p.motivo,
                   r.respuesta, r.valor_normalizado, r.confirmada, MAX(r.fecha) AS fecha
            FROM respuestas r JOIN preguntas p ON p.id = r.pregunta_id
            GROUP BY r.pregunta_id
            ORDER BY p.categoria, p.id
        """).fetchall()

    def valores_facetas(self) -> Dict[str, Any]:
        """
        Valor de cada faceta respondida: el normalizado si el usuario lo
        confirmo; si no, la interpretacion heuristica de la respuesta literal.
        """
        valores: Dict[str, Any] = {}
        for fila in self.respuestas_actuales():
            faceta = FACETAS.get(fila["texto"])
            if not faceta:
                continue
            valor = None
            if fila["confirmada"] and fila["valor_normalizado"]:
                try:
                    valor = json.loads(fila["valor_normalizado"])
                except ValueError:
                    valor = None
            if valor is None:
                valor = interpretar(faceta, fila["respuesta"] or "")
            if valor is not None:
                valores[faceta] = valor
        return valores

    # ========================================================
    # HECHOS (F1)
    # ========================================================

    def guardar_hecho(self, clave: str, categoria: str, valor: str, evidencia: str = "",
                      origen: str = "conversacion", estado: str = "pendiente") -> str:
        """
        Guarda un hecho. Si la clave existe con otro valor, el anterior pasa a
        hechos_historial. Devuelve 'nuevo', 'actualizado' o 'igual'.
        """
        previo = self.conn.execute("SELECT * FROM hechos WHERE clave = ?", (clave,)).fetchone()
        if previo is not None and previo["valor"] == valor:
            if estado == "confirmado" and previo["estado"] != "confirmado":
                self.cambiar_estado_hecho(clave, "confirmado")
            return "igual"
        if previo is not None:
            self.conn.execute(
                "INSERT INTO hechos_historial (clave, valor, evidencia, fecha_original, "
                "fecha_reemplazo) VALUES (?, ?, ?, ?, ?)",
                (clave, previo["valor"], previo["evidencia"], previo["fecha"], _ahora()))
            self.conn.execute(
                "UPDATE hechos SET categoria = ?, valor = ?, evidencia = ?, origen = ?, "
                "estado = ?, fecha = ?, embedding = NULL WHERE clave = ?",
                (categoria, valor, evidencia, origen, estado, _ahora(), clave))
            self.conn.commit()
            return "actualizado"
        self.conn.execute(
            "INSERT INTO hechos (clave, categoria, valor, evidencia, origen, estado, fecha) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (clave, categoria, valor, evidencia, origen, estado, _ahora()))
        self.conn.commit()
        return "nuevo"

    def listar_hechos(self, estados: Optional[List[str]] = None) -> List[sqlite3.Row]:
        if estados:
            marcas = ",".join("?" for _ in estados)
            return self.conn.execute(f"SELECT * FROM hechos WHERE estado IN ({marcas}) "
                                     "ORDER BY categoria, clave", estados).fetchall()
        return self.conn.execute("SELECT * FROM hechos ORDER BY categoria, clave").fetchall()

    def cambiar_estado_hecho(self, clave: str, estado: str) -> bool:
        cursor = self.conn.execute("UPDATE hechos SET estado = ? WHERE clave = ?", (estado, clave))
        self.conn.commit()
        return cursor.rowcount > 0

    def olvidar_hecho(self, clave: str) -> bool:
        """Borra el hecho y todo su historial."""
        cursor = self.conn.execute("DELETE FROM hechos WHERE clave = ?", (clave,))
        self.conn.execute("DELETE FROM hechos_historial WHERE clave = ?", (clave,))
        self.conn.commit()
        return cursor.rowcount > 0

    def historial_hecho(self, clave: str) -> List[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM hechos_historial WHERE clave = ? ORDER BY id",
                                 (clave,)).fetchall()

    # ========================================================
    # CACHE DE EMBEDDINGS (M9)
    # ========================================================

    @staticmethod
    def _sha(texto: str) -> str:
        return hashlib.sha256(texto.encode("utf-8")).hexdigest()

    def embedding_cacheado(self, texto: str, modelo: str) -> Optional[np.ndarray]:
        fila = self.conn.execute("SELECT vector FROM cache_embeddings WHERE sha = ? AND modelo = ?",
                                 (self._sha(texto), modelo)).fetchone()
        return blob_a_vector(fila["vector"]) if fila else None

    def cachear_embedding(self, texto: str, modelo: str, vector: np.ndarray) -> None:
        self.conn.execute("INSERT OR REPLACE INTO cache_embeddings (sha, modelo, vector) "
                          "VALUES (?, ?, ?)", (self._sha(texto), modelo, vector_a_blob(vector)))
        self.conn.commit()

    # ========================================================
    # PRESENTACION
    # ========================================================

    def listar_perfil(self) -> str:
        """Lo aprendido del usuario, con el origen de cada dato."""
        from perfil.normalizacion import describir

        filas = self.respuestas_actuales()
        hechos = self.listar_hechos(["confirmado", "pendiente"])
        if not filas and not hechos:
            return "Aun no se nada sobre usted. Escriba /conoceme para que le haga algunas preguntas."

        salida = ["=" * 62, "  LO QUE SE SOBRE USTED", "=" * 62]
        categoria_actual = None
        for fila in filas:
            if fila["categoria"] != categoria_actual:
                categoria_actual = fila["categoria"]
                salida.append(f"\n[{ETIQUETAS_CATEGORIA.get(categoria_actual, categoria_actual)}]")
            origen = "catalogo" if fila["origen"] == "catalogo" else "propuesta por el modelo"
            salida.append(f"  - {fila['texto']}  ({origen})")
            salida.append(f"    {fila['respuesta']}")
            faceta = FACETAS.get(fila["texto"])
            if faceta and fila["confirmada"] and fila["valor_normalizado"]:
                try:
                    valor = json.loads(fila["valor_normalizado"])
                    salida.append(f"    Entendido como: {describir(faceta, valor)} (confirmado)")
                except ValueError:
                    pass
        if hechos:
            salida.append("\n[Datos aprendidos de la conversacion]")
            for hecho in hechos:
                origen = "declarado por usted" if hecho["origen"] == "usuario" else "conversacion"
                salida.append(f"  - {hecho['clave']}: {hecho['valor']}  "
                              f"({origen}, {hecho['estado']})")
        salida.append("=" * 62)
        return "\n".join(salida)

    def estadisticas(self) -> Dict[str, int]:
        uno = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "preguntas_catalogo": uno("SELECT COUNT(*) FROM preguntas WHERE origen = 'catalogo'"),
            "preguntas_modelo": uno("SELECT COUNT(*) FROM preguntas WHERE origen = 'modelo'"),
            "preguntas_respondidas": uno("SELECT COUNT(DISTINCT pregunta_id) FROM respuestas"),
            "respuestas_totales": uno("SELECT COUNT(*) FROM respuestas"),
            "hechos": uno("SELECT COUNT(*) FROM hechos"),
        }

    def cerrar(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            # Cerrar una conexion ya cerrada o rota no tiene consecuencias.
            pass
