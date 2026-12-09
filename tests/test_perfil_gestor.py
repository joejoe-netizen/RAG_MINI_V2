"""Tests del gestor: migracion desde la version 1, preguntas, hechos y cache."""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from perfil.catalogo import PREGUNTAS_INICIALES, RENOMBRES_PREGUNTAS
from perfil.gestor import GestorPerfil

# Esquema de la version 1 tal como lo crea RAG_MINI/perfil.py (con la columna
# declaracion ya anadida por su propia migracion) y el anterior, sin ella.
ESQUEMA_V1 = """
    CREATE TABLE preguntas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        texto TEXT NOT NULL UNIQUE,
        categoria TEXT NOT NULL,
        veces_preguntada INTEGER NOT NULL DEFAULT 0,
        ultima_vez TEXT
    {extra});
    CREATE TABLE respuestas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pregunta_id INTEGER NOT NULL,
        respuesta TEXT NOT NULL,
        fecha TEXT NOT NULL,
        FOREIGN KEY (pregunta_id) REFERENCES preguntas(id) ON DELETE CASCADE
    );
"""


def crear_base_v1(ruta: Path, con_declaracion: bool, ene_rota: bool) -> dict:
    conn = sqlite3.connect(str(ruta))
    conn.executescript(ESQUEMA_V1.format(extra=", declaracion TEXT" if con_declaracion else ""))
    ids = {}
    for categoria, texto, _ in PREGUNTAS_INICIALES:
        if ene_rota:
            texto = next((a for a, n in RENOMBRES_PREGUNTAS if n == texto), texto)
        ids[texto] = conn.execute("INSERT INTO preguntas (texto, categoria, ultima_vez) "
                                  "VALUES (?, ?, ?)", (texto, categoria,
                                                       "2026-09-01T00:00:00")).lastrowid
    # Varias respuestas por pregunta, como en la base real del usuario.
    for i, (texto, pid) in enumerate(list(ids.items())[:20]):
        conn.execute("INSERT INTO respuestas (pregunta_id, respuesta, fecha) VALUES (?, ?, ?)",
                     (pid, f"respuesta antigua {i}", "2026-08-01T00:00:00"))
        conn.execute("INSERT INTO respuestas (pregunta_id, respuesta, fecha) VALUES (?, ?, ?)",
                     (pid, f"respuesta nueva {i}", "2026-09-01T00:00:00"))
    conn.commit()
    conn.close()
    return ids


@pytest.fixture
def gestor(tmp_path):
    g = GestorPerfil(tmp_path / "perfil.db")
    yield g
    g.cerrar()


def id_de(gestor, texto):
    return gestor.conn.execute("SELECT id FROM preguntas WHERE texto = ?", (texto,)).fetchone()["id"]


class TestMigracion:
    @pytest.mark.parametrize("con_declaracion", [True, False])
    def test_desde_la_version_1_sin_perder_respuestas(self, tmp_path, con_declaracion):
        ruta = tmp_path / "v1.db"
        ids = crear_base_v1(ruta, con_declaracion, ene_rota=True)

        primero = GestorPerfil(ruta)
        stats_1 = primero.estadisticas()
        respuestas_1 = [tuple(f) for f in primero.conn.execute(
            "SELECT id, pregunta_id, respuesta, fecha FROM respuestas ORDER BY id")]
        primero.cerrar()

        segundo = GestorPerfil(ruta)
        stats_2 = segundo.estadisticas()
        respuestas_2 = [tuple(f) for f in segundo.conn.execute(
            "SELECT id, pregunta_id, respuesta, fecha FROM respuestas ORDER BY id")]

        assert stats_1 == stats_2, "la segunda apertura cambio la base"
        assert respuestas_1 == respuestas_2
        assert stats_2["respuestas_totales"] == 40
        assert stats_2["preguntas_catalogo"] == len(PREGUNTAS_INICIALES)

        assert {"declaracion", "origen", "motivo", "estado", "embedding",
                "pospuesta_hasta"} <= segundo.columnas("preguntas")
        assert {"valor_normalizado", "confirmada"} <= segundo.columnas("respuestas")
        tablas = {f[0] for f in segundo.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"hechos", "hechos_historial", "cache_embeddings"} <= tablas

        # Los renombrados conservan el id y, con el, sus respuestas.
        for antiguo, nuevo in RENOMBRES_PREGUNTAS:
            assert id_de(segundo, nuevo) == ids[antiguo]
        # Las filas existentes quedan como catalogo, activas y sin confirmar.
        assert segundo.conn.execute(
            "SELECT COUNT(*) FROM preguntas WHERE origen != 'catalogo' OR estado != 'activa'"
        ).fetchone()[0] == 0
        assert segundo.conn.execute(
            "SELECT COUNT(*) FROM respuestas WHERE confirmada != 0").fetchone()[0] == 0
        # Se usa la respuesta mas reciente de cada pregunta.
        actuales = {f["respuesta"] for f in segundo.respuestas_actuales()}
        assert all(r.startswith("respuesta nueva") for r in actuales)
        segundo.cerrar()

    def test_perfil_copiado_del_usuario_si_existe(self, tmp_path):
        """Migra una copia del perfil real de V2 (si existe) y comprueba que no pierde nada."""
        origen = Path(__file__).resolve().parent.parent / "perfil_usuario.db"
        if not origen.exists():
            pytest.skip("no hay perfil_usuario.db en RAG_MINI_V2")
        copia = tmp_path / "copia.db"
        copia.write_bytes(origen.read_bytes())
        conn = sqlite3.connect(str(copia))
        antes = conn.execute("SELECT id, pregunta_id, respuesta, fecha FROM respuestas "
                             "ORDER BY id").fetchall()
        conn.close()
        g = GestorPerfil(copia)
        despues = g.conn.execute("SELECT id, pregunta_id, respuesta, fecha FROM respuestas "
                                 "ORDER BY id").fetchall()
        assert [tuple(f) for f in despues] == antes
        g.cerrar()


class TestPreguntas:
    def test_saltar_pospone_con_enfriamiento_corto(self, gestor):
        vistas = set()
        pregunta = gestor.obtener_pregunta_pendiente()
        gestor.posponer(pregunta["id"], dias=7)
        for _ in range(60):
            p = gestor.obtener_pregunta_pendiente(excluir=vistas)
            if p is None:
                break
            assert p["id"] != pregunta["id"]
            vistas.add(p["id"])
        # Vencido el plazo, vuelve a ofrecerse.
        pasado = (datetime.now() - timedelta(days=1)).isoformat(timespec="seconds")
        gestor.conn.execute("UPDATE preguntas SET pospuesta_hasta = ? WHERE id = ?",
                            (pasado, pregunta["id"]))
        assert gestor.obtener_pregunta_pendiente(excluir=vistas)["id"] == pregunta["id"]

    def test_nunca_descarta(self, gestor):
        pregunta = gestor.obtener_pregunta_pendiente()
        gestor.descartar(pregunta["id"])
        vistas = set()
        while (p := gestor.obtener_pregunta_pendiente(cooldown_dias=0, excluir=vistas)):
            assert p["id"] != pregunta["id"]
            vistas.add(p["id"])

    def test_respondida_respeta_cooldown(self, gestor):
        pregunta = gestor.obtener_pregunta_pendiente()
        gestor.guardar_respuesta(pregunta["id"], "algo")
        gestor.registrar_pregunta(pregunta["id"])
        vistas = set()
        while (p := gestor.obtener_pregunta_pendiente(cooldown_dias=30, excluir=vistas)):
            assert p["id"] != pregunta["id"]
            vistas.add(p["id"])

    def test_faceta_en_la_pregunta(self, gestor):
        texto = "Quieres markdown, o texto plano por leerlo en terminal?"
        pregunta = next(p for p in gestor.listar_preguntas() if p["texto"] == texto)
        assert pregunta["faceta"] == "marcado"

    def test_agregar_pregunta_del_modelo(self, gestor):
        nuevo = gestor.agregar_pregunta("tecnico", "Usas Docker?", "Uso de Docker: {respuesta}",
                                        origen="modelo", motivo="su consulta sobre Django",
                                        embedding=np.ones(3, dtype="float32"))
        assert nuevo is not None
        assert gestor.agregar_pregunta("tecnico", "Usas Docker?") is None
        assert gestor.embeddings_preguntas()[nuevo].tolist() == [1.0, 1.0, 1.0]


class TestValores:
    TEXTO = "Quieres markdown, o texto plano por leerlo en terminal?"

    def test_heuristica_sin_confirmar(self, gestor):
        gestor.guardar_respuesta(id_de(gestor, self.TEXTO), "sin markdown")
        assert gestor.valores_facetas()["marcado"] == "plano"

    def test_normalizado_confirmado_manda(self, gestor):
        gestor.guardar_respuesta(id_de(gestor, self.TEXTO), "lo que sea", "markdown", True)
        assert gestor.valores_facetas()["marcado"] == "markdown"

    def test_normalizado_rechazado_no_manda(self, gestor):
        gestor.guardar_respuesta(id_de(gestor, self.TEXTO), "sin markdown", "markdown", False)
        assert gestor.valores_facetas()["marcado"] == "plano"


class TestHechos:
    def test_reemplazo_con_historial_y_olvido(self, gestor):
        assert gestor.guardar_hecho("editor", "tecnico", "vim", "uso vim") == "nuevo"
        assert gestor.guardar_hecho("editor", "tecnico", "vim") == "igual"
        assert gestor.guardar_hecho("editor", "tecnico", "neovim", "ahora uso neovim") == \
            "actualizado"
        assert gestor.listar_hechos()[0]["valor"] == "neovim"
        assert [h["valor"] for h in gestor.historial_hecho("editor")] == ["vim"]
        assert gestor.olvidar_hecho("editor")
        assert gestor.listar_hechos() == [] and gestor.historial_hecho("editor") == []

    def test_estados(self, gestor):
        gestor.guardar_hecho("so", "tecnico", "openSUSE")
        assert gestor.listar_hechos(["pendiente"])
        gestor.cambiar_estado_hecho("so", "confirmado")
        assert gestor.listar_hechos(["confirmado"])[0]["clave"] == "so"


def test_cache_de_embeddings(gestor):
    assert gestor.embedding_cacheado("hola", "bge-m3") is None
    gestor.cachear_embedding("hola", "bge-m3", np.array([0.5, 0.5], dtype="float32"))
    assert gestor.embedding_cacheado("hola", "bge-m3").tolist() == [0.5, 0.5]
    assert gestor.embedding_cacheado("hola", "otro") is None


def test_listar_perfil_muestra_origen(gestor):
    gestor.guardar_respuesta(id_de(gestor, TestValores.TEXTO), "sin markdown", "plano", True)
    gestor.guardar_hecho("editor", "tecnico", "neovim", origen="usuario", estado="confirmado")
    texto = gestor.listar_perfil()
    assert "(catalogo)" in texto
    assert "Entendido como: texto plano, sin markdown (confirmado)" in texto
    assert "editor: neovim  (declarado por usted, confirmado)" in texto
