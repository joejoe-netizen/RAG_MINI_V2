"""
sesiones.py
Persistencia de conversaciones en SQLite (F5).

En la version 1 la conversacion vivia solo en memoria: al cerrar el programa
se perdia, y la unica forma de conservarla era "guardar todo" a un archivo de
texto que el programa no podia volver a leer. Ahora cada turno se guarda en
sesiones.db con su modo y sus fuentes, y una sesion anterior puede retomarse
como historial (/retomar), sujeta al mismo presupuesto de tokens (D3).

La sesion se crea de forma perezosa, en el primer turno: abrir el programa y
cerrarlo sin preguntar nada no deja sesiones vacias.

El perfil dinamico (F1) usa las ultimas preguntas como temas recientes.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def _ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


class GestorSesiones:
    """Acceso a sesiones.db."""

    def __init__(self, ruta: Path) -> None:
        self.conn = sqlite3.connect(str(ruta), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS sesiones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inicio TEXT NOT NULL,
                fin TEXT
            );
            CREATE TABLE IF NOT EXISTS turnos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sesion_id INTEGER NOT NULL,
                fecha TEXT NOT NULL,
                pregunta TEXT NOT NULL,
                respuesta TEXT NOT NULL,
                modo TEXT NOT NULL,
                fuentes TEXT,
                FOREIGN KEY (sesion_id) REFERENCES sesiones(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS turnos_sesion ON turnos(sesion_id);
        """)
        self.conn.commit()

    def nueva_sesion(self) -> int:
        cursor = self.conn.execute("INSERT INTO sesiones (inicio) VALUES (?)", (_ahora(),))
        self.conn.commit()
        return int(cursor.lastrowid)

    def existe(self, sesion_id: int) -> bool:
        return self.conn.execute("SELECT 1 FROM sesiones WHERE id = ?",
                                 (sesion_id,)).fetchone() is not None

    def registrar_turno(self, sesion_id: int, pregunta: str, respuesta: str, modo: str,
                        fuentes: Sequence[str] = ()) -> None:
        self.conn.execute(
            "INSERT INTO turnos (sesion_id, fecha, pregunta, respuesta, modo, fuentes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (sesion_id, _ahora(), pregunta, respuesta, modo,
             json.dumps(list(fuentes), ensure_ascii=False)))
        self.conn.execute("UPDATE sesiones SET fin = ? WHERE id = ?", (_ahora(), sesion_id))
        self.conn.commit()

    def listar(self, limite: int = 15) -> List[Dict]:
        """Sesiones recientes con su numero de turnos y su primera pregunta."""
        filas = self.conn.execute("""
            SELECT s.id, s.inicio, s.fin, COUNT(t.id) AS turnos,
                   (SELECT pregunta FROM turnos WHERE sesion_id = s.id ORDER BY id LIMIT 1)
                       AS primera
            FROM sesiones s JOIN turnos t ON t.sesion_id = s.id
            GROUP BY s.id ORDER BY s.id DESC LIMIT ?
        """, (limite,)).fetchall()
        return [dict(f) for f in filas]

    def turnos(self, sesion_id: int) -> List[Dict]:
        filas = self.conn.execute("SELECT * FROM turnos WHERE sesion_id = ? ORDER BY id",
                                  (sesion_id,)).fetchall()
        salida = []
        for f in filas:
            d = dict(f)
            try:
                d["fuentes"] = json.loads(d["fuentes"] or "[]")
            except ValueError:
                d["fuentes"] = []
            salida.append(d)
        return salida

    def ultimas_preguntas(self, n: int = 15, excluir_sesion: Optional[int] = None) -> List[str]:
        """Preguntas mas recientes de todas las sesiones, de la mas nueva a la mas antigua."""
        if excluir_sesion is None:
            filas = self.conn.execute("SELECT pregunta FROM turnos ORDER BY id DESC LIMIT ?", (n,))
        else:
            filas = self.conn.execute("SELECT pregunta FROM turnos WHERE sesion_id != ? "
                                      "ORDER BY id DESC LIMIT ?", (excluir_sesion, n))
        return [f["pregunta"] for f in filas]

    def cerrar(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            # Cerrar una conexion ya cerrada no tiene consecuencias.
            pass
