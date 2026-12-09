"""Tests de sesiones persistentes (F5)."""

import pytest

from rag.asistente import Asistente
from rag.sesiones import GestorSesiones


@pytest.fixture
def sesiones(tmp_path):
    g = GestorSesiones(tmp_path / "sesiones.db")
    yield g
    g.cerrar()


def test_registrar_y_listar(sesiones):
    s1 = sesiones.nueva_sesion()
    sesiones.registrar_turno(s1, "que es TCP", "Un protocolo.", "documentos", ["Archivo: a.pdf"])
    sesiones.registrar_turno(s1, "y UDP", "Otro protocolo.", "documentos")
    s2 = sesiones.nueva_sesion()
    sesiones.registrar_turno(s2, "hola", "Hola.", "directo")
    lista = sesiones.listar()
    assert [s["id"] for s in lista] == [s2, s1]
    assert lista[1]["turnos"] == 2 and lista[1]["primera"] == "que es TCP"
    assert sesiones.turnos(s1)[0]["fuentes"] == ["Archivo: a.pdf"]
    assert sesiones.ultimas_preguntas(2) == ["hola", "y UDP"]
    assert sesiones.ultimas_preguntas(5, excluir_sesion=s2) == ["y UDP", "que es TCP"]


def test_sesion_vacia_no_se_lista(sesiones):
    sesiones.nueva_sesion()
    assert sesiones.listar() == []


def _asistente(config, cliente, sesiones):
    salida = []
    return Asistente(config, cliente, escribir=salida.append, sesiones=sesiones), salida


def test_la_sesion_se_crea_con_el_primer_turno(config, cliente, sesiones, capsys):
    a, _ = _asistente(config, cliente, sesiones)
    assert a.sesion_id is None
    a.responder("hola")
    a.responder("otra")
    assert a.sesion_id is not None
    assert len(sesiones.turnos(a.sesion_id)) == 2


def test_nuevo_empieza_otra_sesion(config, cliente, sesiones, capsys):
    a, _ = _asistente(config, cliente, sesiones)
    a.responder("hola")
    primera = a.sesion_id
    a.cmd_nuevo("")
    a.responder("otra")
    assert a.sesion_id != primera


def test_retomar_carga_el_historial(config, ollama, cliente, sesiones, capsys):
    a, salida = _asistente(config, cliente, sesiones)
    a.responder("primera pregunta")
    antigua = a.sesion_id
    a.cmd_nuevo("")
    a.cmd_retomar(str(antigua))
    assert a.sesion_id == antigua
    assert a.historial[0] == {"role": "user", "content": "primera pregunta"}
    a.responder("seguimos")
    enviados = ollama.cuerpos_chat()[-1]["messages"]
    assert any(m["content"] == "primera pregunta" for m in enviados)
    assert len(sesiones.turnos(antigua)) == 2


def test_retomar_errores(config, cliente, sesiones):
    a, salida = _asistente(config, cliente, sesiones)
    a.cmd_retomar("abc")
    a.cmd_retomar("999")
    assert any("Uso" in s for s in salida) and any("No existe" in s for s in salida)


def test_historial(config, cliente, sesiones, capsys):
    a, salida = _asistente(config, cliente, sesiones)
    a.cmd_historial("")
    assert any("Todavia no hay" in s for s in salida)
    a.responder("que es TCP")
    a.cmd_historial("")
    assert any("que es TCP" in s and "(actual)" in s for s in salida)
