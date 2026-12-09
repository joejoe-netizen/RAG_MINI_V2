"""Tests de D9: preferencias convertidas en comportamiento del programa."""

import json

import pytest

from perfil.comportamiento import MARCA_CONOCIMIENTO_GENERAL, comportamiento_desde
from perfil.gestor import GestorPerfil
from rag.asistente import Asistente


def test_mapeo():
    c = comportamiento_desde({"mostrar_puntaje": "si", "citar_siempre": "si",
                              "sin_resultados": "avisar_y_detener", "avisar_guardado": "si",
                              "deduccion": "solo_declarado", "no_guardar": ["salud"]})
    assert c.mostrar_puntaje and c.citar_siempre and c.avisar_guardado
    assert c.sin_resultados == "avisar_y_detener"
    assert not c.extraccion_activa and c.temas_prohibidos == ["salud"]


def test_valores_por_defecto():
    c = comportamiento_desde({})
    assert c.sin_resultados == "conocimiento_general_marcado"
    assert c.extraccion_activa and not c.confirmar_automaticamente


@pytest.fixture
def perfil(tmp_path):
    g = GestorPerfil(tmp_path / "p.db")
    yield g
    g.cerrar()


def responder(perfil, texto_pregunta, respuesta):
    pid = perfil.conn.execute("SELECT id FROM preguntas WHERE texto = ?",
                              (texto_pregunta,)).fetchone()["id"]
    perfil.guardar_respuesta(pid, respuesta)


def asistente_con(config, cliente, perfil):
    salida = []
    return Asistente(config, cliente, escribir=salida.append, perfil=perfil), salida


def test_mostrar_puntaje_activa_depurar(config, cliente, perfil):
    responder(perfil, "Te interesa ver cuantos fragmentos recupere y su puntaje, o solo la respuesta?",
              "si, quiero verlos")
    a, _ = asistente_con(config, cliente, perfil)
    assert a.depurar


class TestPromptSistema:
    def test_por_defecto_espanol_claro_y_directo(self, config, cliente, perfil):
        a, _ = asistente_con(config, cliente, perfil)
        assert "Responde siempre en espanol de forma clara y directa." in a.prompt_sistema()

    def test_perfil_con_idioma_y_extension_no_se_contradice(self, config, cliente, perfil):
        responder(perfil, "En que idioma prefieres que te responda?", "ingles")
        responder(perfil, "Prefieres respuestas cortas y directas, o explicaciones detalladas?",
                  "detalladas")
        a, _ = asistente_con(config, cliente, perfil)
        sistema = a.prompt_sistema(pregunta="hola")
        assert "espanol" not in sistema.split("\n")[1]
        assert "y directa" not in sistema
        assert "en ingles" in sistema and "respuesta detallada" in sistema

    def test_citar_siempre_refuerza(self, config, cliente, perfil):
        responder(perfil, "Quieres que siempre indique de que documento salio cada respuesta?", "si")
        a, _ = asistente_con(config, cliente, perfil)
        assert "Cita SIEMPRE" in a.prompt_sistema("documentos")

    def test_no_se_inyecta_comportamiento(self, config, cliente, perfil):
        responder(perfil, "Quieres que te avise cada vez que guardo una preferencia nueva?", "si")
        a, _ = asistente_con(config, cliente, perfil)
        assert "guarda" not in a.prompt_sistema(pregunta="hola").lower()


def _con_indice(config, ollama, cliente):
    from rag.indice import indexar
    config.documentos.mkdir(parents=True, exist_ok=True)
    (config.documentos / "a.txt").write_text("TCP garantiza la entrega. " * 30)
    indexar(config, cliente, escribir=lambda s: None)
    config.umbral = 1.01
    config.bm25_min = 1e9


def test_sin_resultados_avisar_y_detener_no_llama_al_modelo(config, ollama, cliente, perfil):
    _con_indice(config, ollama, cliente)
    responder(perfil, "Si no encuentro nada en tus documentos, prefieres que lo diga o que "
                      "responda con conocimiento general?", "dilo y detente")
    a, salida = asistente_con(config, cliente, perfil)
    a.modo = "documentos"
    antes = len(ollama.cuerpos_chat())
    assert a.responder("astronomia") == ""
    assert len(ollama.cuerpos_chat()) == antes
    assert any("Segun su perfil" in s for s in salida)


def test_sin_resultados_conocimiento_general_marcado(config, ollama, cliente, perfil, capsys):
    _con_indice(config, ollama, cliente)
    a, _ = asistente_con(config, cliente, perfil)
    a.modo = "documentos"
    a.responder("astronomia")
    sistema = ollama.cuerpos_chat()[-1]["messages"][0]["content"]
    assert MARCA_CONOCIMIENTO_GENERAL in sistema


def test_citar_siempre_avisa_si_no_hay_citas(config, ollama, cliente, perfil, capsys):
    from rag.indice import indexar
    config.documentos.mkdir(parents=True, exist_ok=True)
    (config.documentos / "a.txt").write_text("TCP garantiza la entrega. " * 30)
    indexar(config, cliente, escribir=lambda s: None)
    responder(perfil, "Quieres que siempre indique de que documento salio cada respuesta?", "si")
    ollama.respuesta_chat = lambda c: "TCP es fiable."
    a, salida = asistente_con(config, cliente, perfil)
    a.modo = "documentos"
    a.responder("que garantiza tcp")
    assert "Aviso: la respuesta no cita ningun documento." in salida


def test_conoceme_desde_el_asistente(config, ollama, cliente, perfil, capsys):
    perfil.conn.execute("UPDATE preguntas SET estado = 'descartada' WHERE texto != ?",
                        ("Te interesa ver cuantos fragmentos recupere y su puntaje, o solo la "
                         "respuesta?",))
    ollama.respuesta_chat = lambda c: json.dumps({"mostrar_puntaje": "si"})
    entradas = iter(["si", "s"])
    salida = []
    a = Asistente(config, cliente, escribir=salida.append, perfil=perfil,
                  leer=lambda _: next(entradas))
    assert not a.depurar
    a.cmd_conoceme("")
    assert a.depurar, "la preferencia confirmada debe aplicarse al terminar"
