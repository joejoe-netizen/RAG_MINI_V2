"""Tests de la normalizacion con esquema JSON (D8 capa 1, M8)."""

import json

from perfil.normalizacion import describir, esquema, normalizar, validar


def llamada_que_devuelve(datos):
    capturado = {}

    def llamada(prompt, sistema, esq):
        capturado.update(prompt=prompt, sistema=sistema, esquema=esq)
        return datos if isinstance(datos, str) else json.dumps(datos)
    llamada.capturado = capturado
    return llamada


def test_esquema_enum():
    e = esquema("marcado")
    assert e["properties"]["marcado"]["enum"] == ["plano", "markdown", "indiferente"]
    assert e["required"] == ["marcado"] and e["additionalProperties"] is False


def test_esquema_lista():
    assert esquema("no_guardar")["properties"]["no_guardar"]["type"] == "array"


def test_normaliza_y_envia_el_esquema():
    llamada = llamada_que_devuelve({"marcado": "plano"})
    assert normalizar(llamada, "marcado", "Quieres markdown?", "sin markdown") == "plano"
    assert llamada.capturado["esquema"] == esquema("marcado")
    assert "sin markdown" in llamada.capturado["prompt"]


def test_polaridad_de_emojis_en_la_instruccion():
    llamada = llamada_que_devuelve({"emojis": "no_quiere"})
    normalizar(llamada, "emojis", "Te molesta que use emojis?", "si, no los uses")
    assert "no_quiere" in llamada.capturado["prompt"]


def test_valor_fuera_del_enum_se_rechaza():
    assert normalizar(llamada_que_devuelve({"marcado": "texto_plano"}), "marcado", "p", "r") is None


def test_json_invalido():
    assert normalizar(llamada_que_devuelve("lo siento"), "marcado", "p", "r") is None


def test_fallo_del_modelo():
    def falla(*a):
        raise RuntimeError("ollama caido")
    assert normalizar(falla, "marcado", "p", "r") is None


def test_lista_de_temas():
    llamada = llamada_que_devuelve({"no_guardar": [" salud ", "", "finanzas"]})
    assert normalizar(llamada, "no_guardar", "p", "r") == ["salud", "finanzas"]


def test_validar():
    assert validar("resumen", "si") and not validar("resumen", "quizas")
    assert validar("longitud", "300 palabras") and validar("longitud", "")


def test_describir():
    assert describir("marcado", "plano") == "texto plano, sin markdown"
    assert describir("longitud", "") == "sin limite de longitud"
    assert describir("no_guardar", ["salud"]) == "no guardar nunca: salud"


def test_si_o_no_a_secas_no_consulta_al_modelo():
    def no_llamar(*a):
        raise AssertionError("no deberia llamarse al modelo")
    assert normalizar(no_llamar, "deduccion", "Puedo deducir...?", "si") == "deducir_con_confirmacion"
    assert normalizar(no_llamar, "emojis", "Te molesta...?", "no") == "acepta"
    assert normalizar(no_llamar, "citar_siempre", "Quieres...?", "sí, claro") == "si"
