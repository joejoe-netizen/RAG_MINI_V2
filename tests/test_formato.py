"""Tests de la interpretacion determinista y la consolidacion (D8, capa 2)."""

import pytest

from perfil.formato import consolidar_formato, es_afirmativa, interpretar


class TestCasosDelEncargo:
    def test_sin_markdown_es_texto_plano(self):
        assert interpretar("marcado", "sin markdown") == "plano"
        assert "texto plano" in consolidar_formato({"marcado": "plano"})

    def test_nada_de_vinetas_es_texto_corrido(self):
        assert interpretar("estructura", "nada de viñetas") == "corrido"

    def test_no_mas_de_300_palabras_conserva_el_limite(self):
        assert interpretar("longitud", "no más de 300 palabras") == "300 palabras"
        assert "sin superar 300 palabras" in consolidar_formato({"longitud": "300 palabras"})

    def test_si_no_los_uses_significa_sin_emojis(self):
        assert interpretar("emojis", "sí, no los uses") == "no_quiere"
        assert "sin emojis" in consolidar_formato({"emojis": "no_quiere"})


class TestNegacion:
    @pytest.mark.parametrize("faceta,respuesta,esperado", [
        ("marcado", "prefiero no usar markdown", "plano"),
        ("marcado", "nada de markdown, lo leo en terminal", "plano"),
        ("estructura", "no, prefiero texto corrido", "corrido"),
        ("estructura", "evita las listas", "corrido"),
        ("estructura", "listas y viñetas", "vinetas"),
        ("tono", "sin tuteo", "formal"),
        ("extension", "nada de respuestas largas", "breve"),
    ])
    def test_negaciones(self, faceta, respuesta, esperado):
        assert interpretar(faceta, respuesta) == esperado

    def test_longitud_negativa_sin_numero(self):
        assert interpretar("longitud", "no") == ""
        assert interpretar("longitud", "no, ninguna") == ""


class TestEmojis:
    @pytest.mark.parametrize("respuesta,esperado", [
        ("si", "no_quiere"), ("me molesta mucho", "no_quiere"),
        ("si, no me gustan los emojis", "no_quiere"), ("no los pongas", "no_quiere"),
        ("no me molesta", "acepta"), ("no", "acepta"), ("me da igual", "indiferente"),
    ])
    def test_polaridad(self, respuesta, esperado):
        assert interpretar("emojis", respuesta) == esperado

    def test_acepta_no_anade_nada(self):
        assert "emojis" not in consolidar_formato({"emojis": "acepta"})


class TestAfirmacion:
    @pytest.mark.parametrize("respuesta,esperado", [
        ("si", True), ("sí, claro", True), ("no", False), ("no, me sirve igual", False),
        ("no hace falta", False), ("me sirve", True), ("me da igual", None), ("", None),
    ])
    def test_es_afirmativa(self, respuesta, esperado):
        assert es_afirmativa(respuesta) is esperado


class TestOtrasFacetas:
    def test_idioma_primera_preferencia(self):
        assert interpretar("idioma", "en espanol, pero no tengo problema si respondes en ingles") \
            == "espanol"
        assert interpretar("idioma", "castellano") == "espanol"

    def test_no_guardar(self):
        assert interpretar("no_guardar", "no") == []
        assert interpretar("no_guardar", "nada sobre mi salud ni mis finanzas") == \
            ["salud", "finanzas"]

    def test_deduccion(self):
        assert interpretar("deduccion", "prefiero que deduzcas preferencias") == \
            "deducir_con_confirmacion"
        assert interpretar("deduccion", "solo lo que yo declare") == "solo_declarado"
        assert interpretar("deduccion", "deduce y guarda automaticamente") == "deducir_automatico"

    def test_sin_resultados(self):
        assert interpretar("sin_resultados", "dilo y detente") == "avisar_y_detener"
        assert interpretar("sin_resultados", "responde con conocimiento general") == \
            "conocimiento_general_marcado"

    def test_si_no(self):
        assert interpretar("mostrar_puntaje", "si") == "si"
        assert interpretar("citar_siempre", "no hace falta") == "no"


class TestConsolidacion:
    """Casos heredados de la version 1."""

    def test_vinetas_con_detallada(self):
        linea = consolidar_formato({"estructura": "vinetas", "extension": "detallada"})
        assert "vinetas" in linea and "parrafo" not in linea

    def test_parrafos_solo_con_corrido(self):
        linea = consolidar_formato({"estructura": "corrido", "extension": "detallada"})
        assert "parrafos" in linea and "vinetas" not in linea

    def test_precedencia(self):
        assert interpretar("estructura", "a veces texto corrido y a veces listas y vinetas") == "vinetas"
        assert interpretar("marcado", "markdown o texto plano, me da igual cual") == "plano"
        assert interpretar("extension", "cortas, aunque a veces detalladas") == "breve"
        assert interpretar("tono", "formal o cercano, segun el caso") == "formal"

    def test_indiferente_no_emite(self):
        assert consolidar_formato({"marcado": "indiferente", "estructura": "indiferente"}) == ""

    def test_vacio(self):
        assert consolidar_formato({}) == ""

    def test_sin_interrogaciones(self):
        linea = consolidar_formato({"estructura": "vinetas", "extension": "breve",
                                    "marcado": "plano", "idioma": "espanol", "tono": "formal",
                                    "emojis": "no_quiere", "resumen": "si",
                                    "longitud": "200 palabras"})
        assert "?" not in linea and linea.startswith("Formato de la respuesta:")
