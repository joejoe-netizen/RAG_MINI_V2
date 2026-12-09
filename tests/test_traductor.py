"""Tests del analisis de /traducir."""

from rag.traductor import interpretar_traduccion


def test_frase_espanola_al_ingles():
    assert interpretar_traduccion("buenos dias al ingles") == ("buenos dias", "es", "en")


def test_idioma_con_tilde_y_mayusculas():
    assert interpretar_traduccion("Hola al Inglés") == ("Hola", "es", "en")


def test_frase_inglesa_al_espanol():
    assert interpretar_traduccion("good morning al espanol") == ("good morning", "en", "es")


def test_formato_no_reconocido():
    assert interpretar_traduccion("hola") is None
    assert interpretar_traduccion("hola al klingon") is None
    assert interpretar_traduccion("al ingles") is None
