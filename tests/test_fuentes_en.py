"""Tests de /fuentes (F4) y /en (F2) sobre el asistente."""

import pytest

from rag.asistente import Asistente
from rag.indice import indexar


@pytest.fixture
def asistente(config, ollama, cliente, capsys):
    docs = config.documentos
    (docs / "apuntes").mkdir(parents=True)
    (docs / "otros").mkdir(parents=True)
    (docs / "apuntes" / "redes.txt").write_text("TCP garantiza la entrega ordenada. " * 30)
    (docs / "otros" / "cocina.txt").write_text("El arroz se cuece con agua y sal. " * 30)
    indexar(config, cliente, escribir=lambda s: None)
    salida = []
    a = Asistente(config, cliente, escribir=salida.append)
    a.salida = salida
    return a


def test_fuentes_sin_respuesta(asistente):
    asistente.cmd_fuentes("")
    assert any("no uso documentos" in s for s in asistente.salida)


def test_fuentes_tras_documentos(asistente):
    asistente.modo = "documentos"
    asistente.responder("que garantiza TCP")
    asistente.salida.clear()
    asistente.cmd_fuentes("")
    texto = "\n".join(asistente.salida)
    assert "[1] Archivo:" in texto
    assert "cos=" in texto and "rrf=" in texto
    assert "TCP garantiza" in texto or "arroz" in texto


def test_en_restringe_la_busqueda(asistente, ollama):
    asistente.cmd_en("otros que es esto")
    mensaje = ollama.cuerpos_chat()[-1]["messages"][-1]["content"]
    assert "otros/cocina.txt" in mensaje
    assert "apuntes/redes.txt" not in mensaje


def test_en_prefijo_inexistente_sugiere(asistente):
    asistente.cmd_en("apunte que es TCP")
    assert any("Rutas parecidas" in s and "apuntes" in s for s in asistente.salida)


def test_en_sin_pregunta(asistente):
    asistente.cmd_en("apuntes")
    assert any("Uso: /en" in s for s in asistente.salida)


@pytest.mark.parametrize("entrada,esperado", [
    ("apuntes/redes.txt que es TCP", ("apuntes/redes.txt", "que es TCP")),
    ('"mis apuntes/redes 1.pdf" que es TCP', ("mis apuntes/redes 1.pdf", "que es TCP")),
    ("apuntes", ("apuntes", "")),
])
def test_separar_ruta(entrada, esperado):
    assert Asistente.separar_ruta(entrada) == esperado
