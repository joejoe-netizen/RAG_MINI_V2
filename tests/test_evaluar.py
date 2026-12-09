"""Tests del evaluador de recuperacion (M1), sin Ollama."""

import json

import numpy as np
import pytest

from eval.evaluar import (ARCHIVO_EJEMPLO, ClienteCacheado, Pregunta, cargar_preguntas,
                          combinaciones, evaluar_configuracion, formatear_tabla, pasaje_correcto)
from rag.indice import Indice
from rag.recuperacion import Pasaje
from tests.test_recuperacion import ClienteFijo, eje, fragmento


@pytest.fixture
def indice():
    fragmentos = [
        fragmento("apuntes/redes.pdf", 0, 2, "TCP garantiza la entrega.", 1),
        fragmento("apuntes/redes.pdf", 1, 2, "UDP no garantiza nada.", 2),
        fragmento("otros/tarifas.docx", 0, 1, "Plan Pro 25 USD."),
        fragmento("cocina.txt", 0, 1, "El arroz se cuece."),
    ]
    return Indice(fragmentos, np.stack([eje(0), eje(0, {1: 1.0}), eje(2), eje(3)]), {}, "m")


CONSULTAS = {"que garantiza TCP": eje(0), "precio del plan": eje(2),
             "mundial de 1986": eje(6), "UDP": eje(1)}

PREGUNTAS = [Pregunta("que garantiza TCP", "apuntes/redes.pdf", 1),
             Pregunta("precio del plan", "tarifas.docx"),
             Pregunta("UDP", "apuntes/redes.pdf", 2),
             Pregunta("mundial de 1986", negativa=True)]


def test_plantilla_valida():
    preguntas = cargar_preguntas(ARCHIVO_EJEMPLO)
    assert 3 <= len(preguntas) <= 5
    assert any(p.negativa for p in preguntas) and any(p.pagina for p in preguntas)


def test_entrada_invalida(tmp_path):
    ruta = tmp_path / "p.json"
    ruta.write_text(json.dumps([{"pregunta": "sin archivo"}]))
    with pytest.raises(ValueError):
        cargar_preguntas(ruta)


def test_pasaje_correcto():
    p = Pasaje("apuntes/redes.pdf", "t", 14, 15, None, [0], [])
    assert pasaje_correcto(p, Pregunta("x", "apuntes/redes.pdf", 15))
    assert pasaje_correcto(p, Pregunta("x", "redes.pdf"))
    assert pasaje_correcto(p, Pregunta("x", "apuntes"))
    assert not pasaje_correcto(p, Pregunta("x", "apuntes/redes.pdf", 16))
    assert not pasaje_correcto(p, Pregunta("x", "otros"))


def test_metricas(indice, config):
    config.bm25_min = 100.0  # solo la via densa abre la puerta
    m = evaluar_configuracion(indice, config, ClienteFijo(CONSULTAS), PREGUNTAS)
    assert m.positivas == 3 and m.n_negativas == 1
    assert m.recall == pytest.approx(1.0)
    assert m.negativas == 1.0
    assert 0 < m.mrr <= 1.0
    assert m.combinada == pytest.approx(1.0)


def test_umbral_alto_cierra_la_puerta(indice, config):
    config.bm25_min = 100.0
    config.umbral = 0.99
    m = evaluar_configuracion(indice, config, ClienteFijo(CONSULTAS), PREGUNTAS)
    assert m.puerta_positivas < 1.0 and m.recall < 1.0 and m.negativas == 1.0


def test_vecinos_cambian_el_acierto_por_pagina(indice, config):
    config.bm25_min = 100.0
    config.top_k = 1
    solo_uno = [Pregunta("que garantiza TCP", "apuntes/redes.pdf", 2)]
    config.vecinos = 0
    sin = evaluar_configuracion(indice, config, ClienteFijo(CONSULTAS), solo_uno)
    config.vecinos = 1
    con = evaluar_configuracion(indice, config, ClienteFijo(CONSULTAS), solo_uno)
    assert sin.recall == 0.0 and con.recall == 1.0


def test_combinaciones(config):
    configs = list(combinaciones(config, {"umbral": [0.3, 0.5], "top_k": [4, 6, 8]}))
    assert len(configs) == 6
    assert {(c.umbral, c.top_k) for c in configs} == {(u, k) for u in (0.3, 0.5)
                                                      for k in (4, 6, 8)}
    assert config.umbral == 0.35, "la configuracion base no debe modificarse"


def test_cache_de_embeddings():
    fijo = ClienteFijo(CONSULTAS)
    cacheado = ClienteCacheado(fijo)
    cacheado.embeber(["UDP"])
    cacheado.embeber(["UDP", "precio del plan"])
    assert fijo.pedidas == [["UDP"], ["precio del plan"]]


def test_tabla_ordenada(indice, config):
    resultados = [evaluar_configuracion(indice, c, ClienteFijo(CONSULTAS), PREGUNTAS)
                  for c in combinaciones(config, {"umbral": [0.99, 0.35], "bm25_min": [100.0]})]
    tabla = formatear_tabla(resultados, ["umbral", "bm25_min"])
    lineas = tabla.splitlines()
    assert "recall@k" in lineas[0] and "combinada" in lineas[0]
    assert lineas[2].split()[0] == "0.35", "la mejor combinacion va primero"
