"""Tests de la configuracion (M10)."""

from pathlib import Path

import pytest

from rag.config import CARPETA_PROGRAMA, Config, ErrorConfiguracion


def test_valores_por_defecto_de_la_version_1():
    c = Config.desde_entorno({})
    assert c.modelo == "qwen3.5:4b-q8_0"
    assert c.modelo_embeddings == "bge-m3"
    assert (c.num_ctx, c.num_batch) == (16384, 256)
    assert (c.umbral, c.proporcion, c.top_k, c.candidatos, c.vecinos) == (0.35, 0.70, 6, 30, 1)
    assert c.keep_alive == "30m"
    assert c.validar() == []


def test_lee_variables():
    c = Config.desde_entorno({"RAG_TOP_K": "8", "RAG_UMBRAL": "0,5",
                              "RAG_RERANK": "si", "OLLAMA_URL": "http://x:1/"})
    assert c.top_k == 8 and c.umbral == 0.5 and c.rerank is True
    assert c.ollama_url == "http://x:1"


def test_booleano_invalido_se_rechaza():
    with pytest.raises(ErrorConfiguracion):
        Config.desde_entorno({"RAG_RERANK": "quizas"})


def test_numero_invalido_se_rechaza():
    with pytest.raises(ErrorConfiguracion):
        Config.desde_entorno({"RAG_TOP_K": "seis"})


@pytest.mark.parametrize("variable,valor", [
    ("RAG_TOP_K", "0"), ("RAG_PROPORCION", "7"), ("RAG_UMBRAL", "-1"),
    ("RAG_VECINOS", "9"), ("RAG_RERANK_MIN", "2"),
])
def test_rangos(variable, valor):
    assert Config.desde_entorno({variable: valor}).validar()


def test_coherencia_top_k_candidatos():
    errores = Config.desde_entorno({"RAG_TOP_K": "40", "RAG_CANDIDATOS": "10"}).validar()
    assert any("CANDIDATOS" in e for e in errores)


def test_num_predict_no_puede_comerse_el_contexto():
    errores = Config.desde_entorno({"RAG_NUM_CTX": "4096", "RAG_NUM_PREDICT": "3000"}).validar()
    assert errores


def test_ruta_relativa_se_resuelve_desde_el_programa():
    c = Config.desde_entorno({"RAG_DOCUMENTOS": "otra"})
    assert c.documentos == CARPETA_PROGRAMA / "otra"
    absoluta = Config.desde_entorno({"RAG_DOCUMENTOS": "/tmp/docs"})
    assert absoluta.documentos == Path("/tmp/docs")


def test_resumen_para_la_cabecera():
    lineas = Config().resumen()
    assert any("BM25" in l for l in lineas)
    assert any("num_ctx" in l for l in lineas)


def test_voz_por_defecto_y_variables():
    c = Config.desde_entorno({})
    assert c.voz is True and c.voz_velocidad == 1.0
    assert c.voz_modelo.name == "es_MX-claude-high.onnx" and c.voz_modelo.is_absolute()
    c = Config.desde_entorno({"RAG_VOZ": "0", "RAG_VOZ_VELOCIDAD": "1,2",
                              "RAG_VOZ_MODELO": "/tmp/otra.onnx"})
    assert (c.voz, c.voz_velocidad, c.voz_modelo) == (False, 1.2, Path("/tmp/otra.onnx"))
    assert c.validar() == []


def test_voz_valores_invalidos():
    with pytest.raises(ErrorConfiguracion):
        Config.desde_entorno({"RAG_VOZ": "quizas"})
    assert Config.desde_entorno({"RAG_VOZ_VELOCIDAD": "5"}).validar()


def test_voz_inexistente_no_impide_arrancar():
    # Falta de voz = aviso y solo texto, nunca un error de configuracion.
    assert Config.desde_entorno({"RAG_VOZ_MODELO": "/no/existe.onnx"}).validar() == []
