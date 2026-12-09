"""Tests del resumen map-reduce (F3)."""

import numpy as np

from rag.indice import Indice
from rag.ollama_cliente import ClienteOllama
from rag.resumen import agrupar, agrupar_textos, archivos_coincidentes, resumir
from tests.simulador import OllamaFalso


def indice_de(paginas: int, palabras: int = 200) -> Indice:
    fragmentos = []
    for i in range(paginas):
        texto = f"Pagina {i + 1}. " + " ".join(["dato"] * palabras)
        fragmentos.append({"archivo": "libros/largo.pdf", "texto": texto, "posicion": i,
                           "total": paginas, "pagina": i + 1, "pagina_fin": i + 1,
                           "seccion": None, "tipo": "texto"})
    fragmentos.append({"archivo": "otro.txt", "texto": "x", "posicion": 0, "total": 1,
                       "pagina": None, "pagina_fin": None, "seccion": None, "tipo": "texto"})
    return Indice(fragmentos, np.zeros((len(fragmentos), 3), dtype="float32"), {}, "m")


def test_agrupar_respeta_el_limite_y_el_orden():
    tramos = agrupar(indice_de(10), "libros/largo.pdf", 3000)
    assert len(tramos) > 1
    assert all(len(t.texto) <= 3000 for t in tramos)
    assert tramos[0].etiqueta.startswith("p. 1")
    assert tramos[-1].pagina_fin == 10


def test_agrupar_textos():
    grupos = agrupar_textos(["a" * 40, "b" * 40, "c" * 40], 90)
    assert [len(g) for g in grupos] == [2, 1]


def test_archivos_coincidentes():
    ind = indice_de(2)
    assert archivos_coincidentes(ind, "libros/largo.pdf") == ["libros/largo.pdf"]
    assert archivos_coincidentes(ind, "largo.pdf") == ["libros/largo.pdf"]
    assert archivos_coincidentes(ind, "libros") == ["libros/largo.pdf"]
    assert archivos_coincidentes(ind, "nada") == []


def test_resumir_map_reduce_en_varios_niveles(config):
    config.num_ctx = 2048  # ventana minima para forzar varios niveles de reduce
    config.num_predict = 1000
    llamadas = []

    def responder(cuerpo):
        llamadas.append(cuerpo)
        return "Resumen parcial " + "palabra " * 150

    cliente = ClienteOllama(config, transporte=OllamaFalso(respuesta_chat=responder))
    emitido = []
    texto = resumir(indice_de(60), "libros/largo.pdf", config, cliente, emitido.append,
                    escribir=lambda s: None)
    assert texto and "".join(emitido).strip() == texto
    prompts = [c["messages"][-1]["content"] for c in llamadas]
    mapas = [p for p in prompts if p.startswith("Texto del documento")]
    combinaciones = [p for p in prompts if p.startswith("Resumenes parciales consecutivos")]
    assert len(mapas) > 1
    assert combinaciones, "con una ventana pequena debe haber reduce en varios niveles"
    assert "[p. 1" in combinaciones[0]
    assert llamadas[-1]["stream"] is True
    for cuerpo in llamadas:
        assert cuerpo["options"]["num_ctx"] == 2048


def test_documento_que_cabe_entero_usa_una_sola_llamada(config):
    llamadas = []

    def responder(cuerpo):
        llamadas.append(cuerpo)
        return "Resumen del documento."

    cliente = ClienteOllama(config, transporte=OllamaFalso(respuesta_chat=responder))
    texto = resumir(indice_de(3, palabras=50), "libros/largo.pdf", config, cliente,
                    lambda t: None, escribir=lambda s: None)
    assert texto == "Resumen del documento."
    assert len(llamadas) == 1 and llamadas[0]["stream"] is True
    assert "Documento completo libros/largo.pdf" in llamadas[0]["messages"][-1]["content"]
