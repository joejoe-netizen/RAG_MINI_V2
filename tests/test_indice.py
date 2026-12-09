"""Tests del indice incremental sin FAISS (D11, D6, M5)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rag import indice as modulo_indice
from rag.indice import VERSION_INDICE, cargar, indexar, listar_documentos
from tests.simulador import OllamaFalso


def _silencio(_):
    pass


def _escribir(ruta: Path, texto: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8")


def _embebidos(ollama: OllamaFalso) -> list:
    textos = []
    for p in ollama.peticiones:
        if p.get("url", "").endswith("/api/embed"):
            textos.extend(p["json"]["input"])
    return textos


@pytest.fixture
def docs(config):
    _escribir(config.documentos / "tema1.txt", "Raiz. " + "Texto de la raiz sobre redes. " * 20)
    _escribir(config.documentos / "a" / "tema1.txt", "Carpeta a. " + "Texto sobre bases de datos. " * 20)
    _escribir(config.documentos / "b" / "notas.md", "# Protocolos\n\n" + "TCP y UDP transportan. " * 20)
    return config.documentos


def test_subcarpetas_y_homonimos_no_colisionan(config, cliente, docs):
    ind = indexar(config, cliente, escribir=_silencio)
    archivos = {f["archivo"] for f in ind.fragmentos}
    assert archivos == {"tema1.txt", "a/tema1.txt", "b/notas.md"}
    assert set(ind.archivos) == archivos


def test_texto_se_guarda_una_sola_vez(config, cliente, docs):
    indexar(config, cliente, escribir=_silencio)
    fragmentos = json.loads((config.ruta_indice / "fragmentos.json").read_text())
    for f in fragmentos:
        assert set(f) == {"archivo", "texto", "posicion", "total", "pagina",
                          "pagina_fin", "seccion", "tipo"}
    assert not (config.ruta_indice / "faiss_index").exists()


def test_cabecera_contextual_al_embeber_pero_no_en_el_texto(config, ollama, cliente, docs):
    ind = indexar(config, cliente, escribir=_silencio)
    embebidos = _embebidos(ollama)
    assert any(t.startswith("b/notas.md › Protocolos\n\n") for t in embebidos)
    notas = [f for f in ind.fragmentos if f["archivo"] == "b/notas.md"][0]
    assert notas["seccion"] == "Protocolos"
    assert "›" not in notas["texto"]


def test_incremental_reutiliza_y_reembebe_solo_lo_cambiado(config, ollama, cliente, docs):
    primero = indexar(config, cliente, escribir=_silencio)
    antes = len(_embebidos(ollama))
    segundo = indexar(config, cliente, escribir=_silencio)
    assert len(_embebidos(ollama)) == antes, "no deberia reembeber nada"
    assert np.array_equal(primero.vectores, segundo.vectores)

    _escribir(docs / "a" / "tema1.txt", "Contenido nuevo distinto. " * 30)
    tercero = indexar(config, cliente, escribir=_silencio)
    nuevos = _embebidos(ollama)[antes:]
    assert nuevos and all(t.startswith("a/tema1.txt") for t in nuevos)
    assert len(tercero.fragmentos) == tercero.vectores.shape[0]


def test_indexar_todo_reembebe_todo(config, ollama, cliente, docs):
    indexar(config, cliente, escribir=_silencio)
    antes = len(_embebidos(ollama))
    indexar(config, cliente, completo=True, escribir=_silencio)
    assert len(_embebidos(ollama)) == 2 * antes


def test_archivo_sin_fragmentos_no_se_reprocesa(config, cliente, docs, monkeypatch):
    _escribir(docs / "vacio.txt", "   \n\n  ")
    llamadas = []
    original = modulo_indice.extraer

    def espia(ruta, *a, **k):
        llamadas.append(ruta.name)
        return original(ruta, *a, **k)

    monkeypatch.setattr(modulo_indice, "extraer", espia)
    ind = indexar(config, cliente, escribir=_silencio)
    assert ind.archivos["vacio.txt"]["fragmentos"] == 0
    llamadas.clear()
    indexar(config, cliente, escribir=_silencio)
    assert llamadas == [], "ningun archivo sin cambios deberia volver a extraerse"


def test_archivos_ocultos_y_extensiones(config, docs):
    _escribir(docs / ".git" / "x.txt", "oculto")
    _escribir(docs / "script.py", "print(1)")
    rutas = [r for r, _ in listar_documentos(docs, indexar_codigo=False)]
    assert ".git/x.txt" not in rutas and "script.py" not in rutas
    assert "script.py" in [r for r, _ in listar_documentos(docs, indexar_codigo=True)]


def test_codigo_se_indexa_con_su_troceador(config, cliente, docs):
    config.indexar_codigo = True
    _escribir(docs / "m.py", "def f():\n    return 1\n")
    ind = indexar(config, cliente, escribir=_silencio)
    frag = [f for f in ind.fragmentos if f["archivo"] == "m.py"][0]
    assert frag["tipo"] == "codigo" and frag["seccion"] == "def f"


class TestCarga:
    def test_carga_correcta(self, config, cliente, docs):
        creado = indexar(config, cliente, escribir=_silencio)
        cargado = cargar(config.ruta_indice, config.modelo_embeddings, cliente.dimension)
        assert cargado.indice is not None
        assert cargado.indice.fragmentos == creado.fragmentos
        assert np.allclose(cargado.indice.vectores, creado.vectores)

    def test_sin_indice(self, config):
        r = cargar(config.ruta_indice, "bge-m3", 3)
        assert r.indice is None and r.motivo == ""

    def test_indice_de_la_version_1(self, config):
        config.ruta_indice.mkdir(parents=True)
        (config.ruta_indice / "faiss_index").write_bytes(b"x")
        r = cargar(config.ruta_indice, "bge-m3", 3)
        assert r.indice is None and "version 1" in r.motivo and "/indexar todo" in r.motivo

    def test_version_distinta(self, config, cliente, docs):
        indexar(config, cliente, escribir=_silencio)
        sello = config.ruta_indice / "index_meta.json"
        datos = json.loads(sello.read_text())
        datos["version"] = VERSION_INDICE - 1
        sello.write_text(json.dumps(datos))
        assert "formato anterior" in cargar(config.ruta_indice, config.modelo_embeddings, 3).motivo

    def test_modelo_distinto(self, config, cliente, docs):
        indexar(config, cliente, escribir=_silencio)
        r = cargar(config.ruta_indice, "nomic-embed-text", 3)
        assert r.indice is None and "nomic-embed-text" in r.motivo

    def test_escritura_interrumpida_se_detecta(self, config, cliente, docs):
        indexar(config, cliente, escribir=_silencio)
        # Simula que se escribieron vectores nuevos pero no el sello.
        np.save(config.ruta_indice / "embeddings.npy", np.ones((1, 3), dtype="float32"))
        r = cargar(config.ruta_indice, config.modelo_embeddings, 3)
        assert r.indice is None and "incompleto" in r.motivo

    def test_no_quedan_temporales(self, config, cliente, docs):
        indexar(config, cliente, escribir=_silencio)
        assert not list(config.ruta_indice.glob("*.tmp"))

    def test_fallo_del_embebedor_no_toca_el_disco(self, config, ollama, cliente, docs):
        indexar(config, cliente, escribir=_silencio)
        sello_antes = (config.ruta_indice / "index_meta.json").read_text()
        _escribir(docs / "nuevo.txt", "Algo nuevo que embeber. " * 10)
        ollama.caido = True
        assert indexar(config, cliente, escribir=_silencio) is None
        assert (config.ruta_indice / "index_meta.json").read_text() == sello_antes
