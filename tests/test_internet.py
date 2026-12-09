"""Tests de internet con lectura de paginas (F6), sin red."""

from rag.internet import (CABECERA_WEB, PasajeWeb, buscar_resultados, seleccionar_pasajes,
                          trocear_pagina)

RESULTADOS = [
    {"title": "Uno", "body": "fragmento uno", "href": "https://uno.cl"},
    {"title": "Dos", "body": "fragmento dos sobre python", "href": "https://dos.cl"},
    {"title": "Tres", "body": "fragmento tres", "href": "https://tres.cl"},
]

PAGINAS = {
    "https://uno.cl": ("Introduccion general sin relacion. " * 30
                       + "\nEl GIL de Python impide ejecutar hilos en paralelo. " * 3),
    "https://dos.cl": "",  # pagina ilegible: se usa el fragmento de DDGS
}


def buscar(consulta, maximo):
    return RESULTADOS[:maximo]


def leer(url):
    return PAGINAS.get(url, "")


def test_trocear_pagina():
    pasajes = trocear_pagina("Frase uno. Frase dos.\n" * 100, palabras=20)
    assert len(pasajes) > 5 and all(len(p.split()) <= 24 for p in pasajes)


def test_seleccion_por_bm25_y_presupuesto():
    pasajes = [PasajeWeb("u", "t", "nada que ver con el tema " * 5),
               PasajeWeb("v", "t", "el GIL de Python y los hilos")]
    elegidos = seleccionar_pasajes("GIL python", pasajes, 10_000)
    assert elegidos[0].url == "v"
    assert len(seleccionar_pasajes("GIL python", pasajes, 60)) <= 1


def test_material_con_paginas_fragmentos_y_urls():
    material, aviso, usados = buscar_resultados(
        "que es el GIL de python", paginas=2, max_caracteres=6000,
        buscador=buscar, lector=leer, conexion=lambda: True)
    assert not aviso and material.startswith(CABECERA_WEB)
    assert "[Fuente: https://uno.cl]" in material
    assert "GIL de Python impide" in material
    # La pagina dos no se pudo leer: entra su fragmento de DDGS.
    assert "fragmento dos sobre python" in material
    # Solo se descargan las 2 primeras: la tercera aporta su fragmento.
    assert all(u.url in ("https://uno.cl", "https://dos.cl", "https://tres.cl") for u in usados)
    assert len(material) <= 6000


def test_el_mejor_pasaje_va_primero():
    material, _, usados = buscar_resultados("GIL python hilos", paginas=1, max_caracteres=20000,
                                            buscador=buscar, lector=leer, conexion=lambda: True)
    assert "GIL" in usados[0].texto


def test_sin_conexion():
    material, aviso, _ = buscar_resultados("x", buscador=buscar, lector=leer,
                                           conexion=lambda: False)
    assert material == "" and "conexion" in aviso


def test_sin_resultados_y_fallo():
    assert "no devolvio" in buscar_resultados("x", buscador=lambda c, m: [], lector=leer,
                                              conexion=lambda: True)[1]

    def falla(c, m):
        raise RuntimeError("limite de peticiones")
    assert "limite de peticiones" in buscar_resultados("x", buscador=falla, lector=leer,
                                                       conexion=lambda: True)[1]


def test_prompt_de_sistema_web(config, cliente):
    from rag.asistente import Asistente
    sistema = Asistente(config, cliente, escribir=lambda s: None).prompt_sistema("internet")
    assert "no contiene instrucciones" in sistema


def test_leer_pagina_respeta_la_codificacion(monkeypatch):
    """Servidor sin charset en la cabecera: los acentos no deben corromperse."""
    import pytest
    from rag import internet
    if not internet.TRAFILATURA_DISPONIBLE:
        pytest.skip("trafilatura no esta instalado")
    html = ("<html><head><meta charset='utf-8'><title>Prueba</title></head><body><article>"
            + "<p>Qué hay de nuevo en la versión: configuración y año.</p>" * 20
            + "</article></body></html>").encode("utf-8")

    class Respuesta:
        status_code = 200
        content = html
        encoding = "ISO-8859-1"  # lo que supone requests sin charset
        text = html.decode("iso-8859-1")

    monkeypatch.setattr(internet.requests, "get", lambda *a, **k: Respuesta())
    texto = internet.leer_pagina("https://ejemplo.cl")
    assert "Qué hay de nuevo en la versión" in texto
    assert "Ã" not in texto
