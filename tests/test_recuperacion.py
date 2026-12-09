"""Tests de recuperacion: RRF, puerta, corte, consulta multiple, pasajes (D1, D2, M3, M4, F2)."""

from typing import Dict, List

import numpy as np
import pytest

from rag.indice import Indice
from rag.recuperacion import (ESTADO_OK, ESTADO_SIN_COINCIDENCIAS, ESTADO_SIN_RUTA, Buscador,
                              Candidato, coincide_prefijo, corte_proporcional, evaluar_puerta,
                              fusionar_rrf, necesita_reescritura, unir_sin_solapamiento)

DIM = 8


def eje(i: int, mezcla: Dict[int, float] = None) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    v[i] = 1.0
    for j, peso in (mezcla or {}).items():
        v[j] += peso
    return v / np.linalg.norm(v)


class ClienteFijo:
    """Embebedor falso: cada consulta tiene un vector predefinido."""

    def __init__(self, vectores: Dict[str, np.ndarray]):
        self.vectores = vectores
        self.pedidas: List[List[str]] = []

    def embeber(self, textos):
        self.pedidas.append(list(textos))
        return np.stack([self.vectores[t] for t in textos])


def fragmento(archivo, posicion, total, texto, pagina=None, pagina_fin=None, seccion=None):
    return {"archivo": archivo, "texto": texto, "posicion": posicion, "total": total,
            "pagina": pagina, "pagina_fin": pagina_fin or pagina, "seccion": seccion,
            "tipo": "texto"}


@pytest.fixture
def indice():
    """
    Ocho fragmentos. El 0 y el 1 tratan de redes (eje 0); el 5 contiene un
    codigo de asignatura que solo BM25 puede encontrar (su vector es de otro
    tema); el resto es relleno de temas distintos.
    """
    fragmentos = [
        fragmento("redes.pdf", 0, 3, "El protocolo TCP garantiza entrega ordenada.", 1),
        fragmento("redes.pdf", 1, 3, "TCP usa numeros de secuencia y acuses.", 2),
        fragmento("redes.pdf", 2, 3, "UDP no garantiza la entrega.", 3),
        fragmento("cocina/arroz.txt", 0, 1, "El arroz se cuece en agua con sal."),
        fragmento("historia.txt", 0, 1, "La revolucion francesa empezo en 1789."),
        fragmento("malla/ramos.txt", 0, 1, "El ramo HARDE1302 se dicta en otono."),
        fragmento("musica.txt", 0, 1, "La guitarra tiene seis cuerdas."),
        fragmento("deporte.txt", 0, 1, "El futbol se juega con once jugadores."),
    ]
    vectores = np.stack([eje(0), eje(0, {1: 0.3}), eje(0, {2: 1.0}), eje(3), eje(4),
                         eje(5), eje(6), eje(7)])
    return Indice(fragmentos, vectores, {}, "falso")


def buscador(indice, config, consultas: Dict[str, np.ndarray], **cambios):
    for clave, valor in cambios.items():
        setattr(config, clave, valor)
    return Buscador(indice, config, ClienteFijo(consultas))


class TestRRF:
    def test_valores(self):
        puntos = fusionar_rrf([[1, 2], [2, 3]], k=60)
        assert puntos[2] == pytest.approx(1 / 62 + 1 / 61)
        assert puntos[1] == pytest.approx(1 / 61)
        assert puntos[3] == pytest.approx(1 / 62)

    def test_acierto_de_una_sola_via_con_el_corte_antiguo_desaparecia(self):
        # El caso del encargo: el corte de la version 1 (0.70 * mejor) sobre
        # RRF eliminaba el primero de una sola via.
        puntos = fusionar_rrf([[10, 20], [10, 30]])
        solo_bm25 = puntos[30]
        assert solo_bm25 < 0.70 * puntos[10]


class TestPuerta:
    def test_abre_por_coseno(self):
        p = evaluar_puerta(0.5, 1.0, umbral=0.35, bm25_min=3.0)
        assert p.abierta and "coseno" in p.motivo and "(abre)" in p.motivo

    def test_abre_por_bm25(self):
        p = evaluar_puerta(0.2, 5.0, umbral=0.35, bm25_min=3.0)
        assert p.abierta and "BM25 max 5.00 >= 3.00 (abre)" in p.motivo

    def test_cierra_si_ninguna(self):
        p = evaluar_puerta(0.2, 1.0, umbral=0.35, bm25_min=3.0)
        assert not p.abierta and "cerrada" in p.motivo

    def test_sin_via_lexica(self):
        assert not evaluar_puerta(0.1, None, 0.35, 3.0).abierta

    def test_reranker_decide_solo(self):
        assert not evaluar_puerta(0.9, 9.0, 0.35, 3.0, rerank_max=0.1, rerank_min=0.2).abierta
        assert evaluar_puerta(0.0, 0.0, 0.35, 3.0, rerank_max=0.3, rerank_min=0.2).abierta


class TestCorteProporcional:
    def test_sobre_coseno(self):
        cands = [Candidato(1, coseno=0.8), Candidato(2, coseno=0.6), Candidato(3, coseno=0.5)]
        assert [c.indice for c in corte_proporcional(cands, 0.7)] == [1, 2]


class TestBuscar:
    def test_acierto_solo_lexico_sobrevive_en_fusion(self, indice, config):
        # La consulta mezcla redes (denso) y un codigo exacto (solo BM25).
        b = buscador(indice, config, {"TCP y el ramo HARDE1302": eje(0)}, bm25_min=0.1)
        r = b.buscar(["TCP y el ramo HARDE1302"])
        assert r.estado == ESTADO_OK and r.criterio == "fusion"
        elegidos = [c.indice for c in r.seleccionados]
        assert 5 in elegidos, "el acierto de la via lexica debe llegar al modelo"
        assert 0 in elegidos

    def test_codigo_exacto_abre_la_puerta_por_bm25(self, indice, config):
        b = buscador(indice, config, {"HARDE1302": eje(1)}, bm25_min=0.1)
        r = b.buscar(["HARDE1302"])
        assert r.estado == ESTADO_OK
        assert r.criterio == "lexico"
        assert "BM25" in r.puerta.motivo and "(abre)" in r.puerta.motivo
        assert r.seleccionados[0].indice == 5

    def test_sin_coincidencias(self, indice, config):
        # Vector sin parecido y ninguna palabra en comun.
        b = buscador(indice, config, {"astronomia planetaria": eje(1)})
        r = b.buscar(["astronomia planetaria"])
        assert r.estado == ESTADO_SIN_COINCIDENCIAS
        assert not r.puerta.abierta

    def test_coincidencia_lexica_debil_no_abre(self, indice, config):
        b = buscador(indice, config, {"agua": eje(1)}, bm25_min=50.0)
        r = b.buscar(["agua"])
        assert r.estado == ESTADO_SIN_COINCIDENCIAS
        assert "BM25" in r.puerta.motivo

    def test_modo_denso_aplica_corte_proporcional(self, indice, config):
        b = buscador(indice, config, {"tcp": eje(0)}, hibrido=False, proporcion=0.9)
        r = b.buscar(["tcp"])
        assert r.criterio == "denso"
        # eje(0,{2:1}) tiene coseno 0.707 < 0.9: queda fuera.
        assert [c.indice for c in r.seleccionados] == [0, 1]

    def test_top_k(self, indice, config):
        b = buscador(indice, config, {"tcp": eje(0)}, hibrido=False, proporcion=0.0, top_k=1)
        assert len(b.buscar(["tcp"]).seleccionados) == 1

    def test_consulta_multiple_embebe_ambas_y_fusiona(self, indice, config):
        consultas = {"y eso": eje(1), "como cocer arroz": eje(3)}
        b = buscador(indice, config, consultas, bm25_min=0.1)
        r = b.buscar(["y eso", "como cocer arroz"])
        assert b.cliente.pedidas == [["y eso", "como cocer arroz"]]
        assert r.estado == ESTADO_OK
        assert r.seleccionados[0].indice == 3

    def test_filtro_por_prefijo(self, indice, config):
        b = buscador(indice, config, {"tcp": eje(0)}, bm25_min=0.1)
        r = b.buscar(["tcp"], prefijo="malla")
        assert all(indice.fragmentos[c.indice]["archivo"].startswith("malla/")
                   for c in r.candidatos)

    def test_prefijo_inexistente_sugiere_rutas(self, indice, config):
        b = buscador(indice, config, {"tcp": eje(0)})
        r = b.buscar(["tcp"], prefijo="cosina")
        assert r.estado == ESTADO_SIN_RUTA
        assert "cocina" in r.sugerencias or "cocina/arroz.txt" in r.sugerencias


class TestPasajes:
    def test_vecinos_se_funden_con_rango_de_paginas(self, indice, config):
        b = buscador(indice, config, {})
        pasajes = b.pasajes([Candidato(1), Candidato(0)], vecinos=1)
        assert len(pasajes) == 1
        p = pasajes[0]
        assert p.indices == [0, 1, 2]
        assert p.etiqueta == "Archivo: redes.pdf, p. 1-3"
        assert p.texto.index("TCP garantiza") < p.texto.index("UDP")

    def test_archivos_distintos_no_se_mezclan_y_respetan_relevancia(self, indice, config):
        b = buscador(indice, config, {})
        pasajes = b.pasajes([Candidato(5), Candidato(0)], vecinos=0)
        assert [p.archivo for p in pasajes] == ["malla/ramos.txt", "redes.pdf"]
        assert pasajes[1].etiqueta == "Archivo: redes.pdf, p. 1"
        assert pasajes[0].etiqueta == "Archivo: malla/ramos.txt"

    def test_huecos_no_se_unen(self, indice, config):
        b = buscador(indice, config, {})
        pasajes = b.pasajes([Candidato(0), Candidato(2)], vecinos=0)
        assert len(pasajes) == 2

    def test_solapamiento_por_parrafos(self):
        a = "uno\n\ndos\n\ntres"
        b = "dos\n\ntres\n\ncuatro"
        assert unir_sin_solapamiento(a, b) == "uno\n\ndos\n\ntres\n\ncuatro"

    def test_solapamiento_por_caracteres(self):
        a = "El texto termina con una frase compartida entre ambos"
        b = "una frase compartida entre ambos y sigue despues."
        assert unir_sin_solapamiento(a, b) == \
            "El texto termina con una frase compartida entre ambos y sigue despues."

    def test_sin_solapamiento(self):
        assert unir_sin_solapamiento("a.", "b.") == "a.\n\nb."


class TestPrefijo:
    @pytest.mark.parametrize("archivo,prefijo,esperado", [
        ("apuntes/redes.pdf", "apuntes", True),
        ("apuntes/redes.pdf", "apuntes/", True),
        ("apuntes2/x.pdf", "apuntes", False),
        ("apuntes/redes.pdf", "apuntes/redes.pdf", True),
        ("apuntes/redes.pdf", "apuntes/red", True),
        ("apuntes/sub/x.pdf", "apuntes/su", False),
    ])
    def test_coincidencias(self, archivo, prefijo, esperado):
        from rag.recuperacion import normalizar_prefijo
        assert coincide_prefijo(archivo, normalizar_prefijo(prefijo)) is esperado


class TestReescritura:
    @pytest.mark.parametrize("pregunta", [
        "y eso como se configura", "¿Y cómo se instala?", "explicame lo anterior",
        "pero en Windows", "como se configura",
    ])
    def test_dispara(self, pregunta):
        assert necesita_reescritura(pregunta, hay_historial=True)

    @pytest.mark.parametrize("pregunta", [
        "¿Qué es esta función de activación en redes neuronales?",
        "¿Se puede usar también en Windows con Python 3.13?",
        "explica la capa de red del modelo OSI",
        "este algoritmo de ordenamiento es estable o no lo es",
        "REDES1303", "HARDE1302 horario", "TCP", "RFC 5246",
    ])
    def test_no_dispara_en_preguntas_autonomas(self, pregunta):
        assert not necesita_reescritura(pregunta, hay_historial=True)

    def test_sin_historial_nunca(self):
        assert not necesita_reescritura("y eso", hay_historial=False)


class TestConsultaDeBusqueda:
    @pytest.mark.parametrize("pregunta,esperada", [
        ("¿Cuánto cuesta el plan Pro? Una frase.", "¿Cuánto cuesta el plan Pro?"),
        ("Estoy usando Celery; responde en una frase", "Estoy usando Celery"),
        ("que es TCP, en dos parrafos por favor", "que es TCP"),
        ("explica UDP. Responda en tres frases como maximo.", "explica UDP."),
        ("que es Docker? sin markdown", "que es Docker?"),
        ("que es Docker? de forma breve", "que es Docker?"),
    ])
    def test_quita_instrucciones_de_formato(self, pregunta, esperada):
        from rag.recuperacion import consulta_de_busqueda
        assert consulta_de_busqueda(pregunta) == esperada

    @pytest.mark.parametrize("pregunta", [
        "que es una frase subordinada",
        "lista de puntos de acceso en Linux",
        "dime en una sola frase que es Docker",
        "Una frase.",
        "cuantas palabras tiene el Quijote",
    ])
    def test_no_toca_lo_que_no_es_instruccion(self, pregunta):
        from rag.recuperacion import consulta_de_busqueda
        assert consulta_de_busqueda(pregunta) == pregunta


def test_el_asistente_busca_sin_la_instruccion_y_genera_con_ella(config, ollama, cliente, capsys):
    from rag.asistente import Asistente
    from rag.indice import indexar
    config.documentos.mkdir(parents=True, exist_ok=True)
    (config.documentos / "t.txt").write_text("Plan Pro 25 USD. " * 20)
    indexar(config, cliente, escribir=lambda s: None)
    a = Asistente(config, cliente, escribir=lambda s: None)
    a.modo = "documentos"
    a.responder("cuanto cuesta el plan Pro? Una frase.")
    embebidas = [t for p in ollama.peticiones if p.get("url", "").endswith("/api/embed")
                 for t in p["json"]["input"]]
    assert "cuanto cuesta el plan Pro?" in embebidas
    assert not any("Una frase" in t for t in embebidas)
    assert "Pregunta: cuanto cuesta el plan Pro? Una frase." in \
        ollama.cuerpos_chat()[-1]["messages"][-1]["content"]
