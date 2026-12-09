"""Tests de la inyeccion del perfil por relevancia (M9, D9, D11 cabecera)."""

import numpy as np
import pytest

from perfil.gestor import GestorPerfil
from perfil.inyeccion import CABECERA_PROMPT, CABECERA_RESPUESTA, SelectorPerfil

RESPUESTAS = {
    "Prefieres respuestas cortas y directas, o explicaciones detalladas?": "cortas y directas",
    "Prefieres listas y vinetas, o texto corrido?": "listas y vinetas",
    "Si no estoy seguro de algo, prefieres que lo diga o que igual arriesgue una respuesta?":
        "decirlo claramente",
    "Que editor o IDE usas para trabajar?": "Neovim",
    "Que version de Python usas y como manejas los entornos?": "3.13 con uv",
    "En que zona horaria estas?": "America/Santiago",
    "Que hobbies tienes fuera del trabajo?": "videojuegos",
    "Cuales son tus temas o areas de mayor interes?": "trading y probabilidad",
    "Cuando haya contradiccion entre tus documentos y mi conocimiento, cual priorizo?":
        "prioriza mis documentos",
    # Comportamiento (D9): nunca se inyecta.
    "Hay informacion que prefieres que nunca guarde sobre ti?": "nada sobre mi salud",
    "Quieres que te avise cada vez que guardo una preferencia nueva?": "no hace falta",
    "Te interesa ver cuantos fragmentos recupere y su puntaje, o solo la respuesta?": "si",
}


class Embebedor:
    """Vector por palabra clave, para controlar la similitud."""

    TEMAS = ["python", "neovim", "trading", "videojuegos", "santiago", "documentos"]

    def __init__(self):
        self.llamadas = []

    def __call__(self, textos):
        self.llamadas.append(list(textos))
        salida = []
        for t in textos:
            v = np.array([1.0 if tema in t.lower() else 0.0 for tema in self.TEMAS] + [0.1],
                         dtype="float32")
            salida.append(v / np.linalg.norm(v))
        return np.stack(salida)


@pytest.fixture
def gestor(tmp_path):
    g = GestorPerfil(tmp_path / "p.db")
    for texto, respuesta in RESPUESTAS.items():
        pid = g.conn.execute("SELECT id FROM preguntas WHERE texto = ?", (texto,)).fetchone()["id"]
        g.guardar_respuesta(pid, respuesta)
    yield g
    g.cerrar()


def test_formato_y_comunicacion_siempre(gestor):
    ctx = SelectorPerfil(gestor, Embebedor(), "m", n=1).construir("respuesta", "trading")
    assert ctx.texto.startswith(CABECERA_RESPUESTA)
    assert "Formato por defecto, salvo que la pregunta pida otro: una lista de vinetas breve" in ctx.texto
    assert "Ante incertidumbre, el asistente debe: decirlo claramente" in ctx.texto


def test_comportamiento_nunca_se_inyecta(gestor):
    ctx = SelectorPerfil(gestor, Embebedor(), "m", n=50).construir("respuesta", "salud")
    for rastro in ("nada sobre mi salud", "no hace falta", "puntaje"):
        assert rastro not in ctx.texto
    assert "MEMORIA Y CONTROL" not in ctx.texto


def test_rag_que_el_modelo_puede_cumplir_si_se_inyecta(gestor):
    ctx = SelectorPerfil(gestor, Embebedor(), "m", n=50).construir("respuesta", "x")
    assert "prioriza mis documentos" in ctx.texto


def test_seleccion_por_relevancia(gestor):
    ctx = SelectorPerfil(gestor, Embebedor(), "m", n=1).construir("respuesta", "estrategias de trading")
    assert [l.texto for l in ctx.elegidas] == [
        "Temas y areas de mayor interes del usuario: trading y probabilidad"]
    assert "Neovim" not in ctx.texto
    assert ctx.descartadas > 0


def test_cache_de_embeddings(gestor):
    emb = Embebedor()
    selector = SelectorPerfil(gestor, emb, "m", n=1)
    selector.construir("respuesta", "trading")
    primera = sum(len(l) for l in emb.llamadas)
    selector.construir("respuesta", "neovim")
    segunda = sum(len(l) for l in emb.llamadas) - primera
    assert segunda == 1, "solo deberia embeberse la consulta nueva"


def test_sin_embebedor_orden_estable(gestor):
    ctx = SelectorPerfil(gestor, None, "m", n=2).construir("respuesta", "trading")
    assert len(ctx.elegidas) == 2


def test_hechos_confirmados_por_relevancia(gestor):
    gestor.guardar_hecho("editor_habitual", "tecnico", "neovim con lazy", estado="confirmado")
    gestor.guardar_hecho("mascota", "gustos", "gato", estado="pendiente")
    ctx = SelectorPerfil(gestor, Embebedor(), "m", n=50).construir("respuesta", "neovim")
    assert "Editor habitual del usuario: neovim con lazy" in ctx.texto
    assert "gato" not in ctx.texto


def test_destino_prompt(gestor):
    selector = SelectorPerfil(gestor, Embebedor(), "m", n=50)
    no_tecnico = selector.construir("prompt", "x", peticion_tecnica=False).texto
    assert no_tecnico.startswith(CABECERA_PROMPT)
    assert "Neovim" not in no_tecnico and "America/Santiago" not in no_tecnico
    assert "prioriza mis documentos" not in no_tecnico
    tecnico = selector.construir("prompt", "x", peticion_tecnica=True).texto
    assert "Neovim" in tecnico and "prioriza mis documentos" not in tecnico


def test_una_sola_cabecera_y_sin_interrogaciones(gestor):
    for destino in ("respuesta", "prompt"):
        texto = SelectorPerfil(gestor, Embebedor(), "m", n=50).construir(destino, "x", True).texto
        assert texto.count("Perfil del usuario") == 1
        assert "?" not in texto and "{respuesta}" not in texto


def test_perfil_vacio(tmp_path):
    g = GestorPerfil(tmp_path / "v.db")
    assert SelectorPerfil(g, Embebedor(), "m").construir("respuesta", "x").texto == ""
    g.cerrar()


def test_depuracion(gestor):
    lineas = SelectorPerfil(gestor, Embebedor(), "m", n=1).construir(
        "respuesta", "trading").lineas_depuracion()
    assert any("relevante" in l and "trading" in l for l in lineas)
