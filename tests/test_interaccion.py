"""Tests del dialogo de /conoceme (D8 confirmacion, D11 saltar/nunca/listo)."""

import json

import pytest

from perfil.gestor import GestorPerfil
from perfil.interaccion import sesion_conoceme


@pytest.fixture
def gestor(tmp_path):
    g = GestorPerfil(tmp_path / "p.db")
    yield g
    g.cerrar()


def correr(gestor, entradas, llamada=None, n=4):
    iterador = iter(entradas)
    salida = []
    preguntadas = []

    def escribir(texto):
        salida.append(texto)
        if texto.endswith("?"):
            preguntadas.append(texto)

    hechas = sesion_conoceme(gestor, n, 30, 7, llamada, lambda _: next(iterador), escribir)
    return hechas, salida, preguntadas


def test_saltar_nunca_listo(gestor):
    hechas, salida, preguntadas = correr(gestor, ["saltar", "nunca", "listo"])
    assert hechas == 0
    fila_saltada = gestor.conn.execute("SELECT * FROM preguntas WHERE texto = ?",
                                       (preguntadas[0],)).fetchone()
    fila_nunca = gestor.conn.execute("SELECT * FROM preguntas WHERE texto = ?",
                                     (preguntadas[1],)).fetchone()
    assert fila_saltada["pospuesta_hasta"] is not None
    assert fila_nunca["estado"] == "descartada"
    assert len(preguntadas) == 3


def test_intro_vacio_equivale_a_saltar(gestor):
    _, salida, _ = correr(gestor, ["", "listo"])
    assert any("saltada" in s for s in salida)


def test_respuesta_con_confirmacion(gestor):
    gestor.conn.execute("UPDATE preguntas SET estado = 'descartada' WHERE texto != ?",
                        ("Quieres markdown, o texto plano por leerlo en terminal?",))
    llamada = lambda p, s, e: json.dumps({"marcado": "plano"})  # noqa: E731
    hechas, salida, _ = correr(gestor, ["sin markdown", "s"], llamada)
    assert hechas == 1
    assert any("Entendido como: texto plano, sin markdown. Es correcto? [s/n]" in s
               for s in salida)
    fila = gestor.respuestas_actuales()[0]
    assert fila["confirmada"] == 1 and json.loads(fila["valor_normalizado"]) == "plano"


def test_respuesta_rechazada_usa_la_lectura_literal(gestor):
    gestor.conn.execute("UPDATE preguntas SET estado = 'descartada' WHERE texto != ?",
                        ("Quieres markdown, o texto plano por leerlo en terminal?",))
    llamada = lambda p, s, e: json.dumps({"marcado": "markdown"})  # noqa: E731
    _, salida, _ = correr(gestor, ["sin markdown", "n"], llamada)
    assert any("lectura literal: texto plano" in s for s in salida)
    assert gestor.respuestas_actuales()[0]["confirmada"] == 0
    assert gestor.valores_facetas()["marcado"] == "plano"


def test_sin_modelo_guarda_literal(gestor):
    hechas, _, _ = correr(gestor, ["algo", "listo"], llamada=None)
    assert hechas == 1


def test_pregunta_del_modelo_muestra_el_motivo(gestor):
    gestor.conn.execute("UPDATE preguntas SET estado = 'descartada'")
    gestor.agregar_pregunta("tecnico", "Usas Docker en tus proyectos?", "Uso de Docker: {respuesta}",
                            origen="modelo", motivo="su consulta sobre Django")
    _, salida, _ = correr(gestor, ["listo"])
    assert "(surge de: su consulta sobre Django)" in salida


@pytest.mark.parametrize("texto,esperado", [
    ("s", True), ("Sí", True), ("si, correcto", True), ("n", False), ("no", False), ("", False),
])
def test_es_confirmacion(texto, esperado):
    from perfil.interaccion import es_confirmacion
    assert es_confirmacion(texto) is esperado
