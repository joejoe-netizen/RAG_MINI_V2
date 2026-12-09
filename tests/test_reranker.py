"""Tests del reranker con un modelo simulado (D2)."""

import pytest

from rag.reranker import Reranker, a_probabilidades, activacion_es_sigmoide, sigmoide


class Sigmoid:  # imita torch.nn.Sigmoid por nombre de clase
    pass


class Identity:
    pass


class Modelo:
    def __init__(self, salida, activacion=None, atributo="activation_fn"):
        self.salida = salida
        if activacion is not None:
            setattr(self, atributo, activacion)

    def predict(self, pares, show_progress_bar=False):
        return self.salida[:len(pares)]


def test_sigmoide():
    assert sigmoide(0) == 0.5
    assert sigmoide(100) == pytest.approx(1.0)
    assert sigmoide(-100) == pytest.approx(0.0)


def test_detecta_activacion():
    assert activacion_es_sigmoide(Modelo([], Sigmoid())) is True
    assert activacion_es_sigmoide(Modelo([], Identity())) is False
    assert activacion_es_sigmoide(Modelo([], Sigmoid(), "default_activation_function")) is True
    assert activacion_es_sigmoide(Modelo([])) is None


def test_logits_se_convierten():
    assert a_probabilidades([-2.0, 0.0, 3.0], ya_sigmoide=False) == \
        [sigmoide(-2.0), 0.5, sigmoide(3.0)]


def test_probabilidades_se_respetan():
    assert a_probabilidades([0.1, 0.9], ya_sigmoide=True) == [0.1, 0.9]


def test_sin_informacion_decide_por_rango():
    assert a_probabilidades([0.2, 0.7], None) == [0.2, 0.7]
    assert a_probabilidades([-1.0, 2.0], None) == [sigmoide(-1.0), sigmoide(2.0)]


def test_reranker_con_logits():
    r = Reranker("x", cargador=lambda: Modelo([-3.0, 4.0], Identity()), escribir=lambda s: None)
    probs = r.probabilidades("q", ["a", "b"])
    assert all(0 <= p <= 1 for p in probs) and probs[1] > probs[0]


def test_fallo_desactiva():
    def falla():
        raise RuntimeError("sin torch")
    salida = []
    r = Reranker("x", cargador=falla, escribir=salida.append)
    assert r.probabilidades("q", ["a"]) is None
    assert not r.disponible and "sin torch" in salida[0]


def test_puerta_con_reranker_en_buscador(config):
    import numpy as np
    from rag.indice import Indice
    from rag.recuperacion import Buscador
    from tests.test_recuperacion import ClienteFijo, eje, fragmento
    ind = Indice([fragmento("a.txt", 0, 1, "tcp redes"), fragmento("b.txt", 0, 1, "tcp cocina")],
                 np.stack([eje(0), eje(0, {1: 0.2})]), {}, "falso")
    reranker = Reranker("x", cargador=lambda: Modelo([0.05, 0.9], Sigmoid()),
                        escribir=lambda s: None)
    config.rerank_min = 0.2
    b = Buscador(ind, config, ClienteFijo({"tcp": eje(0)}), reranker)
    r = b.buscar(["tcp"])
    assert r.criterio == "reranker"
    # Solo el candidato por encima de RAG_RERANK_MIN, aunque el otro tenga mejor coseno.
    assert [c.indice for c in r.seleccionados] == [1]
    assert "reranker" in r.puerta.motivo
