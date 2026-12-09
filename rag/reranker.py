"""
reranker.py
Cross-encoder opcional para reordenar candidatos (requiere sentence-transformers).

Un bi-encoder como bge-m3 codifica pregunta y fragmento por separado, sin que
lleguen a verse; un cross-encoder los procesa juntos y puede juzgar si el
fragmento responde realmente a la pregunta. Es el paso que mas eleva la
precision sobre los primeros resultados.

Se ejecuta en CPU por defecto: reordenar treinta pares tarda unos segundos y
deja la VRAM integra para el generador y el embebedor. Con 'cuda', el modelo
ocupa alrededor de 1,1 GB en fp16, que caben con qwen3.5:4b pero no con un
generador de 8B. La carga es perezosa.

D2. SIEMPRE PROBABILIDADES.
La puerta con reranker es un umbral ABSOLUTO (RAG_RERANK_MIN), de modo que la
escala tiene que ser conocida. CrossEncoder.predict aplica la funcion de
activacion del modelo: para un modelo de una sola salida, como
bge-reranker-v2-m3, sentence-transformers usa por defecto la sigmoide y
devuelve probabilidades; pero un modelo configurado con activacion
identidad, o una version de la biblioteca que cambie el defecto, devuelve
logits. No se asume nada: se inspecciona la activacion del modelo cargado
(atributo 'activation_fn' en sentence-transformers 4 y posteriores,
'default_activation_function' en la 3) y, si no es una sigmoide, se aplica
aqui. Con probabilidades, la rama de "puntuaciones negativas" que tenia
_filtrar_por_proporcion en la version 1 ya no hace falta.

VERIFICADO con sentence-transformers 6.1.0 y BAAI/bge-reranker-v2-m3: el
modelo trae activacion Sigmoid (tanto en 'activation_fn' como en
'default_activation_function') y predict devuelve probabilidades; un par
relevante puntua 0,98 y uno irrelevante 0,00. La deteccion no aplica la
sigmoide dos veces.

La consulta que recibe el reranker va sin instrucciones de formato
("Una frase."): ver recuperacion.consulta_de_busqueda.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence


def sigmoide(x: float) -> float:
    """Sigmoide numericamente estable."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def activacion_es_sigmoide(modelo: object) -> Optional[bool]:
    """
    True si el modelo ya aplica sigmoide, False si no, None si no se sabe.

    Se compara por nombre de clase para no importar torch aqui.
    """
    for atributo in ("activation_fn", "default_activation_function"):
        activacion = getattr(modelo, atributo, None)
        if activacion is not None:
            return type(activacion).__name__.lower() == "sigmoid"
    return None


def a_probabilidades(puntuaciones: Sequence[float], ya_sigmoide: Optional[bool]) -> List[float]:
    """
    Normaliza las puntuaciones del cross-encoder a probabilidades en [0, 1].

    Si no se conoce la activacion, se decide por el rango: cualquier valor
    fuera de [0, 1] delata logits. Un lote de logits que por casualidad caiga
    entero dentro de [0, 1] se tomaria por probabilidades; por eso la
    inspeccion de la activacion va primero.
    """
    valores = [float(p) for p in puntuaciones]
    if ya_sigmoide is None:
        ya_sigmoide = all(0.0 <= v <= 1.0 for v in valores)
    return valores if ya_sigmoide else [sigmoide(v) for v in valores]


class Reranker:
    """Envoltorio perezoso del CrossEncoder."""

    def __init__(self, modelo: str, dispositivo: str = "cpu",
                 cargador: Optional[Callable[[], object]] = None,
                 escribir: Callable[[str], None] = print) -> None:
        self.nombre = modelo
        self.dispositivo = dispositivo
        self.disponible = True
        self._modelo = None
        self._ya_sigmoide: Optional[bool] = None
        self._cargador = cargador
        self.escribir = escribir

    def _cargar(self) -> object:
        if self._modelo is None:
            if self._cargador is not None:
                self._modelo = self._cargador()
            else:
                from sentence_transformers import CrossEncoder
                self.escribir(f"   Cargando reranker {self.nombre} en {self.dispositivo}...")
                self._modelo = CrossEncoder(self.nombre, device=self.dispositivo, max_length=1024)
            self._ya_sigmoide = activacion_es_sigmoide(self._modelo)
        return self._modelo

    def probabilidades(self, consulta: str, textos: Sequence[str]) -> Optional[List[float]]:
        """
        Probabilidad de que cada texto responda a la consulta.

        Ante cualquier fallo el reranker se desactiva para el resto de la
        sesion y devuelve None: la busqueda sigue sin reordenar en lugar de
        interrumpir la consulta.
        """
        if not textos:
            return []
        try:
            modelo = self._cargar()
            puntuaciones = modelo.predict([(consulta, t) for t in textos],
                                          show_progress_bar=False)
        except Exception as e:
            # sentence-transformers puede fallar por falta del paquete, de
            # memoria, de red al descargar el modelo o de torch; el efecto es
            # el mismo en todos los casos.
            self.escribir(f"   Reranker desactivado: {e}")
            self.disponible = False
            return None
        return a_probabilidades(list(puntuaciones), self._ya_sigmoide)
