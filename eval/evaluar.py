"""
evaluar.py
Evaluacion de la recuperacion y barrido de parametros (M1).

Mide solo la RECUPERACION, sin el generador: que pasajes llegarian al
modelo para cada pregunta del conjunto de evaluacion. Metricas:

  recall@k   fraccion de preguntas positivas cuyo archivo (y pagina, si se
             indica) aparece en alguno de los pasajes enviados.
  MRR        media del inverso de la posicion del primer pasaje correcto
             (1 si es el primero, 1/2 si es el segundo...; 0 si no aparece).
  negativas  fraccion de preguntas negativas (sin respuesta en el corpus)
             para las que la puerta de relevancia (D2) dice "no encontre
             nada", que es lo correcto.
  puerta+    fraccion de preguntas positivas para las que la puerta se abre.

Uso:
    python eval/evaluar.py                       # configuracion actual
    python eval/evaluar.py --preguntas mis.json  # otro conjunto
    python eval/evaluar.py --indice otra/vector_index
    python eval/evaluar.py --umbral 0.35,0.45,0.55 --bm25-min 2,3,5 \\
                           --top-k 4,6,8 --vecinos 0,1
    python eval/evaluar.py --rerank-min 0.1,0.2,0.3   (requiere RAG_RERANK=1)

Cada lista separada por comas se combina con las demas (producto
cartesiano) y se muestra una tabla ordenada por la puntuacion combinada
(media de recall@k y acierto en negativas).

Las preguntas se embeben UNA vez y se reutilizan en todas las
combinaciones: el barrido no multiplica las llamadas al embebedor.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Config, ErrorConfiguracion  # noqa: E402
from rag.indice import Indice, cargar  # noqa: E402
from rag.ollama_cliente import ClienteOllama, ErrorOllama  # noqa: E402
from rag.recuperacion import ESTADO_OK, Buscador, Pasaje, normalizar_prefijo  # noqa: E402

ARCHIVO_EJEMPLO = Path(__file__).resolve().parent / "preguntas_ejemplo.json"

# Parametro de la linea de comandos -> atributo de Config.
PARAMETROS = {
    "umbral": ("umbral", float),
    "bm25_min": ("bm25_min", float),
    "rerank_min": ("rerank_min", float),
    "vecinos": ("vecinos", int),
    "top_k": ("top_k", int),
}


@dataclass
class Pregunta:
    pregunta: str
    archivo: str = ""
    pagina: Optional[int] = None
    negativa: bool = False


@dataclass
class Metricas:
    parametros: Dict[str, float]
    recall: float
    mrr: float
    negativas: float
    puerta_positivas: float
    positivas: int
    n_negativas: int

    @property
    def combinada(self) -> float:
        """Media de recall y acierto en negativas; ignora la que no tenga preguntas."""
        valores = ([self.recall] if self.positivas else []) + \
                  ([self.negativas] if self.n_negativas else [])
        return sum(valores) / len(valores) if valores else 0.0


def cargar_preguntas(ruta: Path) -> List[Pregunta]:
    """
    Lee el conjunto de evaluacion. Acepta una lista o un objeto con la clave
    'preguntas' (la plantilla lleva ademas '_instrucciones').
    """
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    entradas = datos.get("preguntas", []) if isinstance(datos, dict) else datos
    preguntas: List[Pregunta] = []
    for i, e in enumerate(entradas, 1):
        if not isinstance(e, dict) or not str(e.get("pregunta", "")).strip():
            raise ValueError(f"La entrada {i} no tiene 'pregunta'.")
        negativa = bool(e.get("negativa", False))
        if not negativa and not str(e.get("archivo", "")).strip():
            raise ValueError(f"La entrada {i} no es negativa y no indica 'archivo'.")
        pagina = e.get("pagina")
        preguntas.append(Pregunta(str(e["pregunta"]).strip(), str(e.get("archivo", "")).strip(),
                                  int(pagina) if pagina not in (None, "") else None, negativa))
    return preguntas


def pasaje_correcto(pasaje: Pasaje, esperada: Pregunta) -> bool:
    """
    El pasaje es del archivo esperado (ruta exacta, prefijo de carpeta o
    mismo nombre base) y, si se indico pagina, la contiene.
    """
    objetivo = normalizar_prefijo(esperada.archivo)
    archivo_ok = (pasaje.archivo == objetivo or pasaje.archivo.startswith(objetivo + "/")
                  or pasaje.archivo.rsplit("/", 1)[-1] == objetivo)
    if not archivo_ok:
        return False
    if esperada.pagina is None or pasaje.pagina is None:
        return True
    fin = pasaje.pagina_fin if pasaje.pagina_fin is not None else pasaje.pagina
    return pasaje.pagina <= esperada.pagina <= fin


class ClienteCacheado:
    """
    Envoltorio del cliente que memoriza los embeddings de las consultas.
    El barrido repite las mismas preguntas con otros parametros; sin cache
    cada combinacion volveria a llamar al embebedor.
    """

    def __init__(self, cliente: object) -> None:
        self.cliente = cliente
        self.cache: Dict[str, np.ndarray] = {}

    def embeber(self, textos: Sequence[str]) -> np.ndarray:
        faltan = [t for t in textos if t not in self.cache]
        if faltan:
            for texto, vector in zip(faltan, self.cliente.embeber(list(faltan))):
                self.cache[texto] = vector
        return np.stack([self.cache[t] for t in textos])


def evaluar_configuracion(indice: Indice, config: Config, cliente: object,
                          preguntas: Sequence[Pregunta], reranker: object = None) -> Metricas:
    """Metricas de una configuracion sobre todo el conjunto."""
    buscador = Buscador(indice, config, cliente, reranker)
    aciertos = 0
    rr_total = 0.0
    abiertas_pos = 0
    negativas_ok = 0
    positivas = [p for p in preguntas if not p.negativa]
    negativas = [p for p in preguntas if p.negativa]

    for pregunta in preguntas:
        resultado = buscador.buscar([pregunta.pregunta])
        abierta = resultado.estado == ESTADO_OK
        if pregunta.negativa:
            negativas_ok += 0 if abierta else 1
            continue
        if not abierta:
            continue
        abiertas_pos += 1
        pasajes = buscador.pasajes(resultado.seleccionados, config.vecinos)
        for posicion, pasaje in enumerate(pasajes, 1):
            if pasaje_correcto(pasaje, pregunta):
                aciertos += 1
                rr_total += 1.0 / posicion
                break

    n_pos = len(positivas)
    return Metricas(
        parametros={nombre: getattr(config, atributo) for nombre, (atributo, _) in
                    PARAMETROS.items()},
        recall=aciertos / n_pos if n_pos else 0.0,
        mrr=rr_total / n_pos if n_pos else 0.0,
        negativas=negativas_ok / len(negativas) if negativas else 0.0,
        puerta_positivas=abiertas_pos / n_pos if n_pos else 0.0,
        positivas=n_pos, n_negativas=len(negativas))


def combinaciones(base: Config, barrido: Dict[str, List]) -> Iterable[Config]:
    """Una Config por cada combinacion del barrido (producto cartesiano)."""
    nombres = list(barrido)
    for valores in itertools.product(*(barrido[n] for n in nombres)):
        cambios = {PARAMETROS[n][0]: v for n, v in zip(nombres, valores)}
        yield replace(base, **cambios)


def formatear_tabla(resultados: Sequence[Metricas], columnas: Sequence[str]) -> str:
    """Tabla de texto ordenada por la puntuacion combinada, la mejor primero."""
    ordenados = sorted(resultados, key=lambda m: (m.combinada, m.mrr), reverse=True)
    cabecera = [c.replace("_", " ") for c in columnas] + \
        ["recall@k", "MRR", "negativas", "puerta+", "combinada"]
    filas = []
    for m in ordenados:
        filas.append([f"{m.parametros[c]:g}" for c in columnas] + [
            f"{m.recall:.2f}", f"{m.mrr:.2f}",
            f"{m.negativas:.2f}" if m.n_negativas else "-",
            f"{m.puerta_positivas:.2f}", f"{m.combinada:.2f}"])
    anchos = [max(len(str(x)) for x in col) for col in zip(cabecera, *filas)]
    lineas = ["  ".join(c.rjust(a) for c, a in zip(cabecera, anchos)),
              "  ".join("-" * a for a in anchos)]
    lineas += ["  ".join(c.rjust(a) for c, a in zip(fila, anchos)) for fila in filas]
    return "\n".join(lineas)


def _lista(texto: Optional[str], tipo: type) -> Optional[List]:
    if not texto:
        return None
    try:
        return [tipo(v.strip().replace(",", ".")) if tipo is float else tipo(v.strip())
                for v in texto.split(",") if v.strip()]
    except ValueError:
        raise SystemExit(f"Valor no valido en la lista: {texto}") from None


def main(argv: Optional[List[str]] = None) -> int:
    analizador = argparse.ArgumentParser(description="Evalua la recuperacion de RAG_Mini V2.")
    analizador.add_argument("--preguntas", type=Path, default=ARCHIVO_EJEMPLO)
    analizador.add_argument("--indice", type=Path, default=None,
                            help="carpeta del indice (por defecto, vector_index del programa)")
    analizador.add_argument("--umbral")
    analizador.add_argument("--bm25-min", dest="bm25_min")
    analizador.add_argument("--rerank-min", dest="rerank_min")
    analizador.add_argument("--vecinos")
    analizador.add_argument("--top-k", dest="top_k")
    argumentos = analizador.parse_args(argv)

    try:
        config = Config.desde_entorno()
    except ErrorConfiguracion as e:
        print(f"Configuracion no valida: {e}")
        return 2
    errores = config.validar()
    if errores:
        print("Configuracion no valida:\n  - " + "\n  - ".join(errores))
        return 2

    try:
        preguntas = cargar_preguntas(argumentos.preguntas)
    except (OSError, ValueError) as e:
        print(f"No se pudo leer el conjunto de evaluacion: {e}")
        return 2
    if not preguntas:
        print("El conjunto de evaluacion esta vacio.")
        return 2

    cliente = ClienteOllama(config)
    if cliente.sondear_dimension() is None:
        print(f"No se pudo consultar el embebedor {config.modelo_embeddings} en {config.ollama_url}.")
        return 1
    carga = cargar(argumentos.indice or config.ruta_indice, config.modelo_embeddings,
                   cliente.dimension)
    if carga.indice is None or carga.indice.vacio:
        print(carga.motivo or "No hay indice. Ejecute rag_mini.py y escriba /indexar todo.")
        return 1

    reranker = None
    if config.rerank:
        from rag.reranker import Reranker
        reranker = Reranker(config.rerank_modelo, config.rerank_dispositivo)

    barrido: Dict[str, List] = {}
    for nombre, (atributo, tipo) in PARAMETROS.items():
        valores = _lista(getattr(argumentos, nombre), tipo)
        if nombre == "rerank_min" and valores and not config.rerank:
            print("Aviso: --rerank-min no tiene efecto sin RAG_RERANK=1; se ignora.")
            continue
        if valores:
            barrido[nombre] = valores
    columnas = list(barrido) or ["umbral", "bm25_min", "top_k", "vecinos"]

    positivas = sum(not p.negativa for p in preguntas)
    print(f"Indice: {len(carga.indice.fragmentos)} fragmentos. Preguntas: {positivas} "
          f"positivas y {len(preguntas) - positivas} negativas.")
    cacheado = ClienteCacheado(cliente)
    resultados: List[Metricas] = []
    configuraciones = list(combinaciones(config, barrido)) if barrido else [config]
    try:
        for n, cfg in enumerate(configuraciones, 1):
            if len(configuraciones) > 1:
                print(f"   combinacion {n}/{len(configuraciones)}", end="\r", flush=True)
            resultados.append(evaluar_configuracion(carga.indice, cfg, cacheado, preguntas,
                                                    reranker))
    except ErrorOllama as e:
        print(f"\nFallo el embebedor: {e}")
        return 1
    print(" " * 40, end="\r")
    print()
    print(formatear_tabla(resultados, columnas))
    mejor = max(resultados, key=lambda m: (m.combinada, m.mrr))
    if len(resultados) > 1:
        ajustes = " ".join(f"RAG_{c.upper()}={mejor.parametros[c]:g}" for c in columnas)
        print(f"\nMejor combinacion: {ajustes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
