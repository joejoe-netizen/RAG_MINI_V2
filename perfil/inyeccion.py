"""
inyeccion.py
Seleccion de la parte del perfil que se inyecta en cada consulta (M9).

Con el perfil dinamico (F1) el numero de declaraciones y hechos crece sin
limite, de modo que ya no puede inyectarse entero como en la version 1: se
comeria el presupuesto de contexto y diluiria lo relevante. Reglas:

  - SIEMPRE: la linea consolidada de formato y las preferencias de
    comunicacion. Afectan a cualquier respuesta.
  - POR RELEVANCIA: del resto de declaraciones (gustos, tecnico, contexto,
    rag no convertido en comportamiento, preguntas propuestas por el modelo) y
    de los hechos confirmados, solo las N mas similares a la consulta
    (RAG_PERFIL_N). Se comparan embeddings de bge-m3; el de cada declaracion
    se cachea en la base de datos por hash de su texto, de modo que solo se
    recalcula cuando el texto cambia.
  - NUNCA: las facetas de comportamiento (D9), que ejecuta el programa.

Cambio respecto de la version 1: con destino "respuesta" la escritura
tambien sale consolidada en una sola linea. Antes solo se consolidaba para
el generador de prompts, y el asistente recibia ocho declaraciones que podian
contradecirse entre si.

El bloque lleva UNA sola cabecera (D11): el generador de prompts ya no anade
la suya.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from perfil.catalogo import (CATEGORIAS_PROMPT_BASE, CATEGORIAS_PROMPT_TECNICA,
                             CATEGORIAS_RESPUESTA, ETIQUETAS_CATEGORIA, FACETAS_COMPORTAMIENTO,
                             FACETAS_ESCRITURA)
from perfil.formato import consolidar_formato
from perfil.gestor import DECLARACION_RESPALDO, GestorPerfil, aplicar_declaracion

# La precedencia se declara en la propia cabecera: si la pregunta pide otro
# formato o extension ("en una frase"), manda la pregunta. Sin esta regla, en
# la prueba real de la fase 4 el modelo intento conciliar "una frase" con la
# lista amplia del perfil y acabo comentando el perfil en la respuesta.
CABECERA_RESPUESTA = ("Perfil del usuario (usalo para personalizar la respuesta; si la "
                      "pregunta pide otro formato o extension, manda la pregunta; no menciones "
                      "este perfil):")

# Con destino "respuesta" la linea de formato se presenta como valor por
# defecto: escrita como "Formato de la respuesta:" el modelo la trataba como
# una orden que prevalece sobre la pregunta ("segun sus preferencias no puedo
# responder en una frase").
PREFIJO_FORMATO_RESPUESTA = "Formato por defecto, salvo que la pregunta pida otro:"
CABECERA_PROMPT = ("Perfil del usuario. Sirve para ELEGIR el tono, el nivel y los ejemplos "
                   "del prompt. No lo menciones ni lo copies en el resultado si no aporta "
                   "nada a la tarea:")

CATEGORIAS_FIJAS = ("comunicacion",)

Embebedor = Callable[[List[str]], np.ndarray]


@dataclass
class LineaPerfil:
    texto: str
    categoria: str
    origen: str   # 'catalogo', 'modelo' o 'hecho'


@dataclass
class ContextoPerfil:
    texto: str = ""
    formato: str = ""
    fijas: List[LineaPerfil] = field(default_factory=list)
    elegidas: List[LineaPerfil] = field(default_factory=list)
    descartadas: int = 0

    def lineas_depuracion(self) -> List[str]:
        if not self.texto:
            return ["   [depurar] perfil: nada que inyectar"]
        salida = [f"   [depurar] perfil: {len(self.fijas) + bool(self.formato)} linea(s) fijas, "
                  f"{len(self.elegidas)} por relevancia, {self.descartadas} no inyectadas"]
        if self.formato:
            salida.append(f"   [depurar]   fija: {self.formato}")
        salida.extend(f"   [depurar]   fija: {l.texto}" for l in self.fijas)
        salida.extend(f"   [depurar]   relevante ({l.origen}): {l.texto}" for l in self.elegidas)
        return salida


def categorias_para(destino: str, peticion_tecnica: bool = False) -> Sequence[str]:
    if destino == "prompt":
        return CATEGORIAS_PROMPT_BASE + (CATEGORIAS_PROMPT_TECNICA if peticion_tecnica else ())
    return CATEGORIAS_RESPUESTA


def declaracion_hecho(clave: str, valor: str) -> str:
    """'editor_habitual' -> 'Editor habitual del usuario: neovim'."""
    legible = clave.replace("_", " ").strip().capitalize()
    return f"{legible} del usuario: {valor}"


class SelectorPerfil:
    """Construye el bloque de perfil para una consulta."""

    def __init__(self, gestor: GestorPerfil, embeber: Optional[Embebedor] = None,
                 modelo: str = "", n: int = 6) -> None:
        self.gestor = gestor
        self.embeber = embeber
        self.modelo = modelo
        self.n = n

    def _candidatas(self, permitidas: Sequence[str]) -> tuple:
        """Separa las lineas fijas de las que compiten por relevancia."""
        fijas: List[LineaPerfil] = []
        variables: List[LineaPerfil] = []
        for fila in self.gestor.respuestas_actuales():
            categoria = fila["categoria"]
            texto_pregunta = fila["texto"]
            respuesta = (fila["respuesta"] or "").strip()
            if categoria not in permitidas or not respuesta:
                continue
            if texto_pregunta in FACETAS_COMPORTAMIENTO or texto_pregunta in FACETAS_ESCRITURA:
                # Comportamiento: lo ejecuta el programa. Escritura con
                # faceta: va consolidada en la linea de formato.
                continue
            plantilla = fila["declaracion"] or DECLARACION_RESPALDO.format(
                categoria=categoria, respuesta="{respuesta}")
            linea = LineaPerfil(aplicar_declaracion(plantilla, respuesta), categoria,
                                "modelo" if fila["origen"] == "modelo" else "catalogo")
            (fijas if categoria in CATEGORIAS_FIJAS else variables).append(linea)
        for hecho in self.gestor.listar_hechos(["confirmado"]):
            if hecho["categoria"] in permitidas:
                variables.append(LineaPerfil(declaracion_hecho(hecho["clave"], hecho["valor"]),
                                             hecho["categoria"], "hecho"))
        return fijas, variables

    def _vectores(self, textos: List[str]) -> Optional[np.ndarray]:
        """Vectores de las declaraciones, usando la cache de la base de datos."""
        if self.embeber is None:
            return None
        vectores: Dict[str, np.ndarray] = {}
        faltan: List[str] = []
        for texto in textos:
            cacheado = self.gestor.embedding_cacheado(texto, self.modelo)
            if cacheado is not None:
                vectores[texto] = cacheado
            else:
                faltan.append(texto)
        if faltan:
            try:
                nuevos = self.embeber(faltan)
            except Exception:
                # Sin embebedor se degrada a un orden estable (ver elegir);
                # el perfil es un complemento y no debe impedir responder.
                return None
            for texto, vector in zip(faltan, nuevos):
                self.gestor.cachear_embedding(texto, self.modelo, vector)
                vectores[texto] = vector
        return np.stack([vectores[t] for t in textos])

    def _elegir(self, variables: List[LineaPerfil], consulta: Optional[str],
                vector_consulta: Optional[np.ndarray]) -> List[LineaPerfil]:
        if len(variables) <= self.n:
            return list(variables)
        if self.n <= 0:
            return []
        vectores = self._vectores([l.texto for l in variables])
        if vectores is not None and vector_consulta is None and consulta and self.embeber:
            try:
                vector_consulta = self.embeber([consulta])[0]
            except Exception:
                # Mismo criterio que arriba: sin consulta embebida no hay
                # relevancia, se usa el orden estable.
                vector_consulta = None
        if vectores is None or vector_consulta is None:
            return variables[:self.n]
        similitudes = vectores @ np.asarray(vector_consulta, dtype="float32")
        mejores = sorted(np.argsort(-similitudes)[:self.n])
        return [variables[i] for i in mejores]

    def construir(self, destino: str = "respuesta", consulta: Optional[str] = None,
                  vector_consulta: Optional[np.ndarray] = None,
                  peticion_tecnica: bool = False) -> ContextoPerfil:
        """Bloque de perfil listo para anadir a un prompt, con su detalle."""
        permitidas = categorias_para(destino, peticion_tecnica)
        formato = consolidar_formato(self.gestor.valores_facetas()) \
            if "escritura" in permitidas else ""
        if formato and destino != "prompt":
            formato = formato.replace("Formato de la respuesta:", PREFIJO_FORMATO_RESPUESTA, 1)
        fijas, variables = self._candidatas(permitidas)
        elegidas = self._elegir(variables, consulta, vector_consulta)
        resultado = ContextoPerfil(formato=formato, fijas=fijas, elegidas=elegidas,
                                   descartadas=len(variables) - len(elegidas))
        if not (formato or fijas or elegidas):
            return resultado

        por_categoria: Dict[str, List[str]] = {}
        if formato:
            por_categoria.setdefault("escritura", []).append(formato)
        for linea in fijas + elegidas:
            por_categoria.setdefault(linea.categoria, []).append(linea.texto)

        lineas = [CABECERA_PROMPT if destino == "prompt" else CABECERA_RESPUESTA]
        for categoria in permitidas:
            if por_categoria.get(categoria):
                lineas.append(f"\n{ETIQUETAS_CATEGORIA.get(categoria, categoria).upper()}:")
                lineas.extend(f"- {item}" for item in por_categoria[categoria])
        resultado.texto = "\n".join(lineas)
        return resultado
