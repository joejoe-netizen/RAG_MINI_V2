"""
citas.py
Verificacion de citas tras la respuesta (M7).

El prompt de sistema pide citar entre corchetes el archivo y la pagina de
cada dato. Un modelo de 4B cumple la forma pero no siempre el fondo: inventa
una pagina verosimil, cita un archivo que no se le envio o mezcla el nombre
de dos. El usuario no tiene manera de notarlo sin abrir el documento. Tras
cada respuesta en modo documentos se extraen las citas y se contrastan con
los pasajes que realmente se enviaron.

Criterios:
  - Solo se examinan corchetes que parecen citas: contienen "Archivo:" o un
    nombre con una extension de archivo indexable. "[1]" o "[i]" dentro de un fragmento de codigo no
    son citas.
  - El archivo coincide si la ruta es igual o si el nombre base es igual y
    no hay ambiguedad (el modelo suele abreviar "apuntes/redes.pdf" a
    "redes.pdf").
  - Si la cita trae pagina y el pasaje tiene paginas, la pagina debe caer en
    el rango del pasaje.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from rag.extraccion import EXTENSIONES_CODIGO, EXTENSIONES_DOCUMENTO
from rag.recuperacion import Pasaje

_CORCHETES = re.compile(r"\[([^\[\]\n]{3,250})\]")
# Solo las extensiones que el indice puede contener: "[3.5]" o "[np.array]"
# en una respuesta sobre codigo no son citas de archivo.
_EXTENSIONES = sorted({e.lstrip(".") for e in EXTENSIONES_DOCUMENTO + EXTENSIONES_CODIGO}
                      | {"doc"}, key=len, reverse=True)
_EXTENSION = re.compile(r"[\w\-]\.(?:" + "|".join(_EXTENSIONES) + r")\b", re.IGNORECASE)
_PAGINAS = re.compile(r"\b(?:p|pp|pag|pags|pagina|paginas|página|páginas|pág|págs)\.?\s*"
                      r"(\d+)(?:\s*[-–]\s*(\d+))?", re.IGNORECASE)

AVISO = "Aviso: la cita [{cita}] no corresponde a ningun fragmento consultado."


@dataclass
class Cita:
    literal: str
    archivo: str
    pagina: Optional[int] = None
    pagina_fin: Optional[int] = None


def extraer_citas(respuesta: str) -> List[Cita]:
    """Citas de la respuesta, sin repetidos, en orden de aparicion."""
    citas: List[Cita] = []
    vistos = set()
    for coincidencia in _CORCHETES.finditer(respuesta or ""):
        literal = coincidencia.group(1).strip()
        if literal in vistos:
            continue
        # Varias citas en un mismo corchete: "[a.pdf, p. 3; b.pdf, p. 7]".
        for parte in re.split(r"\s*;\s*", literal):
            cita = _analizar(parte)
            if cita:
                cita.literal = literal
                citas.append(cita)
        vistos.add(literal)
    return citas


def _analizar(texto: str) -> Optional[Cita]:
    limpio = re.sub(r"^\s*(?:Archivo|Fuente|Documento)\s*:\s*", "", texto, flags=re.IGNORECASE)
    es_cita = limpio != texto or _EXTENSION.search(limpio)
    if not es_cita:
        return None
    paginas = _PAGINAS.search(limpio)
    archivo = limpio[:paginas.start()] if paginas else limpio
    archivo = archivo.strip().rstrip(",").strip().strip("'\"`")
    if not archivo:
        return None
    inicio = int(paginas.group(1)) if paginas else None
    fin = int(paginas.group(2)) if paginas and paginas.group(2) else inicio
    return Cita(texto, archivo, inicio, fin)


def _pasajes_del_archivo(archivo: str, pasajes: Sequence[Pasaje]) -> List[Pasaje]:
    exactos = [p for p in pasajes if p.archivo == archivo]
    if exactos:
        return exactos
    base = archivo.rsplit("/", 1)[-1].lower()
    por_base = [p for p in pasajes if p.archivo.rsplit("/", 1)[-1].lower() == base]
    # Si el mismo nombre base corresponde a dos archivos distintos, la cita es
    # ambigua pero no falsa: se acepta si cuadra con alguno.
    return por_base


def cita_valida(cita: Cita, pasajes: Sequence[Pasaje]) -> bool:
    candidatos = _pasajes_del_archivo(cita.archivo, pasajes)
    if not candidatos:
        return False
    if cita.pagina is None:
        return True
    for pasaje in candidatos:
        if pasaje.pagina is None:
            # El documento no tiene paginas (txt, docx): cualquier numero de
            # pagina es inventado, pero el archivo es correcto. Se acepta el
            # archivo y no se juzga la pagina.
            return True
        fin = pasaje.pagina_fin if pasaje.pagina_fin is not None else pasaje.pagina
        cita_fin = cita.pagina_fin if cita.pagina_fin is not None else cita.pagina
        if pasaje.pagina <= cita.pagina and cita_fin <= fin:
            return True
    return False


def verificar(respuesta: str, pasajes: Sequence[Pasaje]) -> Tuple[List[str], int]:
    """
    Devuelve los avisos por citas que no corresponden al material enviado y
    el numero total de citas encontradas.
    """
    citas = extraer_citas(respuesta)
    avisos: List[str] = []
    ya_avisadas = set()
    for cita in citas:
        if cita.literal in ya_avisadas:
            continue
        if not cita_valida(cita, pasajes):
            avisos.append(AVISO.format(cita=cita.literal))
            ya_avisadas.add(cita.literal)
    return avisos, len(citas)
