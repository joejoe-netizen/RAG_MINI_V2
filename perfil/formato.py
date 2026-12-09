"""
formato.py
Interpretacion determinista de las respuestas del perfil y consolidacion de
las preferencias de escritura en una sola linea.

Es la segunda capa de D8: se usa cuando no hay un valor normalizado por el
modelo y confirmado por el usuario (ver normalizacion.py).

DEFECTOS DE LA VERSION 1 QUE SE CORRIGEN
========================================
La heuristica de la version 1 buscaba palabras sin mirar la negacion ni la
polaridad de la pregunta:
  - "sin markdown"            -> elegia markdown. Ahora: texto plano.
  - "nada de vinetas"         -> elegia vinetas. Ahora: texto corrido.
  - "no mas de 300 palabras"  -> descartaba el limite por contener "no".
                                 Ahora: "300 palabras".
  - A "Te molesta que use emojis?" responder "si, no los uses" no anadia
    "sin emojis", porque la negacion se comprobaba antes que la afirmacion y
    "no los uses" contiene "no". Ahora la primera palabra de si o no fija la
    polaridad de la respuesta y el resto se lee como explicacion.

VALORES
=======
Cada faceta tiene un dominio de valores, el mismo que produce la
normalizacion con el modelo, para que consolidar_formato no distinga de
donde viene el valor:
  extension:        "breve" | "detallada" | "indiferente"
  emojis:           "no_quiere" | "acepta" | "indiferente"
  tono:             "formal" | "cercano" | "indiferente"
  idioma:           texto libre ("espanol")
  estructura:       "vinetas" | "corrido" | "indiferente"
  marcado:          "plano" | "markdown" | "indiferente"
  resumen:          "si" | "no" | "indiferente"
  longitud:         texto ("300 palabras") o "" si no hay limite
  sin_resultados:   "avisar_y_detener" | "conocimiento_general_marcado"
  citar_siempre, mostrar_puntaje, avisar_guardado: "si" | "no"
  deduccion:        "solo_declarado" | "deducir_con_confirmacion" | "deducir_automatico"
  no_guardar:       lista de temas (vacia si no hay ninguno)

ORDEN DE PRECEDENCIA (igual que en la version 1)
================================================
Cuando una respuesta nombra las dos opciones de un par ("a veces listas, a
veces texto corrido") se elige una de forma fija, para que el prompt sea
reproducible:
  estructura: vinetas gana a corrido (la vineta hubo que nombrarla).
  marcado:    plano gana a markdown (se lee bien en cualquier sitio).
  extension:  breve gana a detallada (quedarse corto no incumple un limite).
  tono:       formal gana a cercano (el formal nunca es inadecuado).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from rag.texto import sin_tildes

PRECEDENCIA_ESTRUCTURA = ("vinetas", "corrido")
PRECEDENCIA_MARCADO = ("plano", "markdown")
PRECEDENCIA_EXTENSION = ("breve", "detallada")
PRECEDENCIA_TONO = ("formal", "cercano")

MARCAS_ESTRUCTURA = {
    "vinetas": ("vineta", "vinetas", "lista", "listas", "puntos", "bullet", "bullets"),
    "corrido": ("corrido", "parrafo", "parrafos", "prosa", "seguido"),
}
MARCAS_MARCADO = {
    "plano": ("plano", "terminal", "txt", "sin formato"),
    "markdown": ("markdown", "md", "marcado"),
}
MARCAS_EXTENSION = {
    "breve": ("corta", "cortas", "corto", "cortos", "breve", "breves", "directa", "directas",
              "directo", "directos", "concisa", "concisas", "escueta", "escuetas", "resumida",
              "resumidas"),
    "detallada": ("detallada", "detalladas", "detallado", "detallados", "extensa", "extensas",
                  "extenso", "extensos", "amplia", "amplias", "profunda", "profundas", "larga",
                  "largas", "largo", "largos", "completa", "completas", "exhaustiva",
                  "exhaustivas", "explicativa", "explicativas", "explicaciones"),
}
MARCAS_TONO = {
    "formal": ("formal", "usted", "distante", "profesional"),
    "cercano": ("cercano", "cercana", "informal", "coloquial", "tuteo", "tutea",
                "campechano", "familiar"),
}

# Palabras que niegan lo que viene inmediatamente despues.
NEGADORES = ("sin", "no", "ni", "nada", "nunca", "jamas", "tampoco", "evita", "evitar",
             "evites", "odio", "detesto")
VENTANA_NEGACION = 3

AFIRMACIONES = ("si", "claro", "por supuesto", "obvio", "afirmativo", "siempre",
                "me molesta", "molesta", "bastante", "mucho", "me sirve", "sirve",
                "util", "dale", "vale", "ok", "de acuerdo")
NEGACIONES = ("no", "nada", "ninguna", "ninguno", "para nada", "jamas", "nunca",
              "tampoco", "no hace falta", "no es necesario")
INDIFERENCIA = ("indiferente", "da igual", "me da igual", "no importa", "como quieras",
                "cualquiera", "depende")

IDIOMAS = ("espanol", "castellano", "ingles", "frances", "aleman", "italiano", "portugues",
           "catalan", "gallego", "euskera", "chino", "japones", "ruso", "arabe", "coreano")

UNIDADES_LONGITUD = r"(palabras?|caracteres|lineas?|parrafos?|puntos?|frases?|paginas?|lineas)"


# ============================================================
# ANALISIS BASICO
# ============================================================

def _clausulas(texto: str) -> List[List[str]]:
    """
    Divide en clausulas por puntuacion y 'pero'. La negacion no cruza
    clausulas: en "no, prefiero texto corrido" el "no" contesta a la pregunta
    y no niega "corrido".
    """
    normal = sin_tildes(texto)
    partes = re.split(r"[,.;:!?()]|\bpero\b|\baunque\b", normal)
    return [re.findall(r"[a-z0-9]+", p) for p in partes if p.strip()]


def _menciones(texto: str, palabras: Tuple[str, ...]) -> Tuple[bool, bool]:
    """
    Indica si alguna de las palabras (o frases) aparece afirmada y si aparece
    negada. Una mencion esta negada si un negador la precede a menos de
    VENTANA_NEGACION palabras dentro de la misma clausula.
    """
    afirmada = negada = False
    for tokens in _clausulas(texto):
        for palabra in palabras:
            partes = palabra.split()
            n = len(partes)
            for i in range(len(tokens) - n + 1):
                if tokens[i:i + n] != partes:
                    continue
                previas = tokens[max(0, i - VENTANA_NEGACION):i]
                # "sin formato" ya contiene su propio negador.
                if partes[0] not in NEGADORES and any(p in NEGADORES for p in previas):
                    negada = True
                else:
                    afirmada = True
    return afirmada, negada


def elegir_opcion(respuesta: str, marcas: Dict[str, Tuple[str, ...]],
                  precedencia: Tuple[str, ...]) -> Optional[str]:
    """
    Reconoce la opcion elegida teniendo en cuenta la negacion.

    - Las opciones afirmadas se resuelven por precedencia.
    - Si no hay ninguna afirmada y una opcion de un par binario esta negada,
      se elige la otra: "sin markdown" significa texto plano.
    """
    estado = {opcion: _menciones(respuesta, palabras) for opcion, palabras in marcas.items()}
    afirmadas = [o for o in precedencia if estado[o][0] and not estado[o][1]]
    if afirmadas:
        return afirmadas[0]
    negadas = [o for o in precedencia if estado[o][1]]
    if len(negadas) == 1 and len(precedencia) == 2:
        return next(o for o in precedencia if o != negadas[0])
    return None


def _primera_palabra(texto: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", sin_tildes(texto))
    return tokens[0] if tokens else ""


def es_afirmativa(respuesta: str) -> Optional[bool]:
    """
    Interpreta una respuesta de si o no. Devuelve None si no esta claro.

    La primera palabra manda: "si, no los uses" es un si seguido de una
    explicacion, y "no, me sirve igual" es un no. Si la respuesta no empieza
    por si o no, se buscan expresiones de negacion (antes que las de
    afirmacion, porque "no me molesta" contiene "molesta") y despues de
    afirmacion.
    """
    normal = sin_tildes(respuesta).strip()
    if not normal:
        return None
    primera = _primera_palabra(normal)
    if primera in ("si", "claro", "vale", "ok", "obvio", "dale"):
        return True
    if primera in ("no", "nunca", "jamas", "tampoco", "nada"):
        return False
    for frase in INDIFERENCIA:
        if re.search(rf"(?<![a-z]){re.escape(frase)}(?![a-z])", normal):
            return None
    for frase in NEGACIONES:
        if re.search(rf"(?<![a-z]){re.escape(frase)}(?![a-z])", normal):
            return False
    for frase in AFIRMACIONES:
        if re.search(rf"(?<![a-z]){re.escape(frase)}(?![a-z])", normal):
            return True
    return None


def _si_no(respuesta: str) -> Optional[str]:
    valor = es_afirmativa(respuesta)
    return None if valor is None else ("si" if valor else "no")


# ============================================================
# INTERPRETACION POR FACETA
# ============================================================

def interpretar_emojis(respuesta: str) -> Optional[str]:
    """
    La pregunta es "Te molesta que use emojis?": afirmar significa que NO los
    quiere. Se reconocen primero las formulas explicitas en ambos sentidos,
    que son mas fiables que la polaridad.
    """
    normal = sin_tildes(respuesta)
    if re.search(r"\bno me molesta|\bno me importa|\bme gustan\b|\busalos\b|\bpuedes usar", normal):
        if not re.search(r"\bno me gustan\b", normal):
            return "acepta"
    if re.search(r"\bno (los |las )?(uses|pongas|incluyas|utilices|metas)\b|\bsin emojis?\b|"
                 r"\bevita|\bodio\b|\bno me gustan\b|\bme molesta", normal):
        return "no_quiere"
    for frase in INDIFERENCIA:
        if frase in normal:
            return "indiferente"
    polaridad = es_afirmativa(respuesta)
    if polaridad is None:
        return None
    return "no_quiere" if polaridad else "acepta"


def interpretar_longitud(respuesta: str) -> Optional[str]:
    """
    Extrae un limite como "300 palabras". "no mas de 300 palabras" conserva el
    limite: la negacion alli es parte de la formula, no una respuesta negativa.
    Devuelve "" si la respuesta niega que haya limite.
    """
    normal = sin_tildes(respuesta)
    numero = re.search(rf"(\d+)\s*{UNIDADES_LONGITUD}", normal)
    if numero:
        return f"{numero.group(1)} {numero.group(2)}"
    if es_afirmativa(respuesta) is False:
        return ""
    texto = respuesta.strip()
    return texto or None


def interpretar_idioma(respuesta: str) -> Optional[str]:
    """
    Primer idioma nombrado de forma afirmativa. "en espanol, pero no tengo
    problema si respondes en ingles" es espanol: el primero es la
    preferencia, lo demas una tolerancia.
    """
    normal = sin_tildes(respuesta)
    encontrados = [(normal.find(i), i) for i in IDIOMAS if re.search(rf"\b{i}\b", normal)]
    encontrados = [(pos, i) for pos, i in encontrados
                   if not _menciones(respuesta, (i,))[1] or _menciones(respuesta, (i,))[0]]
    if encontrados:
        idioma = min(encontrados)[1]
        return "espanol" if idioma == "castellano" else idioma
    texto = respuesta.strip()
    return texto or None


def interpretar_sin_resultados(respuesta: str) -> Optional[str]:
    normal = sin_tildes(respuesta)
    if re.search(r"conocimiento general|responde|contesta|igual|de todas formas|lo que sepas", normal) \
            and not _menciones(respuesta, ("conocimiento general",))[1]:
        return "conocimiento_general_marcado"
    if re.search(r"\b(dilo|decir|di|avisa|avisame|avisar|indica|detente|para)\b", normal):
        return "avisar_y_detener"
    return None


def interpretar_deduccion(respuesta: str) -> Optional[str]:
    normal = sin_tildes(respuesta)
    if re.search(r"\bsolo\b.*\b(declare|diga|declaro|digo|explicit)|\bno\b.*\bdedu[cz]",
                 normal):
        return "solo_declarado"
    if re.search(r"automatic|sin preguntar|sin confirmar|sin avisar", normal):
        return "deducir_automatico"
    if re.search(r"dedu[cz]|infier|aprend", normal) or es_afirmativa(respuesta):
        return "deducir_con_confirmacion"
    if es_afirmativa(respuesta) is False:
        return "solo_declarado"
    return None


def interpretar_no_guardar(respuesta: str) -> List[str]:
    """
    Lista de temas que no deben guardarse. "no", "nada" o "ninguna" es una
    lista vacia; "nada sobre mi salud ni mis finanzas" es ['salud', 'finanzas'].
    """
    normal = sin_tildes(respuesta).strip(" .")
    if not normal or normal in ("no", "nada", "ninguna", "ninguno", "no hay", "nada en particular",
                                "no, nada", "no tengo"):
        return []
    normal = re.sub(r"^(no,?\s+)?(nada|no guardes nada|no guardes)\s+(sobre|de|acerca de|relacionado con)\s+",
                    "", normal)
    temas = re.split(r",|;|\by\b|\bni\b|\be\b", normal)
    limpios = []
    for tema in temas:
        tema = re.sub(r"^\s*(mi|mis|sobre|de|la|el|los|las)\s+", "", tema.strip())
        tema = re.sub(r"^\s*(mi|mis)\s+", "", tema).strip()
        if tema and tema not in ("nada", "no"):
            limpios.append(tema)
    return limpios


def interpretar(faceta: str, respuesta: str) -> Any:
    """
    Valor de una faceta a partir de la respuesta literal, sin modelo.
    Devuelve None si no se puede interpretar.
    """
    texto = (respuesta or "").strip()
    if not texto:
        return None
    if faceta == "extension":
        return elegir_opcion(texto, MARCAS_EXTENSION, PRECEDENCIA_EXTENSION)
    if faceta == "estructura":
        return elegir_opcion(texto, MARCAS_ESTRUCTURA, PRECEDENCIA_ESTRUCTURA)
    if faceta == "marcado":
        return elegir_opcion(texto, MARCAS_MARCADO, PRECEDENCIA_MARCADO)
    if faceta == "tono":
        return elegir_opcion(texto, MARCAS_TONO, PRECEDENCIA_TONO)
    if faceta == "emojis":
        return interpretar_emojis(texto)
    if faceta == "idioma":
        return interpretar_idioma(texto)
    if faceta == "longitud":
        return interpretar_longitud(texto)
    if faceta in ("resumen", "citar_siempre", "mostrar_puntaje", "avisar_guardado"):
        return _si_no(texto)
    if faceta == "sin_resultados":
        return interpretar_sin_resultados(texto)
    if faceta == "deduccion":
        return interpretar_deduccion(texto)
    if faceta == "no_guardar":
        return interpretar_no_guardar(texto)
    return None


# ============================================================
# CONSOLIDACION
# ============================================================

# Coherencia entre extension y estructura: impide pedir "3 a 4 parrafos"
# cuando el formato acordado es de vinetas.
EXTENSION_SEGUN_ESTRUCTURA: Dict[Tuple[Optional[str], Optional[str]], str] = {
    ("vinetas", "breve"): "una lista de vinetas breve, de cinco a ocho puntos",
    ("vinetas", "detallada"): "una lista de vinetas amplia, con una explicacion "
                              "de dos o tres frases en cada punto",
    ("vinetas", None): "una lista de vinetas",
    ("corrido", "breve"): "texto corrido breve, de uno a dos parrafos",
    ("corrido", "detallada"): "texto corrido detallado, de tres a cinco parrafos",
    ("corrido", None): "texto corrido",
    (None, "breve"): "una respuesta breve y directa",
    (None, "detallada"): "una respuesta detallada",
}


def consolidar_formato(valores: Dict[str, Any]) -> str:
    """
    Resuelve las preferencias de escritura en una sola instruccion coherente.

    Una declaracion por pregunta producia lineas que se pisaban entre si
    ("texto corrido" en una y "listas y vinetas" en la siguiente) y un modelo
    pequeno no arbitra esa contradiccion. 'valores' asocia cada faceta con su
    valor ya interpretado. Devuelve una linea o cadena vacia.
    """
    def opcion(faceta: str) -> Optional[str]:
        valor = valores.get(faceta)
        return None if valor in (None, "", "indiferente") else valor

    partes: List[str] = []
    forma = EXTENSION_SEGUN_ESTRUCTURA.get((opcion("estructura"), opcion("extension")))
    if forma:
        partes.append(forma)

    if opcion("marcado") == "plano":
        partes.append("en texto plano, sin marcado markdown")
    elif opcion("marcado") == "markdown":
        partes.append("con marcado markdown")

    idioma = opcion("idioma")
    if idioma:
        partes.append(f"en {idioma}")

    if opcion("tono") == "formal":
        partes.append("con trato formal, de usted")
    elif opcion("tono") == "cercano":
        partes.append("con trato cercano")

    if opcion("emojis") == "no_quiere":
        partes.append("sin emojis")

    if opcion("resumen") == "si":
        partes.append("con un resumen de una linea antes del detalle")

    longitud = opcion("longitud")
    if longitud:
        partes.append(f"sin superar {longitud}")

    if not partes:
        return ""
    return "Formato de la respuesta: " + ", ".join(partes) + "."
