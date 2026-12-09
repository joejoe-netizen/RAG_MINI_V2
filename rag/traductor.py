"""
traductor.py
Traduccion breve mediante el servicio publico MyMemory, igual que en la
version 1.

Unico cambio: en la version 1 cualquier frase que empezara por "traduce "
se interceptaba como comando, aunque fuera una pregunta ("traduce este
parrafo y explicame la gramatica"). Ahora solo se activa con /traducir y
recibe los argumentos ya separados del comando.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

from rag.texto import sin_tildes

try:
    import requests
except ImportError:  # pragma: no cover - requests es dependencia obligatoria
    requests = None

IDIOMAS = {
    "ingles": "en", "english": "en",
    "espanol": "es", "castellano": "es", "spanish": "es",
    "frances": "fr", "french": "fr",
    "aleman": "de", "german": "de",
    "italiano": "it", "italian": "it",
    "portugues": "pt", "portuguese": "pt",
    "chino": "zh", "chinese": "zh",
    "japones": "ja", "japanese": "ja",
    "ruso": "ru", "russian": "ru",
    "arabe": "ar", "arabic": "ar",
    "coreano": "ko", "korean": "ko",
    "serbio": "sr", "serbian": "sr",
}

NOMBRES_IDIOMA = {
    "es": "espanol", "en": "ingles", "fr": "frances", "de": "aleman",
    "it": "italiano", "pt": "portugues", "zh": "chino", "ja": "japones",
    "ru": "ruso", "ar": "arabe", "ko": "coreano", "sr": "serbio",
}

# Palabras espanolas frecuentes en frases cortas, para deducir el idioma de
# origen cuando el texto no lleva tildes.
COMUNES_ES = {"hola", "gracias", "buenos", "dias", "por", "favor", "adios",
              "como", "estas", "buenas", "noches", "que", "el", "la", "de"}

USO = "Uso: /traducir <texto> al <idioma>   Ejemplo: /traducir buenos dias al ingles"


def interpretar_traduccion(argumentos: str) -> Optional[Tuple[str, str, str]]:
    """
    Separa texto, idioma de origen e idioma de destino.

    Devuelve None si no se reconoce el formato o el idioma. El origen se
    deduce con la misma heuristica de la version 1: tildes o palabras
    frecuentes en espanol indican espanol; si no, se supone ingles cuando se
    traduce al espanol y espanol en cualquier otro caso.
    """
    entrada = (argumentos or "").strip()
    patron = re.search(r"\s(?:al|a|to)\s+(\S+)\s*$", entrada, flags=re.IGNORECASE)
    if not patron:
        return None
    destino = IDIOMAS.get(sin_tildes(patron.group(1)))
    if not destino:
        return None

    texto = entrada[:patron.start()].strip().strip('"').strip("'").strip()
    if not texto:
        return None

    tiene_acentos = bool(re.search(r"[áéíóúüñ¿¡]", texto, re.IGNORECASE))
    if tiene_acentos or (set(sin_tildes(texto).split()) & COMUNES_ES):
        origen = "es"
    else:
        origen = "en" if destino == "es" else "es"
    if origen == destino:
        origen = "en" if destino == "es" else "es"
    return texto, origen, destino


def traducir(texto: str, origen: str, destino: str, http: Any = None) -> str:
    """Consulta MyMemory. Devuelve siempre un texto para mostrar."""
    cliente = http if http is not None else requests
    try:
        respuesta = cliente.get(
            "https://api.mymemory.translated.net/get",
            params={"q": texto, "langpair": f"{origen}|{destino}"},
            timeout=10,
        )
        if respuesta.status_code != 200:
            return "El servicio de traduccion no esta disponible en este momento."
        datos = respuesta.json()["responseData"]
        nombre = NOMBRES_IDIOMA.get(destino, destino)
        return f"{texto} en {nombre}: {datos['translatedText']}"
    except (KeyError, ValueError, TypeError):
        return "El servicio de traduccion devolvio una respuesta ilegible."
    except Exception as e:
        # Cualquier fallo de red se comunica como texto: la traduccion es una
        # utilidad accesoria y no debe interrumpir la sesion.
        return f"No se pudo traducir: {e}"
