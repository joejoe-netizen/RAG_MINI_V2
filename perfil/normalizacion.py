"""
normalizacion.py
Normalizacion de respuestas del perfil con el modelo, mediante JSON Schema
(D8, primera capa; M8).

Al guardar la respuesta a una pregunta con faceta, una llamada al modelo con
un esquema JSON la convierte en un valor estructurado ({"marcado": "plano"}).
El valor se muestra al usuario ("Entendido como: texto plano, sin markdown.
Es correcto? [s/n]") y solo se marca como confirmado si lo acepta. Si el modelo
no esta disponible o el usuario lo rechaza, se usa la heuristica determinista
de formato.py.

El esquema se envia completo en el campo 'format' de Ollama, que restringe la
generacion a valores del enum: el modelo no puede devolver "sin markdown" ni
"texto_plano" donde se espera "plano". Aun asi, el valor recibido se valida
contra el mismo esquema antes de aceptarlo, por si la version de Ollama no
respetara el esquema.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

from perfil.formato import es_afirmativa, interpretar
from rag.texto import extraer_json

# llm_json(prompt, sistema, esquema) -> texto. ClienteOllama.chat_json cumple
# esta firma; los tests inyectan una funcion simulada.
LlamadaJSON = Callable[[str, str, Optional[Dict]], str]

ENUMS: Dict[str, tuple] = {
    "extension": ("breve", "detallada", "indiferente"),
    "emojis": ("no_quiere", "acepta", "indiferente"),
    "tono": ("formal", "cercano", "indiferente"),
    "estructura": ("vinetas", "corrido", "indiferente"),
    "marcado": ("plano", "markdown", "indiferente"),
    "resumen": ("si", "no", "indiferente"),
    "sin_resultados": ("avisar_y_detener", "conocimiento_general_marcado"),
    "citar_siempre": ("si", "no"),
    "mostrar_puntaje": ("si", "no"),
    "avisar_guardado": ("si", "no"),
    "deduccion": ("solo_declarado", "deducir_con_confirmacion", "deducir_automatico"),
}

# Explicacion de cada faceta para el modelo. Incluye la polaridad de la
# pregunta cuando es enganosa: "Te molesta que use emojis?" -> "si" significa
# que NO los quiere.
INSTRUCCIONES: Dict[str, str] = {
    "extension": "Extension preferida de las respuestas.",
    "emojis": ("La pregunta fue si le molestan los emojis. Si le molestan o pide que no se "
               "usen, el valor es no_quiere; si no le molestan, acepta."),
    "tono": "Registro de trato preferido.",
    "idioma": "Idioma preferido para las respuestas, en espanol y sin tildes (por ejemplo "
              "'espanol' o 'ingles'). Si nombra varios, el primero que prefiere.",
    "estructura": "Si prefiere listas de vinetas o texto corrido. 'nada de vinetas' es corrido.",
    "marcado": "Si prefiere markdown o texto plano. 'sin markdown' es plano.",
    "resumen": "Si quiere un resumen de una linea antes del detalle.",
    "longitud": ("Limite maximo de extension con numero y unidad, por ejemplo '300 palabras'. "
                 "'no mas de 300 palabras' es '300 palabras'. Cadena vacia si no hay limite."),
    "sin_resultados": ("Que hacer si no hay nada en sus documentos: avisar y detenerse, o "
                       "responder con conocimiento general indicandolo."),
    "citar_siempre": "Si quiere que siempre se indique el documento de origen.",
    "mostrar_puntaje": "Si quiere ver los fragmentos recuperados y su puntaje.",
    "avisar_guardado": "Si quiere un aviso cada vez que se guarda una preferencia nueva.",
    "deduccion": ("Si permite deducir preferencias de la conversacion. solo_declarado: pide "
                  "que NO se deduzca y solo se guarde lo que el declare. "
                  "deducir_con_confirmacion: acepta o pide que se deduzca (por ejemplo "
                  "'prefiero que deduzcas'), sin decir nada de guardar sin preguntar. "
                  "deducir_automatico: pide expresamente guardar sin preguntarle. Un si a "
                  "secas responde a la primera opcion de la pregunta: deducir_con_confirmacion."),
    "no_guardar": ("Temas o datos que no se deben guardar nunca, como lista de temas breves "
                   "(por ejemplo ['salud', 'finanzas']). Lista vacia si no hay ninguno."),
}


def esquema(faceta: str) -> Dict:
    """JSON Schema de la respuesta normalizada de una faceta."""
    if faceta in ENUMS:
        propiedad: Dict[str, Any] = {"type": "string", "enum": list(ENUMS[faceta])}
    elif faceta == "no_guardar":
        propiedad = {"type": "array", "items": {"type": "string", "maxLength": 60},
                     "maxItems": 12}
    else:  # idioma, longitud
        propiedad = {"type": "string", "maxLength": 60}
    return {"type": "object", "properties": {faceta: propiedad},
            "required": [faceta], "additionalProperties": False}


def validar(faceta: str, valor: Any) -> bool:
    """Comprueba el valor contra el dominio de la faceta."""
    if faceta in ENUMS:
        return valor in ENUMS[faceta]
    if faceta == "no_guardar":
        return isinstance(valor, list) and all(isinstance(v, str) for v in valor)
    return isinstance(valor, str) and len(valor) <= 60


def normalizar(llamada: LlamadaJSON, faceta: str, pregunta: str, respuesta: str) -> Optional[Any]:
    """
    Pide al modelo el valor estructurado. Devuelve None si falla o si el valor
    no es valido; el llamante recurre entonces a la heuristica.
    """
    if faceta not in INSTRUCCIONES:
        return None
    # Un si o un no de una o dos palabras no necesita al modelo: la lectura
    # determinista es exacta, y un modelo de 4B resulta inestable justo ahi
    # (en la prueba real, un "si" a "Puedo deducir..., o solo guardo lo que
    # declares?" salio una vez como solo_declarado y otra como
    # deducir_automatico).
    if len(respuesta.split()) <= 2 and es_afirmativa(respuesta) is not None:
        literal = interpretar(faceta, respuesta)
        if literal is not None and validar(faceta, literal):
            return literal
    prompt = (
        f"Pregunta hecha al usuario: {pregunta}\n"
        f"Respuesta literal del usuario: {respuesta}\n\n"
        f"Campo a extraer: {faceta}. {INSTRUCCIONES[faceta]}\n"
        "Presta atencion a las negaciones ('sin', 'nada de', 'no mas de') y a la "
        "polaridad de la pregunta. Devuelve solo el JSON.")
    sistema = ("Conviertes respuestas de un cuestionario en valores estructurados. "
               "No inventes preferencias que la respuesta no exprese.")
    try:
        texto = llamada(prompt, sistema, esquema(faceta))
    except Exception:
        # Cualquier fallo del modelo (red, Ollama caido, error del esquema)
        # tiene el mismo efecto: usar la heuristica. La excepcion concreta se
        # ignora a proposito porque este paso es opcional.
        return None
    datos = extraer_json(texto)
    if not datos or faceta not in datos:
        return None
    valor = datos[faceta]
    if isinstance(valor, str):
        valor = valor.strip()
    if faceta == "no_guardar" and isinstance(valor, list):
        valor = [v.strip() for v in valor if isinstance(v, str) and v.strip()]
    return valor if validar(faceta, valor) else None


DESCRIPCIONES: Dict[str, Dict[str, str]] = {
    "extension": {"breve": "respuestas breves y directas", "detallada": "respuestas detalladas",
                  "indiferente": "le da igual la extension"},
    "emojis": {"no_quiere": "sin emojis", "acepta": "los emojis no le molestan",
               "indiferente": "le dan igual los emojis"},
    "tono": {"formal": "trato formal, de usted", "cercano": "trato cercano",
             "indiferente": "le da igual el trato"},
    "estructura": {"vinetas": "listas de vinetas", "corrido": "texto corrido, sin vinetas",
                   "indiferente": "le da igual la estructura"},
    "marcado": {"plano": "texto plano, sin markdown", "markdown": "con markdown",
                "indiferente": "le da igual el marcado"},
    "resumen": {"si": "con resumen de una linea al principio", "no": "sin resumen inicial",
                "indiferente": "le da igual el resumen"},
    "sin_resultados": {"avisar_y_detener": "avisarle y no responder",
                       "conocimiento_general_marcado":
                           "responder con conocimiento general, indicandolo"},
    "citar_siempre": {"si": "citar siempre el documento", "no": "no es necesario citar siempre"},
    "mostrar_puntaje": {"si": "mostrar fragmentos y puntajes", "no": "solo la respuesta"},
    "avisar_guardado": {"si": "avisarle al guardar algo nuevo", "no": "no avisar al guardar"},
    "deduccion": {"solo_declarado": "guardar solo lo que usted declare",
                  "deducir_con_confirmacion": "deducir preferencias y pedirle confirmacion",
                  "deducir_automatico": "deducir y guardar preferencias sin preguntar"},
}


def describir(faceta: str, valor: Any) -> str:
    """Texto legible del valor, para la confirmacion y para /perfil."""
    if faceta in DESCRIPCIONES:
        return DESCRIPCIONES[faceta].get(valor, str(valor))
    if faceta == "idioma":
        return f"responder en {valor}"
    if faceta == "longitud":
        return f"sin superar {valor}" if valor else "sin limite de longitud"
    if faceta == "no_guardar":
        return ("no guardar nunca: " + ", ".join(valor)) if valor else "no hay temas prohibidos"
    return json.dumps(valor, ensure_ascii=False)
