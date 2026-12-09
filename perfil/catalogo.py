"""
catalogo.py
Catalogo de preguntas del perfil, categorias, etiquetas y facetas.

Los textos de PREGUNTAS_INICIALES son identicos a los de la version 1 a
proposito: la columna 'texto' es UNIQUE y es la clave con la que se siembra
el catalogo y se enlazan las respuestas ya guardadas. Cambiar una coma
insertaria una pregunta nueva y dejaria huerfanas las respuestas antiguas.

Cada entrada es (categoria, texto de la pregunta, declaracion en tercera
persona con {respuesta}). La declaracion es lo unico que se inyecta en los
prompts: varias preguntas estan redactadas en primera persona del asistente
("Si no estoy seguro de algo, prefieres...?") y, inyectadas como pares
pregunta-respuesta, el modelo reinterpretaba el sujeto.
"""

from typing import Dict, List, Tuple

PREGUNTAS_INICIALES: List[Tuple[str, str, str]] = [
    # estilo de escritura / formato de respuesta
    ("escritura",
     "Prefieres respuestas cortas y directas, o explicaciones detalladas?",
     "Extension de respuesta preferida por el usuario: {respuesta}"),
    ("escritura",
     "Te molesta que use emojis en las respuestas?",
     "Uso de emojis en las respuestas: {respuesta}"),
    ("escritura",
     "Como prefieres que te trate: formal o cercano?",
     "Registro de trato preferido por el usuario: {respuesta}"),
    ("escritura",
     "En que idioma prefieres que te responda?",
     "Idioma en que se debe responder al usuario: {respuesta}"),
    ("escritura",
     "Prefieres listas y vinetas, o texto corrido?",
     "Estructura de texto preferida, listas o texto corrido: {respuesta}"),
    ("escritura",
     "Quieres markdown, o texto plano por leerlo en terminal?",
     "Formato de marcado preferido, markdown o texto plano: {respuesta}"),
    ("escritura",
     "Te sirve un resumen de una linea antes del detalle?",
     "Resumen de una linea antes del detalle: {respuesta}"),
    ("escritura",
     "Hay alguna longitud maxima que no deberia superar?",
     "Longitud maxima que la respuesta no debe superar: {respuesta}"),

    # gustos / intereses
    ("gustos",
     "Cuales son tus temas o areas de mayor interes?",
     "Temas y areas de mayor interes del usuario: {respuesta}"),
    ("gustos",
     "Que hobbies tienes fuera del trabajo?",
     "Aficiones del usuario fuera del trabajo: {respuesta}"),
    ("gustos",
     "Hay algo que te gustaria aprender o profundizar ultimamente?",
     "Temas que el usuario quiere aprender o profundizar: {respuesta}"),
    ("gustos",
     "Hay temas que prefieres no tocar en las conversaciones?",
     "Temas que el asistente debe evitar en la conversacion: {respuesta}"),

    # tecnico
    ("tecnico",
     "Cual es tu lenguaje de programacion principal?",
     "Lenguaje de programacion principal del usuario: {respuesta}"),
    ("tecnico",
     "Que sistema operativo usas habitualmente?",
     "Sistema operativo habitual del usuario: {respuesta}"),
    ("tecnico",
     "Trabajas con algun framework o herramienta en particular?",
     "Frameworks y herramientas que emplea el usuario: {respuesta}"),
    ("tecnico",
     "Que version de Python usas y como manejas los entornos?",
     "Version de Python y gestion de entornos del usuario: {respuesta}"),
    ("tecnico",
     "Que editor o IDE usas para trabajar?",
     "Editor o entorno de desarrollo del usuario: {respuesta}"),
    ("tecnico",
     "Prefieres los comentarios y docstrings en espanol o en ingles?",
     "Idioma de los comentarios y docstrings en el codigo: {respuesta}"),
    ("tecnico",
     "Quieres type hints y manejo de errores explicito en el codigo?",
     "Type hints y manejo explicito de errores en el codigo: {respuesta}"),
    ("tecnico",
     "Prefieres scripts de un solo archivo o codigo modular?",
     "Organizacion del codigo preferida, un solo archivo o modular: {respuesta}"),
    ("tecnico",
     "Hay librerias o enfoques que prefieres que evite?",
     "Librerias y enfoques que el asistente debe evitar: {respuesta}"),
    ("tecnico",
     "Tienes limitaciones de hardware que deba considerar (RAM, VRAM, CPU)?",
     "Limitaciones de hardware a tener en cuenta: {respuesta}"),

    # comunicacion
    ("comunicacion",
     "Cuando te explico algo tecnico, prefieres ver codigo primero o el concepto?",
     "Al explicar algo tecnico, el asistente debe empezar por: {respuesta}"),
    ("comunicacion",
     "Hay algo que NO deberia hacer cuando te respondo?",
     "El asistente no debe hacer lo siguiente al responder: {respuesta}"),
    ("comunicacion",
     "Si no estoy seguro de algo, prefieres que lo diga o que igual arriesgue una respuesta?",
     "Ante incertidumbre, el asistente debe: {respuesta}"),
    ("comunicacion",
     "Si tu pregunta es ambigua, prefieres que pregunte o que asuma y te avise del supuesto?",
     "Ante una peticion ambigua, el asistente debe: {respuesta}"),
    ("comunicacion",
     "Quieres que te senale errores en tu enfoque aunque no lo pidas?",
     "Senalar errores en el enfoque del usuario sin que los pida: {respuesta}"),
    ("comunicacion",
     "Te molestan las advertencias y descargos de responsabilidad repetidos?",
     "Advertencias y descargos de responsabilidad repetidos: {respuesta}"),
    ("comunicacion",
     "Prefieres que te de la solucion directa o que te guie para llegar tu?",
     "Grado de acompanamiento preferido, solucion directa o guia: {respuesta}"),

    # uso del indice / comportamiento RAG
    ("rag",
     "Si no encuentro nada en tus documentos, prefieres que lo diga o que responda con conocimiento general?",
     "Cuando no hay nada en los documentos, el asistente debe: {respuesta}"),
    ("rag",
     "Quieres que siempre indique de que documento salio cada respuesta?",
     "Indicar siempre el documento de origen de cada dato: {respuesta}"),
    ("rag",
     "Prefieres que cite fragmentos textuales o que resuma con mis palabras?",
     "Forma de citar el material recuperado: {respuesta}"),
    ("rag",
     "Cuando haya contradiccion entre tus documentos y mi conocimiento, cual priorizo?",
     "Ante contradiccion entre los documentos y el conocimiento del modelo, se prioriza: {respuesta}"),
    ("rag",
     "Te interesa ver cuantos fragmentos recupere y su puntaje, o solo la respuesta?",
     "Mostrar el detalle de fragmentos recuperados y su puntaje: {respuesta}"),

    # contexto de uso
    ("contexto",
     "Para que vas a usar este asistente principalmente: estudio, codigo, redaccion o investigacion?",
     "Uso principal que el usuario da al asistente: {respuesta}"),
    ("contexto",
     "En que proyectos estas trabajando actualmente?",
     "Proyectos en los que trabaja el usuario actualmente: {respuesta}"),
    ("contexto",
     "Estudias o trabajas en algun area especifica?",
     "Area de estudio o trabajo del usuario: {respuesta}"),
    ("contexto",
     "En que zona horaria estas?",
     "Zona horaria del usuario: {respuesta}"),
    ("contexto",
     "Como calificarias tu nivel en los temas que sueles consultar: inicial, intermedio o avanzado?",
     "Nivel declarado por el usuario en los temas que consulta: {respuesta}"),

    # memoria y control
    ("memoria",
     "Hay informacion que prefieres que nunca guarde sobre ti?",
     "Informacion que el asistente no debe guardar nunca: {respuesta}"),
    ("memoria",
     "Quieres que te avise cada vez que guardo una preferencia nueva?",
     "Avisar al usuario cada vez que se guarda una preferencia nueva: {respuesta}"),
    ("memoria",
     "Puedo deducir preferencias de como conversamos, o solo guardo lo que declares?",
     "Deduccion de preferencias a partir de la conversacion: {respuesta}"),
]

# Renombrados de preguntas sembradas en bases de datos anteriores (version 1:
# la ene mal codificada). Renombrando se conserva el id y, con el, las
# respuestas.
RENOMBRES_PREGUNTAS: List[Tuple[str, str]] = [
    ("Prefieres listas y viNetas, o texto corrido?",
     "Prefieres listas y vinetas, o texto corrido?"),
    ("Prefieres los comentarios y docstrings en espaNol o en ingles?",
     "Prefieres los comentarios y docstrings en espanol o en ingles?"),
    ("Quieres que te seNale errores en tu enfoque aunque no lo pidas?",
     "Quieres que te senale errores en tu enfoque aunque no lo pidas?"),
]

CATEGORIAS: Tuple[str, ...] = (
    "escritura", "comunicacion", "tecnico", "gustos", "contexto", "rag", "memoria",
)

ETIQUETAS_CATEGORIA: Dict[str, str] = {
    "escritura": "Estilo de escritura y formato preferido",
    "gustos": "Gustos e intereses",
    "tecnico": "Preferencias tecnicas",
    "comunicacion": "Como prefiere comunicarse",
    "contexto": "Contexto de uso",
    "rag": "Uso de sus documentos",
    "memoria": "Memoria y control de datos",
}

# Categorias segun el consumidor del perfil.
#   'respuesta': el asistente de este programa.
#   'prompt': una IA externa que ejecutara una tarea; 'tecnico' y 'contexto'
#   solo si la peticion es tecnica. 'rag' y 'memoria' nunca: describen el
#   funcionamiento de ESTE programa y alli no significan nada.
CATEGORIAS_RESPUESTA: Tuple[str, ...] = CATEGORIAS
CATEGORIAS_PROMPT_BASE: Tuple[str, ...] = ("escritura", "comunicacion")
CATEGORIAS_PROMPT_TECNICA: Tuple[str, ...] = ("tecnico", "contexto")


# ============================================================
# FACETAS
# ============================================================
#
# Una faceta es una preferencia con un valor estructurado (D8). Las de
# escritura se consolidan en una sola linea de formato; las de comportamiento
# no se inyectan como texto: las ejecuta el programa (D9, ver
# comportamiento.py).

FACETAS_ESCRITURA: Dict[str, str] = {
    "Prefieres respuestas cortas y directas, o explicaciones detalladas?": "extension",
    "Te molesta que use emojis en las respuestas?": "emojis",
    "Como prefieres que te trate: formal o cercano?": "tono",
    "En que idioma prefieres que te responda?": "idioma",
    "Prefieres listas y vinetas, o texto corrido?": "estructura",
    "Quieres markdown, o texto plano por leerlo en terminal?": "marcado",
    "Te sirve un resumen de una linea antes del detalle?": "resumen",
    "Hay alguna longitud maxima que no deberia superar?": "longitud",
}

FACETAS_COMPORTAMIENTO: Dict[str, str] = {
    "Si no encuentro nada en tus documentos, prefieres que lo diga o que responda con conocimiento general?":
        "sin_resultados",
    "Quieres que siempre indique de que documento salio cada respuesta?": "citar_siempre",
    "Te interesa ver cuantos fragmentos recupere y su puntaje, o solo la respuesta?":
        "mostrar_puntaje",
    "Hay informacion que prefieres que nunca guarde sobre ti?": "no_guardar",
    "Quieres que te avise cada vez que guardo una preferencia nueva?": "avisar_guardado",
    "Puedo deducir preferencias de como conversamos, o solo guardo lo que declares?":
        "deduccion",
}

FACETAS: Dict[str, str] = {**FACETAS_ESCRITURA, **FACETAS_COMPORTAMIENTO}
