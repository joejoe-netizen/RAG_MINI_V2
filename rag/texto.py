"""
texto.py
Utilidades puras de texto compartidas por varios modulos.

Todo lo de este modulo es deterministico y no depende de Ollama, para que
pueda probarse directamente. En la version 1 estas funciones vivian dentro de
RAG_Mini.py, perfil.py y prompts.py, y la normalizacion sin tildes estaba
duplicada con dos implementaciones ligeramente distintas.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Dict, List, Optional


# ============================================================
# NORMALIZACION
# ============================================================

def sin_tildes(texto: str) -> str:
    """Minusculas y sin diacriticos, para comparar contra vocabularios."""
    descompuesto = unicodedata.normalize("NFD", (texto or "").lower())
    return "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")


def normalizar(texto: str) -> str:
    """
    Minusculas, sin tildes y sin signos, con espacios colapsados.

    Se quitan las tildes porque el usuario escribe indistintamente "explicame"
    y con tilde, y una marca que no se reconoce manda la peticion por el
    camino equivocado.
    """
    texto = sin_tildes(texto)
    texto = re.sub(r"[^a-z0-9_\s.-]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


# ============================================================
# PENSAMIENTO
# ============================================================

class FiltroPensamiento:
    """
    Suprime los bloques <think>...</think> de un flujo de texto que llega
    troceado token a token.

    Aunque el modo pensante vaya desactivado, un modelo hibrido puede emitir
    igualmente estas etiquetas segun la version de Ollama. Mostrarlas en
    pantalla confunde y ademas ensucia el historial de conversacion.

    El detalle importante es que una etiqueta puede llegar partida entre dos
    fragmentos consecutivos ("<thi" y "nk>"), por lo que siempre se retienen
    los ultimos caracteres del buffer en vez de emitirlos de inmediato.
    """

    APERTURA = "<think>"
    CIERRE = "</think>"

    def __init__(self) -> None:
        self.dentro = False
        self.buffer = ""

    def procesar(self, fragmento: str) -> str:
        """Recibe un trozo del flujo y devuelve la parte visible ya segura."""
        self.buffer += fragmento
        salida: List[str] = []

        while True:
            if not self.dentro:
                inicio = self.buffer.find(self.APERTURA)
                if inicio == -1:
                    # Se retiene la cola por si contiene una etiqueta partida.
                    corte = max(0, len(self.buffer) - (len(self.APERTURA) - 1))
                    salida.append(self.buffer[:corte])
                    self.buffer = self.buffer[corte:]
                    break
                salida.append(self.buffer[:inicio])
                self.buffer = self.buffer[inicio + len(self.APERTURA):]
                self.dentro = True
            else:
                fin = self.buffer.find(self.CIERRE)
                if fin == -1:
                    self.buffer = self.buffer[-(len(self.CIERRE) - 1):]
                    break
                self.buffer = self.buffer[fin + len(self.CIERRE):]
                self.dentro = False

        return "".join(salida)

    def cerrar(self) -> str:
        """Devuelve lo que quede pendiente al terminar el flujo."""
        resto = "" if self.dentro else self.buffer
        self.buffer = ""
        self.dentro = False
        return resto


def limpiar_pensamiento(texto: str) -> str:
    """Version no incremental del filtro, para respuestas sin streaming."""
    if not texto:
        return ""
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL | re.IGNORECASE)
    texto = re.sub(r"^.*?</think>", "", texto, flags=re.DOTALL | re.IGNORECASE)
    return texto.strip()


# ============================================================
# RECORTE
# ============================================================

_FIN_DE_FRASE = re.compile(r"[.!?]\s")


def recortar_en_frontera(texto: str, limite: int) -> str:
    """
    Recorta un texto sin partir palabras ni, si se puede evitar, frases.

    Cortar con texto[:limite] deja fragmentos terminados a mitad de palabra.
    En un contexto extractivo eso es peor que no enviar el fragmento: el
    modelo cita una frase incompleta y el usuario no tiene forma de saber que
    el corte lo hizo el programa y no el documento.

    Diferencia con la version 1: se reconoce como fin de frase tambien '?' y
    '!', no solo '.'.
    """
    if limite <= 0:
        return ""
    if len(texto) <= limite:
        return texto

    corte = -1
    for coincidencia in _FIN_DE_FRASE.finditer(texto, 0, limite + 1):
        corte = coincidencia.start()
    if corte < limite * 0.5:
        corte = texto.rfind(" ", 0, limite)
        if corte <= 0:
            return ""
        return texto[:corte].rstrip()
    return texto[:corte + 1].rstrip()


# ============================================================
# TOKENIZACION LEXICA
# ============================================================

# Palabras vacias del castellano, mas algunas del ingles por los documentos
# tecnicos mixtos. Su supresion no es cosmetica: sin ella, una consulta como
# "que es eso de los agujeros negros" obtiene puntuacion BM25 positiva en
# practicamente todos los fragmentos del corpus, porque "que", "es" y "de"
# aparecen en todos. El sistema no puede entonces responder nunca "no encontre
# nada", que es justo lo que debe decir cuando el material no trata el tema.
PALABRAS_VACIAS = {
    "a", "al", "algo", "algun", "alguna", "algunas", "alguno", "algunos",
    "ante", "antes", "aqui", "asi", "aun", "aunque", "cada", "como", "con",
    "contra", "cual", "cuales", "cuando", "cuanto", "de", "del", "desde",
    "donde", "dos", "el", "ella", "ellas", "ello", "ellos", "en", "entre",
    "era", "eran", "es", "esa", "esas", "ese", "eso", "esos", "esta",
    "estan", "estas", "este", "esto", "estos", "fue", "fueron", "ha",
    "hace", "hacer", "han", "hasta", "hay", "la", "las", "le", "les", "lo",
    "los", "mas", "me", "mi", "mis", "mucho", "muy", "ni", "no", "nos",
    "o", "otra", "otras", "otro", "otros", "para", "pero", "poco", "por",
    "porque", "que", "quien", "se", "segun", "ser", "si", "sin", "sobre",
    "solo", "son", "su", "sus", "tambien", "tan", "te", "tiene", "tienen",
    "todo", "todos", "tu", "un", "una", "unas", "uno", "unos", "y", "ya",
    "and", "are", "as", "at", "be", "but", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "which", "with",
}


def tokenizar_bm25(texto: str) -> List[str]:
    """
    Tokenizacion deliberadamente simple para la via lexica.

    Se conservan digitos, guiones y guiones bajos para que codigos como
    HARDE1302, RFC-5246 o num_ctx sobrevivan intactos. Son justamente los
    terminos que la busqueda densa no sabe recuperar.

    Diferencia con la version 1: se quitan las tildes antes de tokenizar. Asi
    una palabra acentuada en la consulta y la misma sin tilde en un documento
    sin tildes coinciden, y las palabras vacias (escritas sin tildes) se
    reconocen tambien cuando el usuario las acentua.

    Se aplica la MISMA funcion al corpus y a la consulta. Usar tokenizaciones
    distintas en uno y otra es la forma mas silenciosa de romper un BM25.
    """
    tokens = re.findall(r"[a-z0-9_-]+", sin_tildes(texto))
    return [t.strip("-") for t in tokens
            if t.strip("-") and t.strip("-") not in PALABRAS_VACIAS
            and len(t.strip("-")) > 1]


# ============================================================
# JSON
# ============================================================

def extraer_json(texto: str) -> Optional[Dict]:
    """
    Extrae el primer objeto JSON valido de la respuesta del modelo.

    Con JSON Schema en el campo 'format' de Ollama (M8) la respuesta ya deberia
    ser JSON puro; esta funcion queda como salvaguarda para modelos o
    versiones de Ollama que no respeten el esquema.
    """
    if not texto:
        return None

    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL | re.IGNORECASE)
    texto = re.sub(r"```(?:json)?", "", texto, flags=re.IGNORECASE).strip()

    try:
        data = json.loads(texto)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass

    inicio = texto.find("{")
    fin = texto.rfind("}")
    if inicio != -1 and fin > inicio:
        try:
            data = json.loads(texto[inicio:fin + 1])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None
    return None


# ============================================================
# PRESENTACION
# ============================================================

ANCHO = 62


def linea(caracter: str = "-") -> str:
    return caracter * ANCHO


def titulo(texto: str) -> str:
    return f"\n{linea('=')}\n  {texto}\n{linea('=')}"


def nombre_archivo_seguro(texto: str, largo: int = 30, defecto: str = "consulta") -> str:
    """Convierte el inicio de una frase en un nombre de archivo sin signos."""
    nombre = re.sub(r"[^\w\s-]", "", (texto or "")[:largo]).strip().replace(" ", "_")
    return nombre or defecto


# ============================================================
# TITULOS DE SECCION (M5)
# ============================================================

_TITULO_MARKDOWN = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_TITULO_NUMERADO = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3}){0,4})\.?\s+(\S.*)$")


def detectar_titulo(linea_texto: str) -> Optional[str]:
    """
    Devuelve el titulo si la linea parece un encabezado de seccion, o None.

    Se reconocen tres formas:
      - Markdown: "## Configuracion de red".
      - Numeracion: "2.3 Protocolos de enlace". Se exige que el texto empiece
        por mayuscula, que no termine en puntuacion de frase y que sea corto;
        asi "3. se abre el archivo y se lee." no se toma como titulo.
      - Linea corta en mayusculas: "INTRODUCCION". Se exige una proporcion
        alta de letras para que un codigo suelto como "HARDE1302" no pase por
        titulo.

    Es una heuristica: un falso positivo solo cambia la cabecera contextual
    de un fragmento, nunca su texto.
    """
    texto = (linea_texto or "").strip()
    if not texto or len(texto) > 90:
        return None

    marca = _TITULO_MARKDOWN.match(texto)
    if marca:
        return marca.group(2).strip()

    numerado = _TITULO_NUMERADO.match(texto)
    if numerado:
        resto = numerado.group(2).strip()
        if (resto[:1].isupper() and not resto.endswith((".", ",", ";", ":"))
                and len(resto.split()) <= 12):
            return f"{numerado.group(1)} {resto}"
        return None

    letras = [c for c in texto if c.isalpha()]
    if (len(letras) >= 4 and len(letras) / len(texto.replace(" ", "")) >= 0.8
            and all(c.isupper() for c in letras) and len(texto.split()) <= 10
            and not texto.endswith((".", ","))):
        return texto
    return None
