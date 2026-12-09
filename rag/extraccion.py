"""
extraccion.py
Extraccion de texto de PDF, DOCX, TXT/MD y codigo, con limpieza (D7, M6).

Cambios respecto de la version 1:

1. .doc YA NO SE ACEPTA EN SILENCIO. python-docx no lee el formato binario
   de Word 97-2003: la version 1 lo pasaba a DocxDocument, fallaba y el
   archivo desaparecia del indice con un aviso poco claro. Ahora se omite con
   un aviso explicito, o se convierte a .docx con LibreOffice (soffice) si
   RAG_CONVERTIR_DOC=1. La copia convertida se guarda en la carpeta del
   indice, nunca junto a los documentos del usuario.

2. DOCX CON TABLAS. La version 1 leia solo documento.paragraphs, que no
   incluye el contenido de las tablas: en apuntes y normativas es a menudo
   donde estan los datos. Ahora se recorre el cuerpo en orden de aparicion y
   cada fila sale como "celda | celda | celda". Los estilos de titulo se
   convierten en encabezados Markdown para que el troceador detecte las
   secciones (M5).

3. LIMPIEZA DE PDF. El texto de un PDF llega con saltos de linea fisicos, no
   de parrafo. Sin limpieza:
     - "configu-\\nracion" se indexa como dos palabras que no coinciden con
       nada en BM25 ni aportan significado al vector;
     - un parrafo aparece como veinte lineas y el troceador lo trata como un
       bloque indivisible sin fronteras de frase utiles;
     - la cabecera "Universidad X - Apuntes de Redes" y el numero de pagina se
       repiten en cada fragmento, inflan la similitud entre fragmentos que no
       tienen nada que ver y consumen presupuesto de contexto.
   Se usa PyMuPDF si esta instalado (extrae mejor el orden de lectura y los
   espacios) y pypdf como respaldo.

El marcador [[PAG:n]] se conserva y lo consume el troceador.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from rag.texto import detectar_titulo, sin_tildes

# PyMuPDF se importa como 'pymupdf'; 'fitz' es el nombre antiguo, obsoleto
# desde la version 1.24 (emite un aviso), y solo se usa como respaldo.
try:
    import pymupdf as fitz
    PYMUPDF_DISPONIBLE = True
except ImportError:
    try:
        import fitz
        PYMUPDF_DISPONIBLE = True
    except ImportError:
        fitz = None
        PYMUPDF_DISPONIBLE = False

try:
    from pypdf import PdfReader
    PYPDF_DISPONIBLE = True
except ImportError:
    PdfReader = None
    PYPDF_DISPONIBLE = False

try:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    DOCX_DISPONIBLE = True
except ImportError:
    docx = None
    DOCX_DISPONIBLE = False


EXTENSIONES_DOCUMENTO = (".pdf", ".docx", ".txt", ".md")

# Lista de la version 1 (AdvancedChunker._detect_content_type). Antes era
# inalcanzable porque el indexador filtraba por extensiones de documento.
EXTENSIONES_CODIGO = (
    ".py", ".js", ".java", ".cpp", ".c", ".cs", ".php", ".rb",
    ".go", ".rs", ".kt", ".swift", ".sql", ".html", ".css",
    ".xml", ".json", ".yaml", ".yml", ".sh", ".bat", ".ps1",
)

MARCADOR_PAGINA = "[[PAG:{n}]]"


@dataclass
class Extraccion:
    """Texto extraido y avisos para mostrar al usuario."""

    texto: str = ""
    avisos: List[str] = field(default_factory=list)
    omitido: bool = False


def extensiones_admitidas(indexar_codigo: bool) -> tuple:
    """Extensiones que recorre el indexador segun la configuracion."""
    base = EXTENSIONES_DOCUMENTO + (".doc",)
    return base + EXTENSIONES_CODIGO if indexar_codigo else base


# ============================================================
# LIMPIEZA DE PDF
# ============================================================

def _firma_linea(linea_texto: str) -> str:
    """
    Forma canonica de una linea para detectar cabeceras y pies repetidos.

    Los digitos se sustituyen por '#', de modo que "Pagina 3 de 20" y
    "Pagina 4 de 20" son la misma linea: eso es lo que "casi identicas"
    significa en la practica.
    """
    firma = sin_tildes(linea_texto)
    firma = re.sub(r"\d+", "#", firma)
    return re.sub(r"\s+", " ", firma).strip()


def quitar_cabeceras_y_pies(paginas: List[str], lineas_borde: int = 2,
                            largo_maximo: int = 100) -> List[str]:
    """
    Elimina las lineas que se repiten en el borde de mas de la mitad de las
    paginas.

    Solo se examinan las primeras y ultimas 'lineas_borde' lineas no vacias de
    cada pagina, y solo si son cortas: una frase repetida en el cuerpo (una
    definicion que se cita varias veces) no es una cabecera y no debe
    desaparecer, y una cabecera real rara vez pasa de una linea breve. Con
    menos de tres paginas no hay estadistica suficiente y no se toca nada.
    """
    if len(paginas) < 3:
        return list(paginas)

    def bordes(texto: str) -> List[int]:
        lineas = texto.splitlines()
        indices = [i for i, l in enumerate(lineas) if l.strip()]
        return sorted(i for i in set(indices[:lineas_borde] + indices[-lineas_borde:])
                      if len(lineas[i].strip()) <= largo_maximo)

    conteo: Counter = Counter()
    for pagina in paginas:
        lineas = pagina.splitlines()
        conteo.update({_firma_linea(lineas[i]) for i in bordes(pagina)})

    mitad = len(paginas) / 2
    repetidas = {firma for firma, n in conteo.items() if firma and n > mitad}
    if not repetidas:
        return list(paginas)

    limpias: List[str] = []
    for pagina in paginas:
        lineas = pagina.splitlines()
        quitar = {i for i in bordes(pagina) if _firma_linea(lineas[i]) in repetidas}
        limpias.append("\n".join(l for i, l in enumerate(lineas) if i not in quitar))
    return limpias


_VINETA = re.compile(r"^\s*(?:[-*•●▪]|\d{1,3}[.)]|[a-z][.)])\s+")
_CORTADA_CON_GUION = re.compile(r"[a-záéíóúüñ]-$", re.IGNORECASE)


def unir_lineas(texto: str) -> str:
    """
    Reconstruye parrafos a partir de lineas fisicas.

    Reglas, en orden:
      - palabra cortada con guion a fin de linea y la siguiente empieza en
        minuscula: se une sin guion ("configu-" + "racion");
      - la linea es un titulo: se cierra el parrafo;
      - la siguiente empieza por una vineta o numeracion: salto de linea;
      - la linea termina en puntuacion de frase y es claramente mas corta que
        las demas: fin de parrafo (es la ultima linea de un parrafo);
      - en cualquier otro caso se une con un espacio.

    Las lineas en blanco se respetan como separadores de parrafo.
    """
    lineas = [l.strip() for l in texto.splitlines()]
    longitudes = sorted(len(l) for l in lineas if l)
    ancho = longitudes[int(len(longitudes) * 0.75)] if longitudes else 0

    parrafos: List[str] = []
    actual = ""
    previa = ""

    def cerrar() -> None:
        nonlocal actual, previa
        if actual.strip():
            parrafos.append(actual.strip())
        actual, previa = "", ""

    for linea_texto in lineas:
        if not linea_texto:
            cerrar()
            continue
        if detectar_titulo(linea_texto):
            # Un titulo es siempre un parrafo propio: se cierra el anterior y
            # el titulo no se une a la linea siguiente.
            cerrar()
            parrafos.append(linea_texto)
            continue
        if not actual:
            actual, previa = linea_texto, linea_texto
            continue

        if _CORTADA_CON_GUION.search(previa) and linea_texto[:1].islower():
            actual = actual[:-1] + linea_texto
        elif _VINETA.match(linea_texto):
            actual += "\n" + linea_texto
        elif (previa.endswith((".", "!", "?", ":")) and ancho
              and len(previa) < ancho * 0.7):
            cerrar()
            actual = linea_texto
        else:
            actual += " " + linea_texto
        previa = linea_texto

    cerrar()
    return "\n\n".join(parrafos)


def limpiar_paginas_pdf(paginas: List[str]) -> str:
    """
    Aplica la limpieza completa y devuelve el texto con marcadores de pagina.

    Las paginas vacias no llevan marcador, igual que en la version 1.
    """
    partes: List[str] = []
    for numero, pagina in enumerate(quitar_cabeceras_y_pies(paginas), 1):
        contenido = unir_lineas(pagina)
        if contenido.strip():
            partes.append(MARCADOR_PAGINA.format(n=numero))
            partes.append(contenido)
    return "\n\n".join(partes)


# ============================================================
# EXTRACTORES
# ============================================================

def _paginas_pdf(ruta: Path) -> List[str]:
    """Texto crudo de cada pagina, con PyMuPDF si esta disponible."""
    if PYMUPDF_DISPONIBLE:
        with fitz.open(str(ruta)) as documento:
            return [pagina.get_text("text") or "" for pagina in documento]
    if PYPDF_DISPONIBLE:
        lector = PdfReader(str(ruta))
        return [pagina.extract_text() or "" for pagina in lector.pages]
    raise RuntimeError("No hay lector de PDF instalado (uv pip install pypdf).")


def extraer_pdf(ruta: Path) -> str:
    return limpiar_paginas_pdf(_paginas_pdf(ruta))


def _texto_parrafo_docx(parrafo: "Paragraph") -> str:
    """Texto del parrafo; los titulos se convierten en encabezados Markdown."""
    texto = parrafo.text.strip()
    if not texto:
        return ""
    estilo = (parrafo.style.name if parrafo.style is not None else "") or ""
    nivel = re.match(r"^(?:Heading|Titulo|Título)\s*(\d)?", estilo, re.IGNORECASE)
    if nivel or estilo.lower() in ("title", "titulo", "título"):
        profundidad = int(nivel.group(1)) if nivel and nivel.group(1) else 1
        return "#" * min(profundidad, 6) + " " + texto
    return texto


def _texto_tabla_docx(tabla: "Table") -> str:
    """
    Una fila por linea, celdas separadas por ' | '.

    python-docx devuelve la misma celda varias veces cuando esta combinada;
    se descartan las repeticiones consecutivas para no duplicar su texto.
    """
    filas: List[str] = []
    for fila in tabla.rows:
        celdas: List[str] = []
        anterior = None
        for celda in fila.cells:
            if anterior is not None and celda._tc is anterior:
                continue
            anterior = celda._tc
            celdas.append(" ".join(celda.text.split()))
        if any(celdas):
            filas.append(" | ".join(celdas))
    return "\n".join(filas)


def extraer_docx(ruta: Path) -> str:
    """Parrafos y tablas en el orden en que aparecen en el documento."""
    if not DOCX_DISPONIBLE:
        raise RuntimeError("python-docx no esta instalado (uv pip install python-docx).")
    documento = docx.Document(str(ruta))
    bloques: List[str] = []
    for hijo in documento.element.body.iterchildren():
        etiqueta = hijo.tag.rsplit("}", 1)[-1]
        if etiqueta == "p":
            texto = _texto_parrafo_docx(Paragraph(hijo, documento))
        elif etiqueta == "tbl":
            texto = _texto_tabla_docx(Table(hijo, documento))
        else:
            continue
        if texto:
            bloques.append(texto)
    return "\n\n".join(bloques)


def extraer_texto_plano(ruta: Path) -> str:
    """Lee un archivo de texto probando codificaciones habituales."""
    for codificacion in ("utf-8", "cp1252", "latin-1"):
        try:
            return ruta.read_text(encoding=codificacion)
        except UnicodeDecodeError:
            continue
    return ""


def convertir_doc(ruta: Path, carpeta_destino: Path, nombre_base: str) -> Optional[Path]:
    """
    Convierte un .doc a .docx con LibreOffice en modo desatendido.

    Devuelve la ruta del .docx o None si soffice no esta o la conversion
    falla. 'nombre_base' se usa como nombre del archivo convertido (el
    llamante pasa el SHA-256, para que dos .doc homonimos no se pisen y una
    conversion ya hecha se reutilice).
    """
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    destino = carpeta_destino / f"{nombre_base}.docx"
    if destino.exists():
        return destino
    temporal = carpeta_destino / f"{nombre_base}.doc"
    shutil.copyfile(ruta, temporal)
    try:
        subprocess.run([soffice, "--headless", "--convert-to", "docx",
                        "--outdir", str(carpeta_destino), str(temporal)],
                       check=True, capture_output=True, timeout=180)
    except (subprocess.SubprocessError, OSError):
        return None
    finally:
        temporal.unlink(missing_ok=True)
    return destino if destino.exists() else None


def extraer(ruta: Path, convertir: bool = False, carpeta_conversion: Optional[Path] = None,
            huella: str = "") -> Extraccion:
    """
    Extrae el texto de un archivo segun su extension.

    Nunca lanza por un archivo concreto: un documento danado no debe detener
    la indexacion de los demas. El fallo se devuelve como aviso.
    """
    sufijo = ruta.suffix.lower()
    try:
        if sufijo == ".pdf":
            return Extraccion(extraer_pdf(ruta))
        if sufijo == ".docx":
            return Extraccion(extraer_docx(ruta))
        if sufijo == ".doc":
            if not convertir:
                return Extraccion(omitido=True, avisos=[
                    "formato .doc antiguo no admitido; se omite. Guardelo como .docx "
                    "o active la conversion con RAG_CONVERTIR_DOC=1 (requiere LibreOffice)."])
            convertido = convertir_doc(ruta, carpeta_conversion or ruta.parent,
                                       huella or ruta.stem)
            if convertido is None:
                return Extraccion(omitido=True, avisos=[
                    "no se pudo convertir el .doc con LibreOffice (soffice); se omite."])
            return Extraccion(extraer_docx(convertido))
        if sufijo in (".txt", ".md") or sufijo in EXTENSIONES_CODIGO:
            return Extraccion(extraer_texto_plano(ruta))
    except Exception as e:
        # Cada biblioteca de lectura lanza sus propias excepciones (pypdf,
        # PyMuPDF, zipfile, lxml). Se agrupan aqui a proposito: el efecto es
        # siempre el mismo, omitir ese archivo y avisar.
        return Extraccion(omitido=True, avisos=[f"no se pudo leer: {e}"])
    return Extraccion(omitido=True, avisos=[f"extension {sufijo} no admitida."])
