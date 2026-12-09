"""
indice.py
Indice incremental de documentos: almacenamiento NumPy y escritura atomica.

Cambios respecto de la version 1 (D6, D11 de indice, M5):

1. SIN FAISS. Con IndexFlatIP y menos de 100.000 fragmentos, un producto
   matricial de NumPy sobre la matriz normalizada es igual de rapido (es
   exactamente la misma operacion), y el archivo faiss_index duplicaba en
   disco el contenido de embeddings.npy. Una dependencia pesada menos.

2. ESCRITURA ATOMICA. Cada archivo se escribe primero a un temporal y se
   sustituye con os.replace, que es atomico en el mismo sistema de archivos.
   El sello (index_meta.json) se escribe el ULTIMO: si el proceso muere a
   mitad, el sello viejo no coincide con los archivos nuevos y la carga lo
   detecta al comparar el numero de vectores con el de fragmentos.

3. RUTAS RELATIVAS Y SUBCARPETAS. Se recorre documentos/ con rglob y la clave
   de cada archivo es su ruta relativa ("apuntes/redes.pdf"). En la version 1
   la clave era el nombre, de modo que dos "tema1.pdf" en carpetas distintas
   se pisaban en el registro de huellas y en la expansion por vecinos.

4. EL TEXTO SE GUARDA UNA SOLA VEZ. metadata.json guardaba cada fragmento dos
   veces ('chunk' y metadata['text']).

5. ARCHIVOS SIN FRAGMENTOS REGISTRADOS. Un PDF escaneado sin capa de texto
   producia cero fragmentos, no quedaba registrado y se volvia a extraer en
   cada indexacion. Ahora se registra con su SHA-256 y no se reprocesa hasta
   que cambie.

6. AVISO DE TRUNCADO. Antes de embeber se estima el tamano en tokens de cada
   texto; si alguno pudiera superar RAG_EMB_NUM_CTX se avisa, en lugar de
   dejar que el embebedor lo trunque en silencio.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from rag.config import Config
from rag.extraccion import EXTENSIONES_CODIGO, extensiones_admitidas, extraer
from rag.ollama_cliente import ClienteOllama, ErrorEmbeddings
from rag.troceado import (CARACTERES_POR_TOKEN_EMB, Troceador, limite_duro_caracteres,
                          texto_para_embeber)

# Version del formato en disco. 3 era la version 1 (FAISS + metadata.json con
# texto duplicado y nombre de archivo como clave). 4: NumPy, rutas relativas,
# secciones y paginas de fin.
VERSION_INDICE = 4

ARCHIVO_VECTORES = "embeddings.npy"
ARCHIVO_FRAGMENTOS = "fragmentos.json"
ARCHIVO_SELLO = "index_meta.json"
ARCHIVO_ESTADISTICAS = "stats.json"

# Carpeta, dentro del indice, donde se guardan los .doc convertidos a .docx.
CARPETA_CONVERSION = "doc_convertidos"


@dataclass
class Indice:
    """
    Fragmentos y vectores en memoria.

    Cada fragmento es un diccionario con: archivo (ruta relativa), texto,
    posicion, total, pagina, pagina_fin, seccion y tipo. La fila i de
    'vectores' corresponde al fragmento i.
    """

    fragmentos: List[Dict] = field(default_factory=list)
    vectores: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype="float32"))
    archivos: Dict[str, Dict] = field(default_factory=dict)
    modelo: str = ""

    @property
    def vacio(self) -> bool:
        return not self.fragmentos

    @property
    def dimension(self) -> int:
        return int(self.vectores.shape[1]) if self.vectores.ndim == 2 else 0


@dataclass
class ResultadoCarga:
    indice: Optional[Indice]
    motivo: str = ""


# ============================================================
# UTILIDADES
# ============================================================

def huella_archivo(ruta: Path) -> str:
    """SHA-256 del contenido, para detectar cambios en la indexacion."""
    digest = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _escribir_atomico(ruta: Path, escribir: Callable[[object], None], binario: bool) -> None:
    """
    Escribe mediante un temporal en la misma carpeta y os.replace.

    El temporal se crea en la misma carpeta porque os.replace solo es atomico
    dentro de un mismo sistema de archivos.
    """
    temporal = ruta.with_name(ruta.name + ".tmp")
    modo = "wb" if binario else "w"
    try:
        with open(temporal, modo, **({} if binario else {"encoding": "utf-8"})) as archivo:
            escribir(archivo)
            archivo.flush()
            os.fsync(archivo.fileno())
        os.replace(temporal, ruta)
    finally:
        if temporal.exists():
            temporal.unlink()


def listar_documentos(carpeta: Path, indexar_codigo: bool,
                      excluir: Optional[Path] = None) -> List[Tuple[str, Path]]:
    """
    Archivos indexables bajo 'carpeta', recursivamente, con su ruta relativa.

    Se omiten los archivos y carpetas ocultos (.git, .venv) y, si se indica,
    la carpeta del indice, por si el usuario apuntara RAG_DOCUMENTOS a la
    carpeta del programa.
    """
    if not carpeta.exists():
        return []
    extensiones = extensiones_admitidas(indexar_codigo)
    encontrados: List[Tuple[str, Path]] = []
    for ruta in sorted(carpeta.rglob("*")):
        if not ruta.is_file() or ruta.suffix.lower() not in extensiones:
            continue
        relativa = ruta.relative_to(carpeta)
        if any(parte.startswith(".") for parte in relativa.parts):
            continue
        if excluir is not None and excluir.resolve() in ruta.resolve().parents:
            continue
        encontrados.append((relativa.as_posix(), ruta))
    return encontrados


# ============================================================
# CARGA Y GUARDADO
# ============================================================

def cargar(carpeta: Path, modelo: str, dimension: Optional[int]) -> ResultadoCarga:
    """
    Carga el indice desde disco verificando sello, modelo, dimension y
    coherencia entre vectores y fragmentos.

    Devuelve ResultadoCarga con indice None y un motivo legible si no se puede
    usar. Un indice ausente no es un error: el motivo queda vacio.
    """
    sello_ruta = carpeta / ARCHIVO_SELLO
    if not sello_ruta.exists():
        if (carpeta / "faiss_index").exists() or (carpeta / "metadata.json").exists():
            return ResultadoCarga(None, "El indice guardado es de la version 1 del programa. "
                                        "Escriba /indexar todo para crearlo de nuevo.")
        return ResultadoCarga(None, "")

    try:
        sello = json.loads(sello_ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ResultadoCarga(None, "El indice guardado esta danado. Escriba /indexar todo.")

    if sello.get("version") != VERSION_INDICE:
        return ResultadoCarga(None, "El indice guardado usa un formato anterior. "
                                    "Escriba /indexar todo para crearlo de nuevo.")
    if sello.get("modelo_embeddings") != modelo or (
            dimension is not None and sello.get("dimension") != dimension):
        return ResultadoCarga(None, (
            "El indice guardado no corresponde al modelo de busqueda actual "
            f"(indice: {sello.get('modelo_embeddings')}, {sello.get('dimension')} dimensiones; "
            f"actual: {modelo}, {dimension} dimensiones). Escriba /indexar todo."))

    try:
        fragmentos = json.loads((carpeta / ARCHIVO_FRAGMENTOS).read_text(encoding="utf-8"))
        vectores = np.load(carpeta / ARCHIVO_VECTORES).astype("float32")
    except (OSError, ValueError) as e:
        return ResultadoCarga(None, f"No se pudo abrir el indice guardado ({e}). "
                                    "Escriba /indexar todo.")

    esperados = sello.get("fragmentos")
    if (vectores.ndim != 2 or vectores.shape[0] != len(fragmentos)
            or esperados != len(fragmentos)):
        # Es el sintoma de una escritura interrumpida: los archivos no son de
        # la misma generacion. Mezclarlos daria resultados sin sentido.
        return ResultadoCarga(None, (
            f"El indice esta incompleto ({vectores.shape[0] if vectores.ndim == 2 else 0} "
            f"vectores, {len(fragmentos)} fragmentos, sello {esperados}). "
            "Escriba /indexar todo."))

    return ResultadoCarga(Indice(fragmentos, vectores, sello.get("archivos", {}), modelo))


def guardar(carpeta: Path, indice: Indice, estadisticas: Dict) -> None:
    """Escribe vectores, fragmentos, estadisticas y, por ultimo, el sello."""
    carpeta.mkdir(parents=True, exist_ok=True)
    _escribir_atomico(carpeta / ARCHIVO_VECTORES,
                      lambda f: np.save(f, indice.vectores), binario=True)
    _escribir_atomico(carpeta / ARCHIVO_FRAGMENTOS,
                      lambda f: json.dump(indice.fragmentos, f, ensure_ascii=False),
                      binario=False)
    _escribir_atomico(carpeta / ARCHIVO_ESTADISTICAS,
                      lambda f: json.dump(estadisticas, f, indent=2, ensure_ascii=False),
                      binario=False)
    sello = {
        "version": VERSION_INDICE,
        "modelo_embeddings": indice.modelo,
        "dimension": indice.dimension,
        "fragmentos": len(indice.fragmentos),
        "archivos": indice.archivos,
        "creado": datetime.now().isoformat(timespec="seconds"),
    }
    _escribir_atomico(carpeta / ARCHIVO_SELLO,
                      lambda f: json.dump(sello, f, indent=2, ensure_ascii=False),
                      binario=False)


# ============================================================
# INDEXACION
# ============================================================

def indexar(config: Config, cliente: ClienteOllama, completo: bool = False,
            escribir: Callable[[str], None] = print) -> Optional[Indice]:
    """
    Lee la carpeta de documentos y construye el indice.

    Por defecto es INCREMENTAL: se conservan los vectores de los archivos
    cuyo SHA-256 no ha cambiado. 'completo' fuerza la reconstruccion.
    Devuelve el indice nuevo, o None si no se pudo construir; en ese caso el
    indice en disco queda intacto.
    """
    carpeta = config.documentos
    carpeta.mkdir(parents=True, exist_ok=True)
    escribir(f"\nLeyendo {carpeta} ...")

    archivos = listar_documentos(carpeta, config.indexar_codigo, excluir=config.ruta_indice)
    if not archivos:
        escribir("La carpeta de documentos esta vacia.")
        escribir(f"Copie alli sus archivos PDF, Word, TXT o Markdown: {carpeta}\n")
        return None

    previo = Indice()
    if not completo:
        carga = cargar(config.ruta_indice, config.modelo_embeddings, cliente.dimension)
        if carga.indice is not None:
            previo = carga.indice

    posiciones_previas: Dict[str, List[int]] = {}
    for posicion, fragmento in enumerate(previo.fragmentos):
        posiciones_previas.setdefault(fragmento["archivo"], []).append(posicion)

    limite = limite_duro_caracteres(config.emb_num_ctx)
    troceador = Troceador(limite)
    carpeta_conversion = config.ruta_indice / CARPETA_CONVERSION

    fragmentos: List[Dict] = []
    origen_fila: List[int] = []          # fila en previo.vectores, o -1 si es nuevo
    textos_nuevos: List[str] = []
    registro: Dict[str, Dict] = {}
    estadisticas = {"archivos": 0, "fragmentos": 0, "reutilizados": 0,
                    "sin_texto": 0, "omitidos": 0, "por_tipo": {}}

    for relativa, ruta in archivos:
        try:
            huella = huella_archivo(ruta)
        except OSError as e:
            escribir(f"   {relativa}: no se pudo leer ({e})")
            estadisticas["omitidos"] += 1
            continue

        anterior = previo.archivos.get(relativa, {})
        if anterior.get("sha256") == huella and (
                relativa in posiciones_previas or anterior.get("fragmentos") == 0):
            posiciones = posiciones_previas.get(relativa, [])
            escribir(f"   {relativa} (sin cambios"
                     + (", sin texto legible)" if not posiciones else ")"))
            for posicion in posiciones:
                fragmentos.append(previo.fragmentos[posicion])
                origen_fila.append(posicion)
            registro[relativa] = anterior
            estadisticas["reutilizados"] += len(posiciones)
            if not posiciones:
                estadisticas["sin_texto"] += 1
            cantidad = len(posiciones)
        else:
            escribir(f"   {relativa}")
            extraccion = extraer(ruta, convertir=config.convertir_doc,
                                 carpeta_conversion=carpeta_conversion, huella=huella)
            for aviso in extraccion.avisos:
                escribir(f"      Aviso: {aviso}")
            if extraccion.omitido:
                # No se registra: si el usuario activa la conversion de .doc o
                # instala un lector, el archivo debe volver a intentarse.
                estadisticas["omitidos"] += 1
                continue

            es_codigo = ruta.suffix.lower() in EXTENSIONES_CODIGO
            trozos = troceador.trocear(extraccion.texto, ruta.suffix, es_codigo) \
                if extraccion.texto.strip() else []
            if not trozos:
                escribir("      (sin texto legible; no se volvera a procesar mientras no cambie)")
                registro[relativa] = {"sha256": huella, "fragmentos": 0}
                estadisticas["sin_texto"] += 1
                continue

            for posicion, trozo in enumerate(trozos):
                fragmentos.append({
                    "archivo": relativa,
                    "texto": trozo.texto,
                    "posicion": posicion,
                    "total": len(trozos),
                    "pagina": trozo.pagina,
                    "pagina_fin": trozo.pagina_fin,
                    "seccion": trozo.seccion,
                    "tipo": trozo.tipo,
                })
                origen_fila.append(-1)
                textos_nuevos.append(texto_para_embeber(relativa, trozo.seccion, trozo.texto))
            registro[relativa] = {"sha256": huella, "fragmentos": len(trozos)}
            cantidad = len(trozos)

        estadisticas["archivos"] += 1
        estadisticas["fragmentos"] += cantidad
        extension = ruta.suffix.lower()
        por_tipo = estadisticas["por_tipo"].setdefault(extension, {"archivos": 0, "fragmentos": 0})
        por_tipo["archivos"] += 1
        por_tipo["fragmentos"] += cantidad

    if not fragmentos:
        escribir("\nNo se pudo extraer texto de ningun archivo.\n")
        if registro:
            # Se guarda igualmente el registro de archivos sin texto, para no
            # reprocesarlos en la proxima indexacion.
            guardar(config.ruta_indice, Indice([], np.zeros((0, cliente.dimension or 1),
                                                            dtype="float32"),
                                               registro, config.modelo_embeddings),
                    estadisticas)
        return None

    # Aviso de posible truncado (D6). No deberia ocurrir con el limite duro,
    # pero la estimacion es aproximada y el usuario debe saberlo si pasa.
    max_tokens = config.emb_num_ctx
    largos = [t for t in textos_nuevos if len(t) / CARACTERES_POR_TOKEN_EMB > max_tokens]
    if largos:
        escribir(f"   Aviso: {len(largos)} fragmento(s) podrian superar el contexto del "
                 f"embebedor ({max_tokens} tokens) y truncarse. Considere subir "
                 "RAG_EMB_NUM_CTX.")

    if textos_nuevos:
        escribir(f"\nPreparando el indice ({len(textos_nuevos)} fragmento(s) nuevo(s) "
                 f"de {len(fragmentos)}). Puede tardar.")
        try:
            nuevos = cliente.embeber(
                textos_nuevos,
                progreso=lambda hechos, total: print(f"      {hechos}/{total} fragmentos",
                                                     end="\r", flush=True))
            print(" " * 40, end="\r")
        except ErrorEmbeddings as e:
            # Se aborta sin tocar el disco: es preferible conservar el indice
            # anterior, que al menos funciona, antes que uno incompleto.
            escribir(f"\nFallo la generacion de vectores: {e}")
            escribir("El indice anterior se conserva intacto. Vuelva a intentarlo.\n")
            return None
    else:
        escribir("\nNo hay fragmentos nuevos que procesar.")
        nuevos = np.zeros((0, previo.dimension or cliente.dimension or 1), dtype="float32")

    dimension = int(nuevos.shape[1]) if nuevos.size else previo.dimension
    matriz = np.zeros((len(fragmentos), dimension), dtype="float32")
    siguiente = 0
    for destino, origen in enumerate(origen_fila):
        if origen >= 0:
            matriz[destino] = previo.vectores[origen]
        else:
            matriz[destino] = nuevos[siguiente]
            siguiente += 1

    indice = Indice(fragmentos, matriz, registro, config.modelo_embeddings)
    try:
        guardar(config.ruta_indice, indice, estadisticas)
    except OSError as e:
        escribir(f"\nNo se pudo guardar el indice en disco: {e}")
        escribir("El indice queda disponible solo durante esta sesion.\n")
        return indice

    reutilizados = estadisticas["reutilizados"]
    escribir(f"Listo: {estadisticas['archivos']} archivo(s) y {estadisticas['fragmentos']} "
             "fragmento(s) disponibles"
             + (f" ({reutilizados} reutilizados)." if reutilizados else ".") + "\n")
    return indice
