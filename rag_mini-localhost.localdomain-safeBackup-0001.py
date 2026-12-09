"""
rag_mini.py
Punto de entrada de RAG_Mini V2.

Uso:
    python rag_mini.py               sesion interactiva
    python rag_mini.py --depurar     arranca con el modo depurar activo
    python rag_mini.py --comprobar   comprueba configuracion, Ollama, modelos y
                                     dependencias opcionales, y termina

La comprobacion sigue el orden que exige la VRAM: primero la lista de
modelos, despues la precarga del generador y solo al final la primera
peticion al embebedor (el sondeo de dimension).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from typing import Callable, List, Tuple

from rag.config import Config, ErrorConfiguracion
from rag.ollama_cliente import ClienteOllama, ErrorOllama, modelo_instalado

# Dependencias opcionales: (modulo importable, paquete para uv pip, para que sirve).
# Todas degradan con un aviso; ninguna impide arrancar.
DEPENDENCIAS_OPCIONALES: Tuple[Tuple[str, str, str], ...] = (
    ("rank_bm25", "rank-bm25", "busqueda por palabras exactas (BM25)"),
    ("fitz", "pymupdf", "extraccion de PDF de mayor calidad (respaldo: pypdf)"),
    ("sentence_transformers", "sentence-transformers", "reranker cross-encoder (RAG_RERANK=1)"),
    ("trafilatura", "trafilatura", "lectura de paginas web completas en modo internet"),
    ("ddgs", "ddgs", "busqueda en Internet"),
    ("PySide6", "PySide6", "ventana de /prompt con contexto opcional"),
)


def disponible(modulo: str) -> bool:
    """Comprueba si un modulo se puede importar sin importarlo."""
    return importlib.util.find_spec(modulo) is not None


def avisos_dependencias(config: Config) -> List[str]:
    """
    Avisos por dependencias opcionales ausentes.

    Solo se avisa de lo que la configuracion actual usaria: no tiene sentido
    pedir sentence-transformers si el reranker esta desactivado.
    """
    avisos: List[str] = []
    for modulo, paquete, uso in DEPENDENCIAS_OPCIONALES:
        if disponible(modulo):
            continue
        if modulo == "rank_bm25" and not config.hibrido:
            continue
        if modulo == "sentence_transformers" and not config.rerank:
            continue
        avisos.append(f"Aviso: falta {paquete} ({uso}). Para instalarlo:  uv pip install {paquete}")
    return avisos


def comprobar_entorno(config: Config, cliente: ClienteOllama,
                      escribir: Callable[[str], None] = print) -> bool:
    """
    Verifica que Ollama responda y que los modelos esten descargados.

    Devuelve False si falta algo imprescindible. Los mensajes indican siempre
    el comando exacto que hay que escribir.
    """
    escribir("Comprobando el sistema...")

    try:
        instalados = cliente.listar_modelos()
    except ErrorOllama:
        escribir("\nNo se pudo contactar con Ollama en " + config.ollama_url)
        escribir("Abra otra terminal y escriba:  ollama serve")
        escribir("Despues vuelva a ejecutar este programa.\n")
        return False

    faltantes = [m for m in (config.modelo, config.modelo_embeddings)
                 if not modelo_instalado(m, instalados)]
    if faltantes:
        escribir("\nFaltan modelos por descargar. Escriba en la terminal:")
        for m in faltantes:
            escribir(f"   ollama pull {m}")
        escribir("Despues vuelva a ejecutar este programa.\n")
        return False

    cliente.detectar_pensamiento()
    if config.think and not cliente.pensamiento_disponible:
        escribir("Aviso: este modelo no admite modo pensante. Se ignora RAG_THINK.")

    for aviso in avisos_dependencias(config):
        escribir(aviso)

    # La precarga va ANTES del sondeo de dimension, que es la primera
    # peticion al embebedor. Ver ClienteOllama.precargar.
    if config.precarga:
        escribir("   Cargando el modelo en memoria...")
        if not cliente.precargar():
            escribir("   (la precarga no respondio; el modelo se cargara en la primera consulta)")

    if cliente.sondear_dimension() is None:
        escribir("\nNo se pudo consultar el modelo de embeddings.")
        escribir(f"Compruebe que este descargado:  ollama pull {config.modelo_embeddings}\n")
        return False

    escribir("Todo listo.")
    return True


def avisar_indice(asistente, escribir: Callable[[str], None] = print) -> None:
    """
    Avisa al arrancar si el indice no se puede usar o si hay documentos sin
    indexar. La version 2 no reutiliza el indice de la version 1 (el formato
    cambio), de modo que la primera vez hay que crearlo con /indexar todo.
    """
    from rag.indice import listar_documentos

    if asistente.cargar_indice():
        return
    if asistente.motivo_indice:
        escribir(f"Aviso: {asistente.motivo_indice}")
    elif listar_documentos(asistente.config.documentos, asistente.config.indexar_codigo):
        escribir("Aviso: hay documentos sin indexar. Escriba /indexar todo para crear el indice.")


def cargar_configuracion(escribir: Callable[[str], None] = print) -> Config:
    """Lee y valida la configuracion. Termina el programa si no es valida."""
    try:
        config = Config.desde_entorno()
    except ErrorConfiguracion as e:
        escribir(f"Configuracion no valida: {e}")
        sys.exit(2)
    errores = config.validar()
    if errores:
        escribir("Configuracion no valida:")
        for error in errores:
            escribir(f"  - {error}")
        sys.exit(2)
    return config


def main(argv: List[str] = None) -> int:
    analizador = argparse.ArgumentParser(description="Asistente RAG local sobre Ollama.")
    analizador.add_argument("--comprobar", action="store_true",
                            help="comprueba el entorno y termina")
    analizador.add_argument("--depurar", action="store_true",
                            help="arranca con el modo depurar activo")
    argumentos = analizador.parse_args(argv)

    config = cargar_configuracion()
    if argumentos.depurar:
        config.depurar = True

    cliente = ClienteOllama(config)
    correcto = comprobar_entorno(config, cliente)

    if argumentos.comprobar:
        print()
        for linea_resumen in config.resumen():
            print(f"  {linea_resumen}")
        print(f"  Dimension de embeddings: {cliente.dimension}")
        print(f"  Modo pensante disponible: {'si' if cliente.pensamiento_disponible else 'no'}")
        from rag.voz import diagnosticar
        problema_voz = diagnosticar(config.voz_modelo)
        print(f"  Voz: {'desactivada (RAG_VOZ=0), ' if not config.voz else ''}"
              + (f"no disponible: {problema_voz}" if problema_voz
                 else f"disponible ({config.voz_modelo.name})"))
        print(f"\nResultado: {'correcto' if correcto else 'con errores'}.")
        return 0 if correcto else 1

    if not correcto:
        return 1

    from rag.asistente import Asistente
    from rag import internet

    from perfil.gestor import GestorPerfil

    from rag.sesiones import GestorSesiones
    from rag.voz import crear_voz

    perfil = GestorPerfil(config.ruta_perfil)
    sesiones = GestorSesiones(config.ruta_sesiones)
    # La voz se carga en su propio hilo: crearla no retrasa el arranque. Si
    # falta algo, avisa aqui una sola vez y el programa sigue solo con texto.
    voz = crear_voz(config.voz_modelo, config.voz_velocidad, config.voz)
    asistente = Asistente(config, cliente, perfil=perfil, sesiones=sesiones, voz=voz)
    asistente.hay_internet = internet.hay_conexion()
    avisar_indice(asistente)
    try:
        asistente.ejecutar()
    finally:
        # Antes que nada, para que no quede ningun aplay sonando al salir.
        voz.cerrar()
        perfil.cerrar()
        sesiones.cerrar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
