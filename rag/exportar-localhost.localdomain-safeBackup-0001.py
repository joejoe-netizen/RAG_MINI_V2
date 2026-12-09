"""
exportar.py
Guardado de respuestas, conversaciones y prompts en la carpeta 'respuestas'.

Cambio respecto de la version 1: un formato desconocido ya no cae en .txt en
silencio ("guardar pdf" producia un .txt sin avisar). Los formatos validos
estan en FORMATOS y cualquier otro lanza ValueError; el interprete de
comandos lo rechaza antes con un mensaje.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

from rag.texto import linea, nombre_archivo_seguro

FORMATOS = ("txt", "md", "json")


def _limpiar(texto: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", texto or "").strip()


def guardar_respuesta(carpeta: Path, pregunta: str, respuesta: str,
                      formato: str = "txt", modelo: str = "", modo: str = "",
                      fuentes: Sequence[str] = ()) -> Path:
    """Guarda una respuesta. Devuelve la ruta; lanza ValueError u OSError."""
    formato = formato.lower()
    if formato not in FORMATOS:
        raise ValueError(f"Formato desconocido: {formato}. Use uno de: {', '.join(FORMATOS)}.")

    carpeta.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    base = f"{nombre_archivo_seguro(pregunta)}_{ahora.strftime('%Y%m%d_%H%M%S')}"
    ruta = carpeta / f"{base}.{formato}"

    if formato == "md":
        contenido = f"# {pregunta}\n\nFecha: {ahora:%Y-%m-%d %H:%M:%S}\n\n{_limpiar(respuesta)}\n"
        if fuentes:
            contenido += "\n## Fuentes\n\n" + "\n".join(f"- {f}" for f in fuentes) + "\n"
    elif formato == "json":
        contenido = json.dumps({
            "fecha": ahora.isoformat(timespec="seconds"),
            "modelo": modelo,
            "modo": modo,
            "pregunta": pregunta,
            "respuesta": _limpiar(respuesta),
            "fuentes": list(fuentes),
        }, ensure_ascii=False, indent=2)
    else:
        contenido = (f"Fecha: {ahora:%Y-%m-%d %H:%M:%S}\n{linea('=')}\n\n"
                     f"PREGUNTA:\n{pregunta}\n\nRESPUESTA:\n{_limpiar(respuesta)}\n")
        if fuentes:
            contenido += "\nFUENTES:\n" + "\n".join(f"  {f}" for f in fuentes) + "\n"

    ruta.write_text(contenido, encoding="utf-8")
    return ruta


def guardar_historial(carpeta: Path, entradas: Sequence[Dict]) -> Path:
    """
    Guarda la conversacion completa. Cada entrada lleva 'fecha', 'pregunta' y
    'respuesta'. Lanza ValueError si no hay nada y OSError si falla el disco.
    """
    if not entradas:
        raise ValueError("Todavia no hay conversaciones que guardar.")
    carpeta.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    ruta = carpeta / f"historial_{ahora:%Y%m%d_%H%M%S}.txt"
    partes: List[str] = [f"Historial de consultas - {ahora:%Y-%m-%d %H:%M:%S}",
                         linea("="), ""]
    for i, entrada in enumerate(entradas, 1):
        momento = str(entrada.get("fecha", ""))[11:19]
        partes.append(f"{i}. [{momento}] {entrada.get('pregunta', '')}")
        partes.append("")
        partes.append(_limpiar(entrada.get("respuesta", "")))
        partes.append(linea("-"))
        partes.append("")
    ruta.write_text("\n".join(partes), encoding="utf-8")
    return ruta


def guardar_prompt(carpeta: Path, peticion: str, texto_plano: str,
                   texto_json: str) -> List[Path]:
    """Guarda un prompt generado en .txt y .json con el mismo nombre base."""
    carpeta.mkdir(parents=True, exist_ok=True)
    base = f"prompt_{nombre_archivo_seguro(peticion)}_{datetime.now():%Y%m%d_%H%M%S}"
    rutas: List[Path] = []
    for sufijo, contenido in ((".txt", texto_plano), (".json", texto_json)):
        ruta = carpeta / (base + sufijo)
        ruta.write_text(contenido, encoding="utf-8")
        rutas.append(ruta)
    return rutas


def leer_prompt_json(ruta: Path) -> Dict:
    """
    Lee un prompt guardado en .json.

    Los archivos anteriores a la ventana de /prompt no tienen la clave
    'contexto_referencia'; se completa con cadena vacia para que el llamante
    no distinga entre versiones. El resto de claves se devuelve sin cambios.
    """
    data = json.loads(Path(ruta).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{ruta} no contiene un prompt guardado (se esperaba un objeto JSON).")
    data.setdefault("contexto_referencia", "")
    return data


def listar_guardados(carpeta: Path, limite: int = 20) -> str:
    """Texto con los archivos guardados mas recientes."""
    if not carpeta.exists():
        return "Todavia no hay archivos guardados."
    archivos = sorted((f for f in carpeta.iterdir() if f.is_file() and not f.name.startswith(".")),
                      key=lambda x: x.stat().st_mtime, reverse=True)
    if not archivos:
        return "Todavia no hay archivos guardados."
    lineas = [f"Carpeta: {carpeta.resolve()}", ""]
    for archivo in archivos[:limite]:
        fecha = datetime.fromtimestamp(archivo.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        lineas.append(f"  {archivo.name}  ({fecha})")
    return "\n".join(lineas)
