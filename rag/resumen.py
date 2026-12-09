"""
resumen.py
Resumen de un documento completo con map-reduce (F3).

Recuperar los k mejores fragmentos no sirve para resumir: un resumen necesita
TODO el documento, y la busqueda devuelve solo lo que se parece a la
consulta. Aqui se recorre el documento entero en orden:

  1. MAP. Los fragmentos se agrupan en tramos que caben en el presupuesto de
     tokens y cada tramo se resume por separado, etiquetado con su rango de
     paginas.
  2. REDUCE. Los resumenes parciales se combinan. Si juntos no caben en la
     ventana, se agrupan y se vuelven a resumir, en tantos niveles como haga
     falta.
  3. La combinacion final se muestra en streaming y cita rangos de paginas.

Todas las llamadas usan las mismas opciones fijas del generador (num_ctx,
num_batch), de modo que no provocan recargas del modelo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from rag.config import Config
from rag.indice import Indice
from rag.ollama_cliente import ClienteOllama
from rag.recuperacion import coincide_prefijo, normalizar_prefijo, unir_sin_solapamiento

# Tokens de respuesta reservados para cada resumen parcial. Un resumen
# parcial debe ser mucho mas corto que su tramo; si no, el reduce no converge.
TOKENS_PARCIAL = 600
MAX_NIVELES = 6

SISTEMA = ("Resumes documentos con fidelidad. No anades informacion que no este en el texto. "
           "Responde en espanol.")


@dataclass
class Tramo:
    texto: str
    pagina: Optional[int]
    pagina_fin: Optional[int]

    @property
    def etiqueta(self) -> str:
        if self.pagina is None:
            return ""
        if self.pagina_fin in (None, self.pagina):
            return f"p. {self.pagina}"
        return f"p. {self.pagina}-{self.pagina_fin}"


def archivos_coincidentes(indice: Indice, prefijo: str) -> List[str]:
    """Rutas indexadas que coinciden con lo que escribio el usuario."""
    objetivo = normalizar_prefijo(prefijo)
    rutas = sorted({f["archivo"] for f in indice.fragmentos})
    exactas = [r for r in rutas if r == objetivo]
    if exactas:
        return exactas
    return [r for r in rutas if coincide_prefijo(r, objetivo)
            or r.rsplit("/", 1)[-1] == objetivo]


def agrupar(indice: Indice, archivo: str, max_caracteres: int) -> List[Tramo]:
    """
    Tramos en orden del documento, sin solapamiento repetido y de como
    maximo 'max_caracteres'. Un fragmento nunca se parte: el troceador ya
    garantiza que cada uno es menor que el limite del embebedor.
    """
    fragmentos = sorted((f for f in indice.fragmentos if f["archivo"] == archivo),
                        key=lambda f: f["posicion"])
    tramos: List[Tramo] = []
    actual: Optional[Tramo] = None
    for f in fragmentos:
        if actual is not None:
            unido = unir_sin_solapamiento(actual.texto, f["texto"])
            if len(unido) <= max_caracteres:
                actual.texto = unido
                actual.pagina_fin = f.get("pagina_fin") or f.get("pagina") or actual.pagina_fin
                continue
            tramos.append(actual)
        actual = Tramo(f["texto"], f.get("pagina"), f.get("pagina_fin") or f.get("pagina"))
    if actual is not None:
        tramos.append(actual)
    return tramos


def agrupar_textos(textos: Sequence[str], max_caracteres: int) -> List[List[str]]:
    """Agrupa resumenes parciales para un nivel de reduce."""
    grupos: List[List[str]] = []
    actual: List[str] = []
    tamano = 0
    for texto in textos:
        if actual and tamano + len(texto) + 2 > max_caracteres:
            grupos.append(actual)
            actual, tamano = [], 0
        actual.append(texto)
        tamano += len(texto) + 2
    if actual:
        grupos.append(actual)
    return grupos


def presupuesto_caracteres(config: Config, cliente: ClienteOllama, respuesta_tokens: int) -> int:
    """Caracteres de entrada que caben junto al sistema, la instruccion y la respuesta."""
    disponibles = config.num_ctx - respuesta_tokens - 400 - config.margen_tokens
    return max(2000, cliente.tokens.caracteres(disponibles))


def resumir(indice: Indice, archivo: str, config: Config, cliente: ClienteOllama,
            emitir: Callable[[str], None], escribir: Callable[[str], None] = print) -> str:
    """
    Resume un archivo completo. Devuelve el texto final (ya mostrado en
    streaming con 'emitir'). Lanza ErrorOllama si el modelo falla.
    """
    # Si el documento cabe entero junto a la respuesta final, se resume en
    # una sola llamada en streaming: el map-reduce solo anadiria una llamada y
    # el modelo, al recibir un unico "resumen parcial", protestaba porque
    # creia que faltaba el resto (observado en la prueba real de la fase 6).
    completo = agrupar(indice, archivo, presupuesto_caracteres(config, cliente,
                                                                config.num_predict))
    if len(completo) == 1:
        tramo = completo[0]
        escribir(f"Resumiendo {archivo} (cabe entero en una llamada).")
        mensajes = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": (
            f"Documento completo {archivo}"
            + (f" ({tramo.etiqueta})" if tramo.etiqueta else "") + f":\n\n{tramo.texto}\n\n"
            "Redacta un resumen del documento completo, organizado por temas. Cita entre "
            "corchetes la pagina de cada idea (por ejemplo [p. 3]) cuando el texto la indique "
            "con marcas de pagina o secciones.")}]
        return cliente.chat_stream(mensajes, al_recibir=emitir, pensar=False).texto

    limite = presupuesto_caracteres(config, cliente, TOKENS_PARCIAL)
    tramos = agrupar(indice, archivo, limite)
    escribir(f"Resumiendo {archivo}: {len(tramos)} tramo(s).")

    # ----- MAP -----
    parciales: List[str] = []
    for n, tramo in enumerate(tramos, 1):
        escribir(f"   tramo {n}/{len(tramos)}" + (f" ({tramo.etiqueta})" if tramo.etiqueta else ""))
        texto = cliente.completar(
            f"Texto del documento {archivo}"
            + (f", {tramo.etiqueta}" if tramo.etiqueta else "") + f":\n\n{tramo.texto}\n\n"
            "Resume este tramo en un parrafo denso. Conserva cifras, definiciones y "
            "conclusiones.",
            SISTEMA, pensar=False, opciones_extra={"num_predict": TOKENS_PARCIAL})
        etiqueta = f"[{tramo.etiqueta}] " if tramo.etiqueta else ""
        parciales.append(etiqueta + texto.strip())

    # ----- REDUCE por niveles -----
    limite_reduce = presupuesto_caracteres(config, cliente, config.num_predict)
    nivel = 1
    while sum(len(p) + 2 for p in parciales) > limite_reduce and len(parciales) > 1:
        if nivel > MAX_NIVELES:
            break
        grupos = agrupar_textos(parciales, presupuesto_caracteres(config, cliente, TOKENS_PARCIAL))
        escribir(f"   combinando nivel {nivel}: {len(parciales)} resumenes en {len(grupos)}")
        parciales = [cliente.completar(
            "Resumenes parciales consecutivos de un documento, cada uno con su rango de "
            "paginas entre corchetes:\n\n" + "\n\n".join(grupo) + "\n\n"
            "Combinalos en un solo resumen. Conserva los rangos de paginas entre corchetes "
            "junto a cada idea.",
            SISTEMA, pensar=False, opciones_extra={"num_predict": TOKENS_PARCIAL}).strip()
            for grupo in grupos]
        nivel += 1

    # ----- Combinacion final en streaming -----
    mensajes = [
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": (
            f"Resumenes parciales del documento {archivo}, en orden; juntos cubren el "
            "documento completo, de principio a fin:\n\n"
            + "\n\n".join(parciales) + "\n\n"
            "Redacta el resumen final del documento completo. Organizalo por temas, cita "
            "entre corchetes el rango de paginas de cada idea (por ejemplo [p. 3-5]) cuando "
            "este disponible y no anadas nada que no aparezca en los resumenes.")},
    ]
    respuesta = cliente.chat_stream(mensajes, al_recibir=emitir, pensar=False)
    return respuesta.texto
