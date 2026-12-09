"""
interaccion.py
Dialogo de /conoceme: preguntar, normalizar, confirmar y guardar.

Opciones al preguntar (D11):
  - una respuesta:  se normaliza (D8), se confirma y se guarda;
  - 'saltar' o Intro vacio: se pospone RAG_SALTAR_DIAS dias. En la version 1
    las saltadas no se registraban y se repetian cada sesion;
  - 'nunca': la pregunta queda descartada y no se vuelve a hacer;
  - 'listo': termina la sesion.

La lectura y la escritura se inyectan para poder probar el dialogo sin
terminal.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Set

from perfil.formato import interpretar
from perfil.gestor import GestorPerfil
from perfil.normalizacion import LlamadaJSON, describir, normalizar

Leer = Callable[[str], str]
Escribir = Callable[[str], None]

PALABRAS_TERMINAR = ("listo", "salir", "terminar", "/salir")
PALABRAS_SALTAR = ("saltar", "")
PALABRAS_NUNCA = ("nunca",)


def es_confirmacion(texto: str) -> bool:
    """
    Respuesta a "[s/n]". Acepta la letra sola, que es lo que casi todo el
    mundo escribe, ademas de las formas completas.
    """
    from rag.texto import sin_tildes

    palabras = sin_tildes(texto).strip().split()
    return bool(palabras) and palabras[0].strip(".,!") in (
        "s", "si", "y", "yes", "claro", "correcto", "vale", "ok", "exacto")


def guardar_con_confirmacion(gestor: GestorPerfil, pregunta: Dict[str, Any], respuesta: str,
                             llamada: Optional[LlamadaJSON], leer: Leer,
                             escribir: Escribir) -> None:
    """
    Guarda la respuesta con su valor normalizado cuando la pregunta tiene
    faceta. El valor solo queda confirmado si el usuario lo acepta; si lo
    rechaza, se guarda sin confirmar y cuenta la heuristica.
    """
    faceta = pregunta.get("faceta")
    valor: Any = None
    confirmada = False
    if faceta and llamada is not None:
        valor = normalizar(llamada, faceta, pregunta["texto"], respuesta)
        if valor is not None:
            escribir(f"Entendido como: {describir(faceta, valor)}. Es correcto? [s/n]")
            try:
                confirmada = es_confirmacion(leer("> "))
            except EOFError:
                confirmada = False
            if not confirmada:
                literal = interpretar(faceta, respuesta)
                if literal is not None:
                    escribir(f"De acuerdo. Se usara la lectura literal: {describir(faceta, literal)}.")
                else:
                    escribir("De acuerdo. Se guarda solo su respuesta literal.")
    gestor.guardar_respuesta(pregunta["id"], respuesta, valor, confirmada)
    gestor.registrar_pregunta(pregunta["id"])
    escribir("Guardado.\n")


def sesion_conoceme(gestor: GestorPerfil, preguntas_por_sesion: int, cooldown_dias: int,
                    saltar_dias: int, llamada: Optional[LlamadaJSON], leer: Leer,
                    escribir: Escribir, excluir: Optional[Set[int]] = None,
                    prioritarias: Sequence[int] = ()) -> int:
    """
    Hace preguntas pendientes. Devuelve el numero de respuestas guardadas.

    'prioritarias' son las preguntas recien propuestas por el modelo (F1): se
    hacen primero y no cuentan para el limite de preguntas del catalogo, de
    modo que la sesion pregunta hasta RAG_PREGUNTAS_SESION del catalogo mas
    las RAG_PREGUNTAS_DINAMICAS propuestas.
    """
    escribir("Le hare algunas preguntas para adaptar mis respuestas.")
    escribir("Responda, o escriba 'saltar' (se la hare mas adelante), 'nunca' (no se la "
             "volvere a hacer) o 'listo' (terminar).\n")
    hechas = 0
    hechas_catalogo = 0
    vistas: Set[int] = set(excluir or ())
    pendientes_modelo = list(prioritarias)
    while pendientes_modelo or hechas_catalogo < preguntas_por_sesion:
        if pendientes_modelo:
            pregunta = gestor.pregunta_por_id(pendientes_modelo.pop(0))
            if pregunta is None:
                continue
        else:
            pregunta = gestor.obtener_pregunta_pendiente(cooldown_dias, excluir=vistas)
        if pregunta is None:
            escribir("No quedan preguntas pendientes por ahora.")
            break
        vistas.add(pregunta["id"])
        if pregunta.get("origen") == "modelo" and pregunta.get("motivo"):
            escribir(f"(surge de: {pregunta['motivo']})")
        escribir(pregunta["texto"])
        try:
            respuesta = leer("> ").strip()
        except EOFError:
            break

        orden = respuesta.lower()
        if orden in PALABRAS_TERMINAR:
            break
        if orden in PALABRAS_SALTAR:
            gestor.posponer(pregunta["id"], saltar_dias)
            escribir(f"(saltada; se la volvere a hacer dentro de {saltar_dias} dia(s))\n")
            continue
        if orden in PALABRAS_NUNCA:
            gestor.descartar(pregunta["id"])
            escribir("(no se la volvere a hacer)\n")
            continue

        guardar_con_confirmacion(gestor, pregunta, respuesta, llamada, leer, escribir)
        hechas += 1
        if pregunta["id"] not in prioritarias:
            hechas_catalogo += 1

    escribir(f"Gracias. Se anotaron {hechas} respuesta(s).\n")
    return hechas


# ============================================================
# /memoria (F1)
# ============================================================

def sesion_memoria(gestor: GestorPerfil, leer: Leer, escribir: Escribir) -> Dict[str, int]:
    """
    Lista los hechos y permite aceptar, rechazar o editar cada pendiente.

    Un hecho rechazado se conserva con estado 'rechazado' en lugar de
    borrarse: si la extraccion vuelve a proponerlo con el mismo valor,
    guardar_hecho lo reconoce como igual y no reaparece como pendiente.
    """
    confirmados = gestor.listar_hechos(["confirmado"])
    pendientes = gestor.listar_hechos(["pendiente"])
    cuenta = {"aceptados": 0, "rechazados": 0, "editados": 0}
    if not confirmados and not pendientes:
        escribir("No hay datos aprendidos de la conversacion.\n")
        return cuenta
    if confirmados:
        escribir("CONFIRMADOS:")
        for h in confirmados:
            escribir(f"  - {h['clave']}: {h['valor']}  ({h['categoria']})")
        escribir("")
    if not pendientes:
        escribir("No hay datos pendientes de revisar. Use /olvidar <clave> para borrar uno.\n")
        return cuenta

    escribir(f"PENDIENTES ({len(pendientes)}). Para cada uno escriba: a (aceptar), "
             "r (rechazar), e (editar), s (saltar) o l (listo).")
    for h in pendientes:
        escribir(f"\n  {h['clave']}: {h['valor']}  ({h['categoria']})")
        if h["evidencia"]:
            escribir(f"  usted dijo: \"{h['evidencia']}\"")
        try:
            orden = leer("> ").strip().lower()
        except EOFError:
            break
        if orden in ("l", "listo"):
            break
        if orden in ("a", "aceptar", "s\u00ed", "si"):
            gestor.cambiar_estado_hecho(h["clave"], "confirmado")
            cuenta["aceptados"] += 1
            escribir("  (aceptado)")
        elif orden in ("r", "rechazar"):
            gestor.cambiar_estado_hecho(h["clave"], "rechazado")
            cuenta["rechazados"] += 1
            escribir("  (rechazado)")
        elif orden in ("e", "editar"):
            try:
                nuevo = leer("  Valor correcto: ").strip()
            except EOFError:
                break
            if nuevo:
                gestor.guardar_hecho(h["clave"], h["categoria"], nuevo, h["evidencia"] or "",
                                     origen="usuario", estado="confirmado")
                cuenta["editados"] += 1
                escribir("  (corregido y confirmado)")
        else:
            escribir("  (sin cambios)")
    escribir("")
    return cuenta
