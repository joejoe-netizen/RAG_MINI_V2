"""
contexto.py
Presupuesto de tokens, recorte del historial y armado del mensaje (D3).

En la version 1 el historial se acotaba por turnos (10) y el material por una
constante de caracteres (num_ctx * 4 * 0,45). Las cuentas no cerraban: diez
turnos con respuestas de hasta 1536 tokens suman unos 15.000 tokens, a los
que se anaden el material (7.000 a 8.000), el perfil y num_predict, y todo
eso supera num_ctx = 16384. Cuando ocurre, Ollama trunca por la izquierda sin
avisar y lo primero que desaparece es el prompt de sistema, con las reglas de
citar y no inventar.

Ahora el presupuesto se reparte de forma explicita:

    num_ctx
      - num_predict (el de la llamada: mas alto en modo pensante)
      - prompt de sistema
      - pregunta
      - margen de seguridad (RAG_MARGEN_TOKENS)
      = disponible para material + historial

El material se decide primero, con un tope del 45 % de num_ctx (el mismo
reparto de la version 1) y dejando siempre sitio para el ultimo intercambio
del historial; el historial ocupa lo que quede y se recorta desde los turnos
mas antiguos. Todas las conversiones entre caracteres y tokens usan la
relacion calibrada con prompt_eval_count (CalibradorTokens).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Tuple

from rag.ollama_cliente import CalibradorTokens
from rag.recuperacion import Pasaje
from rag.texto import recortar_en_frontera

# Fraccion maxima de la ventana destinada al material recuperado.
FRACCION_MATERIAL = 0.45

# Tokens que se reservan para el historial antes de repartir el material,
# para que una consulta con mucho material no deje al modelo sin el ultimo
# intercambio, que es el que da sentido a una pregunta de seguimiento.
RESERVA_HISTORIAL = 1024

# Por debajo de este numero de caracteres no merece la pena anadir un pasaje
# recortado: el modelo citaria un trozo sin contexto.
MINIMO_PASAJE = 300

CABECERA_MATERIAL = "Fragmentos encontrados en los documentos del usuario:"
SEPARADOR_PASAJES = "\n\n---\n\n"


@dataclass
class Presupuesto:
    """Reparto de la ventana de contexto para una llamada concreta."""

    num_ctx: int
    respuesta: int
    sistema: int
    pregunta: int
    margen: int
    material: int
    historial: int

    def lineas(self) -> List[str]:
        return [f"   [depurar] presupuesto (tokens): ventana {self.num_ctx} = respuesta "
                f"{self.respuesta} + sistema {self.sistema} + pregunta {self.pregunta} + "
                f"margen {self.margen} + material <= {self.material} + historial <= "
                f"{self.historial}"]


def calcular_presupuesto(num_ctx: int, num_predict: int, tokens_sistema: int,
                         tokens_pregunta: int, margen: int, con_material: bool) -> Presupuesto:
    """
    Reparte la ventana. Funcion pura: recibe los tokens ya estimados.

    Sin material, todo lo disponible va al historial.
    """
    disponible = max(0, num_ctx - num_predict - tokens_sistema - tokens_pregunta - margen)
    if con_material:
        material = max(0, min(int(num_ctx * FRACCION_MATERIAL), disponible - RESERVA_HISTORIAL))
    else:
        material = 0
    return Presupuesto(num_ctx, num_predict, tokens_sistema, tokens_pregunta, margen,
                       material, max(0, disponible - material))


def recortar_historial(historial: Sequence[Dict[str, str]], tokens_disponibles: int,
                       calibrador: CalibradorTokens) -> Tuple[List[Dict[str, str]], int]:
    """
    Conserva los turnos mas recientes que caben en el presupuesto.

    Se recorta por pares (pregunta y respuesta) desde el principio: un
    mensaje de asistente sin la pregunta que lo origino confunde al modelo.
    Devuelve el historial recortado y el numero de turnos descartados.
    """
    mensajes = list(historial)
    # Si por cualquier motivo el historial empieza por una respuesta suelta,
    # se descarta: no hay pregunta a la que pertenezca.
    while mensajes and mensajes[0].get("role") != "user":
        mensajes.pop(0)

    pares: List[List[Dict[str, str]]] = []
    for mensaje in mensajes:
        if mensaje.get("role") == "user" or not pares:
            pares.append([mensaje])
        else:
            pares[-1].append(mensaje)

    conservados: List[List[Dict[str, str]]] = []
    usados = 0
    for par in reversed(pares):
        coste = calibrador.tokens_mensajes(par)
        if usados + coste > tokens_disponibles:
            break
        conservados.insert(0, par)
        usados += coste
    descartados = len(pares) - len(conservados)
    return [m for par in conservados for m in par], descartados


def formatear_material(pasajes: Sequence[Pasaje], max_caracteres: int
                       ) -> Tuple[str, List[Pasaje]]:
    """
    Construye el bloque de material dentro del presupuesto de caracteres.

    Los pasajes llegan en orden de relevancia; el que no cabe entero se
    recorta en frontera de frase y los siguientes se descartan. Devuelve el
    texto y los pasajes efectivamente enviados (con el texto recortado), que
    son los que despues se usan para verificar las citas y para /fuentes.
    """
    if not pasajes or max_caracteres <= len(CABECERA_MATERIAL) + MINIMO_PASAJE:
        return "", []
    partes: List[str] = []
    usados: List[Pasaje] = []
    consumido = len(CABECERA_MATERIAL) + 2
    for pasaje in pasajes:
        cabecera = f"[{pasaje.etiqueta}]\n"
        restante = max_caracteres - consumido - len(cabecera) - len(SEPARADOR_PASAJES)
        if restante < MINIMO_PASAJE:
            break
        texto = recortar_en_frontera(pasaje.texto, restante)
        if not texto:
            break
        partes.append(cabecera + texto)
        usados.append(replace(pasaje, texto=texto))
        consumido += len(cabecera) + len(texto) + len(SEPARADOR_PASAJES)
        if len(texto) < len(pasaje.texto):
            break
    if not partes:
        return "", []
    return CABECERA_MATERIAL + "\n\n" + SEPARADOR_PASAJES.join(partes), usados


def mensaje_con_material(material: str, pregunta: str) -> str:
    """Mensaje de usuario cuando hay material recuperado."""
    return (f"{material}\n\nPregunta: {pregunta}\n\n"
            "Responde usando el material anterior. Si el material no contiene la "
            "respuesta, dilo claramente.")
