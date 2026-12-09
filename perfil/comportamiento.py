"""
comportamiento.py
Preferencias que se ejecutan como comportamiento del programa y no se
inyectan como texto (D9).

En la version 1, con destino "respuesta" se inyectaban en el prompt las
preferencias de las categorias 'rag' y 'memoria', por ejemplo "avisar cada
vez que se guarda una preferencia" o "mostrar el puntaje de los fragmentos".
El modelo no puede cumplirlas -no guarda nada ni ve puntajes- y acababa
afirmando falsamente que habia guardado algo. Ahora esas preferencias se
traducen en decisiones del programa:

TABLA PREGUNTA -> COMPORTAMIENTO
================================
Faceta            Pregunta del catalogo                         Efecto en el programa
----------------  --------------------------------------------  ---------------------------------------------
mostrar_puntaje   Te interesa ver cuantos fragmentos recupere   "si" activa el modo depurar al arrancar y al
                  y su puntaje, o solo la respuesta?            cambiar el perfil.
citar_siempre     Quieres que siempre indique de que documento  "si" refuerza la regla de citar en el prompt
                  salio cada respuesta?                         de sistema y avisa si una respuesta con
                                                                documentos no trae ninguna cita (M7).
sin_resultados    Si no encuentro nada en tus documentos,       Con la puerta cerrada: "avisar_y_detener" no
                  prefieres que lo diga o que responda con      llama al modelo; "conocimiento_general_marcado"
                  conocimiento general?                         responde y obliga a empezar marcandolo.
avisar_guardado   Quieres que te avise cada vez que guardo      F1: informa al terminar la extraccion de
                  una preferencia nueva?                        hechos.
deduccion         Puedo deducir preferencias de como            F1: "solo_declarado" desactiva la extraccion
                  conversamos, o solo guardo lo que declares?   pasiva; "deducir_automatico" confirma los
                                                                hechos sin pasar por 'pendiente'.
no_guardar        Hay informacion que prefieres que nunca       F1: lista de temas prohibidos; cada hecho
                  guarde sobre ti?                              extraido se contrasta con ella.

Las demas preguntas de 'rag' (forma de citar, prioridad ante contradicciones)
SI se inyectan: son instrucciones que el modelo puede cumplir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

# Valor por defecto de 'sin_resultados' cuando el perfil no lo define. Se
# elige responder con conocimiento general MARCADO porque es lo mas cercano al
# comportamiento de la version 1 (que respondia igualmente) sin su defecto
# (no se distinguia la respuesta inventada de la documentada).
SIN_RESULTADOS_DEFECTO = "conocimiento_general_marcado"

# Valor por defecto de 'deduccion': se extraen hechos pero quedan pendientes
# de confirmacion. Es la opcion que no guarda nada sin el visto bueno del
# usuario y tampoco pierde lo que declara.
DEDUCCION_DEFECTO = "deducir_con_confirmacion"


@dataclass
class Comportamiento:
    mostrar_puntaje: bool = False
    citar_siempre: bool = False
    sin_resultados: str = SIN_RESULTADOS_DEFECTO
    avisar_guardado: bool = False
    deduccion: str = DEDUCCION_DEFECTO
    temas_prohibidos: List[str] = field(default_factory=list)

    @property
    def extraccion_activa(self) -> bool:
        return self.deduccion != "solo_declarado"

    @property
    def confirmar_automaticamente(self) -> bool:
        return self.deduccion == "deducir_automatico"


def comportamiento_desde(valores: Dict[str, Any]) -> Comportamiento:
    """Construye el comportamiento a partir de los valores de las facetas."""
    c = Comportamiento()
    c.mostrar_puntaje = valores.get("mostrar_puntaje") == "si"
    c.citar_siempre = valores.get("citar_siempre") == "si"
    if valores.get("sin_resultados") in ("avisar_y_detener", "conocimiento_general_marcado"):
        c.sin_resultados = valores["sin_resultados"]
    c.avisar_guardado = valores.get("avisar_guardado") == "si"
    if valores.get("deduccion") in ("solo_declarado", "deducir_con_confirmacion",
                                    "deducir_automatico"):
        c.deduccion = valores["deduccion"]
    temas = valores.get("no_guardar")
    c.temas_prohibidos = [t for t in temas if t] if isinstance(temas, list) else []
    return c


# Frase con la que debe empezar una respuesta de conocimiento general cuando
# no se encontro nada en los documentos.
MARCA_CONOCIMIENTO_GENERAL = ("No encontre esto en sus documentos; respondo con "
                              "conocimiento general:")
