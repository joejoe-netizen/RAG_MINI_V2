"""
dinamico.py
Perfil dinamico (F1): preguntas propuestas por el modelo y extraccion
pasiva de hechos declarados por el usuario.

En la version 1 el sistema solo preguntaba lo que estaba escrito en
PREGUNTAS_INICIALES. Aqui el modelo propone preguntas a partir de lo que se
ha conversado (aprendizaje activo) y extrae lo que el usuario declara sobre
si mismo (aprendizaje pasivo). Ambos caminos pasan por salvaguardas de
codigo, porque un modelo de 4B inventa, repite y se equivoca de persona:

PREGUNTAS PROPUESTAS
  - JSON Schema con enum de categorias (M8).
  - La declaracion debe contener {respuesta}, no llevar signos de pregunta y
    no usar segunda persona: se inyecta en tercera persona (ver catalogo).
  - Longitudes razonables.
  - Similitud coseno <= 0,85 con TODAS las preguntas existentes, incluidas las
    descartadas, calculada con bge-m3. La restriccion UNIQUE de la tabla solo
    evita duplicados literales; "Usas Docker?" y "Trabajas con Docker?" son
    la misma pregunta.
  - Las categorias 'rag' y 'memoria' quedan fuera del enum: describen el
    comportamiento del programa, que el modelo no puede ejecutar (D9).

HECHOS
  - Solo lo que el usuario declara explicitamente sobre si mismo, nunca
    inferencias.
  - La evidencia debe aparecer LITERALMENTE (sin distinguir mayusculas,
    tildes ni espacios) en algun mensaje del usuario de la sesion. Es la
    salvaguarda principal contra hechos inventados.
  - DATOS SENSIBLES EXCLUIDOS por defecto: salud, finanzas personales,
    credenciales y datos de terceros. Se filtran por vocabulario en la clave,
    el valor y la evidencia (PATRONES_SENSIBLES), ademas de pedirlo en el
    prompt. Es preferible perder un dato inocuo que guardar uno sensible.
  - Se respetan las preferencias de 'memoria' (D9): extraccion desactivada si
    el usuario pidio que solo se guarde lo que declare, temas prohibidos
    contrastados por similitud, aviso al guardar y guardado automatico solo
    si lo autorizo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from perfil.catalogo import CATEGORIAS, ETIQUETAS_CATEGORIA
from perfil.comportamiento import Comportamiento
from perfil.gestor import GestorPerfil, aplicar_declaracion
from perfil.normalizacion import LlamadaJSON
from rag.texto import extraer_json, sin_tildes

Embebedor = Callable[[List[str]], np.ndarray]

CATEGORIAS_DINAMICAS = tuple(c for c in CATEGORIAS if c not in ("rag", "memoria"))
SIMILITUD_MAXIMA = 0.85
SIMILITUD_TEMA_PROHIBIDO = 0.55

# Segunda persona: la declaracion debe hablar DEL usuario, no AL usuario.
SEGUNDA_PERSONA = re.compile(
    r"\b(tu|tus|te|ti|contigo|usted|ustedes|prefieres|quieres|usas|tienes|eres|"
    r"trabajas|sueles|te gusta|prefiere usted)\b")

PATRONES_SENSIBLES = {
    "salud": r"salud|enferm|diagnos|medic|sintoma|terapia|psicolog|psiquiatr|depresi|ansiedad|"
             r"embaraz|cancer|diabet|alergi|discapacid|hospital|tratamiento",
    "finanzas": r"sueldo|salario|deuda|prestamo|hipoteca|tarjeta de credito|cuenta bancaria|"
                r"ingresos|patrimonio|ahorros|credito|banco",
    "credenciales": r"contrasen|password|clave de acceso|token|api key|apikey|\bpin\b|"
                    r"usuario y clave|secreto",
    "terceros": r"\bmi (esposa|esposo|pareja|novia|novio|hij[oa]s?|madre|padre|mama|papa|"
                r"herman[oa]s?|jefe|jefa|amig[oa]s?|companer[oa]s?|abuel[oa]s?|tio|tia)\b",
}


# ============================================================
# PREGUNTAS PROPUESTAS (aprendizaje activo)
# ============================================================

def esquema_preguntas(maximo: int) -> Dict:
    return {
        "type": "object",
        "properties": {"preguntas": {
            "type": "array", "maxItems": maximo,
            "items": {
                "type": "object",
                "properties": {
                    "categoria": {"type": "string", "enum": list(CATEGORIAS_DINAMICAS)},
                    "pregunta": {"type": "string"},
                    "declaracion": {"type": "string"},
                    "motivo": {"type": "string"},
                },
                "required": ["categoria", "pregunta", "declaracion", "motivo"],
                "additionalProperties": False,
            }}},
        "required": ["preguntas"], "additionalProperties": False,
    }


def validar_propuesta(propuesta: Dict) -> Optional[str]:
    """
    Devuelve None si la propuesta es valida o el motivo del rechazo. Los
    rechazos se descartan en silencio ante el usuario; el motivo sirve para
    los tests y para depurar.
    """
    categoria = propuesta.get("categoria")
    pregunta = str(propuesta.get("pregunta", "")).strip()
    declaracion = str(propuesta.get("declaracion", "")).strip()
    motivo = str(propuesta.get("motivo", "")).strip()
    if categoria not in CATEGORIAS_DINAMICAS:
        return "categoria fuera del enum"
    if not 10 <= len(pregunta) <= 160:
        return "longitud de la pregunta"
    if not 10 <= len(declaracion) <= 160:
        return "longitud de la declaracion"
    if len(motivo) > 120:
        return "longitud del motivo"
    if "{respuesta}" not in declaracion:
        return "la declaracion no contiene {respuesta}"
    if "?" in declaracion or "¿" in declaracion:
        return "la declaracion lleva signos de pregunta"
    if SEGUNDA_PERSONA.search(sin_tildes(declaracion.replace("{respuesta}", ""))):
        return "la declaracion usa segunda persona"
    return None


def _resumen_perfil(gestor: GestorPerfil) -> List[str]:
    lineas = []
    for fila in gestor.respuestas_actuales():
        plantilla = fila["declaracion"] or f"{fila['categoria']}: {{respuesta}}"
        lineas.append(aplicar_declaracion(plantilla, fila["respuesta"]))
    for hecho in gestor.listar_hechos(["confirmado"]):
        lineas.append(f"{hecho['clave'].replace('_', ' ')}: {hecho['valor']}")
    return lineas


def _categorias_con_menos_cobertura(gestor: GestorPerfil) -> List[str]:
    cuenta = {c: 0 for c in CATEGORIAS_DINAMICAS}
    for fila in gestor.respuestas_actuales():
        if fila["categoria"] in cuenta:
            cuenta[fila["categoria"]] += 1
    return sorted(cuenta, key=lambda c: cuenta[c])


def _vectores_preguntas(gestor: GestorPerfil, embeber: Embebedor) -> Dict[int, np.ndarray]:
    """Embeddings de todas las preguntas, calculando y guardando los que falten."""
    guardados = gestor.embeddings_preguntas()
    faltan = [p for p in gestor.listar_preguntas() if guardados.get(p["id"]) is None]
    if faltan:
        vectores = embeber([p["texto"] for p in faltan])
        for pregunta, vector in zip(faltan, vectores):
            gestor.guardar_embedding_pregunta(pregunta["id"], vector)
            guardados[pregunta["id"]] = vector
    return {k: v for k, v in guardados.items() if v is not None}


def proponer_preguntas(gestor: GestorPerfil, llamada: LlamadaJSON, embeber: Embebedor,
                       temas_recientes: Sequence[str], maximo: int) -> List[int]:
    """
    Pide al modelo hasta 'maximo' preguntas nuevas, las valida y guarda las
    aceptadas con origen 'modelo'. Devuelve sus ids. Ante cualquier fallo del
    modelo o del embebedor devuelve una lista vacia: es una funcion opcional.
    """
    if maximo <= 0:
        return []
    existentes = gestor.listar_preguntas(incluir_descartadas=True)
    prompt = (
        "Perfil actual del usuario:\n"
        + ("\n".join(f"- {l}" for l in _resumen_perfil(gestor)) or "- (vacio)") + "\n\n"
        "Temas de sus ultimas conversaciones:\n"
        + ("\n".join(f"- {t[:150]}" for t in temas_recientes) or "- (ninguno)") + "\n\n"
        "Categorias con menos informacion: "
        + ", ".join(f"{c} ({ETIQUETAS_CATEGORIA[c]})"
                    for c in _categorias_con_menos_cobertura(gestor)[:3]) + "\n\n"
        "Preguntas que ya existen (no las repitas ni las reformules):\n"
        + "\n".join(f"- {p['texto']}" for p in existentes) + "\n\n"
        f"Propone como maximo {maximo} preguntas nuevas, breves y naturales, que ayuden a "
        "personalizar las respuestas y que surjan de los temas de conversacion. Para cada una "
        "da: la pregunta dirigida al usuario; una declaracion en TERCERA persona sobre el "
        "usuario que contenga el marcador {respuesta} y ningun signo de pregunta, NEUTRA: "
        "nombra el tema sin dar por hecha ninguna respuesta (por ejemplo 'Base de datos "
        "preferida por el usuario: {respuesta}', y no 'El usuario prefiere PostgreSQL: "
        "{respuesta}'); y el motivo, en pocas "
        "palabras, citando el tema de conversacion que la origina.")
    try:
        texto = llamada(prompt, "Disenas preguntas de perfil de usuario. Respondes solo con JSON.",
                        esquema_preguntas(maximo))
    except Exception:
        # Fallo del modelo: no hay preguntas nuevas en esta sesion.
        return []
    datos = extraer_json(texto) or {}
    propuestas = [p for p in datos.get("preguntas", []) if isinstance(p, dict)][:maximo]
    validas = [p for p in propuestas if validar_propuesta(p) is None]
    if not validas:
        return []

    try:
        existentes_vec = _vectores_preguntas(gestor, embeber)
        nuevos_vec = embeber([p["pregunta"].strip() for p in validas])
    except Exception:
        # Sin embebedor no se puede comprobar la similitud semantica; se
        # prefiere no anadir nada antes que anadir duplicados.
        return []

    matriz = np.stack(list(existentes_vec.values())) if existentes_vec else None
    aceptadas: List[int] = []
    aceptados_vec: List[np.ndarray] = []
    for propuesta, vector in zip(validas, nuevos_vec):
        similitudes = [] if matriz is None else list(matriz @ vector)
        similitudes += [float(v @ vector) for v in aceptados_vec]
        if similitudes and max(similitudes) > SIMILITUD_MAXIMA:
            continue
        nuevo_id = gestor.agregar_pregunta(
            propuesta["categoria"], propuesta["pregunta"].strip().lstrip("¿"),
            propuesta["declaracion"].strip(), origen="modelo",
            motivo=propuesta["motivo"].strip(), embedding=vector)
        if nuevo_id is not None:
            aceptadas.append(nuevo_id)
            aceptados_vec.append(vector)
    return aceptadas


# ============================================================
# HECHOS (aprendizaje pasivo)
# ============================================================

def esquema_hechos() -> Dict:
    return {
        "type": "object",
        "properties": {"hechos": {
            "type": "array", "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "clave": {"type": "string", "pattern": "^[a-z0-9_]{2,40}$"},
                    "categoria": {"type": "string", "enum": list(CATEGORIAS_DINAMICAS)},
                    "valor": {"type": "string"},
                    "evidencia": {"type": "string"},
                },
                "required": ["clave", "categoria", "valor", "evidencia"],
                "additionalProperties": False,
            }}},
        "required": ["hechos"], "additionalProperties": False,
    }


def _normal(texto: str) -> str:
    return re.sub(r"\s+", " ", sin_tildes(texto)).strip(" .,;:\"'")


def evidencia_literal(evidencia: str, mensajes_usuario: Sequence[str]) -> bool:
    """La evidencia aparece tal cual en algun mensaje del usuario (min. 8 caracteres)."""
    buscada = _normal(evidencia)
    return len(buscada) >= 8 and any(buscada in _normal(m) for m in mensajes_usuario)


def categoria_sensible(*textos: str) -> Optional[str]:
    """Nombre de la categoria sensible que aparece en los textos, o None."""
    unido = " ".join(sin_tildes(t) for t in textos)
    for nombre, patron in PATRONES_SENSIBLES.items():
        if re.search(patron, unido):
            return nombre
    return None


@dataclass
class ResultadoExtraccion:
    guardados: List[Dict] = field(default_factory=list)
    descartados: List[Dict] = field(default_factory=list)
    omitida: str = ""


def extraer_hechos(gestor: GestorPerfil, llamada: LlamadaJSON, mensajes_usuario: Sequence[str],
                   comportamiento: Comportamiento,
                   embeber: Optional[Embebedor] = None) -> ResultadoExtraccion:
    """
    Extrae y guarda los hechos declarados en 'mensajes_usuario'.

    Cada descarte queda en ResultadoExtraccion.descartados con su motivo.
    """
    resultado = ResultadoExtraccion()
    if not comportamiento.extraccion_activa:
        resultado.omitida = "el usuario pidio que solo se guarde lo que declare"
        return resultado
    mensajes = [m for m in mensajes_usuario if m and m.strip()]
    if not mensajes:
        resultado.omitida = "no hay mensajes"
        return resultado

    prompt = (
        "Mensajes escritos por el usuario en esta sesion:\n"
        + "\n".join(f"- {m[:500]}" for m in mensajes) + "\n\n"
        "Extrae SOLO hechos que el usuario declara explicitamente sobre si mismo (sus "
        "herramientas, proyectos, estudios, trabajo, intereses, preferencias). No hagas "
        "inferencias ni supongas nada que no diga. No extraigas datos de salud, finanzas, "
        "credenciales ni datos de otras personas. Para cada hecho da: una clave breve en "
        "minusculas con guiones bajos (por ejemplo 'editor_habitual'), la categoria, el valor "
        "y la evidencia: la frase EXACTA del usuario, copiada literalmente. Si no hay hechos, "
        "devuelve una lista vacia.")
    try:
        texto = llamada(prompt, "Extraes datos declarados por el usuario. Respondes solo con JSON.",
                        esquema_hechos())
    except Exception:
        # Fallo del modelo: no se extrae nada en esta pasada.
        resultado.omitida = "el modelo no respondio"
        return resultado

    datos = extraer_json(texto) or {}
    candidatos = [h for h in datos.get("hechos", []) if isinstance(h, dict)]
    temas = comportamiento.temas_prohibidos
    temas_vec = None
    if temas and embeber is not None:
        try:
            temas_vec = embeber(list(temas))
        except Exception:
            # Sin vectores se contrasta solo por coincidencia de texto.
            temas_vec = None

    estado = "confirmado" if comportamiento.confirmar_automaticamente else "pendiente"
    for hecho in candidatos:
        clave = str(hecho.get("clave", "")).strip()
        categoria = hecho.get("categoria")
        valor = str(hecho.get("valor", "")).strip()
        evidencia = str(hecho.get("evidencia", "")).strip()
        motivo = None
        if not re.fullmatch(r"[a-z0-9_]{2,40}", clave) or categoria not in CATEGORIAS_DINAMICAS \
                or not valor or len(valor) > 120:
            motivo = "formato invalido"
        elif not evidencia_literal(evidencia, mensajes):
            motivo = "la evidencia no aparece en los mensajes del usuario"
        elif categoria_sensible(clave, valor, evidencia):
            motivo = f"dato sensible ({categoria_sensible(clave, valor, evidencia)})"
        elif temas and _toca_tema_prohibido(f"{clave} {valor} {evidencia}", temas, temas_vec,
                                            embeber):
            motivo = "tema que el usuario pidio no guardar"
        if motivo:
            resultado.descartados.append({**hecho, "motivo": motivo})
            continue
        efecto = gestor.guardar_hecho(clave, categoria, valor, evidencia, "conversacion", estado)
        if efecto != "igual":
            resultado.guardados.append({"clave": clave, "valor": valor, "estado": estado,
                                        "efecto": efecto})
    return resultado


def _toca_tema_prohibido(texto: str, temas: Sequence[str], temas_vec: Optional[np.ndarray],
                         embeber: Optional[Embebedor]) -> bool:
    normal = sin_tildes(texto)
    if any(sin_tildes(t) in normal for t in temas if t.strip()):
        return True
    if temas_vec is None or embeber is None:
        return False
    try:
        vector = embeber([texto])[0]
    except Exception:
        # Sin vector se queda la comprobacion por texto ya hecha.
        return False
    return float(np.max(temas_vec @ vector)) > SIMILITUD_TEMA_PROHIBIDO
