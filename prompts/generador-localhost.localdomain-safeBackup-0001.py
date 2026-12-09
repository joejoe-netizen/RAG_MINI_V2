"""
generador.py
Generador de prompts estructurados para otras IA.

Toma una peticion en lenguaje natural y la convierte en un prompt claro y
accionable, en JSON y en texto plano. Se conservan las decisiones de la
version 1:

1. EL TAMANO DEL PROMPT ES PROPORCIONAL A LA PETICION. Hay dos esquemas
   (simple y completo) y la eleccion es DETERMINISTA: si la tomara el modelo
   volveria a inflar la tarea, porque inflar es justamente su sesgo.
2. LA PETICION ORIGINAL NO LA REDACTA EL MODELO. Se copia por codigo: cuando
   se le pedia, la reescribia y la devolvia con comillas escapadas.
3. SALIDA TAMBIEN EN TEXTO PLANO. Un modelo pequeno sigue mejor un prompt con
   secciones que un objeto JSON.

Cambios de la version 2:

D10. CLASIFICADOR SIN DOBLES CONTEOS.
   VERBOS_CONSTRUCCION mezclaba verbos y sustantivos ("pipeline", "funcion",
   "clase", "api", "modulo"), y algunos contaban tambien en
   TERMINOS_TECNICOS. "explicame como funciona un pipeline de RAG con Python
   y como se integra con Ollama" sumaba +4 por construccion ("pipeline" e
   "integra"), -2 por conceptual y +0,4 por tecnico: 2,4, modo completo,
   siendo una pregunta conceptual. Ahora:
     - los verbos de construccion son solo verbos, y solo cuentan en
       imperativo o infinitivo: "se integra", "que genera" o "un programa"
       son descripcion, no encargo;
     - los sustantivos de artefacto pesan como vocabulario tecnico;
     - cada termino cuenta una sola vez;
     - una marca conceptual en las cuatro primeras palabras decide el modo
       simple, salvo que haya ademas un verbo de construccion en imperativo o
       infinitivo ("explica el algoritmo y despues implementalo").

D11. UNA SOLA CABECERA DE PERFIL. generar() envolvia el perfil con una
   cabecera y construir_contexto_usuario(destino="prompt") anadia otra casi
   identica. El bloque de perfil ya llega con la suya (perfil/inyeccion.py).

M8. JSON SCHEMA. El esquema elegido se convierte en un JSON Schema completo y
   se envia en el campo 'format' de Ollama. _ajustar_al_esquema queda como
   salvaguarda.

C1. CONTEXTO DE REFERENCIA SEPARADO DE LA PETICION.
   La ventana de /prompt admite un contexto opcional (un documento, notas,
   codigo). Entra en generar() como argumento propio y nunca se mezcla con la
   peticion:
     - la clasificacion simple/completo y la seleccion del perfil usan solo la
       peticion;
     - el modelo NO recibe el texto del contexto, solo el aviso de que se
       adjuntara al prompt final. Con el texto delante, qwen3.5:4b lo copiaba
       en la tarea y los requisitos (tablas, cifras, nombres) por mucho que se
       le prohibiera, y al endurecer la prohibicion la convertia en
       restricciones que impedian a la otra IA usar el contexto. Lo que no
       lee no lo puede resumir, reescribir ni reinterpretar;
     - el texto se copia por codigo en la salida final (componer_salida), en
       el bloque [CONTEXTO DE REFERENCIA], y en el JSON bajo
       'contexto_referencia'. No se usa la clave 'contexto', que ya es un
       campo del esquema completo;
     - con contexto, ese campo 'contexto' no se pide al modelo y se rellena
       por codigo con una remision al bloque adjunto, para que no invente un
       contexto que contradiga al real.
   Sin contexto, el meta-prompt y el texto plano son identicos a los de antes.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional, Tuple

from rag.texto import extraer_json, normalizar

# llm_caller(prompt, sistema, esquema_json) -> texto. ClienteOllama.chat_json
# cumple esta firma.
LlamadaLLM = Callable[[str, str, Optional[Dict]], str]


# ============================================================
# ESQUEMAS
# ============================================================

ESQUEMA_SIMPLE: Dict[str, object] = {
    "rol": "Rol que debe adoptar la IA (ej: 'Divulgador tecnico')",
    "tarea": "Lo que se pide, en una o dos frases, sin ampliar el alcance",
    "audiencia": "A quien va dirigida la respuesta y con que nivel previo",
    "idioma": "Idioma de la respuesta",
    "extension_aproximada": "Extension esperada (ej: '3 a 4 parrafos')",
    "formato_salida": "Como debe entregarse (ej: 'texto corrido con subtitulos')",
    "restricciones": ["Lista breve de cosas a evitar"],
}

ESQUEMA_COMPLETO: Dict[str, object] = {
    "rol": "Rol que debe adoptar la IA (ej: 'Desarrollador Python senior')",
    "tarea": "Descripcion clara, especifica y sin ambiguedades de lo que se pide",
    "contexto": "Contexto relevante: entorno, proposito, supuestos",
    "audiencia": "A quien va dirigido el resultado y con que nivel previo",
    "idioma": "Idioma del resultado",
    "extension_aproximada": "Extension o tamano esperado del resultado",
    "requisitos": ["Lista de requisitos funcionales concretos"],
    "restricciones": ["Lista de restricciones o cosas a evitar"],
    "formato_salida": "Como debe entregarse el resultado (ej: 'un solo archivo .py')",
    "criterios_aceptacion": ["Condiciones comprobables una por una sobre el resultado"],
}

SECCIONES_TEXTO: List[tuple] = [
    ("rol", "ROL"),
    ("tarea", "TAREA"),
    ("contexto", "CONTEXTO"),
    ("audiencia", "AUDIENCIA"),
    ("idioma", "IDIOMA"),
    ("extension_aproximada", "EXTENSION APROXIMADA"),
    ("requisitos", "REQUISITOS"),
    ("restricciones", "RESTRICCIONES"),
    ("formato_salida", "FORMATO DE SALIDA"),
    ("criterios_aceptacion", "CRITERIOS DE ACEPTACION"),
    ("peticion_original", "PETICION ORIGINAL DEL USUARIO"),
    ("_nota", "NOTA"),
]

# Clave del JSON con el contexto aportado por el usuario, copiado por codigo
# (C1). No se vuelca en el texto plano: alli va en su propio bloque.
CLAVE_CONTEXTO_REFERENCIA = "contexto_referencia"
CLAVES_SIN_SECCION = {CLAVE_CONTEXTO_REFERENCIA}

CABECERA_CONTEXTO = "[CONTEXTO DE REFERENCIA]"
CABECERA_PROMPT = "[PROMPT]"

# Valor fijo del campo 'contexto' del esquema completo cuando hay contexto de
# referencia (C1): remite al bloque en lugar de reescribirlo.
TEXTO_CAMPO_CONTEXTO = (f"Se adjunta un contexto de referencia en el bloque {CABECERA_CONTEXTO}. "
                        "Uselo solo como informacion de consulta.")


def json_schema(esquema: Dict[str, object]) -> Dict:
    """
    JSON Schema equivalente a un esquema de ejemplo: cadena para los campos
    de texto y lista de cadenas para los de lista. Todos obligatorios y sin
    propiedades adicionales, que es por donde el modelo colaba campos propios
    ('pasos_sugeridos') y con ellos ampliaba el alcance.
    """
    propiedades = {
        clave: ({"type": "array", "items": {"type": "string"}} if isinstance(valor, list)
                else {"type": "string"})
        for clave, valor in esquema.items()
    }
    return {"type": "object", "properties": propiedades, "required": list(esquema),
            "additionalProperties": False}


# ============================================================
# CLASIFICACION (D10)
# ============================================================

# Solo verbos, en imperativo (con o sin pronombre enclitico) e infinitivo.
VERBOS_CONSTRUCCION = {
    "crea", "crear", "creame", "implementa", "implementar", "implementame",
    "disena", "disenar", "disename", "desarrolla", "desarrollar", "desarrollame",
    "programa", "programar", "programame", "refactoriza", "refactorizar",
    "construye", "construir", "construyeme", "escribe", "escribir", "escribeme",
    "genera", "generar", "generame", "automatiza", "automatizar",
    "optimiza", "optimizar", "corrige", "corregir", "depura", "depurar",
    "migra", "migrar", "integra", "integrar", "redacta", "redactar", "redactame",
    "haz", "hazme", "hacer", "arma", "armar", "armame", "monta", "montar",
    "implementalo", "implementala", "crealo", "creala", "escribelo", "escribela",
}

# Palabras que, justo delante de una forma verbal ambigua, delatan que no es
# un imperativo: "se integra" (impersonal), "que genera" (relativo), "un
# programa" (sustantivo), "lo crea" (tercera persona).
NO_IMPERATIVO_DELANTE = {
    "se", "que", "lo", "la", "los", "las", "le", "les", "el", "un", "una", "unos", "unas",
    "este", "esta", "ese", "esa", "mi", "tu", "su", "sus", "mis", "del", "al", "nos", "me",
}

# Sustantivos que nombran un artefacto de software. Pesan como vocabulario
# tecnico, no como encargo: nombrar un pipeline no es pedir que se construya.
SUSTANTIVOS_ARTEFACTO = {
    "script", "funcion", "clase", "modulo", "aplicacion", "app", "api", "endpoint",
    "pipeline", "prototipo", "plantilla", "programa", "bot", "servicio", "libreria",
}

MARCAS_CONCEPTUALES = {
    "que es", "que son", "que significa", "explica", "explicame", "explicar",
    "describe", "describeme", "descripcion", "resume", "resumen", "resumeme",
    "en que consiste", "para que sirve", "cual es la diferencia", "diferencia entre",
    "definicion", "define", "dime que", "cuentame", "hablame de", "introduccion a",
    "como funciona", "por que",
}

# Vocabulario tecnico sin los sustantivos de artefacto, que ya cuentan en su
# propio conjunto: cada termino suma una sola vez.
TERMINOS_TECNICOS = {
    "python", "javascript", "java", "sql", "bash", "docker", "git", "codigo",
    "algoritmo", "metodo", "variable", "base de datos", "servidor", "json", "csv",
    "regex", "framework", "dependencia", "entorno virtual", "test", "pruebas",
    "excepcion", "hilo", "asincrono", "compilar", "desplegar", "repositorio", "commit",
    "linux", "terminal", "archivo", "rag", "ollama", "django", "fastapi",
}

MODO_SIMPLE = "simple"
MODO_COMPLETO = "completo"


def _cuenta_marcas(texto_normalizado: str, marcas) -> int:
    """Cuantas marcas del vocabulario aparecen como palabra o frase."""
    return sum(1 for marca in marcas
               if re.search(r"(?<![a-z0-9])" + re.escape(marca) + r"(?![a-z0-9])",
                            texto_normalizado))


def verbos_de_construccion(texto_normalizado: str) -> List[str]:
    """
    Verbos de construccion usados como imperativo o infinitivo.

    Una forma como "integra", "genera" o "programa" coincide con la tercera
    persona del presente y con un sustantivo. Se descarta si la precede una
    palabra que delata esos usos (NO_IMPERATIVO_DELANTE).
    """
    palabras = texto_normalizado.split()
    hallados: List[str] = []
    for i, palabra in enumerate(palabras):
        palabra = palabra.strip(".,;:")
        if palabra not in VERBOS_CONSTRUCCION:
            continue
        anterior = palabras[i - 1].strip(".,;:") if i > 0 else ""
        if anterior in NO_IMPERATIVO_DELANTE:
            continue
        hallados.append(palabra)
    return hallados


def _conceptual_al_inicio(texto_normalizado: str, palabras: int = 4) -> bool:
    inicio = " ".join(texto_normalizado.split()[:palabras])
    return _cuenta_marcas(inicio, MARCAS_CONCEPTUALES) > 0


def es_peticion_tecnica(peticion: str) -> bool:
    """
    Indica si la peticion es tecnica, para decidir si el perfil aporta sus
    categorias 'tecnico' y 'contexto'. Basta una senal: incluirlas de mas en
    una peticion tecnica cuesta poco; omitirlas cuando lo era, mucho.
    """
    normal = normalizar(peticion)
    return bool(_cuenta_marcas(normal, TERMINOS_TECNICOS)
                or _cuenta_marcas(normal, SUSTANTIVOS_ARTEFACTO)
                or verbos_de_construccion(normal))


def marcas_conceptuales(texto_normalizado: str) -> List[Tuple[int, int]]:
    """
    Tramos (inicio, fin) de marcas conceptuales, fundiendo las contiguas.

    "explica que es" contiene dos marcas ("explica" y "que es") pero una sola
    intencion; contarlas por separado era otro doble conteo (D10).
    """
    tramos = sorted(
        (m.start(), m.end())
        for marca in MARCAS_CONCEPTUALES
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(marca) + r"(?![a-z0-9])",
                             texto_normalizado))
    fundidos: List[List[int]] = []
    for inicio, fin in tramos:
        if fundidos and inicio <= fundidos[-1][1] + 1:
            fundidos[-1][1] = max(fundidos[-1][1], fin)
        else:
            fundidos.append([inicio, fin])
    return [(a, b) for a, b in fundidos]


def puntuar_peticion(peticion: str) -> Tuple[float, Dict[str, object]]:
    """
    Puntuacion y desglose, para los tests y para depurar el clasificador.

    Una marca conceptual que aparece DESPUES de un verbo de construccion pesa
    la mitad: en "crea un script y explica cada parte" la explicacion
    acompana al encargo, no lo sustituye.
    """
    normal = normalizar(peticion)
    palabras = len(normal.split())
    verbos = verbos_de_construccion(normal)
    construccion = len(set(verbos))
    primer_verbo = min((m.start() for v in verbos
                        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(v) + r"(?![a-z0-9])",
                                             normal)), default=None)
    tramos = marcas_conceptuales(normal)
    conceptual = sum(0.5 if primer_verbo is not None and inicio > primer_verbo else 1.0
                     for inicio, _ in tramos)
    tecnicos = _cuenta_marcas(normal, TERMINOS_TECNICOS | SUSTANTIVOS_ARTEFACTO)

    puntos = 2.0 * construccion - 2.0 * conceptual + 0.4 * min(tecnicos, 3)
    # La longitud solo desempata: una pregunta puede ser larga y seguir
    # siendo una pregunta.
    if palabras >= 25:
        puntos += 1.0
    elif palabras <= 8:
        puntos -= 0.5
    return puntos, {"verbos": verbos, "conceptual": conceptual, "tecnicos": tecnicos,
                    "palabras": palabras}


def clasificar_peticion(peticion: str) -> str:
    """
    Decide entre el esquema simple y el completo, sin consultar al modelo.

    Una marca conceptual en las cuatro primeras palabras decide 'simple' por
    si sola, salvo que haya un verbo de construccion en imperativo o
    infinitivo. En los demas casos decide la puntuacion.
    """
    normal = normalizar(peticion)
    if not normal:
        return MODO_SIMPLE
    if _conceptual_al_inicio(normal) and not verbos_de_construccion(normal):
        return MODO_SIMPLE
    puntos, _ = puntuar_peticion(peticion)
    return MODO_COMPLETO if puntos >= 1.0 else MODO_SIMPLE


# ============================================================
# SELECTOR DE MODO EN /prompt
# ============================================================

# Palabras que, detras de 'simple' o 'completo', delatan que esa palabra forma
# parte de la frase y no es un selector: "/prompt completo el informe
# trimestral" no es modo completo sobre "el informe trimestral", y "/prompt
# simple y llanamente, explica X" no pierde la palabra 'simple'.
CONTINUACIONES_NO_MODO = {
    "y", "o", "e", "u", "pero", "que", "el", "la", "los", "las", "mi", "mis", "su", "sus",
    "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas", "lo",
}


def separar_modo(peticion: str) -> Tuple[str, Optional[str]]:
    """
    Reconoce 'simple ...' y 'completo ...' al principio de /prompt.

    Devuelve la peticion sin el selector y el modo, o la peticion intacta y
    None. El llamante conserva la entrada literal para 'peticion_original'.
    """
    limpia = peticion.strip()
    if limpia.lower() in (MODO_SIMPLE, MODO_COMPLETO):
        return "", limpia.lower()
    coincidencia = re.match(r"^(simple|completo)\s+(.+)$", limpia, flags=re.IGNORECASE)
    if not coincidencia:
        return peticion, None
    resto = coincidencia.group(2).strip()
    primera = resto.split()[0].lower().strip(",.;:")
    if primera in CONTINUACIONES_NO_MODO:
        return peticion, None
    return resto, coincidencia.group(1).lower()


# ============================================================
# ROLES
# ============================================================

# Un rol generico ("Experto tecnico", "Asistente") no orienta al modelo y
# ocupa la primera linea del prompt. Se descarta por composicion: si TODAS sus
# palabras son genericas, el rol no aporta dominio.
NUCLEOS_GENERICOS = {
    "experto", "experta", "asistente", "profesional", "especialista", "consultor",
    "consultora", "ayudante", "agente", "ia", "inteligencia", "artificial", "modelo",
    "lenguaje", "generalista", "colaborador", "sistema",
}
CALIFICADORES_VACIOS = {
    "tecnico", "tecnica", "tecnicos", "tecnicas", "general", "generales", "senior",
    "junior", "experimentado", "experimentada", "cualificado", "competente", "virtual",
    "digital", "util", "versatil", "polivalente", "avanzado", "avanzada", "alto", "nivel",
    "gran", "buen", "buena", "capaz", "eficiente", "multidisciplinar",
}
ENLACES_ROL = {"de", "del", "en", "el", "la", "los", "las", "un", "una", "y", "e", "con",
               "para", "por", "al", "a"}


def rol_es_generico(rol: str) -> bool:
    palabras = [p for p in normalizar(rol).split() if p not in ENLACES_ROL]
    if not palabras:
        return True
    return all(p in NUCLEOS_GENERICOS | CALIFICADORES_VACIOS for p in palabras)


# ============================================================
# TEXTO PLANO
# ============================================================

def a_texto_plano(data: Dict) -> str:
    """
    Convierte el prompt estructurado en texto con secciones, sin JSON. Las
    claves internas (con guion bajo) no se vuelcan salvo la nota.
    """
    if not data:
        return ""
    lineas: List[str] = ["PROMPT", "=" * 62, ""]
    conocidas = {clave for clave, _ in SECCIONES_TEXTO}

    def volcar(clave: str, titulo_seccion: str) -> None:
        valor = data.get(clave)
        if valor is None:
            return
        if isinstance(valor, (list, tuple)):
            items = [str(v).strip() for v in valor if str(v).strip()]
            if not items:
                return
            lineas.append(f"{titulo_seccion}:")
            lineas.extend(f"  - {item}" for item in items)
        else:
            texto = str(valor).strip()
            if not texto:
                return
            lineas.append(f"{titulo_seccion}:")
            lineas.extend(f"  {parrafo.strip()}" for parrafo in texto.split("\n"))
        lineas.append("")

    for clave, titulo_seccion in SECCIONES_TEXTO:
        volcar(clave, titulo_seccion)
    for clave in data:
        if clave not in conocidas and clave not in CLAVES_SIN_SECCION \
                and not clave.startswith("_"):
            volcar(clave, clave.replace("_", " ").upper())
    return "\n".join(lineas).rstrip() + "\n"


def componer_salida(texto_plano: str, contexto_referencia: str = "") -> str:
    """
    Salida final de /prompt (C1).

    Sin contexto devuelve el texto plano sin cambios. Con contexto antepone el
    bloque [CONTEXTO DE REFERENCIA] con el texto exactamente como lo escribio
    el usuario y rotula el prompt generado como [PROMPT].
    """
    if not contexto_referencia.strip():
        return texto_plano
    separador = "" if contexto_referencia.endswith("\n") else "\n"
    return (f"{CABECERA_CONTEXTO}\n{contexto_referencia}{separador}\n"
            f"{CABECERA_PROMPT}\n{texto_plano}")


# ============================================================
# GENERADOR
# ============================================================

class GeneradorPrompts:
    """Convierte una peticion en un prompt estructurado para otra IA."""

    REGLAS_ALCANCE = [
        "No amplies el alcance de la peticion. El prompt resultante debe pedir "
        "exactamente lo que pidio el usuario, ni mas ni menos.",
        "Si el usuario pide una descripcion o una explicacion, no la conviertas en un "
        "tutorial, ni en un curso, ni en una guia paso a paso.",
        "No anadas requisitos, entregables, secciones ni fases que el usuario no haya pedido.",
        "Incluye codigo, ejemplos de codigo o estructura de archivos solo si la peticion lo "
        "requiere de verdad.",
        "Prefiere un prompt corto y exacto antes que uno largo y exhaustivo.",
        "El campo 'rol' debe nombrar un dominio concreto, deducido de la materia de la "
        "peticion (por ejemplo 'Historiador del arte del Renacimiento' o 'Administrador de "
        "bases de datos PostgreSQL'). Esta PROHIBIDO usar roles genericos como 'Experto "
        "tecnico', 'Asistente', 'Profesional', 'Especialista' o 'Consultor' a secas.",
        "Si de la peticion no se puede deducir un dominio concreto, deja el campo 'rol' "
        "vacio. Un rol vacio es preferible a un rol generico.",
    ]

    # Lo unico que el modelo sabe del contexto de referencia (C1).
    AVISO_CONTEXTO = (
        "El usuario adjuntara al prompt final un contexto de referencia que tu no ves (un "
        "documento, notas o codigo). La otra IA lo recibira completo junto al prompt. Redacta "
        "el prompt solo a partir de la peticion; si hace falta, refierete a el como 'el "
        "contexto de referencia adjunto', sin suponer su contenido.")

    def __init__(self, llm_caller: LlamadaLLM) -> None:
        self.llm_caller = llm_caller

    clasificar = staticmethod(clasificar_peticion)
    es_tecnica = staticmethod(es_peticion_tecnica)

    def _system_prompt(self) -> str:
        reglas = "\n".join(f"- {r}" for r in self.REGLAS_ALCANCE)
        return ("Eres un ingeniero de prompts experto. Tu trabajo es transformar una peticion "
                "breve o ambigua en un prompt claro y accionable para otra IA. No ejecutes la "
                "tarea: solo produce el prompt.\n\n"
                f"Reglas de alcance:\n{reglas}\n\n"
                "Responde EXCLUSIVAMENTE con un objeto JSON valido, sin texto adicional.")

    @staticmethod
    def _instrucciones_esquema(modo: str) -> str:
        if modo == MODO_COMPLETO:
            return ("Rellena cada campo con contenido util y especifico. Si algun dato no fue "
                    "indicado por el usuario, infiere una opcion razonable y concreta en vez de "
                    "dejarlo vacio, pero sin agrandar el encargo.\n"
                    "Los criterios de aceptacion deben ser COMPROBABLES uno por uno sobre el "
                    "resultado. No escribas criterios como 'libre de ambiguedades', 'de alta "
                    "calidad' o 'bien estructurado', que no se pueden verificar.")
        return ("La peticion es simple: una consulta conceptual o un encargo breve. Manten el "
                "prompt corto. Rellena solo los campos del esquema, con una o dos frases cada "
                "uno. No anadas requisitos ni criterios de aceptacion.")

    def generar(self, peticion: str, contexto_perfil: str = "", modo: Optional[str] = None,
                peticion_original: Optional[str] = None,
                contexto_referencia: str = "") -> Dict:
        """
        Produce el prompt estructurado.

        'contexto_perfil' llega ya con su cabecera (perfil/inyeccion.py,
        destino "prompt") y se anade tal cual: una sola cabecera (D11).
        'peticion_original' es la entrada literal del usuario, antes de quitar
        el selector de modo; si se omite, se usa 'peticion'.
        'contexto_referencia' es el contexto opcional de la ventana (C1). El
        modelo no lo recibe: solo se le avisa de que ira adjunto. No interviene
        en la clasificacion y se copia por codigo en el resultado.
        """
        hay_contexto = bool(contexto_referencia.strip())
        if not hay_contexto:
            contexto_referencia = ""
        modo = modo if modo in (MODO_SIMPLE, MODO_COMPLETO) else self.clasificar(peticion)
        esquema = ESQUEMA_COMPLETO if modo == MODO_COMPLETO else ESQUEMA_SIMPLE
        # Esquema que rellena el modelo. Con contexto de referencia no se le
        # pide el campo 'contexto': lo rellena el codigo (C1).
        esquema_modelo = esquema
        if hay_contexto and "contexto" in esquema:
            esquema_modelo = {k: v for k, v in esquema.items() if k != "contexto"}

        prompt = (
            (f"{self.AVISO_CONTEXTO}\n\n" if hay_contexto else "")
            + f"Peticion original del usuario:\n\"{peticion}\"\n\n"
            "Convierte esa peticion en un prompt estructurado siguiendo EXACTAMENTE este "
            "esquema de claves JSON (manten las claves en espanol y no anadas otras):\n"
            f"{json.dumps(esquema_modelo, ensure_ascii=False, indent=2)}\n\n"
            f"{self._instrucciones_esquema(modo)}"
            + (f"\n\n{contexto_perfil}" if contexto_perfil else "")
            + "\n\nDevuelve SOLO el JSON."
        )

        try:
            respuesta = self.llm_caller(prompt, self._system_prompt(),
                                        json_schema(esquema_modelo))
        except Exception:
            # Cualquier fallo del modelo desemboca en la estructura minima de
            # respaldo: el comando nunca debe quedarse sin resultado.
            respuesta = ""
        data = extraer_json(respuesta)
        if data is None:
            data = {clave: ([] if isinstance(valor, list) else "")
                    for clave, valor in esquema.items()}
            data["tarea"] = peticion
            data["_nota"] = "No se pudo estructurar automaticamente; revise y complete."

        data = self._ajustar_al_esquema(data, esquema)
        if esquema_modelo is not esquema:
            data["contexto"] = TEXTO_CAMPO_CONTEXTO
        # Un rol generico se descarta por codigo: un modelo pequeno reincide
        # en "Experto tecnico" por mucho que se le prohiba.
        if rol_es_generico(str(data.get("rol", ""))):
            data.pop("rol", None)
        # La peticion original se copia por codigo y SIEMPRE se sobrescribe,
        # por las dos ramas (normal y de respaldo).
        data["peticion_original"] = peticion if peticion_original is None else peticion_original
        # Tambien por codigo y siempre presente, vacia si no hubo contexto (C1).
        data[CLAVE_CONTEXTO_REFERENCIA] = contexto_referencia
        data["_modo"] = modo
        return data

    @staticmethod
    def _ajustar_al_esquema(data: Dict, esquema: Dict) -> Dict:
        """
        Deja solo las claves del esquema, en su orden y con el tipo correcto.
        Con JSON Schema no deberia hacer falta; se conserva como salvaguarda
        por si la version de Ollama no respeta el esquema.
        """
        ajustado: Dict = {}
        for clave, referencia in esquema.items():
            valor = data.get(clave)
            if isinstance(referencia, list):
                if isinstance(valor, (list, tuple)):
                    ajustado[clave] = [str(v).strip() for v in valor if str(v).strip()]
                elif isinstance(valor, str) and valor.strip():
                    ajustado[clave] = [valor.strip()]
                else:
                    ajustado[clave] = []
            elif isinstance(valor, (list, tuple)):
                ajustado[clave] = "; ".join(str(v).strip() for v in valor)
            else:
                ajustado[clave] = "" if valor is None else str(valor).strip()
        for clave, valor in data.items():
            if clave.startswith("_"):
                ajustado[clave] = valor
        return ajustado
