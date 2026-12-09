"""
cli.py
Interprete de comandos con prefijo "/" y bucle interactivo.

D4. En la version 1 los comandos se reconocian con startswith("guardar"),
startswith("umbral"), etc., de modo que preguntas legitimas como "guardar
datos en SQLite con Django" o "umbral de pobreza en Chile" se ejecutaban como
comandos. Ahora:
  - todo comando empieza por "/";
  - todo lo que no empieza por "/" es una pregunta;
  - un comando desconocido o con argumentos invalidos produce un mensaje de
    error, nunca un comportamiento por defecto silencioso;
  - "salir" sin barra se admite como unica excepcion, por comodidad.

El analisis (interpretar) es una funcion pura, separada de la ejecucion, para
poder probarla sin Ollama.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from rag.texto import linea, titulo


@dataclass(frozen=True)
class EspecComando:
    """Especificacion de un comando: como se escribe y que argumentos admite."""

    nombre: str
    ayuda: str
    # "ninguno": no admite argumentos.
    # "opcional": admite texto libre o nada.
    # "requerido": exige texto libre.
    # "opciones": solo admite una de las 'opciones' (o nada si opcional_vacio).
    argumentos: str = "ninguno"
    opciones: Tuple[str, ...] = ()
    uso: str = ""
    grupo: str = "OTROS"


ESPECIFICACIONES: Tuple[EspecComando, ...] = (
    # ----- Modos -----
    EspecComando("directo", "responde con lo que sabe el modelo", grupo="MODOS"),
    EspecComando("internet", "busca en Internet y luego responde", grupo="MODOS"),
    EspecComando("documentos", "busca en sus archivos y luego responde", grupo="MODOS"),
    EspecComando("en", "busca solo en un archivo o carpeta",
                 argumentos="requerido", uso="/en <archivo o carpeta> <pregunta>",
                 grupo="MODOS"),

    # ----- Archivos -----
    EspecComando("indexar", "lee los archivos nuevos o modificados; "
                            "'/indexar todo' reconstruye el indice",
                 argumentos="opciones", opciones=("todo",), uso="/indexar [todo]",
                 grupo="SUS ARCHIVOS"),
    EspecComando("resumir", "resume un documento completo",
                 argumentos="requerido", uso="/resumir <archivo>", grupo="SUS ARCHIVOS"),
    EspecComando("fuentes", "muestra los pasajes usados en la ultima respuesta",
                 grupo="SUS ARCHIVOS"),

    # ----- Personalizacion -----
    EspecComando("conoceme", "el asistente le hace algunas preguntas",
                 grupo="PERSONALIZACION"),
    EspecComando("perfil", "muestra lo que el asistente sabe de usted",
                 grupo="PERSONALIZACION"),
    EspecComando("memoria", "revisa los datos aprendidos de la conversacion",
                 grupo="PERSONALIZACION"),
    EspecComando("olvidar", "borra un dato aprendido y su historial",
                 argumentos="requerido", uso="/olvidar <clave>", grupo="PERSONALIZACION"),
    EspecComando("prompt", "crea un prompt listo para otra IA; sin texto abre "
                           "una ventana con contexto opcional",
                 argumentos="opcional", uso="/prompt [simple|completo] [peticion]",
                 grupo="PERSONALIZACION"),

    # ----- Sesiones y guardado -----
    EspecComando("guardar", "guarda la ultima respuesta (txt, md, json) "
                            "o toda la conversacion (todo)",
                 argumentos="opciones", opciones=("txt", "md", "json", "todo"),
                 uso="/guardar [txt|md|json|todo]", grupo="GUARDAR Y SESIONES"),
    EspecComando("archivos", "muestra lo que ya se guardo", grupo="GUARDAR Y SESIONES"),
    EspecComando("historial", "lista las sesiones recientes", grupo="GUARDAR Y SESIONES"),
    EspecComando("retomar", "continua una sesion anterior",
                 argumentos="requerido", uso="/retomar <id>", grupo="GUARDAR Y SESIONES"),
    EspecComando("nuevo", "empieza una conversacion desde cero",
                 grupo="GUARDAR Y SESIONES"),

    # ----- Ajustes -----
    EspecComando("depurar", "muestra fragmentos, puntuaciones y decisiones internas",
                 grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("umbral", "coseno minimo de la puerta de relevancia (0 a 1)",
                 argumentos="opcional", uso="/umbral [valor]", grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("bm25min", "puntuacion BM25 minima de la puerta de relevancia",
                 argumentos="opcional", uso="/bm25min [valor]", grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("proporcion", "corte relativo al mejor resultado, solo en modo denso (0 a 1)",
                 argumentos="opcional", uso="/proporcion [valor]",
                 grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("vecinos", "fragmentos contiguos que se anaden a cada acierto (0 a 3)",
                 argumentos="opcional", uso="/vecinos [valor]", grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("hibrido", "activa o desactiva la busqueda por palabras exactas",
                 grupo="AJUSTES DE BUSQUEDA"),
    EspecComando("razonar", "el modelo piensa antes de responder (mas lento)",
                 grupo="AJUSTES DE BUSQUEDA"),

    # ----- Voz -----
    EspecComando("voz", "activa o desactiva la lectura en voz alta de las respuestas",
                 grupo="VOZ"),
    EspecComando("callar", "detiene la lectura de la respuesta actual "
                           "(tambien la corta cualquier entrada nueva)", grupo="VOZ"),

    # ----- Otros -----
    EspecComando("traducir", "traduce una palabra o frase",
                 argumentos="requerido", uso="/traducir <texto> al <idioma>"),
    EspecComando("ayuda", "muestra esta lista"),
    EspecComando("salir", "cierra el programa (tambien vale 'salir' sin barra)"),
)

ESPEC_POR_NOMBRE: Dict[str, EspecComando] = {e.nombre: e for e in ESPECIFICACIONES}


@dataclass(frozen=True)
class Comando:
    """Resultado de interpretar una entrada que empieza por '/'."""

    nombre: str
    argumentos: str = ""
    error: str = ""


def interpretar(entrada: str) -> Optional[Comando]:
    """
    Analiza una linea escrita por el usuario.

    Devuelve None si la entrada es una pregunta. Devuelve un Comando si
    empieza por '/' (o es exactamente 'salir'); si el comando no existe o sus
    argumentos no son validos, el Comando lleva 'error' relleno y el llamante
    debe mostrarlo sin ejecutar nada.

    El nombre del comando no distingue mayusculas; los argumentos se
    devuelven tal cual, porque /prompt y /traducir necesitan el texto literal.
    """
    texto = (entrada or "").strip()
    if not texto:
        return None
    if texto.lower() == "salir":
        return Comando("salir")
    if not texto.startswith("/"):
        return None

    cuerpo = texto[1:].strip()
    if not cuerpo:
        return Comando("", error="Escriba el nombre del comando despues de '/'. "
                                 "Use /ayuda para ver la lista.")
    partes = cuerpo.split(maxsplit=1)
    nombre = partes[0].lower()
    argumentos = partes[1].strip() if len(partes) > 1 else ""

    espec = ESPEC_POR_NOMBRE.get(nombre)
    if espec is None:
        return Comando(nombre, argumentos,
                       error=f"Comando desconocido: /{nombre}. Use /ayuda para ver la lista.")

    if espec.argumentos == "ninguno" and argumentos:
        return Comando(nombre, argumentos,
                       error=f"/{nombre} no admite argumentos.")
    if espec.argumentos == "requerido" and not argumentos:
        return Comando(nombre, argumentos, error=f"Falta el argumento. {espec.uso}")
    if espec.argumentos == "opciones" and argumentos:
        opcion = argumentos.lower()
        if opcion not in espec.opciones:
            return Comando(nombre, argumentos,
                           error=f"Opcion desconocida para /{nombre}: '{argumentos}'. "
                                 f"{espec.uso}")
        argumentos = opcion
    return Comando(nombre, argumentos)


def analizar_numero(texto: str, minimo: float, maximo: float,
                    entero: bool = False) -> Tuple[Optional[float], str]:
    """
    Convierte el argumento de /umbral, /vecinos, etc. Devuelve (valor, error).

    Acepta coma decimal. Si 'entero' es True, rechaza valores con decimales en
    lugar de truncarlos: "/vecinos 1.7" no debe convertirse en 1 sin avisar.
    """
    try:
        valor = float(texto.strip().replace(",", "."))
    except ValueError:
        return None, f"Escriba un numero entre {minimo:g} y {maximo:g}."
    if entero and not valor.is_integer():
        return None, f"Escriba un numero entero entre {minimo:g} y {maximo:g}."
    if not minimo <= valor <= maximo:
        return None, f"El valor debe estar entre {minimo:g} y {maximo:g}."
    return valor, ""


def texto_ayuda(pensamiento_disponible: bool = True) -> str:
    """Lista de comandos agrupada, generada desde ESPECIFICACIONES."""
    lineas: List[str] = [titulo("OPCIONES").lstrip("\n"),
                         "  Todo lo que no empiece por '/' es una pregunta."]
    grupo_actual = None
    for espec in ESPECIFICACIONES:
        if espec.nombre == "razonar" and not pensamiento_disponible:
            continue
        if espec.grupo != grupo_actual:
            grupo_actual = espec.grupo
            lineas.append("")
            lineas.append(f"  {grupo_actual}")
        forma = espec.uso or f"/{espec.nombre}"
        lineas.append(f"    {forma:<34} {espec.ayuda}")
    lineas.append(linea("="))
    return "\n".join(lineas)


# ============================================================
# BUCLE INTERACTIVO
# ============================================================

Manejador = Callable[[str], Optional[bool]]


def bucle(manejadores: Dict[str, Manejador], preguntar: Callable[[str], None],
          indicador: Callable[[], str],
          leer: Callable[[str], str] = input,
          escribir: Callable[[str], None] = print,
          al_entrada: Optional[Callable[[str], None]] = None) -> None:
    """
    Bucle de lectura de la terminal.

    'manejadores' asocia el nombre de cada comando con una funcion que recibe
    los argumentos; si devuelve True, el bucle termina. 'preguntar' recibe las
    lineas que no son comandos. Se inyectan para que el bucle no conozca al
    asistente y pueda probarse con funciones simples.

    'al_entrada' se llama con cada entrada no vacia antes de atenderla, sea
    pregunta o comando: el asistente la usa para cortar la voz de la
    respuesta anterior. Una linea vacia no la invoca.
    """
    while True:
        try:
            entrada = leer(indicador())
        except (KeyboardInterrupt, EOFError):
            # Fin de la entrada: se cierra igual que con /salir, para que se
            # ejecute lo que haga falta al terminar (extraccion de hechos).
            escribir("")
            manejador_salida = manejadores.get("salir")
            if manejador_salida:
                manejador_salida("")
            else:
                escribir("Hasta luego.\n")
            return

        if al_entrada is not None and entrada.strip():
            al_entrada(entrada)

        comando = interpretar(entrada)
        if comando is None:
            if entrada.strip():
                try:
                    preguntar(entrada.strip())
                except KeyboardInterrupt:
                    escribir("\n(respuesta interrumpida)\n")
            continue

        if comando.error:
            escribir(comando.error + "\n")
            continue

        manejador = manejadores.get(comando.nombre)
        if manejador is None:
            # No deberia ocurrir: cada especificacion tiene su manejador. Se
            # informa en lugar de ignorarlo en silencio.
            escribir(f"El comando /{comando.nombre} no esta disponible.\n")
            continue
        try:
            if manejador(comando.argumentos):
                return
        except KeyboardInterrupt:
            escribir("\n(interrumpido)\n")
