"""
ollama_cliente.py
Cliente de Ollama: chat, stream, JSON con esquema, embeddings, precarga,
capacidades y conteo de tokens.

Reune todas las llamadas HTTP a Ollama que en la version 1 estaban repartidas
por RAGSystem. Tres cambios de fondo:

1. LOS ERRORES SE LANZAN, NO SE DEVUELVEN COMO TEXTO.
   La version 1 devolvia "Ocurrio un problema al consultar el modelo: ..."
   como si fuera la respuesta. Cada llamante tenia que reconocer esas frases
   por su prefijo (la reescritura de consulta lo hacia) y los que no lo
   hacian podian tratar un mensaje de error como una consulta reescrita o
   como un JSON fallido. Ahora se lanza ErrorOllama con el mensaje ya
   redactado para el usuario.

2. LAS OPCIONES QUE FUERZAN UNA RECARGA SON INMUTABLES.
   num_ctx y num_batch se fijan en el constructor y se aplican a TODAS las
   llamadas al generador, incluidas la precarga, la reescritura y las
   llamadas JSON. Un solo valor distinto obliga a Ollama a descargar y volver
   a cargar el modelo, lo que cuesta segundos y puede cambiar el reparto de
   capas entre GPU y CPU. opciones_extra no puede sobrescribirlas.

3. CONTEO DE TOKENS REAL.
   La version 1 suponia 4 caracteres por token. Cada respuesta de /api/chat
   trae prompt_eval_count, que es el numero exacto de tokens del prompt; se
   usa para calibrar la relacion caracteres/token (CalibradorTokens). Se
   comprobo con Ollama 0.32.7 que prompt_eval_count informa el prompt
   completo aunque reutilice la cache KV del prefijo.

El transporte HTTP se inyecta (por defecto, el modulo requests) para que los
tests puedan simular Ollama sin red.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from rag.config import Config
from rag.texto import FiltroPensamiento, limpiar_pensamiento

try:
    import requests
    from requests import exceptions as excepciones_http
except ImportError:  # pragma: no cover - requests es dependencia obligatoria
    requests = None
    excepciones_http = None


class ErrorOllama(RuntimeError):
    """Fallo al hablar con Ollama. El mensaje ya esta redactado para el usuario."""


class ErrorEmbeddings(ErrorOllama):
    """
    Fallo al generar vectores.

    Se propaga en lugar de devolver una matriz de ceros. Una matriz de ceros
    tiene la forma correcta y supera cualquier comprobacion de tamano, de modo
    que se colaba hasta el disco y dejaba un indice permanentemente inutil sin
    un solo mensaje de error.
    """


# ============================================================
# COMPROBACION DE MODELOS (D5)
# ============================================================

def modelo_instalado(pedido: str, instalados: Sequence[str]) -> bool:
    """
    Indica si el modelo pedido esta instalado, por etiqueta exacta.

    La version 1 comparaba solo el nombre base: con qwen3.5:4b instalado y
    qwen3.5:4b-q8_0 pedido decia que estaba instalado y despues fallaba con
    un 404 en la primera consulta. Ahora se acepta unicamente:
      - el nombre exacto, o
      - nombre + ":latest" cuando el pedido no lleva etiqueta, porque es la
        forma en que Ollama registra "ollama pull bge-m3".
    """
    pedido = pedido.strip()
    if not pedido:
        return False
    conjunto = {m.strip() for m in instalados}
    if pedido in conjunto:
        return True
    if ":" not in pedido and f"{pedido}:latest" in conjunto:
        return True
    return False


# ============================================================
# CONTEO DE TOKENS (D3)
# ============================================================

class CalibradorTokens:
    """
    Estima tokens a partir de caracteres y se autocalibra con Ollama.

    Tras cada llamada al generador se conoce el numero de caracteres enviado
    y prompt_eval_count. La relacion se suaviza con una media movil
    exponencial para que una llamada atipica (un mensaje casi todo codigo,
    que tokeniza peor) no descalibre el presupuesto de la siguiente.

    Se descarta cualquier medida fuera de [MINIMO, MAXIMO] caracteres por
    token. No deberia ocurrir con prosa en espanol o ingles, pero una version
    de Ollama que descontara la cache del prefijo produciria relaciones
    absurdas y se prefiere ignorarlas a presupuestar con ellas.

    Cada mensaje de chat anade tokens de plantilla (rol, delimitadores) que
    no corresponden a ningun caracter del contenido; se modelan como una
    constante por mensaje.
    """

    INICIAL = 4.0
    MINIMO = 2.0
    MAXIMO = 6.0
    SUAVIZADO = 0.3
    TOKENS_POR_MENSAJE = 8

    def __init__(self, inicial: float = INICIAL) -> None:
        self.caracteres_por_token = inicial
        self.muestras = 0

    def registrar(self, caracteres: int, mensajes: int, tokens: int) -> None:
        """Incorpora una medida real. Ignora las que no son plausibles."""
        tokens_contenido = tokens - self.TOKENS_POR_MENSAJE * mensajes
        if caracteres < 200 or tokens_contenido <= 0:
            # Una medida sobre un mensaje minusculo esta dominada por la
            # plantilla y no dice nada util sobre la relacion real.
            return
        relacion = caracteres / tokens_contenido
        if not self.MINIMO <= relacion <= self.MAXIMO:
            return
        if self.muestras == 0:
            self.caracteres_por_token = relacion
        else:
            self.caracteres_por_token = (
                (1 - self.SUAVIZADO) * self.caracteres_por_token
                + self.SUAVIZADO * relacion
            )
        self.muestras += 1

    def tokens(self, texto_o_caracteres: Any) -> int:
        """Tokens estimados de un texto o de un numero de caracteres."""
        n = (texto_o_caracteres if isinstance(texto_o_caracteres, int)
             else len(texto_o_caracteres or ""))
        return int(n / self.caracteres_por_token) + 1

    def tokens_mensajes(self, mensajes: Sequence[Dict[str, str]]) -> int:
        """Tokens estimados de una lista de mensajes de chat, con plantilla."""
        caracteres = sum(len(m.get("content", "")) for m in mensajes)
        return self.tokens(caracteres) + self.TOKENS_POR_MENSAJE * len(mensajes)

    def caracteres(self, tokens: int) -> int:
        """Caracteres que caben en un numero de tokens."""
        return max(0, int(tokens * self.caracteres_por_token))


# ============================================================
# RESPUESTA
# ============================================================

@dataclass
class RespuestaChat:
    """Resultado de una llamada al generador."""

    texto: str
    prompt_tokens: Optional[int] = None
    respuesta_tokens: Optional[int] = None
    motivo_fin: str = ""
    pensamiento: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# CLIENTE
# ============================================================

class ClienteOllama:
    """Todas las llamadas a Ollama pasan por aqui."""

    def __init__(self, config: Config, transporte: Any = None) -> None:
        self.config = config
        self.url = config.ollama_url.rstrip("/")
        self.http = transporte if transporte is not None else requests
        self.tokens = CalibradorTokens()

        # Se determina en detectar_pensamiento() leyendo las capacidades
        # reales del modelo. Nunca se envia el parametro 'think' a ciegas:
        # un modelo que no lo admite responde con un error 400.
        self.pensamiento_disponible = False
        self.usar_pensamiento = config.think

        self.dimension: Optional[int] = None

        # ----- Opciones que obligan a recargar el modelo -----
        # Iguales en TODAS las llamadas al generador. Ver punto 2 del modulo.
        self._opciones_fijas = {
            "num_ctx": config.num_ctx,
            "num_batch": config.num_batch,
        }

        # ----- Muestreo calibrado para qwen3.5 (identico a la version 1) -----
        # Qwen3.5 responde mal a top_k alto: los valores recomendados por sus
        # autores son top_k 20 y top_p 0.8 en modo no pensante. La
        # temperatura queda en 0.3 porque la tarea es extractiva: interesa
        # que se atenga al material recuperado. repeat_penalty moderado:
        # valores altos degradan el espanol en modelos pequenos.
        self.opciones_normales = {
            "temperature": 0.3,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "repeat_penalty": 1.05,
            "num_predict": config.num_predict,
        }
        # Al razonar, los autores de Qwen advierten contra el muestreo casi
        # codicioso: una temperatura baja con top_p estrecho provoca bucles
        # de repeticion durante la cadena de pensamiento. num_predict sube
        # porque el presupuesto es TOTAL y el razonamiento se descuenta de el.
        self.opciones_pensar = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "num_predict": config.num_predict_pensar,
        }

        # Ultima medida real de tokens del prompt, para avisos y depuracion.
        self.ultimo_prompt_tokens: Optional[int] = None

    # --------------------------------------------------------
    # Utilidades internas
    # --------------------------------------------------------

    def _post(self, ruta: str, cuerpo: Dict, timeout: int, stream: bool = False) -> Any:
        """POST con traduccion de los fallos de red a ErrorOllama."""
        try:
            return self.http.post(f"{self.url}{ruta}", json=cuerpo,
                                  timeout=timeout, stream=stream)
        except Exception as e:
            raise ErrorOllama(self._explicar_excepcion(e)) from e

    def _explicar_excepcion(self, e: Exception) -> str:
        if excepciones_http is not None:
            if isinstance(e, excepciones_http.Timeout):
                return ("El modelo tardo demasiado en responder. "
                        "Intente con una pregunta mas corta.")
            if isinstance(e, excepciones_http.ConnectionError):
                return ("Se perdio la conexion con Ollama. "
                        "Verifique que siga abierto (ollama serve).")
        return f"Ocurrio un problema al consultar Ollama: {e}"

    def _explicar_codigo(self, codigo: int, modelo: str) -> str:
        if codigo == 404:
            return f"No se encontro el modelo. Escriba en la terminal: ollama pull {modelo}"
        return f"Ollama respondio con un error (codigo {codigo})."

    def pensando(self, pensar: Optional[bool]) -> bool:
        """Decide si una llamada concreta usa el modo pensante."""
        if not self.pensamiento_disponible:
            return False
        return self.usar_pensamiento if pensar is None else bool(pensar)

    def opciones(self, pensar: bool, extra: Optional[Dict] = None) -> Dict:
        """
        Opciones de una llamada al generador.

        Orden de aplicacion: muestreo normal, muestreo pensante si procede,
        opciones_extra de la llamada y, al final, las opciones fijas, que
        ninguna llamada puede alterar.
        """
        opciones = dict(self.opciones_normales)
        if pensar:
            opciones.update(self.opciones_pensar)
        if extra:
            opciones.update({k: v for k, v in extra.items()
                             if k not in self._opciones_fijas})
        opciones.update(self._opciones_fijas)
        return opciones

    def cuerpo_chat(self, mensajes: List[Dict[str, str]], stream: bool,
                    pensar: Optional[bool] = None,
                    opciones_extra: Optional[Dict] = None,
                    formato: Any = None) -> Dict:
        """Cuerpo de la peticion a /api/chat."""
        piensa = self.pensando(pensar)
        cuerpo: Dict[str, Any] = {
            "model": self.config.modelo,
            "messages": mensajes,
            "stream": stream,
            "keep_alive": self.config.keep_alive,
            "options": self.opciones(piensa, opciones_extra),
        }
        if self.pensamiento_disponible:
            cuerpo["think"] = piensa
        if formato:
            cuerpo["format"] = formato
        return cuerpo

    def _registrar_tokens(self, mensajes: Sequence[Dict[str, str]],
                          prompt_tokens: Optional[int]) -> None:
        if not prompt_tokens:
            return
        self.ultimo_prompt_tokens = int(prompt_tokens)
        caracteres = sum(len(m.get("content", "")) for m in mensajes)
        self.tokens.registrar(caracteres, len(mensajes), int(prompt_tokens))

    # --------------------------------------------------------
    # Arranque
    # --------------------------------------------------------

    def listar_modelos(self) -> List[str]:
        """Nombres de los modelos instalados. Lanza ErrorOllama si no responde."""
        try:
            respuesta = self.http.get(f"{self.url}/api/tags", timeout=10)
        except Exception as e:
            raise ErrorOllama("No se pudo contactar con Ollama.") from e
        if respuesta.status_code != 200:
            raise ErrorOllama(f"Ollama respondio con el codigo {respuesta.status_code}.")
        try:
            return [m.get("name", "") for m in respuesta.json().get("models", [])]
        except (ValueError, AttributeError) as e:
            raise ErrorOllama("Ollama devolvio una lista de modelos ilegible.") from e

    def detectar_pensamiento(self) -> bool:
        """
        Pregunta a Ollama que capacidades declara el generador.

        Se averigua una sola vez al arrancar en lugar de descubrirlo a mitad
        de una respuesta con un error 400.
        """
        try:
            respuesta = self._post("/api/show", {"model": self.config.modelo}, timeout=30)
            capacidades = (respuesta.json().get("capabilities", []) or []
                           if respuesta.status_code == 200 else [])
        except (ErrorOllama, ValueError):
            # Si no se puede averiguar, se asume que no lo admite: enviar
            # 'think' a un modelo que no lo soporta rompe todas las llamadas,
            # mientras que no enviarlo solo desactiva una funcion opcional.
            capacidades = []
        self.pensamiento_disponible = "thinking" in [str(c).lower() for c in capacidades]
        if not self.pensamiento_disponible:
            self.usar_pensamiento = False
        return self.pensamiento_disponible

    def precargar(self) -> bool:
        """
        Carga el generador en memoria antes de la primera peticion real.

        Debe llamarse ANTES de la primera peticion al embebedor. Ollama reparte
        capas entre GPU y CPU segun la VRAM libre en el instante de la carga,
        y ese reparto queda fijado mientras el modelo siga residente. Cargando
        primero el generador, es el embebedor -mucho mas pequeno y usado con
        una sola cadena corta por turno- el que cede si llegara a faltar sitio.

        Usa exactamente las mismas opciones fijas que el resto de llamadas; de
        lo contrario la primera consulta real forzaria una recarga.
        """
        cuerpo = self.cuerpo_chat([{"role": "user", "content": "ok"}], stream=False,
                                  pensar=False, opciones_extra={"num_predict": 1})
        try:
            respuesta = self._post("/api/chat", cuerpo, timeout=600)
            return respuesta.status_code == 200
        except ErrorOllama:
            # No es un fallo critico: si la precarga no sale, el modelo se
            # cargara igualmente en la primera consulta.
            return False

    def sondear_dimension(self) -> Optional[int]:
        """
        Determina la dimension real de los vectores del embebedor.

        Nunca se asume un numero: nomic devuelve 768 y bge-m3 devuelve 1024, y
        confundirlos produce un indice corrupto en lugar de un error claro.
        """
        try:
            matriz = self.embeber(["sonda de dimension"])
        except ErrorEmbeddings:
            return None
        self.dimension = int(matriz.shape[1]) if matriz.size else None
        return self.dimension

    # --------------------------------------------------------
    # Generador
    # --------------------------------------------------------

    def chat(self, mensajes: List[Dict[str, str]], pensar: Optional[bool] = None,
             opciones_extra: Optional[Dict] = None, formato: Any = None,
             timeout: int = 600) -> RespuestaChat:
        """Llamada sin streaming. Lanza ErrorOllama ante cualquier fallo."""
        cuerpo = self.cuerpo_chat(mensajes, stream=False, pensar=pensar,
                                  opciones_extra=opciones_extra, formato=formato)
        respuesta = self._post("/api/chat", cuerpo, timeout=timeout)
        if respuesta.status_code != 200:
            raise ErrorOllama(self._explicar_codigo(respuesta.status_code,
                                                    self.config.modelo))
        try:
            dato = respuesta.json()
        except ValueError as e:
            raise ErrorOllama("Ollama devolvio una respuesta ilegible.") from e
        if "error" in dato:
            raise ErrorOllama(f"El modelo devolvio un error: {dato['error']}")

        self._registrar_tokens(mensajes, dato.get("prompt_eval_count"))
        mensaje = dato.get("message", {}) or {}
        return RespuestaChat(
            texto=limpiar_pensamiento(mensaje.get("content", "")),
            prompt_tokens=dato.get("prompt_eval_count"),
            respuesta_tokens=dato.get("eval_count"),
            motivo_fin=dato.get("done_reason", ""),
            pensamiento=bool(mensaje.get("thinking")),
        )

    def completar(self, prompt: str, sistema: str = "", pensar: Optional[bool] = False,
                  opciones_extra: Optional[Dict] = None) -> str:
        """Atajo para una llamada de un solo turno que devuelve el texto."""
        mensajes: List[Dict[str, str]] = []
        if sistema:
            mensajes.append({"role": "system", "content": sistema})
        mensajes.append({"role": "user", "content": prompt})
        return self.chat(mensajes, pensar=pensar, opciones_extra=opciones_extra).texto

    def chat_json(self, prompt: str, sistema: str = "",
                  esquema: Optional[Dict] = None,
                  opciones_extra: Optional[Dict] = None) -> str:
        """
        Llamada que obliga a Ollama a devolver JSON.

        Si se pasa 'esquema' (un JSON Schema completo), se envia en el campo
        'format' y Ollama restringe la generacion a ese esquema (M8). Sin
        esquema se usa format="json", que solo garantiza JSON valido.

        El modo pensante se desactiva SIEMPRE: los tokens de razonamiento se
        mezclarian con la salida estructurada. La temperatura baja a 0.1
        porque aqui interesa la salida mas probable, no la variedad.

        Devuelve el texto crudo; el llamante lo analiza con texto.extraer_json
        y lo ajusta a su esquema como salvaguarda.
        """
        mensajes: List[Dict[str, str]] = []
        if sistema:
            mensajes.append({"role": "system", "content": sistema})
        mensajes.append({"role": "user", "content": prompt})
        extra = {"temperature": 0.1}
        if opciones_extra:
            extra.update(opciones_extra)
        respuesta = self.chat(mensajes, pensar=False, opciones_extra=extra,
                              formato=esquema if esquema else "json")
        return respuesta.texto

    def chat_stream(self, mensajes: List[Dict[str, str]],
                    al_recibir: Callable[[str], None],
                    al_pensar: Optional[Callable[[], None]] = None,
                    pensar: Optional[bool] = None,
                    opciones_extra: Optional[Dict] = None) -> RespuestaChat:
        """
        Conversa mostrando el texto a medida que se genera.

        La escritura progresiva es importante en un equipo modesto: el usuario
        ve que el programa esta trabajando en lugar de una pantalla congelada.

        'al_recibir' recibe cada trozo visible, ya sin bloques <think>.
        'al_pensar' se invoca una vez cuando llega el primer fragmento de
        razonamiento, para avisar durante el silencio previo.

        El ultimo fragmento del flujo trae prompt_eval_count, que se usa para
        calibrar el conteo de tokens (D3).
        """
        cuerpo = self.cuerpo_chat(mensajes, stream=True, pensar=pensar,
                                  opciones_extra=opciones_extra)
        respuesta = self._post("/api/chat", cuerpo, timeout=600, stream=True)

        try:
            if respuesta.status_code != 200:
                raise ErrorOllama(self._explicar_codigo(respuesta.status_code,
                                                        self.config.modelo))
            partes: List[str] = []
            filtro = FiltroPensamiento()
            pensamiento_avisado = False
            final: Dict[str, Any] = {}

            try:
                for linea_bruta in respuesta.iter_lines():
                    if not linea_bruta:
                        continue
                    try:
                        dato = json.loads(linea_bruta.decode("utf-8")
                                          if isinstance(linea_bruta, bytes) else linea_bruta)
                    except json.JSONDecodeError:
                        # Una linea corrupta no debe abortar la respuesta
                        # entera; Ollama emite un objeto JSON por linea y las
                        # siguientes siguen siendo validas.
                        continue

                    if "error" in dato:
                        raise ErrorOllama(f"El modelo devolvio un error: {dato['error']}")

                    mensaje = dato.get("message", {}) or {}
                    if mensaje.get("thinking") and not pensamiento_avisado:
                        pensamiento_avisado = True
                        if al_pensar:
                            al_pensar()

                    trozo = mensaje.get("content", "")
                    if trozo:
                        visible = filtro.procesar(trozo)
                        if visible:
                            partes.append(visible)
                            al_recibir(visible)

                    if dato.get("done"):
                        final = dato
                        break
            except ErrorOllama:
                raise
            except Exception as e:
                raise ErrorOllama(self._explicar_excepcion(e)) from e

            cola = filtro.cerrar()
            if cola:
                partes.append(cola)
                al_recibir(cola)
        finally:
            cerrar = getattr(respuesta, "close", None)
            if callable(cerrar):
                cerrar()

        self._registrar_tokens(mensajes, final.get("prompt_eval_count"))
        return RespuestaChat(
            texto="".join(partes).strip(),
            prompt_tokens=final.get("prompt_eval_count"),
            respuesta_tokens=final.get("eval_count"),
            motivo_fin=final.get("done_reason", ""),
            pensamiento=pensamiento_avisado,
        )

    # --------------------------------------------------------
    # Embebedor
    # --------------------------------------------------------

    def embeber(self, textos: Sequence[str], lote: int = 16,
                progreso: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
        """
        Genera los vectores de una lista de textos, normalizados a norma 1.

        Se envia por lotes porque bge-m3 es sensiblemente mayor que
        nomic-embed-text y una peticion unica con cientos de fragmentos puede
        agotar el tiempo de espera.

        Se normalizan aqui, y no en quien los usa, porque sin FAISS la
        busqueda es un producto matricial y solo equivale al coseno si ambos
        lados tienen norma 1. Normalizar en un unico sitio evita que un
        llamante lo olvide.

        'truncate' sigue activo como ultima salvaguarda, pero el troceador
        impone un limite duro por debajo de RAG_EMB_NUM_CTX (D6) y avisa si
        algun texto lo supera: el truncado ya no deberia ocurrir nunca en
        silencio.

        Ante cualquier fallo se lanza ErrorEmbeddings.
        """
        if not textos:
            return np.zeros((0, self.dimension or 1), dtype="float32")

        acumulado: List[List[float]] = []
        for inicio in range(0, len(textos), lote):
            bloque = list(textos[inicio:inicio + lote])
            try:
                respuesta = self.http.post(
                    f"{self.url}/api/embed",
                    json={
                        "model": self.config.modelo_embeddings,
                        "input": bloque,
                        "truncate": True,
                        "keep_alive": self.config.keep_alive_emb,
                        "options": {"num_ctx": self.config.emb_num_ctx},
                    },
                    timeout=900,
                )
            except Exception as e:
                raise ErrorEmbeddings(f"No se pudo contactar con el embebedor: {e}") from e

            if respuesta.status_code != 200:
                raise ErrorEmbeddings(
                    f"El embebedor devolvio el codigo {respuesta.status_code} "
                    f"en el lote que empieza en el texto {inicio}."
                )
            try:
                vectores = respuesta.json().get("embeddings") or []
            except ValueError as e:
                raise ErrorEmbeddings("El embebedor devolvio una respuesta ilegible.") from e
            if len(vectores) != len(bloque):
                raise ErrorEmbeddings(
                    f"Se pidieron {len(bloque)} vectores y llegaron {len(vectores)}."
                )
            acumulado.extend(vectores)
            if progreso:
                progreso(min(inicio + lote, len(textos)), len(textos))

        matriz = np.asarray(acumulado, dtype="float32")
        if matriz.ndim != 2 or matriz.shape[1] == 0:
            raise ErrorEmbeddings("El embebedor devolvio vectores vacios.")
        normas = np.linalg.norm(matriz, axis=1, keepdims=True)
        if np.any(normas == 0):
            # Un vector nulo no tiene direccion: su coseno con cualquier otro
            # es indefinido. Es el sintoma de un embebedor averiado.
            raise ErrorEmbeddings("El embebedor devolvio un vector nulo.")
        matriz = matriz / normas
        if self.dimension is None:
            self.dimension = int(matriz.shape[1])
        return matriz.astype("float32")
