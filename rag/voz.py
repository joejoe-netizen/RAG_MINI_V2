"""
voz.py
Lectura en voz alta de las respuestas con Piper, independiente del texto.

El texto y la voz van por caminos separados. El hilo principal imprime cada
trozo del stream y se lo entrega a Voz.recibir, que solo limpia, segmenta y
encola: nunca sintetiza ni escribe audio, de modo que la impresion no espera
nunca al sonido. Un hilo daemon sintetiza cada frase y la escribe en un
proceso aplay propio de la respuesta. La voz empieza en cuanto llega la
primera frase completa, sin esperar al final de la respuesta.

Tres piezas separadas, para poder probarlas con dobles y cambiar de motor:

  - LimpiadorVoz: convierte el Markdown del stream en frases para leer. Es
    incremental y tolera marcas partidas entre trozos ("**neg" + "rita**").
  - MotorPiper: carga la voz y sintetiza una frase en PCM de 16 bits. La
    frecuencia se lee de la propia voz; no esta fija en el codigo.
  - ReproductorAplay: un proceso aplay por respuesta, alimentado por su stdin.

No hay temporizador global de reproduccion ni duracion maxima de respuesta:
al terminar el stream se escriben 0,5 s de silencio, se cierra stdin y aplay
termina solo cuando acaba de sonar. El unico plazo es de seguridad y por
fragmento (su duracion mas un margen amplio), para no quedar bloqueado si el
dispositivo de audio deja de consumir datos.

Interrupcion: cada respuesta tiene un numero de generacion. callar() lo
incrementa, vacia la cola y termina los aplay; el hilo comprueba la
generacion antes y durante cada escritura, de modo que el audio de una
respuesta antigua no puede sonar despues de una pregunta nueva.

Ningun fallo de voz interrumpe el RAG: si falta piper-tts, la voz o aplay, se
avisa una sola vez y el programa sigue solo con texto.
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import queue
import re
import select
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Protocol, Tuple

from rag.texto import sin_tildes

# Silencio que se escribe al final de cada respuesta antes de cerrar aplay.
SILENCIO_FINAL = 0.5
# Margen del plazo de seguridad de cada fragmento, ademas de su duracion.
# Holgado a proposito: solo debe saltar si el dispositivo deja de consumir.
PLAZO_MARGEN = 15.0
# Intervalo con el que una escritura bloqueada comprueba si se cancelo.
SONDEO = 0.05


# ============================================================
# LIMPIEZA Y SEGMENTACION INCREMENTAL
# ============================================================

# Frases mas largas se parten en una pausa natural (coma, punto y coma, dos
# puntos o raya) para que la voz no tarde en empezar ni en reaccionar.
MAX_FRASE = 220
MIN_PAUSA = 40
# Caracteres que se espera el cierre de un corchete o de una comilla
# invertida antes de tomarlos como texto literal.
RETENCION = 300

# Abreviaturas tras las que un punto no cierra frase (sin tildes, sin punto).
# Las iniciales sueltas ("J. R.") y los plurales duplicados ("EE. UU.",
# "FF. AA.") se reconocen aparte. "no" no figura: "dijo que no." cierra frase.
ABREVIATURAS = frozenset({
    "sr", "sra", "srta", "sres", "sras", "dr", "dra", "dres", "ud", "uds", "vd", "vds",
    "lic", "lda", "ldo", "ing", "arq", "prof", "profa", "mtro", "mtra", "gral", "cnel",
    "sto", "sta", "etc", "ej", "pp", "pag", "pags", "num", "nums", "art", "arts", "cap",
    "caps", "vol", "vols", "ed", "eds", "fig", "figs", "tel", "aprox", "max", "min",
    "av", "avda", "cia", "dpto", "depto", "cf", "vs", "obs", "ref", "secc", "esq",
    "col", "approx", "mr", "mrs", "ms", "jr", "inc", "ltd", "co",
})

_MARCA_BLOQUE = re.compile(r"\s*(?:#{1,6}\s+|>\s*|[-*+•]\s+|\d{1,3}[.)]\s+|[a-z]\)\s+)")
_REGLA = re.compile(r"\s*(?:[-*_]\s*){3,}$")
_IMAGEN = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_ENLACE = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_CORCHETE = re.compile(r"\[[^\]\n]*\]")
_CORCHETE_ABIERTO = re.compile(r"\[[^\]\n]*$")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_CODIGO_EN_LINEA = re.compile(r"`([^`\n]*)`")
_ETIQUETA_HTML = re.compile(r"</?[a-zA-Z][^>\n]*>")
_SUBRAYADO = re.compile(r"(?<!\w)_+|_+(?!\w)")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿"
                    "︎️‍⃣]")
_FLECHA = re.compile("[←-⇿]")
_ESPACIO_ANTES_DE_SIGNO = re.compile(r"[ \t]+([.,;:!?)])")
_PARENTESIS_VACIO = re.compile(r"\(\s*\)")
_ESPACIOS = re.compile(r"[ \t]+")
_FIN_DE_FRASE = re.compile(r"(?:[.!?]+|…)[\"'”’»)\]]*")
_PAUSA = re.compile(r"[,;:—–]\s")


def es_abreviatura(palabra: str) -> bool:
    """Indica si la palabra que precede a un punto es una abreviatura."""
    palabra = palabra.lstrip("(\"'¿¡«“")
    if not palabra:
        return False
    if len(palabra) == 1 and palabra.isalpha():
        return True                                   # inicial o "p. 3"
    if re.fullmatch(r"([A-Z])\1", palabra):
        return True                                   # EE. UU., FF. AA.
    if re.fullmatch(r"(?:[A-Za-z]{1,3}\.)+[A-Za-z]{1,3}", palabra):
        return True                                   # e.g., a.m., EE.UU.
    return sin_tildes(palabra) in ABREVIATURAS


def limpiar_en_linea(texto: str, final: bool = False) -> str:
    """
    Quita el Markdown en linea de un texto cuyas marcas estan completas.

    Conserva el texto visible de los enlaces y el contenido del codigo en
    linea; omite imagenes, URL, citas y cualquier otro corchete, etiquetas
    HTML, enfasis y emojis. Con 'final' se descartan tambien los corchetes que
    quedaron sin cerrar al terminar la respuesta.
    """
    texto = _IMAGEN.sub("", texto)
    texto = _ENLACE.sub(r"\1", texto)
    texto = _CORCHETE.sub("", texto)
    if final:
        texto = _CORCHETE_ABIERTO.sub("", texto)
    texto = _URL.sub("", texto)
    texto = _CODIGO_EN_LINEA.sub(lambda m: m.group(1) if len(m.group(1)) <= 40 else "", texto)
    texto = _ETIQUETA_HTML.sub(" ", texto)
    texto = texto.replace("*", "").replace("~~", "").replace("`", "")
    texto = _SUBRAYADO.sub("", texto)
    texto = _EMOJI.sub("", texto)
    texto = _FLECHA.sub(" ", texto)
    texto = _PARENTESIS_VACIO.sub("", texto)
    texto = _ESPACIO_ANTES_DE_SIGNO.sub(r"\1", texto)
    return _ESPACIOS.sub(" ", texto)


def fin_seguro(texto: str) -> int:
    """
    Posicion hasta la que el texto pendiente puede limpiarse ya.

    Todo lo anterior al ultimo salto de linea es seguro: ninguna marca en
    linea cruza lineas. De la linea en curso solo se toma hasta el ultimo
    espacio, y nunca desde un corchete o una comilla invertida sin cerrar:
    "[1" o "[texto](htt" deben esperar al siguiente trozo del stream.
    """
    base = texto.rfind("\n") + 1
    cola = texto[base:]
    seguro = max(cola.rfind(" "), cola.rfind("\t")) + 1
    i = 0
    while i < seguro:
        caracter = cola[i]
        fin = -1
        if caracter == "[":
            cierre = cola.find("]", i + 1)
            if cierre != -1 and cierre + 1 < len(cola):
                if cola[cierre + 1] == "(":
                    parentesis = cola.find(")", cierre + 2)
                    fin = parentesis + 1 if parentesis != -1 else -1
                else:
                    fin = cierre + 1
        elif caracter == "`":
            cierre = cola.find("`", i + 1)
            fin = cierre + 1 if cierre != -1 else -1
        else:
            i += 1
            continue
        if fin == -1:
            if len(cola) - i <= RETENCION:
                return base + i                       # marca sin cerrar: se espera
            i += 1                                    # demasiado larga: es texto
            continue
        if fin > seguro:
            return base + i                           # la palabra aun no termino
        i = fin
    return base + seguro


class LimpiadorVoz:
    """
    Convierte el stream de una respuesta en frases listas para sintetizar.

    agregar() recibe cada trozo y devuelve las frases ya completas; cerrar()
    devuelve el resto al terminar el stream. Trabaja en dos niveles:

      1. Lineas. El tipo de cada linea se decide en cuanto se conoce su
         comienzo: una valla ``` abre o cierra un bloque de codigo (que se
         omite entero, aunque nunca se cierre), una linea que empieza por '|'
         es una tabla y se omite, y en el resto se quitan las marcas de
         encabezado, lista y cita.
      2. Texto. La prosa se limpia en cuanto sus marcas en linea estan
         completas (fin_seguro) y se corta en frases sin partir abreviaturas,
         decimales ni versiones.
    """

    def __init__(self, max_frase: int = MAX_FRASE, min_pausa: int = MIN_PAUSA) -> None:
        self.max_frase = max_frase
        self.min_pausa = min_pausa
        self._cabeza = ""          # comienzo de linea aun sin clasificar
        self._tipo: Optional[str] = None
        self._valla: Optional[str] = None
        self._crudo = ""           # prosa pendiente de limpiar
        self._limpio = ""          # texto limpio pendiente de segmentar

    # ----- Interfaz -----

    def agregar(self, trozo: str) -> List[str]:
        partes = trozo.split("\n")
        for parte in partes[:-1]:
            self._procesar(parte, fin_linea=True)
        if partes[-1]:
            self._procesar(partes[-1], fin_linea=False)
        self._pasar_a_limpio(final=False)
        return self._frases(final=False)

    def cerrar(self) -> List[str]:
        if self._tipo is not None or self._cabeza:
            self._procesar("", fin_linea=True)
        # Un bloque de codigo sin cerrar se descarta entero: nada de lo que
        # siguio a la valla de apertura llego a la prosa.
        self._valla = None
        self._pasar_a_limpio(final=True)
        return self._frases(final=True)

    # ----- Nivel de lineas -----

    def _clasificar(self, cabeza: str, fin_linea: bool) -> Optional[str]:
        """Tipo de la linea, o None si todavia no se puede saber."""
        s = cabeza.lstrip()
        if self._valla:
            if s.startswith(self._valla):
                return "valla"
            if fin_linea or len(s) >= len(self._valla) or not self._valla.startswith(s):
                return "omitir"
            return None
        if not s:
            return "vacia" if fin_linea else None
        if s[0] in "`~":
            if s.startswith(("```", "~~~")):
                return "valla"
            if not fin_linea and len(s) < 3 and s == s[0] * len(s):
                return None
        if s[0] == "|":
            return "omitir"
        resto = s
        while True:
            marca = _MARCA_BLOQUE.match(resto)
            if not marca or marca.end() == 0:
                break
            resto = resto[marca.end():]
        if fin_linea:
            return "vacia" if _REGLA.match(s) else "prosa"
        # Se espera a tener completa la primera palabra tras las marcas: "1"
        # puede ser "1. " (lista) o "1990 fue..." y "-" puede ser "---".
        return "prosa" if re.match(r"\S+\s", resto) else None

    def _procesar(self, parte: str, fin_linea: bool) -> None:
        if self._tipo is None:
            self._cabeza += parte
            tipo = self._clasificar(self._cabeza, fin_linea)
            if tipo is None:
                return
            self._tipo = tipo
            parte, self._cabeza = self._cabeza, ""
            if tipo == "valla":
                s = parte.lstrip()
                self._valla = None if self._valla else s[:3]
            elif tipo == "prosa":
                while True:
                    marca = _MARCA_BLOQUE.match(parte)
                    if not marca or marca.end() == 0:
                        break
                    parte = parte[marca.end():]
        if self._tipo == "prosa":
            self._crudo += parte
        if fin_linea:
            if self._tipo in ("prosa", "vacia"):
                self._crudo += "\n"
            self._tipo = None

    # ----- Nivel de texto -----

    def _pasar_a_limpio(self, final: bool) -> None:
        corte = len(self._crudo) if final else fin_seguro(self._crudo)
        if corte <= 0:
            return
        listo, self._crudo = self._crudo[:corte], self._crudo[corte:]
        # El signo puede llegar en otro tramo que la palabra ("dato [1]" y
        # "."): el espacio que deja la cita se quita sobre el texto unido.
        self._limpio = _ESPACIO_ANTES_DE_SIGNO.sub(
            r"\1", self._limpio + limpiar_en_linea(listo, final=final))

    def _buscar_corte(self, texto: str, final: bool, despues: str = "") -> Optional[int]:
        """
        Posicion del primer fin de frase seguro, o None si aun no lo hay.

        'despues' es el primer caracter del texto aun retenido sin limpiar:
        tras "Uno. " la palabra siguiente puede estar todavia ahi.
        """
        salto = texto.find("\n")
        for m in _FIN_DE_FRASE.finditer(texto):
            if salto != -1 and m.start() >= salto:
                break
            espacios = re.match(r"\s*", texto[m.end():]).group(0)
            if not espacios:
                continue                              # 3.14, 1.2.3, a.m
            if "\n" in espacios or "." not in m.group(0) or "…" in m.group(0) \
                    or any(c in m.group(0) for c in "!?"):
                return m.end()
            palabra = re.search(r"(\S*)$", texto[:m.start()]).group(1)
            if es_abreviatura(palabra):
                continue
            siguiente = m.end() + len(espacios)
            if siguiente < len(texto):
                letra = texto[siguiente]
            elif final:
                return m.end()
            elif despues:
                letra = despues
            else:
                # No se sabe aun si sigue una minuscula: se espera al
                # siguiente trozo.
                return None
            if letra.islower():
                continue
            return m.end()
        return salto + 1 if salto != -1 else None

    def _partir_larga(self, texto: str) -> int:
        ventana = texto[:self.max_frase]
        pausas = [m.end() for m in _PAUSA.finditer(ventana) if m.start() >= self.min_pausa]
        if pausas:
            return pausas[-1]
        espacio = ventana.rfind(" ", self.min_pausa)
        return espacio + 1 if espacio > 0 else self.max_frase

    def _frases(self, final: bool) -> List[str]:
        frases: List[str] = []
        despues = self._crudo.lstrip(" \t*_~`")[:1]
        while self._limpio:
            corte = self._buscar_corte(self._limpio, final, despues)
            if corte is None:
                if final:
                    corte = len(self._limpio)
                elif len(self._limpio) > self.max_frase:
                    corte = self._partir_larga(self._limpio)
                else:
                    break
            frase, self._limpio = self._limpio[:corte], self._limpio[corte:]
            frase = " ".join(frase.split())
            if re.search(r"\w", frase):
                frases.append(frase)
        return frases


# ============================================================
# MOTOR
# ============================================================

class Motor(Protocol):
    """Sintetizador: frecuencia de muestreo y PCM de 16 bits mono por frase."""

    frecuencia: int

    def sintetizar(self, texto: str) -> Iterable[bytes]: ...


class MotorPiper:
    """Voz de Piper en CPU. Se construye con cargar(), desde el hilo de la voz."""

    def __init__(self, voz, ajustes) -> None:
        self._voz = voz
        self._ajustes = ajustes
        self.frecuencia = int(voz.config.sample_rate)

    @classmethod
    def cargar(cls, modelo: Path, velocidad: float) -> "MotorPiper":
        # Importacion diferida: onnxruntime tarda en importarse y no debe
        # retrasar el arranque ni cargarse si la voz esta desactivada.
        from piper import PiperVoice, SynthesisConfig

        voz = PiperVoice.load(str(modelo), use_cuda=False)
        return cls(voz, SynthesisConfig(length_scale=velocidad))

    def sintetizar(self, texto: str) -> Iterable[bytes]:
        for trozo in self._voz.synthesize(texto, syn_config=self._ajustes):
            yield trozo.audio_int16_bytes


# ============================================================
# REPRODUCTOR
# ============================================================

class ErrorPlazo(RuntimeError):
    """El dispositivo de audio no consumio un fragmento dentro de su plazo."""


class Reproductor(Protocol):
    def escribir(self, datos: bytes, plazo: float, cancelado: Callable[[], bool]) -> bool: ...

    def terminar(self, silencio: bytes, plazo: float, cancelado: Callable[[], bool]) -> None: ...

    def detener(self) -> None: ...

    def sonando(self) -> bool: ...


def comando_aplay(frecuencia: int) -> List[str]:
    return ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(int(frecuencia)), "-"]


def _lanzar_aplay(frecuencia: int) -> subprocess.Popen:
    return subprocess.Popen(comando_aplay(frecuencia), stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            close_fds=True)


class ReproductorAplay:
    """
    Un proceso aplay que recibe PCM por stdin durante toda una respuesta.

    stdin se usa en modo no bloqueante con select: asi cada escritura puede
    comprobar cada SONDEO segundos si la respuesta se cancelo y aplicar el
    plazo de seguridad del fragmento. Solo el hilo de la voz escribe y cierra
    stdin; detener(), que puede llamarse desde el hilo principal, solo mata el
    proceso, y la escritura en curso termina con BrokenPipeError.
    """

    def __init__(self, frecuencia: int,
                 lanzar: Optional[Callable[[int], subprocess.Popen]] = None) -> None:
        self.proceso = (lanzar or _lanzar_aplay)(frecuencia)
        self._fd = self.proceso.stdin.fileno()
        os.set_blocking(self._fd, False)
        # Protege stdin entre la escritura (hilo de la voz) y detener() (hilo
        # principal): cerrar un descriptor mientras otro hilo espera en select
        # podria hacer que la escritura cayera en un descriptor reutilizado.
        self._cerrojo = threading.Lock()
        self._cerrada = False

    def escribir(self, datos: bytes, plazo: float, cancelado: Callable[[], bool]) -> bool:
        """Escribe todo el fragmento. Devuelve False si se cancelo a medias."""
        vista = memoryview(datos)
        limite = time.monotonic() + plazo
        while vista:
            if cancelado():
                return False
            restante = limite - time.monotonic()
            if restante <= 0:
                raise ErrorPlazo("el dispositivo de audio no consume datos")
            with self._cerrojo:
                if self._cerrada:
                    raise BrokenPipeError("aplay detenido")
                _, listos, _ = select.select([], [self._fd], [], min(SONDEO, restante))
                if not listos:
                    continue
                try:
                    escritos = os.write(self._fd, vista)
                except BlockingIOError:
                    continue
            vista = vista[escritos:]
        return True

    def _cerrar_entrada(self) -> None:
        with self._cerrojo:
            if self._cerrada:
                return
            self._cerrada = True
            try:
                self.proceso.stdin.close()
            except OSError:
                pass

    def terminar(self, silencio: bytes, plazo: float, cancelado: Callable[[], bool]) -> None:
        """Silencio final y cierre de stdin; aplay acaba solo al terminar de sonar."""
        try:
            self.escribir(silencio, plazo, cancelado)
        finally:
            self._cerrar_entrada()

    def detener(self) -> None:
        if self.proceso.poll() is None:
            try:
                self.proceso.kill()
            except OSError:
                pass
        self._cerrar_entrada()
        try:
            self.proceso.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass

    def sonando(self) -> bool:
        return self.proceso.poll() is None


# ============================================================
# DIAGNOSTICO
# ============================================================

def diagnosticar(modelo: Path) -> str:
    """Motivo por el que la voz no puede funcionar, o "" si todo esta en orden."""
    if importlib.util.find_spec("piper") is None:
        return "falta piper-tts (uv pip install piper-tts==1.4.2)"
    if not Path(modelo).is_file():
        return f"no se encontro la voz {modelo} (RAG_VOZ_MODELO)"
    if not Path(str(modelo) + ".json").is_file():
        return f"falta la configuracion de la voz {modelo}.json"
    if shutil.which("aplay") is None:
        return "no se encontro aplay (paquete alsa-utils)"
    return ""


# ============================================================
# COORDINADOR
# ============================================================

_FIN_HILO = object()


class Voz:
    """
    Cola, hilo de sintesis y reproduccion de las respuestas.

    Se usa desde el hilo principal con iniciar_respuesta(), recibir() por
    cada trozo, terminar_respuesta(), y callar() ante cualquier entrada nueva.
    Ninguno de estos metodos espera a la sintesis ni al audio, ni lanza
    excepciones.

    'crear_motor' se llama una vez dentro del hilo de la voz; 'abrir' recibe
    la frecuencia del motor y devuelve el reproductor de una respuesta.
    """

    def __init__(self, crear_motor: Callable[[], Motor],
                 abrir: Callable[[int], Reproductor] = ReproductorAplay,
                 activa: bool = True, problema: str = "") -> None:
        self._crear_motor = crear_motor
        self._abrir = abrir
        self.problema = problema
        self.activa = activa and not problema

        self._cerrojo = threading.RLock()
        self._cola: "queue.Queue" = queue.Queue()
        self._pendientes = 0
        self._condicion = threading.Condition()
        self._hilo: Optional[threading.Thread] = None

        self._generacion = 0
        self._abandonada = -1
        self._gen_respuesta = 0
        self._limpiador: Optional[LimpiadorVoz] = None
        self._actual: Optional[Tuple[int, Reproductor]] = None
        self._sonando: List[Reproductor] = []
        self._motor: Optional[Motor] = None
        self._frecuencia = 0

        self._avisos: List[str] = []
        self._avisados: set = set()
        self._cerrada = False
        if self.activa:
            self._arrancar()

    # ----- Hilo principal -----

    @property
    def disponible(self) -> bool:
        return not self.problema

    def activar(self) -> bool:
        """Activa la lectura. Devuelve False si la voz no esta disponible."""
        if self.problema or self._cerrada:
            return False
        self.activa = True
        self._arrancar()
        return True

    def desactivar(self) -> None:
        self.activa = False
        self.callar()

    def iniciar_respuesta(self) -> None:
        """Empieza una respuesta nueva; corta la anterior si aun sonaba."""
        self.callar()
        if self.activa:
            self._limpiador = LimpiadorVoz()
            self._gen_respuesta = self._generacion

    def recibir(self, trozo: str) -> None:
        """Callback del stream: limpia, segmenta y encola. Nunca bloquea."""
        limpiador = self._limpiador
        if limpiador is None or not self.activa:
            return
        try:
            for frase in limpiador.agregar(trozo):
                self._encolar((self._gen_respuesta, frase))
        except Exception as e:  # noqa: BLE001 - la voz no puede romper el RAG
            self._limpiador = None
            self._avisar("limpieza", f"no se pudo preparar el texto para la voz ({e})")

    def terminar_respuesta(self) -> None:
        """Fin del stream: encola el resto y el cierre natural del reproductor."""
        limpiador, self._limpiador = self._limpiador, None
        if limpiador is None or not self.activa:
            return
        try:
            for frase in limpiador.cerrar():
                self._encolar((self._gen_respuesta, frase))
        except Exception as e:  # noqa: BLE001
            self._avisar("limpieza", f"no se pudo preparar el texto para la voz ({e})")
        self._encolar((self._gen_respuesta, None))

    def callar(self) -> bool:
        """
        Detiene de inmediato la respuesta en curso: vacia la cola, invalida la
        frase en sintesis y termina aplay. Devuelve si habia algo pendiente o
        sonando. La voz sigue activa para las respuestas siguientes.
        """
        with self._cerrojo:
            self._generacion += 1
            self._limpiador = None
            habia = self._vaciar_cola() > 0
            actual, self._actual = self._actual, None
            reproductores = self._sonando + ([actual[1]] if actual else [])
            self._sonando = []
        for reproductor in reproductores:
            try:
                habia = reproductor.sonando() or habia
                reproductor.detener()
            except Exception:  # noqa: BLE001
                pass
        return habia

    def avisos(self) -> List[str]:
        """Avisos pendientes, para que los muestre el hilo principal."""
        with self._cerrojo:
            avisos, self._avisos = self._avisos, []
        return avisos

    def esperar(self, timeout: float = 5.0) -> bool:
        """Espera a que el hilo procese todo lo encolado (pruebas y medidas)."""
        with self._condicion:
            return self._condicion.wait_for(lambda: self._pendientes == 0, timeout)

    def hablando(self) -> bool:
        """Hay frases pendientes o algun aplay sonando."""
        with self._cerrojo:
            reproductores = self._sonando + ([self._actual[1]] if self._actual else [])
        return self._pendientes > 0 or any(r.sonando() for r in reproductores)

    def cerrar(self) -> None:
        """Al salir: corta el audio, termina los aplay y detiene el hilo."""
        if self._cerrada:
            return
        self._cerrada = True
        self.activa = False
        self.callar()
        hilo = self._hilo
        if hilo is not None and hilo.is_alive():
            self._cola.put(_FIN_HILO)
            hilo.join(timeout=1)

    # ----- Cola -----

    def _encolar(self, elemento) -> None:
        with self._condicion:
            self._pendientes += 1
        self._cola.put(elemento)

    def _hecho(self, cantidad: int = 1) -> None:
        with self._condicion:
            self._pendientes = max(0, self._pendientes - cantidad)
            self._condicion.notify_all()

    def _vaciar_cola(self) -> int:
        vaciados = 0
        fin_hilo = False
        while True:
            try:
                elemento = self._cola.get_nowait()
            except queue.Empty:
                break
            if elemento is _FIN_HILO:
                fin_hilo = True
            else:
                vaciados += 1
        if fin_hilo:
            self._cola.put(_FIN_HILO)
        if vaciados:
            self._hecho(vaciados)
        return vaciados

    def _avisar(self, clave: str, mensaje: str) -> None:
        with self._cerrojo:
            if clave in self._avisados:
                return
            self._avisados.add(clave)
            self._avisos.append(mensaje)

    # ----- Hilo de la voz -----

    def _arrancar(self) -> None:
        with self._cerrojo:
            if self._hilo is None:
                self._hilo = threading.Thread(target=self._trabajar, name="voz", daemon=True)
                self._hilo.start()

    def _deshabilitar(self, motivo: str) -> None:
        with self._cerrojo:
            self.problema = motivo
            self.activa = False
        self.callar()
        self._avisar("deshabilitada", f"voz desactivada: {motivo}. Se continua solo con texto.")

    def _vigente(self, gen: int) -> bool:
        return gen == self._generacion and gen != self._abandonada

    def _trabajar(self) -> None:
        try:
            motor = self._crear_motor()
            frecuencia = int(motor.frecuencia)
            if frecuencia <= 0:
                raise ValueError(f"frecuencia de muestreo no valida: {frecuencia}")
        except Exception as e:  # noqa: BLE001
            self._deshabilitar(f"no se pudo cargar la voz ({e})")
            return
        self._motor, self._frecuencia = motor, frecuencia
        while True:
            elemento = self._cola.get()
            if elemento is _FIN_HILO:
                return
            gen, frase = elemento
            try:
                self._procesar(gen, frase)
            except Exception as e:  # noqa: BLE001
                self._abandonar(gen)
                self._avisar("interno", f"fallo de la voz ({e}); se omite el audio "
                                        "de esa respuesta")
            finally:
                self._hecho()

    def _procesar(self, gen: int, frase: Optional[str]) -> None:
        if not self._vigente(gen):
            return
        if frase is None:
            self._cerrar_reproductor(gen)
            return
        reproductor = self._reproductor_de(gen)
        if reproductor is None:
            return
        cancelado = lambda: not self._vigente(gen)  # noqa: E731
        for audio in self._motor.sintetizar(frase):
            if cancelado():
                return                                # se descarta la frase
            if not audio:
                continue
            plazo = len(audio) / (2 * self._frecuencia) + PLAZO_MARGEN
            try:
                if not reproductor.escribir(audio, plazo, cancelado):
                    return
            except ErrorPlazo:
                self._abandonar(gen)
                self._avisar("plazo", "el dispositivo de audio no responde; se omite el "
                                      "audio de esa respuesta")
                return
            except OSError:                           # BrokenPipeError incluido
                if self._vigente(gen):
                    self._abandonar(gen)
                    self._avisar("tuberia", "aplay se cerro inesperadamente; se omite el "
                                            "audio de esa respuesta")
                return

    def _reproductor_de(self, gen: int) -> Optional[Reproductor]:
        """Reproductor de la respuesta; se abre con su primera frase."""
        with self._cerrojo:
            if not self._vigente(gen):
                return None
            if self._actual is not None and self._actual[0] == gen:
                return self._actual[1]
            self._sonando = [r for r in self._sonando if r.sonando()]
            try:
                reproductor = self._abrir(self._frecuencia)
            except FileNotFoundError:
                self._deshabilitar("no se encontro aplay")
                return None
            except OSError as e:
                self._abandonar(gen)
                self._avisar("abrir", f"no se pudo iniciar aplay ({e})")
                return None
            self._actual = (gen, reproductor)
            return reproductor

    def _cerrar_reproductor(self, gen: int) -> None:
        with self._cerrojo:
            if self._actual is None or self._actual[0] != gen:
                return
            reproductor = self._actual[1]
            self._actual = None
            # Pasa a la lista de los que suenan ANTES de escribir el silencio:
            # asi callar() lo encuentra aunque llegue durante esta escritura.
            self._sonando.append(reproductor)
        silencio = bytes(2 * int(self._frecuencia * SILENCIO_FINAL))
        try:
            reproductor.terminar(silencio, SILENCIO_FINAL + PLAZO_MARGEN,
                                 lambda: not self._vigente(gen))
        except (OSError, ErrorPlazo):
            reproductor.detener()

    def _abandonar(self, gen: int) -> None:
        """Descarta el resto del audio de una respuesta tras un fallo."""
        with self._cerrojo:
            self._abandonada = gen
            actual = self._actual
            if actual is not None and actual[0] == gen:
                self._actual = None
        if actual is not None and actual[0] == gen:
            try:
                actual[1].detener()
            except Exception:  # noqa: BLE001
                pass


def crear_voz(modelo: Path, velocidad: float, activa: bool,
              escribir: Callable[[str], None] = print) -> Voz:
    """
    Voz real con Piper y aplay. Si falta algo, avisa una vez (solo si la voz
    se pidio activada) y devuelve una Voz que no hace nada.
    """
    problema = diagnosticar(modelo)
    if problema and activa:
        escribir(f"Aviso: voz desactivada: {problema}. Se continua solo con texto.")
    voz = Voz(lambda: MotorPiper.cargar(modelo, velocidad), ReproductorAplay,
              activa=activa, problema=problema)
    atexit.register(voz.cerrar)
    return voz
