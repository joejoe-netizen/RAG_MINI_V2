"""
ventana_prompt.py
Ventana de /prompt: contexto opcional y pregunta por separado (C1).

Este modulo solo recoge texto. La generacion vive en prompts/generador.py y
la orquesta Asistente.cmd_prompt. PySide6 es opcional: si falta, o no hay
entorno grafico, gui_disponible() lo dice y el asistente vuelve a la consola.

Decisiones:
- UNA SOLA QApplication POR PROCESO (aplicacion()). Qt no admite crear una
  segunda despues de destruir la primera, y crearla cuesta.
- PRUEBA PREVIA EN UN SUBPROCESO. Si el plugin de plataforma grafica no se
  puede cargar, Qt aborta el proceso entero (qFatal) y se perderia la sesion
  de la terminal. En un subproceso solo se pierde la prueba. El resultado se
  conserva para el resto de la sesion.
- VENTANA MODAL CON exec(). La terminal espera mientras esta abierta y, al
  cerrarla, el bucle sigue donde estaba. Ctrl+C en la terminal equivale a
  Cancelar: Qt retiene la senal mientras corre su bucle, y un temporizador le
  devuelve el control a Python cada poco para que la atienda.
- EL CONTEXTO NO SE TOCA. Se devuelve tal como se escribio; solo un contexto
  formado unicamente por espacios cuenta como vacio.
"""

from __future__ import annotations

import importlib.util
import math
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

from prompts.generador import separar_modo

try:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut, QTextCursor
    from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog, QHBoxLayout,
                                   QLabel, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
                                   QVBoxLayout, QWidget)
    QT_DISPONIBLE = True
    MOTIVO_SIN_QT = ""
except ImportError as e:  # PySide6 ausente o con bibliotecas del sistema rotas
    QT_DISPONIBLE = False
    MOTIVO_SIN_QT = str(e)

TITULO_VENTANA = "RAG_Mini_V2 - generador de prompts"
CARACTERES_POR_TOKEN = 4


def estimar_tokens(texto: str) -> int:
    """Tokens aproximados: caracteres / 4, redondeado hacia arriba."""
    return math.ceil(len(texto) / CARACTERES_POR_TOKEN)


@dataclass(frozen=True)
class ResultadoVentana:
    """Lo que el usuario envio desde la ventana."""

    contexto: str
    pregunta: str
    conservar: bool


# ============================================================
# DISPONIBILIDAD Y QApplication
# ============================================================

_estado_gui: Optional[Tuple[bool, str]] = None
_aplicacion = None

CODIGO_PRUEBA = ("import sys\n"
                 "from PySide6.QtWidgets import QApplication\n"
                 "app = QApplication(sys.argv[:1])\n")


def _probar_plataforma() -> Tuple[bool, str]:
    """Crea una QApplication en un subproceso para no arriesgar este."""
    try:
        proceso = subprocess.run([sys.executable, "-c", CODIGO_PRUEBA], capture_output=True,
                                 text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"no se pudo comprobar la plataforma grafica ({e})"
    if proceso.returncode == 0:
        return True, ""
    lineas = [l for l in (proceso.stderr or "").splitlines() if l.strip()]
    detalle = lineas[-1].strip() if lineas else f"codigo de salida {proceso.returncode}"
    return False, f"Qt no pudo abrir la plataforma grafica: {detalle}"


def comprobar_gui(entorno: Optional[dict] = None,
                  probar: Callable[[], Tuple[bool, str]] = _probar_plataforma,
                  qt_disponible: Optional[bool] = None) -> Tuple[bool, str]:
    """
    Indica si se puede abrir la ventana y, si no, por que. Sin cache: para
    los tests. El programa usa gui_disponible().
    """
    entorno = os.environ if entorno is None else entorno
    plataforma = entorno.get("QT_QPA_PLATFORM", "").split(":")[0]
    if (not (entorno.get("DISPLAY") or entorno.get("WAYLAND_DISPLAY"))
            and plataforma not in ("offscreen", "minimal")):
        return False, "no hay entorno grafico (no estan definidos DISPLAY ni WAYLAND_DISPLAY)"
    if qt_disponible is None:
        qt_disponible = QT_DISPONIBLE
    if not qt_disponible:
        if importlib.util.find_spec("PySide6") is None:
            return False, "PySide6 no esta instalado (uv pip install PySide6)"
        return False, f"PySide6 no se pudo cargar ({MOTIVO_SIN_QT})"
    if QApplication.instance() is not None:
        return True, ""
    return probar()


def gui_disponible() -> Tuple[bool, str]:
    """comprobar_gui() con el resultado guardado para toda la sesion."""
    global _estado_gui
    if _estado_gui is None or not _estado_gui[0]:
        # Un fallo se reintenta: el usuario puede haber instalado PySide6 o
        # arrancado el entorno grafico; un acierto ya no hace falta repetirlo.
        _estado_gui = comprobar_gui()
    return _estado_gui


def aplicacion():
    """La QApplication del proceso; se crea la primera vez y se reutiliza."""
    global _aplicacion
    existente = QApplication.instance()
    if existente is not None:
        _aplicacion = existente
        return existente
    # Los avisos internos de la plataforma (Wayland, X11) ensucian la
    # terminal sin aportar nada al usuario.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.*=false")
    _aplicacion = QApplication([sys.argv[0] if sys.argv else "rag_mini"])
    _aplicacion.setQuitOnLastWindowClosed(False)
    return _aplicacion


def leer_archivo_texto(ruta: Path) -> str:
    """Lee un .txt o .md: UTF-8 (sin BOM) y, si falla, Latin-1."""
    datos = Path(ruta).read_bytes()
    try:
        return datos.decode("utf-8-sig")
    except UnicodeDecodeError:
        return datos.decode("latin-1")


# ============================================================
# VENTANA
# ============================================================

if QT_DISPONIBLE:

    class VentanaPrompt(QDialog):
        """Dialogo modal con el contexto opcional arriba y la pregunta abajo."""

        def __init__(self, contexto: str = "", conservar: bool = True, num_ctx: int = 16384,
                     fraccion_aviso: float = 0.85, carpeta_inicial: Optional[Path] = None,
                     parent=None) -> None:
            super().__init__(parent)
            self.setWindowTitle(TITULO_VENTANA)
            self.setModal(True)
            self.resize(860, 660)
            self.num_ctx = num_ctx
            self.limite_tokens = int(num_ctx * fraccion_aviso)
            self.carpeta_inicial = str(carpeta_inicial or Path.home())
            self.resultado: Optional[ResultadoVentana] = None
            # Se sustituye en los tests para no abrir el cuadro de aviso.
            self.confirmar_exceso: Callable[[int], bool] = self._preguntar_exceso

            # ----- Contexto -----
            panel_contexto = QWidget()
            disposicion_contexto = QVBoxLayout(panel_contexto)
            disposicion_contexto.setContentsMargins(0, 0, 0, 0)
            cabecera = QHBoxLayout()
            cabecera.addWidget(QLabel("<b>Contexto (opcional)</b>"))
            self.indicador = QLabel()
            cabecera.addWidget(self.indicador)
            cabecera.addStretch(1)
            self.contador = QLabel()
            cabecera.addWidget(self.contador)
            self.boton_cargar = QPushButton("Cargar .txt/.md")
            self.boton_cargar.setAutoDefault(False)
            self.boton_cargar.clicked.connect(self.cargar_archivo)
            cabecera.addWidget(self.boton_cargar)
            self.boton_limpiar = QPushButton("Limpiar")
            self.boton_limpiar.setAutoDefault(False)
            self.boton_limpiar.clicked.connect(self.limpiar_contexto)
            cabecera.addWidget(self.boton_limpiar)
            disposicion_contexto.addLayout(cabecera)

            self.texto_contexto = QPlainTextEdit()
            self.texto_contexto.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
            self.texto_contexto.setPlaceholderText(
                "Pegue aqui un documento, notas o codigo de referencia. Se adjuntara tal cual "
                "al prompt; el prompt se genera solo a partir de la pregunta.")
            self.texto_contexto.setPlainText(contexto)
            self.texto_contexto.textChanged.connect(self._actualizar_contador)
            disposicion_contexto.addWidget(self.texto_contexto, 1)

            self.casilla_conservar = QCheckBox("Conservar para la siguiente pregunta")
            self.casilla_conservar.setChecked(conservar)
            self.casilla_conservar.setToolTip(
                "El contexto se guarda solo en memoria mientras dure esta sesion.")
            disposicion_contexto.addWidget(self.casilla_conservar)

            # ----- Pregunta -----
            panel_pregunta = QWidget()
            disposicion_pregunta = QVBoxLayout(panel_pregunta)
            disposicion_pregunta.setContentsMargins(0, 0, 0, 0)
            disposicion_pregunta.addWidget(QLabel("<b>Pregunta</b>"))
            self.texto_pregunta = QPlainTextEdit()
            self.texto_pregunta.setPlaceholderText(
                "Escriba su peticion. Puede empezar por 'simple' o 'completo' para forzar el "
                "modo.")
            self.texto_pregunta.textChanged.connect(self._ocultar_error)
            disposicion_pregunta.addWidget(self.texto_pregunta, 1)
            self.error = QLabel()
            self.error.setStyleSheet("color: #c62828;")
            self.error.setWordWrap(True)
            self.error.hide()
            disposicion_pregunta.addWidget(self.error)

            divisor = QSplitter(Qt.Orientation.Vertical)
            divisor.addWidget(panel_contexto)
            divisor.addWidget(panel_pregunta)
            divisor.setChildrenCollapsible(False)
            divisor.setSizes([400, 220])

            # ----- Botones -----
            botones = QHBoxLayout()
            botones.addStretch(1)
            self.boton_cancelar = QPushButton("Cancelar")
            self.boton_cancelar.setAutoDefault(False)
            self.boton_cancelar.clicked.connect(self.reject)
            botones.addWidget(self.boton_cancelar)
            self.boton_enviar = QPushButton("Enviar")
            self.boton_enviar.setToolTip("Ctrl+Enter")
            self.boton_enviar.setAutoDefault(False)
            self.boton_enviar.clicked.connect(self.enviar)
            botones.addWidget(self.boton_enviar)

            principal = QVBoxLayout(self)
            principal.addWidget(divisor, 1)
            principal.addLayout(botones)

            # Ctrl+Enter envia desde cualquier campo (Return del teclado
            # principal y Enter del numerico). Esc cancela: lo hace QDialog.
            self._atajos = [QShortcut(QKeySequence(secuencia), self, activated=self.enviar)
                            for secuencia in ("Ctrl+Return", "Ctrl+Enter")]

            self._actualizar_contador()
            self.texto_pregunta.setFocus()

        # ----- Contexto -----

        def contexto(self) -> str:
            texto = self.texto_contexto.toPlainText()
            return texto if texto.strip() else ""

        def _actualizar_contador(self) -> None:
            texto = self.texto_contexto.toPlainText()
            caracteres = len(texto)
            tokens = estimar_tokens(texto)
            self.indicador.setText("Contexto activo" if texto.strip() else "Sin contexto")
            self.indicador.setStyleSheet("color: #2e7d32;" if texto.strip() else "color: gray;")
            self.contador.setText(f"{caracteres} caracteres, ~{tokens} tokens")
            self.contador.setStyleSheet("color: #c62828;" if tokens > self.limite_tokens else "")

        def _reemplazar_contexto(self, texto: str) -> None:
            # Con el cursor, en lugar de setPlainText, para que Ctrl+Z deshaga.
            cursor = self.texto_contexto.textCursor()
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(texto)

        def limpiar_contexto(self) -> None:
            self._reemplazar_contexto("")

        def cargar_archivo(self) -> None:
            ruta, _ = QFileDialog.getOpenFileName(
                self, "Cargar contexto", self.carpeta_inicial,
                "Texto (*.txt *.md);;Todos los archivos (*)")
            if ruta:
                self.cargar_ruta(Path(ruta))

        def cargar_ruta(self, ruta: Path) -> bool:
            """Sustituye el contexto por el contenido del archivo."""
            try:
                texto = leer_archivo_texto(ruta)
            except OSError as e:
                QMessageBox.warning(self, "No se pudo leer el archivo",
                                    f"No se pudo leer {ruta}:\n{e}")
                return False
            self._reemplazar_contexto(texto)
            self.carpeta_inicial = str(Path(ruta).parent)
            return True

        # ----- Envio -----

        def _mostrar_error(self, mensaje: str) -> None:
            self.error.setText(mensaje)
            self.error.show()
            self.texto_pregunta.setFocus()

        def _ocultar_error(self) -> None:
            if self.error.isVisible():
                self.error.hide()

        def _preguntar_exceso(self, tokens: int) -> bool:
            caja = QMessageBox(self)
            caja.setIcon(QMessageBox.Icon.Warning)
            caja.setWindowTitle("Texto demasiado largo")
            caja.setText(f"El contexto y la pregunta suman unos {tokens} tokens, cerca o por "
                         f"encima de la ventana configurada ({self.num_ctx} tokens, num_ctx).")
            caja.setInformativeText(
                "El contexto se adjuntara completo al prompt. Una IA con una ventana de ese "
                "tamano podria no leerlo entero. Desea continuar de todos modos?")
            continuar = caja.addButton("Continuar", QMessageBox.ButtonRole.AcceptRole)
            volver = caja.addButton("Volver", QMessageBox.ButtonRole.RejectRole)
            caja.setDefaultButton(volver)
            caja.setEscapeButton(volver)
            caja.exec()
            return caja.clickedButton() is continuar

        def enviar(self) -> None:
            pregunta = self.texto_pregunta.toPlainText().strip()
            if not pregunta:
                self._mostrar_error("Escriba una pregunta antes de enviar.")
                return
            peticion, _ = separar_modo(pregunta)
            if not peticion.strip():
                self._mostrar_error("Escriba que necesita despues de 'simple' o 'completo'.")
                return
            contexto = self.contexto()
            tokens = estimar_tokens(contexto) + estimar_tokens(pregunta)
            if tokens > self.limite_tokens and not self.confirmar_exceso(tokens):
                return
            self.resultado = ResultadoVentana(contexto, pregunta,
                                              self.casilla_conservar.isChecked())
            self.accept()


def pedir_prompt(contexto: str = "", conservar: bool = True, num_ctx: int = 16384,
                 fraccion_aviso: float = 0.85,
                 carpeta_inicial: Optional[Path] = None) -> Optional[ResultadoVentana]:
    """
    Abre la ventana y espera a que se cierre. Devuelve lo enviado, o None si
    el usuario cancelo (boton, Esc, cierre de la ventana o Ctrl+C).
    """
    app = aplicacion()
    ventana = VentanaPrompt(contexto, conservar, num_ctx, fraccion_aviso, carpeta_inicial)

    try:
        anterior = signal.signal(signal.SIGINT, lambda *_: ventana.reject())
    except ValueError:  # fuera del hilo principal no se pueden instalar senales
        anterior = None
    latido = QTimer(ventana)
    latido.timeout.connect(lambda: None)
    latido.start(200)
    try:
        ventana.show()
        ventana.raise_()
        ventana.activateWindow()
        aceptada = ventana.exec() == QDialog.DialogCode.Accepted
        return ventana.resultado if aceptada else None
    finally:
        latido.stop()
        if anterior is not None:
            signal.signal(signal.SIGINT, anterior)
        ventana.hide()
        ventana.deleteLater()
        # Procesa el cierre ya, para que la ventana no quede dibujada
        # mientras el modelo genera.
        app.processEvents()
