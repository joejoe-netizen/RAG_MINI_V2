"""
Tests de la ventana real de /prompt, sin pantalla (QT_QPA_PLATFORM=offscreen).
Se omiten si PySide6 no esta instalado.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from rag import ventana_prompt  # noqa: E402
from rag.ventana_prompt import TITULO_VENTANA, ResultadoVentana, VentanaPrompt  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return ventana_prompt.aplicacion()


@pytest.fixture
def ventana(app):
    v = VentanaPrompt(num_ctx=2048, fraccion_aviso=0.85)
    v.show()
    # Los atajos de teclado solo actuan sobre la ventana activa.
    v.activateWindow()
    QTest.qWaitForWindowActive(v)
    yield v
    v.close()
    v.deleteLater()


def _escribir(campo, texto):
    campo.setPlainText(texto)


def test_una_sola_qapplication(app):
    assert ventana_prompt.aplicacion() is app is QApplication.instance()


def test_titulo_y_estado_inicial(ventana):
    assert ventana.windowTitle() == TITULO_VENTANA
    assert ventana.indicador.text() == "Sin contexto"
    assert ventana.contador.text() == "0 caracteres, ~0 tokens"
    assert ventana.casilla_conservar.isChecked()
    from PySide6.QtGui import QFontDatabase
    fija = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    assert ventana.texto_contexto.font().family() == fija.family()


def test_indicador_y_contador(ventana):
    _escribir(ventana.texto_contexto, "abcdefghi")
    assert ventana.indicador.text() == "Contexto activo"
    assert ventana.contador.text() == "9 caracteres, ~3 tokens"
    _escribir(ventana.texto_contexto, "   ")
    assert ventana.indicador.text() == "Sin contexto"


def test_limpiar_se_puede_deshacer(ventana):
    _escribir(ventana.texto_contexto, "texto de referencia")
    ventana.boton_limpiar.click()
    assert ventana.texto_contexto.toPlainText() == ""
    ventana.texto_contexto.undo()
    assert ventana.texto_contexto.toPlainText() == "texto de referencia"


def test_precarga_contexto_y_casilla(app):
    v = VentanaPrompt(contexto="previo", conservar=False)
    assert v.texto_contexto.toPlainText() == "previo"
    assert not v.casilla_conservar.isChecked()
    assert v.indicador.text() == "Contexto activo"


def test_pregunta_vacia_muestra_error_y_no_envia(ventana):
    _escribir(ventana.texto_contexto, "algo de contexto")
    _escribir(ventana.texto_pregunta, "   \n ")
    ventana.boton_enviar.click()
    assert ventana.resultado is None
    assert ventana.isVisible()
    assert not ventana.error.isHidden() and "pregunta" in ventana.error.text()
    # Al escribir, el error desaparece.
    _escribir(ventana.texto_pregunta, "q")
    assert ventana.error.isHidden()


def test_solo_selector_de_modo_es_error(ventana):
    _escribir(ventana.texto_pregunta, "completo")
    ventana.boton_enviar.click()
    assert ventana.resultado is None and not ventana.error.isHidden()


def test_enviar_devuelve_contexto_literal(ventana):
    contexto = "  linea 1\n\tlinea 2  \n"
    _escribir(ventana.texto_contexto, contexto)
    _escribir(ventana.texto_pregunta, "  que es una closure \n")
    ventana.boton_enviar.click()
    assert ventana.result() == QDialog.DialogCode.Accepted
    assert ventana.resultado == ResultadoVentana(contexto, "que es una closure", True)


def test_contexto_de_espacios_se_envia_vacio(ventana):
    _escribir(ventana.texto_contexto, " \n ")
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.boton_enviar.click()
    assert ventana.resultado.contexto == ""


def test_ctrl_enter_envia(ventana):
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.texto_pregunta.setFocus()
    QTest.keyClick(ventana.texto_pregunta, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert ventana.resultado is not None
    assert ventana.texto_pregunta.toPlainText() == "pregunta"  # sin salto de linea anadido


def test_ctrl_enter_desde_el_contexto(ventana):
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.texto_contexto.setFocus()
    QTest.keyClick(ventana.texto_contexto, Qt.Key.Key_Enter,
                   Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.KeypadModifier)
    assert ventana.resultado is not None


def test_esc_cancela(ventana):
    _escribir(ventana.texto_pregunta, "pregunta")
    QTest.keyClick(ventana.texto_pregunta, Qt.Key.Key_Escape)
    assert ventana.result() == QDialog.DialogCode.Rejected
    assert ventana.resultado is None


def test_cancelar(ventana):
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.boton_cancelar.click()
    assert ventana.result() == QDialog.DialogCode.Rejected
    assert ventana.resultado is None


def test_aviso_de_num_ctx_permite_volver(ventana):
    avisos = []
    ventana.confirmar_exceso = lambda tokens: avisos.append(tokens) or False
    # 2048 * 0.85 = 1740 tokens de limite, unos 6960 caracteres.
    _escribir(ventana.texto_contexto, "x" * 8000)
    _escribir(ventana.texto_pregunta, "pregunta")
    assert "color: #c62828" in ventana.contador.styleSheet()
    ventana.boton_enviar.click()
    assert avisos == [2000 + 2]
    assert ventana.resultado is None and ventana.isVisible()


def test_aviso_de_num_ctx_permite_continuar(ventana):
    ventana.confirmar_exceso = lambda tokens: True
    _escribir(ventana.texto_contexto, "x" * 8000)
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.boton_enviar.click()
    assert ventana.resultado is not None and len(ventana.resultado.contexto) == 8000


def test_sin_exceso_no_hay_aviso(ventana):
    ventana.confirmar_exceso = lambda tokens: pytest.fail("no debia avisar")
    _escribir(ventana.texto_contexto, "x" * 100)
    _escribir(ventana.texto_pregunta, "pregunta")
    ventana.boton_enviar.click()
    assert ventana.resultado is not None


def test_cuadro_de_aviso_real(ventana):
    # Pulsa 'Volver' en el cuadro real en cuanto aparezca.
    def pulsar_volver():
        caja = QApplication.activeModalWidget()
        for boton in caja.buttons():
            if boton.text() == "Volver":
                boton.click()
    QTimer.singleShot(50, pulsar_volver)
    assert ventana._preguntar_exceso(5000) is False


def test_cargar_archivo(ventana, tmp_path):
    ruta = tmp_path / "notas.md"
    contenido = "# Titulo\n\ncamión  con  espacios\n"
    ruta.write_bytes(b"\xef\xbb\xbf" + contenido.encode("utf-8"))
    assert ventana.cargar_ruta(ruta)
    assert ventana.texto_contexto.toPlainText() == contenido
    assert ventana.carpeta_inicial == str(tmp_path)


def test_cargar_archivo_latin1(ventana, tmp_path):
    ruta = tmp_path / "viejo.txt"
    ruta.write_bytes("camión".encode("latin-1"))
    assert ventana.cargar_ruta(ruta)
    assert ventana.texto_contexto.toPlainText() == "camión"


def _al_abrir(accion):
    """Ejecuta 'accion' sobre la ventana modal en cuanto se abra."""
    def intentar():
        ventana = QApplication.activeModalWidget()
        if isinstance(ventana, VentanaPrompt):
            accion(ventana)
        else:
            QTimer.singleShot(20, intentar)
    QTimer.singleShot(20, intentar)


def test_pedir_prompt_cancelar(app):
    _al_abrir(lambda v: v.reject())
    assert ventana_prompt.pedir_prompt() is None


def test_pedir_prompt_enviar_y_reutilizar_la_aplicacion(app):
    def rellenar(v):
        assert v.texto_contexto.toPlainText() == "conservado"
        v.texto_pregunta.setPlainText("que es un decorador")
        v.enviar()
    _al_abrir(rellenar)
    resultado = ventana_prompt.pedir_prompt(contexto="conservado")
    assert resultado == ResultadoVentana("conservado", "que es un decorador", True)
    # Una segunda apertura funciona con la misma QApplication.
    _al_abrir(lambda v: v.reject())
    assert ventana_prompt.pedir_prompt() is None
    assert QApplication.instance() is app


def test_pedir_prompt_restaura_ctrl_c(app):
    import signal
    anterior = signal.getsignal(signal.SIGINT)
    _al_abrir(lambda v: v.reject())
    ventana_prompt.pedir_prompt()
    assert signal.getsignal(signal.SIGINT) is anterior


def test_ctrl_c_cancela_la_ventana(app):
    import signal

    def interrumpir(_v):
        signal.raise_signal(signal.SIGINT)
    _al_abrir(interrumpir)
    assert ventana_prompt.pedir_prompt() is None
