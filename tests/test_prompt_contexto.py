"""
Tests del contexto de referencia de /prompt (C1): generador, flujo del
asistente con la ventana simulada, vuelta a la consola y lectura de JSON
antiguos. La ventana real se prueba en test_ventana_prompt.py.
"""

import json
from pathlib import Path
from typing import Dict, List

import pytest

from perfil.gestor import GestorPerfil
from prompts.generador import (CABECERA_CONTEXTO, CABECERA_PROMPT, ESQUEMA_COMPLETO,
                               MODO_COMPLETO, MODO_SIMPLE, TEXTO_CAMPO_CONTEXTO,
                               GeneradorPrompts, a_texto_plano, componer_salida)
from rag import exportar, ventana_prompt
from tests.test_generador import llm_de_prueba

# Un contexto lleno de verbos de construccion y vocabulario tecnico: si se
# colara en la clasificacion, la peticion conceptual pasaria a modo completo.
CONTEXTO = ('  Crea un script en Python, implementa la API y desarrolla el modulo.\n'
            'Linea con "comillas", acentos (camión) y    espacios.\n\n'
            'MARCA_CONTEXTO_UNICA\n')
PREGUNTA = "que es una closure"


class Espia:
    """llm_caller que registra lo que recibe y responde como el modelo de prueba."""

    def __init__(self) -> None:
        self.llamadas: List[Dict] = []

    def __call__(self, prompt, sistema, esquema=None):
        self.llamadas.append({"prompt": prompt, "sistema": sistema, "esquema": esquema})
        return llm_de_prueba(prompt, sistema, esquema)


# ============================================================
# GENERADOR
# ============================================================

class TestGenerador:
    def test_sin_contexto_el_meta_prompt_no_cambia(self):
        antes, ahora = Espia(), Espia()
        GeneradorPrompts(antes).generar(PREGUNTA, "PERFIL")
        GeneradorPrompts(ahora).generar(PREGUNTA, "PERFIL", contexto_referencia="")
        assert antes.llamadas == ahora.llamadas
        assert "contexto de referencia" not in ahora.llamadas[0]["sistema"].lower()

    def test_contexto_solo_de_espacios_cuenta_como_vacio(self):
        espia = Espia()
        datos = GeneradorPrompts(espia).generar(PREGUNTA, contexto_referencia="  \n\t ")
        assert datos["contexto_referencia"] == ""
        assert GeneradorPrompts.AVISO_CONTEXTO not in espia.llamadas[0]["prompt"]

    def test_el_modelo_no_recibe_el_texto_del_contexto(self):
        espia = Espia()
        GeneradorPrompts(espia).generar(PREGUNTA, "PERFIL", contexto_referencia=CONTEXTO)
        llamada = espia.llamadas[0]
        assert "MARCA_CONTEXTO_UNICA" not in llamada["prompt"]
        assert "MARCA_CONTEXTO_UNICA" not in llamada["sistema"]
        assert "Crea un script" not in llamada["prompt"]

    def test_el_modelo_recibe_solo_el_aviso(self):
        sin, con = Espia(), Espia()
        GeneradorPrompts(sin).generar(PREGUNTA, "PERFIL")
        GeneradorPrompts(con).generar(PREGUNTA, "PERFIL", contexto_referencia=CONTEXTO)
        # El meta-prompt es el de siempre con el aviso delante; el sistema no cambia.
        assert con.llamadas[0]["prompt"] == (f"{GeneradorPrompts.AVISO_CONTEXTO}\n\n"
                                             + sin.llamadas[0]["prompt"])
        assert con.llamadas[0]["sistema"] == sin.llamadas[0]["sistema"]

    def test_el_contexto_no_cambia_la_clasificacion(self):
        datos = GeneradorPrompts(Espia()).generar(PREGUNTA, contexto_referencia=CONTEXTO)
        assert datos["_modo"] == MODO_SIMPLE

    ENCARGO = "crea un script en Python que lea un CSV y calcule promedios por columna"

    def test_json_con_contexto_literal(self):
        datos = GeneradorPrompts(Espia()).generar(self.ENCARGO, contexto_referencia=CONTEXTO)
        assert datos["contexto_referencia"] == CONTEXTO
        assert datos["_modo"] == MODO_COMPLETO

    def test_campo_contexto_lo_rellena_el_codigo_si_hay_contexto(self):
        espia = Espia()
        datos = GeneradorPrompts(espia).generar(self.ENCARGO, contexto_referencia=CONTEXTO)
        esquema = espia.llamadas[0]["esquema"]
        assert "contexto" not in esquema["properties"]
        assert "contexto" not in esquema["required"]
        assert '"contexto"' not in espia.llamadas[0]["prompt"]
        # Aunque el modelo lo devuelva, se sustituye por la remision fija.
        assert datos["contexto"] == TEXTO_CAMPO_CONTEXTO
        assert list(datos)[:3] == list(ESQUEMA_COMPLETO)[:3]

    def test_campo_contexto_es_del_modelo_sin_contexto(self):
        espia = Espia()
        datos = GeneradorPrompts(espia).generar(self.ENCARGO)
        assert "contexto" in espia.llamadas[0]["esquema"]["properties"]
        assert datos["contexto"] == "Consulta conceptual"

    def test_respaldo_con_contexto(self):
        datos = GeneradorPrompts(lambda *a: "no es json").generar(
            self.ENCARGO, contexto_referencia=CONTEXTO)
        assert datos["tarea"] == self.ENCARGO
        assert datos["contexto"] == TEXTO_CAMPO_CONTEXTO
        assert datos["contexto_referencia"] == CONTEXTO

    def test_el_contexto_no_entra_en_el_texto_plano(self):
        datos = GeneradorPrompts(Espia()).generar(PREGUNTA, contexto_referencia=CONTEXTO)
        texto = a_texto_plano(datos)
        assert "MARCA_CONTEXTO_UNICA" not in texto
        assert "CONTEXTO REFERENCIA" not in texto


class TestComponerSalida:
    def test_sin_contexto_identica(self):
        assert componer_salida("PROMPT\n===\n", "") == "PROMPT\n===\n"
        assert componer_salida("PROMPT\n===\n", "   \n") == "PROMPT\n===\n"

    def test_dos_bloques_con_el_contexto_tal_cual(self):
        salida = componer_salida("PROMPT\nTAREA:\n  x\n", CONTEXTO)
        assert salida == (f"{CABECERA_CONTEXTO}\n{CONTEXTO}\n{CABECERA_PROMPT}\n"
                          "PROMPT\nTAREA:\n  x\n")

    def test_contexto_sin_salto_final(self):
        salida = componer_salida("P\n", "linea unica")
        assert salida == f"{CABECERA_CONTEXTO}\nlinea unica\n\n{CABECERA_PROMPT}\nP\n"


# ============================================================
# ASISTENTE
# ============================================================

@pytest.fixture
def salida() -> List[str]:
    return []


@pytest.fixture
def asistente(config, cliente, tmp_path, salida, monkeypatch):
    from rag.asistente import Asistente
    perfil = GestorPerfil(tmp_path / "p.db")
    a = Asistente(config, cliente, escribir=salida.append, perfil=perfil)
    a.espia = Espia()
    a.generador_prompts = GeneradorPrompts(a.espia)
    # Ninguna prueba debe abrir una ventana real por accidente.
    monkeypatch.setattr(ventana_prompt, "pedir_prompt", _prohibido)
    yield a
    perfil.cerrar()


def _prohibido(*_a, **_k):
    raise AssertionError("no debia abrirse la ventana")


def _ventana(monkeypatch, respuestas):
    """Simula la ventana: devuelve las respuestas en orden y guarda lo recibido."""
    recibido: List[Dict] = []
    pendientes = list(respuestas)

    def falsa(**kwargs):
        recibido.append(kwargs)
        return pendientes.pop(0)

    monkeypatch.setattr(ventana_prompt, "gui_disponible", lambda: (True, ""))
    monkeypatch.setattr(ventana_prompt, "pedir_prompt", falsa)
    return recibido


def _archivos(asistente, extension):
    return sorted(Path(asistente.config.ruta_respuestas).glob(f"prompt_*.{extension}"))


class TestAsistente:
    def test_prompt_con_texto_igual_que_antes(self, asistente, salida):
        asistente.cmd_prompt(PREGUNTA)
        datos = json.loads(_archivos(asistente, "json")[0].read_text("utf-8"))
        txt = _archivos(asistente, "txt")[0].read_text("utf-8")
        esperado = dict(datos)
        esperado.pop("contexto_referencia")
        assert datos["contexto_referencia"] == ""
        assert txt == a_texto_plano(esperado)
        assert CABECERA_CONTEXTO not in "\n".join(salida)
        assert datos["peticion_original"] == PREGUNTA

    def test_ventana_con_contexto(self, asistente, salida, monkeypatch):
        _ventana(monkeypatch, [ventana_prompt.ResultadoVentana(CONTEXTO, PREGUNTA, True)])
        consultas = []
        construir = asistente.selector.construir

        def construir_espia(destino, consulta=None, **k):
            consultas.append(consulta)
            return construir(destino, consulta=consulta, **k)

        monkeypatch.setattr(asistente.selector, "construir", construir_espia)
        asistente.cmd_prompt("")

        datos = json.loads(_archivos(asistente, "json")[0].read_text("utf-8"))
        txt = _archivos(asistente, "txt")[0].read_text("utf-8")
        assert datos["contexto_referencia"] == CONTEXTO
        assert datos["peticion_original"] == PREGUNTA
        assert txt == componer_salida(a_texto_plano(datos), CONTEXTO)
        assert txt.startswith(f"{CABECERA_CONTEXTO}\n{CONTEXTO}")
        assert txt in "\n".join(salida)
        # El perfil se elige solo con la pregunta.
        assert consultas == [PREGUNTA]
        assert asistente.ultima_respuesta == txt

    def test_ventana_sin_contexto(self, asistente, salida, monkeypatch):
        _ventana(monkeypatch, [ventana_prompt.ResultadoVentana("", PREGUNTA, True)])
        asistente.cmd_prompt("")
        datos = json.loads(_archivos(asistente, "json")[0].read_text("utf-8"))
        txt = _archivos(asistente, "txt")[0].read_text("utf-8")
        assert datos["contexto_referencia"] == ""
        assert CABECERA_CONTEXTO not in txt and CABECERA_PROMPT not in txt

    def test_ventana_respeta_selector_de_modo(self, asistente, monkeypatch):
        _ventana(monkeypatch, [ventana_prompt.ResultadoVentana(
            "", "completo el informe trimestral de ventas por region", True)])
        asistente.cmd_prompt("")
        datos = json.loads(_archivos(asistente, "json")[0].read_text("utf-8"))
        assert datos["peticion_original"] == "completo el informe trimestral de ventas por region"

    def test_cancelar_no_genera_ni_guarda(self, asistente, salida, monkeypatch):
        _ventana(monkeypatch, [None])
        asistente.cmd_prompt("")
        assert _archivos(asistente, "json") == [] and _archivos(asistente, "txt") == []
        assert asistente.espia.llamadas == []
        assert any("cancelado" in s for s in salida)
        assert asistente.ultima_respuesta is None

    def test_conservar_precarga_el_contexto(self, asistente, monkeypatch):
        R = ventana_prompt.ResultadoVentana
        recibido = _ventana(monkeypatch, [R(CONTEXTO, PREGUNTA, True),
                                          R(CONTEXTO, "que es un decorador", False),
                                          None])
        asistente.cmd_prompt("")
        asistente.cmd_prompt("")
        asistente.cmd_prompt("")
        assert recibido[0]["contexto"] == "" and recibido[0]["conservar"] is True
        assert recibido[1]["contexto"] == CONTEXTO
        # Con la casilla desmarcada, la siguiente vez llega vacio y desmarcada.
        assert recibido[2]["contexto"] == "" and recibido[2]["conservar"] is False

    def test_cancelar_mantiene_el_contexto_conservado(self, asistente, monkeypatch):
        R = ventana_prompt.ResultadoVentana
        recibido = _ventana(monkeypatch, [R(CONTEXTO, PREGUNTA, True), None, None])
        for _ in range(3):
            asistente.cmd_prompt("")
        assert recibido[2]["contexto"] == CONTEXTO

    def test_ventana_recibe_num_ctx(self, asistente, monkeypatch):
        recibido = _ventana(monkeypatch, [None])
        asistente.cmd_prompt("")
        assert recibido[0]["num_ctx"] == asistente.config.num_ctx
        assert recibido[0]["fraccion_aviso"] == asistente.config.aviso_contexto

    def test_el_contexto_no_llega_al_perfil(self, asistente, monkeypatch, tmp_path):
        _ventana(monkeypatch, [ventana_prompt.ResultadoVentana(CONTEXTO, PREGUNTA, True)])
        asistente.cmd_prompt("")
        asistente.perfil.conn.commit()
        volcado = "\n".join(asistente.perfil.conn.iterdump())
        assert "MARCA_CONTEXTO_UNICA" not in volcado
        assert asistente._mensajes_sin_extraer == []

    def test_fallo_de_la_ventana_no_rompe_la_sesion(self, asistente, salida, monkeypatch):
        def rota(**_k):
            raise RuntimeError("se rompio")
        monkeypatch.setattr(ventana_prompt, "gui_disponible", lambda: (True, ""))
        monkeypatch.setattr(ventana_prompt, "pedir_prompt", rota)
        asistente.cmd_prompt("")
        assert any("fallo" in s for s in salida)
        assert _archivos(asistente, "json") == []


class TestSinEntornoGrafico:
    def _sin_gui(self, asistente, monkeypatch, lineas):
        monkeypatch.setattr(ventana_prompt, "gui_disponible",
                            lambda: (False, "no hay entorno grafico"))
        pendientes = list(lineas)
        asistente.leer = lambda _indicador: pendientes.pop(0)

    def test_vuelve_a_la_consola(self, asistente, salida, monkeypatch):
        self._sin_gui(asistente, monkeypatch, [PREGUNTA])
        asistente.cmd_prompt("")
        assert any("no hay entorno grafico" in s for s in salida)
        datos = json.loads(_archivos(asistente, "json")[0].read_text("utf-8"))
        assert datos["peticion_original"] == PREGUNTA and datos["contexto_referencia"] == ""

    def test_linea_vacia_cancela(self, asistente, salida, monkeypatch):
        self._sin_gui(asistente, monkeypatch, [""])
        asistente.cmd_prompt("")
        assert _archivos(asistente, "json") == []
        assert any("cancelado" in s for s in salida)

    def test_ctrl_d_cancela(self, asistente, salida, monkeypatch):
        monkeypatch.setattr(ventana_prompt, "gui_disponible", lambda: (False, "x"))

        def eof(_):
            raise EOFError
        asistente.leer = eof
        asistente.cmd_prompt("")
        assert _archivos(asistente, "json") == []


class TestComprobarGui:
    def test_sin_display(self):
        ok, motivo = ventana_prompt.comprobar_gui(entorno={}, probar=_prohibido)
        assert not ok and "DISPLAY" in motivo

    def test_sin_pyside(self):
        ok, motivo = ventana_prompt.comprobar_gui(entorno={"DISPLAY": ":0"}, probar=_prohibido,
                                                  qt_disponible=False)
        assert not ok and "PySide6" in motivo

    def test_offscreen_sin_display_es_valido(self):
        ok, _ = ventana_prompt.comprobar_gui(entorno={"QT_QPA_PLATFORM": "offscreen"},
                                             probar=lambda: (True, ""),
                                             qt_disponible=True)
        assert ok

    def test_fallo_de_la_plataforma(self):
        if ventana_prompt.QT_DISPONIBLE and ventana_prompt.QApplication.instance() is not None:
            pytest.skip("ya hay una QApplication en este proceso; no se prueba la plataforma")
        ok, motivo = ventana_prompt.comprobar_gui(
            entorno={"WAYLAND_DISPLAY": "wayland-1"}, qt_disponible=True,
            probar=lambda: (False, "Qt no pudo abrir la plataforma grafica: x"))
        assert not ok and "plataforma" in motivo

    def test_prueba_real_en_subproceso(self, monkeypatch):
        if not ventana_prompt.QT_DISPONIBLE:
            pytest.skip("PySide6 no esta instalado")
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        assert ventana_prompt._probar_plataforma() == (True, "")

    def test_estimar_tokens(self):
        assert ventana_prompt.estimar_tokens("") == 0
        assert ventana_prompt.estimar_tokens("abcd") == 1
        assert ventana_prompt.estimar_tokens("abcde") == 2


# ============================================================
# JSON ANTIGUOS
# ============================================================

ANTIGUO = {
    "rol": "Profesor universitario", "tarea": "Revisar el documento",
    "contexto": "Campo que rellena el modelo", "requisitos": ["uno"],
    "peticion_original": "revisa mi proyecto", "_modo": "completo",
}


class TestJsonAntiguo:
    def test_lee_json_sin_la_clave_nueva(self, tmp_path):
        ruta = tmp_path / "prompt_antiguo.json"
        ruta.write_text(json.dumps(ANTIGUO, ensure_ascii=False, indent=2), encoding="utf-8")
        datos = exportar.leer_prompt_json(ruta)
        assert datos["contexto_referencia"] == ""
        assert {k: v for k, v in datos.items() if k != "contexto_referencia"} == ANTIGUO
        assert datos["contexto"] == "Campo que rellena el modelo"

    def test_lee_json_nuevo_sin_cambios(self, asistente, monkeypatch):
        _ventana(monkeypatch, [ventana_prompt.ResultadoVentana(CONTEXTO, PREGUNTA, True)])
        asistente.cmd_prompt("")
        ruta = _archivos(asistente, "json")[0]
        assert exportar.leer_prompt_json(ruta) == json.loads(ruta.read_text("utf-8"))

    def test_el_texto_plano_de_un_json_antiguo_no_cambia(self):
        # El texto que se regeneraria a partir de un JSON antiguo es el mismo
        # con o sin la clave nueva vacia.
        assert a_texto_plano(dict(ANTIGUO, contexto_referencia="")) == a_texto_plano(ANTIGUO)

    def test_rechaza_lo_que_no_es_un_objeto(self, tmp_path):
        ruta = tmp_path / "lista.json"
        ruta.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError):
            exportar.leer_prompt_json(ruta)

    def test_archivos_reales_de_la_carpeta_respuestas(self):
        carpeta = Path(__file__).resolve().parent.parent / "respuestas"
        reales = sorted(carpeta.glob("prompt_*.json"))
        if not reales:
            pytest.skip("no hay prompts guardados en respuestas/")
        for ruta in reales:
            datos = exportar.leer_prompt_json(ruta)
            assert "contexto_referencia" in datos and "peticion_original" in datos
