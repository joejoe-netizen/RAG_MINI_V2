"""
Tests de la salida por voz (rag/voz.py) con dobles de motor y reproductor.

Ninguno produce sonido ni carga un modelo: conftest.sin_audio_real bloquea
aplay y MotorPiper.cargar. Las pruebas del reproductor usan 'cat' y 'sleep'
como procesos sustitutos de aplay.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rag import voz as modulo_voz
from rag.asistente import Asistente
from rag.cli import interpretar
from rag.config import Config
from rag.voz import (ErrorPlazo, LimpiadorVoz, MAX_FRASE, ReproductorAplay, Voz,
                     comando_aplay, crear_voz, diagnosticar)
from tests.simulador import OllamaFalso
from rag.ollama_cliente import ClienteOllama


# ============================================================
# DOBLES
# ============================================================

class MotorFalso:
    """Devuelve el texto codificado como 'audio'. 'bloqueo' retiene la sintesis."""

    def __init__(self, frecuencia: int = 16000, bloqueo: threading.Event = None) -> None:
        self.frecuencia = frecuencia
        self.bloqueo = bloqueo
        self.pedidas = []

    def sintetizar(self, texto):
        self.pedidas.append(texto)
        if self.bloqueo is not None:
            self.bloqueo.wait(5)
        yield texto.encode("utf-8")


class ReproductorFalso:
    """Registra lo escrito. Tras terminar() sigue 'sonando' hasta que fin=True."""

    def __init__(self, frecuencia: int, fallo: Exception = None) -> None:
        self.frecuencia = frecuencia
        self.fallo = fallo
        self.audio = []
        self.silencio = None
        self.terminado = False
        self.detenido = False
        self.fin = False

    def escribir(self, datos, plazo, cancelado):
        if self.fallo is not None:
            raise self.fallo
        if self.detenido:
            raise BrokenPipeError
        self.audio.append(datos)
        return True

    def terminar(self, silencio, plazo, cancelado):
        self.silencio = silencio
        self.terminado = True

    def detener(self):
        self.detenido = True

    def sonando(self):
        return not (self.detenido or self.fin)

    def texto(self) -> str:
        return "|".join(a.decode("utf-8") for a in self.audio)


def crear(motor=None, fallo=None, activa=True):
    motor = motor or MotorFalso()
    reproductores = []

    def abrir(frecuencia):
        reproductores.append(ReproductorFalso(frecuencia, fallo))
        return reproductores[-1]

    return Voz(lambda: motor, abrir, activa=activa), reproductores, motor


def esperar_que(condicion, timeout=2.0):
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        if condicion():
            return True
        time.sleep(0.005)
    return condicion()


def leer(trozos):
    limpiador = LimpiadorVoz()
    frases = []
    for trozo in trozos:
        frases += limpiador.agregar(trozo)
    return frases + limpiador.cerrar()


# ============================================================
# LIMPIEZA Y SEGMENTACION
# ============================================================

MUESTRA = """## Resumen de **Python**

El Sr. Perez vive en EE. UU. desde 2020, etc. y usa Python 3.13.1 con pi = 3.14. Va bien [1].

- Punto con [enlace](https://python.org) y `num_ctx`.
- Segundo punto \U0001F680 sin punto final
1. Ver https://ejemplo.com/a.b para mas.

| col | col2 |
|-----|------|
| a | b |

```python
print("no leer")
```

> Nota: dato [Archivo: apuntes/redes.pdf, p. 3]. Final sin puntuacion"""

ESPERADO = [
    "Resumen de Python",
    "El Sr. Perez vive en EE. UU. desde 2020, etc. y usa Python 3.13.1 con pi = 3.14.",
    "Va bien.",
    "Punto con enlace y num_ctx.",
    "Segundo punto sin punto final",
    "Ver para mas.",
    "Nota: dato.",
    "Final sin puntuacion",
]


class TestLimpieza:
    @pytest.mark.parametrize("tamano", [len(MUESTRA), 1, 2, 3, 7, 50])
    def test_misma_salida_con_cualquier_troceado(self, tamano):
        trozos = [MUESTRA[i:i + tamano] for i in range(0, len(MUESTRA), tamano)]
        assert leer(trozos) == ESPERADO

    def test_marcas_partidas_entre_trozos(self):
        assert leer(["**neg", "rita** con [", "1", "] cita. ", "Fin."]) == \
            ["negrita con cita.", "Fin."]

    def test_enlace_partido_conserva_solo_el_texto(self):
        assert leer(["Vea [la doc", "umentacion](https://ex", "ample.com/a) ya. "]) == \
            ["Vea la documentacion ya."]

    def test_bloque_de_codigo_completo_se_omite(self):
        assert leer(["Antes.\n```python\nx = 1. Y mas\n```\nDespues."]) == ["Antes.", "Despues."]

    def test_valla_partida_entre_trozos(self):
        assert leer(["Hola.\n`", "``py\nx = 1. Y\n", "``", "`\nAdios."]) == ["Hola.", "Adios."]

    def test_bloque_sin_cerrar_se_descarta(self):
        assert leer(["Texto.\n```py\nprint('x')\nsigue el codigo. Otra"]) == ["Texto."]

    def test_tabla_se_omite(self):
        assert leer(["Tabla:\n| a | b |\n|---|---|\n| 1 | 2 |\nFin."]) == ["Tabla:", "Fin."]

    def test_encabezados_listas_y_enfasis(self):
        texto = "# Titulo\n* uno *importante*\n2) dos __fuerte__\n> cita ~~tachada~~\n---\n"
        assert leer([texto]) == ["Titulo", "uno importante", "dos fuerte", "cita tachada"]

    @pytest.mark.parametrize("frase", [
        "El Sr. Gomez llego tarde.",
        "Vive en EE. UU. desde hace anos.",
        "Frutas, verduras, etc. Y otras cosas.",
        "Vea la p. 3 del manual.",
        "La Dra. Ruiz y el Lic. Soto hablaron.",
        "J. R. R. Tolkien escribio mucho.",
    ])
    def test_no_corta_en_abreviaturas(self, frase):
        assert leer([frase]) == [frase]

    def test_no_corta_en_decimales_ni_versiones(self):
        assert leer(["Pi vale 3.14 y la version 1.2.3 salio. Python 3.13 tambien."]) == \
            ["Pi vale 3.14 y la version 1.2.3 salio.", "Python 3.13 tambien."]

    def test_minuscula_tras_punto_no_corta(self):
        assert leer(["Es aprox. tres veces mayor. Fin."]) == ["Es aprox. tres veces mayor.", "Fin."]

    def test_citas_entre_corchetes(self):
        assert leer(["Dato uno [1]. Dato dos [2][3]. Otro [Archivo: a.pdf, p. 3]."]) == \
            ["Dato uno.", "Dato dos.", "Otro."]

    def test_url_y_emojis(self):
        assert leer(["Mire https://ej.com/x?a=1 ahora ✅\U0001F600. Listo."]) == \
            ["Mire ahora.", "Listo."]

    def test_ultimo_fragmento_sin_puntuacion(self):
        limpiador = LimpiadorVoz()
        assert limpiador.agregar("Hola. Esto no termina") == ["Hola."]
        assert limpiador.cerrar() == ["Esto no termina"]

    def test_espera_a_la_siguiente_letra_para_cortar(self):
        limpiador = LimpiadorVoz()
        assert limpiador.agregar("Uno. ") == []
        assert limpiador.agregar("Dos") == ["Uno."]

    def test_interrogacion_y_exclamacion(self):
        assert leer(["¿Que es? ¡Esto! Bien."]) == ["¿Que es?", "¡Esto!", "Bien."]

    def test_frase_larga_se_parte_en_una_pausa(self):
        texto = "Esta parte inicial es bastante larga y descriptiva, " * 8
        limpiador = LimpiadorVoz()
        antes = limpiador.agregar(texto)
        # Empieza a leerse antes de que termine el stream, cortada en una coma.
        assert antes and all(len(f) <= MAX_FRASE for f in antes)
        assert all(f.endswith(",") for f in antes)
        resto = limpiador.cerrar()
        assert resto
        assert " ".join(antes + resto) == " ".join(texto.split())

    def test_solo_codigo_no_produce_frases(self):
        assert leer(["```\nx = 1\n```\n"]) == []


# ============================================================
# COLA, HILO E INTERRUPCION
# ============================================================

class TestVoz:
    def test_empieza_antes_de_terminar_la_respuesta(self):
        voz, reproductores, _ = crear()
        voz.iniciar_respuesta()
        voz.recibir("Primera frase. Segun")
        assert esperar_que(lambda: reproductores and reproductores[0].audio)
        assert reproductores[0].texto() == "Primera frase."
        assert not reproductores[0].terminado
        voz.recibir("da frase")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert reproductores[0].texto() == "Primera frase.|Segunda frase"
        voz.cerrar()

    def test_frecuencia_del_motor_y_silencio_final(self):
        voz, reproductores, _ = crear(MotorFalso(frecuencia=16000))
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert len(reproductores) == 1
        assert reproductores[0].frecuencia == 16000
        assert reproductores[0].terminado and not reproductores[0].detenido
        assert reproductores[0].silencio == bytes(16000)    # 0,5 s a 16 bits mono
        voz.cerrar()

    def test_un_reproductor_por_respuesta(self):
        voz, reproductores, _ = crear()
        for _ in range(2):
            voz.iniciar_respuesta()
            voz.recibir("Una. Dos. Tres.")
            voz.terminar_respuesta()
            assert voz.esperar()
        assert len(reproductores) == 2
        assert all(r.texto() == "Una.|Dos.|Tres." for r in reproductores)
        voz.cerrar()

    def test_callback_no_bloquea_aunque_la_sintesis_si(self):
        bloqueo = threading.Event()
        voz, reproductores, motor = crear(MotorFalso(bloqueo=bloqueo))
        voz.iniciar_respuesta()
        inicio = time.perf_counter()
        for n in range(200):
            voz.recibir(f"Frase numero {n}. ")
        voz.terminar_respuesta()
        assert time.perf_counter() - inicio < 0.5
        assert esperar_que(lambda: motor.pedidas)
        voz.callar()
        bloqueo.set()
        assert voz.esperar()
        voz.cerrar()

    def test_callar_vacia_la_cola_y_descarta_la_frase_en_sintesis(self):
        bloqueo = threading.Event()
        voz, reproductores, motor = crear(MotorFalso(bloqueo=bloqueo))
        voz.iniciar_respuesta()
        voz.recibir("Uno. Dos. Tres. Cuatro.")
        assert esperar_que(lambda: motor.pedidas)
        assert voz.callar() is True
        assert reproductores[0].detenido
        bloqueo.set()
        assert voz.esperar()
        assert motor.pedidas == ["Uno."]
        assert reproductores[0].audio == []
        assert voz.activa
        voz.cerrar()

    def test_audio_antiguo_no_suena_tras_una_pregunta_nueva(self):
        bloqueo = threading.Event()
        voz, reproductores, motor = crear(MotorFalso(bloqueo=bloqueo))
        voz.iniciar_respuesta()
        voz.recibir("Respuesta vieja. Mas vieja.")
        assert esperar_que(lambda: motor.pedidas)
        voz.iniciar_respuesta()                         # pregunta nueva
        voz.recibir("Respuesta nueva.")
        voz.terminar_respuesta()
        bloqueo.set()
        assert voz.esperar()
        assert reproductores[0].detenido and reproductores[0].audio == []
        assert reproductores[1].texto() == "Respuesta nueva."
        voz.cerrar()

    def test_callar_detiene_tambien_lo_que_sigue_sonando_tras_terminar(self):
        voz, reproductores, _ = crear()
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert reproductores[0].terminado and reproductores[0].sonando()
        assert voz.hablando()
        assert voz.callar() is True
        assert reproductores[0].detenido and not voz.hablando()
        voz.cerrar()

    def test_tras_callar_la_siguiente_respuesta_se_lee(self):
        voz, reproductores, _ = crear()
        voz.iniciar_respuesta()
        voz.recibir("Primera.")
        voz.callar()
        voz.recibir("No debe sonar.")
        voz.terminar_respuesta()
        voz.iniciar_respuesta()
        voz.recibir("Segunda.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert "Segunda." in reproductores[-1].texto()
        assert all("No debe sonar." not in r.texto() for r in reproductores)
        voz.cerrar()

    def test_desactivada_no_arranca_ni_encola(self):
        voz, reproductores, motor = crear(activa=False)
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz._hilo is None and reproductores == [] and motor.pedidas == []

    def test_activar_y_desactivar(self):
        voz, reproductores, _ = crear(activa=False)
        assert voz.activar() and voz.activa
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar() and reproductores[0].texto() == "Hola."
        voz.desactivar()
        assert not voz.activa and reproductores[0].detenido
        voz.cerrar()

    def test_cerrar_detiene_el_hilo_y_los_reproductores(self):
        voz, reproductores, _ = crear()
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar()
        voz.cerrar()
        assert reproductores[0].detenido
        assert not voz._hilo.is_alive()
        assert not voz.activar()


class TestFallos:
    def test_tuberia_rota_avisa_una_sola_vez_y_sigue(self):
        voz, reproductores, _ = crear(fallo=BrokenPipeError())
        for _ in range(3):
            voz.iniciar_respuesta()
            voz.recibir("Hola. Adios.")
            voz.terminar_respuesta()
            assert voz.esperar()
        avisos = voz.avisos()
        assert len(avisos) == 1 and "aplay" in avisos[0]
        assert voz.activa and len(reproductores) == 3
        voz.cerrar()

    def test_plazo_de_seguridad_solo_abandona_esa_respuesta(self):
        voz, reproductores, _ = crear(fallo=ErrorPlazo("atascado"))
        voz.iniciar_respuesta()
        voz.recibir("Uno. Dos.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert reproductores[0].detenido and len(voz.avisos()) == 1
        assert voz.activa
        voz.cerrar()

    def test_motor_que_no_carga_desactiva_la_voz_con_un_aviso(self):
        def falla():
            raise ImportError("No module named 'piper'")

        voz = Voz(falla, lambda f: pytest.fail("no debe abrir el reproductor"))
        assert esperar_que(lambda: voz.problema)
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert not voz.activa and not voz.disponible
        avisos = voz.avisos()
        assert len(avisos) == 1 and "piper" in avisos[0]
        assert voz.avisos() == []
        assert not voz.activar()
        voz.cerrar()

    def test_falta_aplay_desactiva_la_voz(self):
        def abrir(_frecuencia):
            raise FileNotFoundError("aplay")

        voz = Voz(lambda: MotorFalso(), abrir)
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert not voz.activa and "aplay" in voz.problema
        assert len(voz.avisos()) == 1
        voz.cerrar()

    def test_motor_que_falla_al_sintetizar_no_rompe_nada(self):
        class MotorRoto(MotorFalso):
            def sintetizar(self, texto):
                raise RuntimeError("onnx")

        voz, reproductores, _ = crear(MotorRoto())
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.esperar()
        assert len(voz.avisos()) == 1 and reproductores[0].detenido
        voz.cerrar()


class TestDiagnostico:
    @pytest.fixture
    def modelo(self, tmp_path):
        ruta = tmp_path / "voz.onnx"
        ruta.write_bytes(b"x")
        Path(str(ruta) + ".json").write_text("{}")
        return ruta

    def test_todo_presente(self, modelo, monkeypatch):
        monkeypatch.setattr(modulo_voz.importlib.util, "find_spec", lambda m: object())
        monkeypatch.setattr(modulo_voz.shutil, "which", lambda p: "/usr/bin/" + p)
        assert diagnosticar(modelo) == ""

    def test_falta_piper(self, modelo, monkeypatch):
        monkeypatch.setattr(modulo_voz.importlib.util, "find_spec", lambda m: None)
        assert "piper-tts" in diagnosticar(modelo)

    def test_falta_la_voz(self, tmp_path):
        assert "RAG_VOZ_MODELO" in diagnosticar(tmp_path / "no_existe.onnx")

    def test_falta_la_configuracion_de_la_voz(self, modelo):
        Path(str(modelo) + ".json").unlink()
        assert ".onnx.json" in diagnosticar(modelo)

    def test_falta_aplay(self, modelo, monkeypatch):
        monkeypatch.setattr(modulo_voz.shutil, "which", lambda p: None)
        assert "aplay" in diagnosticar(modelo)

    def test_crear_voz_avisa_una_vez_y_sigue_sin_voz(self, tmp_path, monkeypatch):
        monkeypatch.setattr(modulo_voz.atexit, "register", lambda f: None)
        salida = []
        voz = crear_voz(tmp_path / "no_existe.onnx", 1.0, True, escribir=salida.append)
        assert len(salida) == 1 and salida[0].startswith("Aviso: voz desactivada")
        assert not voz.activa and voz._hilo is None
        voz.iniciar_respuesta()
        voz.recibir("Hola.")
        voz.terminar_respuesta()
        assert voz.avisos() == []

    def test_sin_aviso_si_la_voz_se_pidio_desactivada(self, tmp_path, monkeypatch):
        monkeypatch.setattr(modulo_voz.atexit, "register", lambda f: None)
        salida = []
        crear_voz(tmp_path / "no_existe.onnx", 1.0, False, escribir=salida.append)
        assert salida == []

    def test_los_tests_no_inician_aplay_aunque_rag_voz_valga_1(self, monkeypatch):
        monkeypatch.setenv("RAG_VOZ", "1")
        monkeypatch.setattr(modulo_voz.atexit, "register", lambda f: None)
        monkeypatch.setattr(modulo_voz, "diagnosticar", lambda m: "")
        config = Config.desde_entorno()
        assert config.voz
        voz = crear_voz(config.voz_modelo, config.voz_velocidad, config.voz,
                        escribir=lambda s: None)
        # La guardia de conftest hace fallar la carga real en el hilo.
        assert esperar_que(lambda: voz.problema)
        with pytest.raises(AssertionError):
            modulo_voz._lanzar_aplay(22050)
        with pytest.raises(AssertionError):
            subprocess.Popen(comando_aplay(22050))
        voz.cerrar()


# ============================================================
# REPRODUCTOR APLAY (con procesos sustitutos)
# ============================================================

def sustituto(programa):
    if shutil.which(programa[0]) is None:
        pytest.skip(f"{programa[0]} no disponible")
    return lambda _frecuencia: subprocess.Popen(programa, stdin=subprocess.PIPE,
                                                stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL)


class TestReproductorAplay:
    def test_comando(self):
        assert comando_aplay(22050) == ["aplay", "-q", "-t", "raw", "-f", "S16_LE",
                                        "-c", "1", "-r", "22050", "-"]

    def test_escribe_y_termina_de_forma_natural(self):
        reproductor = ReproductorAplay(22050, lanzar=sustituto(["cat"]))
        assert reproductor.escribir(bytes(300_000), 10, lambda: False)
        reproductor.terminar(bytes(22050), 10, lambda: False)
        assert reproductor.proceso.wait(timeout=5) == 0
        assert not reproductor.sonando()

    def test_detener_corta_una_escritura_bloqueada(self):
        reproductor = ReproductorAplay(22050, lanzar=sustituto(["sleep", "30"]))
        errores = []

        def escribir():
            try:
                reproductor.escribir(bytes(2_000_000), 30, lambda: False)
            except OSError as e:
                errores.append(e)

        hilo = threading.Thread(target=escribir)
        hilo.start()
        time.sleep(0.2)
        inicio = time.monotonic()
        reproductor.detener()
        hilo.join(timeout=2)
        assert not hilo.is_alive() and time.monotonic() - inicio < 1.5
        assert errores and isinstance(errores[0], BrokenPipeError)
        assert not reproductor.sonando()

    def test_cancelacion_durante_la_escritura(self):
        reproductor = ReproductorAplay(22050, lanzar=sustituto(["sleep", "30"]))
        limite = time.monotonic() + 0.2
        assert reproductor.escribir(bytes(2_000_000), 30,
                                    lambda: time.monotonic() > limite) is False
        reproductor.detener()

    def test_plazo_de_seguridad_del_fragmento(self):
        reproductor = ReproductorAplay(22050, lanzar=sustituto(["sleep", "30"]))
        with pytest.raises(ErrorPlazo):
            reproductor.escribir(bytes(2_000_000), 0.3, lambda: False)
        reproductor.detener()
        assert not reproductor.sonando()


# ============================================================
# INTEGRACION CON EL ASISTENTE Y LOS COMANDOS
# ============================================================

RESPUESTA = "Hola mundo. Esto es **una** prueba [1].\n```\ncodigo()\n```\nFin"


@pytest.fixture
def asistente_con_voz(config, capsys):
    ollama = OllamaFalso(respuesta_chat=lambda cuerpo: RESPUESTA)
    voz, reproductores, _ = crear()
    salida = []
    a = Asistente(config, ClienteOllama(config, transporte=ollama),
                  escribir=salida.append, voz=voz)
    yield a, voz, reproductores, salida
    voz.cerrar()


class TestAsistente:
    def test_la_respuesta_se_lee_y_el_texto_no_cambia(self, asistente_con_voz, capsys):
        a, voz, reproductores, _ = asistente_con_voz
        assert a.responder("hola") == RESPUESTA
        assert voz.esperar()
        assert reproductores[0].texto() == "Hola mundo.|Esto es una prueba.|Fin"
        assert "codigo()" in capsys.readouterr().out

    def test_avisos_y_mensajes_no_se_leen(self, asistente_con_voz):
        a, voz, reproductores, _ = asistente_con_voz
        a.modo = "documentos"                  # "Buscando..." y aviso de indice
        a.responder("hola")
        assert voz.esperar()
        assert all("Buscando" not in r.texto() and "Aviso" not in r.texto()
                   for r in reproductores)

    def test_comandos_sin_respuesta_final_no_se_leen(self, asistente_con_voz):
        a, voz, reproductores, _ = asistente_con_voz
        a.cmd_ayuda("")
        a.cmd_perfil("")
        a.cmd_fuentes("")
        assert voz.esperar() and reproductores == []

    def test_error_de_ollama_corta_la_voz(self, config):
        ollama = OllamaFalso()
        ollama.caido = True
        voz, reproductores, _ = crear()
        a = Asistente(config, ClienteOllama(config, transporte=ollama),
                      escribir=lambda s: None, voz=voz)
        assert a.responder("hola") == ""
        assert voz.esperar() and reproductores == []
        voz.cerrar()

    def test_cmd_voz_alterna(self, asistente_con_voz):
        a, voz, _, salida = asistente_con_voz
        a.cmd_voz("")
        assert not voz.activa and "desactivada" in salida[-1]
        a.cmd_voz("")
        assert voz.activa and "activada" in salida[-1]

    def test_cmd_voz_no_disponible(self, config):
        a = Asistente(config, ClienteOllama(config, transporte=OllamaFalso()),
                      escribir=(salida := []).append)
        a.cmd_voz("")
        a.cmd_callar("")
        assert "no esta disponible" in salida[0] and "desactivada" in salida[1]
        voz = Voz(lambda: MotorFalso(), activa=True, problema="falta piper-tts")
        a.voz = voz
        a.cmd_voz("")
        assert "falta piper-tts" in salida[-1]

    def test_cmd_callar_detiene_solo_la_respuesta_actual(self, asistente_con_voz):
        a, voz, reproductores, salida = asistente_con_voz
        a.responder("hola")
        assert voz.esperar()
        a.cmd_callar("")
        assert reproductores[0].detenido and voz.activa
        assert "Lectura detenida" in salida[-1]
        a.responder("otra")
        assert voz.esperar() and reproductores[1].texto()

    def test_cualquier_entrada_corta_la_voz(self, asistente_con_voz):
        a, voz, reproductores, _ = asistente_con_voz
        a.responder("hola")
        assert voz.esperar() and reproductores[0].sonando()
        entradas = iter(["", "/ayuda", "/salir"])
        a.leer = lambda _indicador: next(entradas)
        a.ejecutar()
        assert reproductores[0].detenido

    def test_cabecera_muestra_el_estado(self, asistente_con_voz):
        a, voz, _, _ = asistente_con_voz
        assert "Voz:        activada" in a.cabecera()


class TestComandos:
    def test_voz_y_callar_existen_sin_argumentos(self):
        assert interpretar("/voz").nombre == "voz" and not interpretar("/voz").error
        assert interpretar("/callar").nombre == "callar"
        assert interpretar("/callar ya").error

    def test_voz_sin_barra_es_una_pregunta(self):
        assert interpretar("voz pasiva en ingles") is None
