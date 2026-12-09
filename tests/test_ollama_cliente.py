"""Tests del cliente de Ollama con un transporte simulado (D3, D5, VRAM)."""

import numpy as np
import pytest

from rag.ollama_cliente import (CalibradorTokens, ClienteOllama, ErrorEmbeddings,
                                ErrorOllama, modelo_instalado)
from tests.simulador import OllamaFalso, RespuestaFalsa


class TestModeloInstalado:
    """D5: comprobacion por etiqueta exacta."""

    INSTALADOS_REALES = ["qwen3.5:4b", "bge-m3:latest", "qwen2.5:7b"]

    def test_caso_real_del_defecto(self):
        # Con qwen3.5:4b instalado, pedir qwen3.5:4b-q8_0 NO esta instalado.
        assert not modelo_instalado("qwen3.5:4b-q8_0", self.INSTALADOS_REALES)

    def test_nombre_exacto(self):
        assert modelo_instalado("qwen3.5:4b", self.INSTALADOS_REALES)

    def test_sin_etiqueta_acepta_latest(self):
        assert modelo_instalado("bge-m3", self.INSTALADOS_REALES)

    def test_sin_etiqueta_no_acepta_otra_etiqueta(self):
        assert not modelo_instalado("qwen2.5", self.INSTALADOS_REALES)

    def test_con_etiqueta_no_acepta_latest(self):
        assert not modelo_instalado("bge-m3:v2", self.INSTALADOS_REALES)

    def test_vacio(self):
        assert not modelo_instalado("", self.INSTALADOS_REALES)


class TestCalibrador:
    def test_valor_inicial(self):
        assert CalibradorTokens().caracteres_por_token == 4.0

    def test_primera_muestra_fija_la_relacion(self):
        c = CalibradorTokens()
        c.registrar(caracteres=4700, mensajes=2, tokens=1000 + 16)
        assert c.caracteres_por_token == pytest.approx(4.7)

    def test_suavizado(self):
        c = CalibradorTokens()
        c.registrar(4000, 1, 1000 + 8)
        c.registrar(5000, 1, 1000 + 8)
        assert 4.0 < c.caracteres_por_token < 5.0

    def test_descarta_medidas_absurdas(self):
        c = CalibradorTokens()
        c.registrar(10000, 1, 100)  # 100 caracteres por token
        assert c.caracteres_por_token == 4.0
        assert c.muestras == 0

    def test_descarta_mensajes_minusculos(self):
        c = CalibradorTokens()
        c.registrar(50, 1, 20)
        assert c.muestras == 0

    def test_estimaciones(self):
        c = CalibradorTokens()
        assert c.tokens("a" * 400) == 101
        assert c.caracteres(100) == 400
        assert c.tokens_mensajes([{"content": "a" * 400}]) == 101 + 8


class TestOpcionesFijas:
    """num_ctx y num_batch identicos en todas las llamadas al generador."""

    def test_opciones_extra_no_pueden_cambiar_num_ctx(self, cliente, config):
        opciones = cliente.opciones(False, {"num_ctx": 2048, "num_batch": 64,
                                            "temperature": 0.1})
        assert opciones["num_ctx"] == config.num_ctx
        assert opciones["num_batch"] == config.num_batch
        assert opciones["temperature"] == 0.1

    def test_todas_las_llamadas_llevan_las_mismas_fijas(self, cliente, ollama, config):
        cliente.detectar_pensamiento()
        cliente.precargar()
        cliente.chat([{"role": "user", "content": "hola"}])
        cliente.chat_json("dame json", esquema={"type": "object"})
        cliente.chat_stream([{"role": "user", "content": "hola"}], al_recibir=lambda t: None)
        cliente.completar("reescribe", opciones_extra={"num_predict": 96})
        cuerpos = ollama.cuerpos_chat()
        assert len(cuerpos) == 5
        for cuerpo in cuerpos:
            assert cuerpo["options"]["num_ctx"] == config.num_ctx
            assert cuerpo["options"]["num_batch"] == config.num_batch
            assert cuerpo["keep_alive"] == config.keep_alive

    def test_modo_pensante_cambia_muestreo(self, cliente):
        cliente.pensamiento_disponible = True
        normal = cliente.opciones(False)
        pensar = cliente.opciones(True)
        assert (normal["temperature"], normal["top_p"]) == (0.3, 0.8)
        assert (pensar["temperature"], pensar["top_p"]) == (0.6, 0.95)
        assert pensar["num_predict"] == 4096


class TestPensamiento:
    def test_no_envia_think_si_no_hay_capacidad(self, config):
        ollama = OllamaFalso(capacidades=["completion"])
        cliente = ClienteOllama(config, transporte=ollama)
        cliente.detectar_pensamiento()
        cliente.chat([{"role": "user", "content": "x"}])
        assert "think" not in ollama.cuerpos_chat()[-1]

    def test_json_siempre_sin_pensar(self, cliente, ollama):
        cliente.detectar_pensamiento()
        cliente.usar_pensamiento = True
        cliente.chat_json("x")
        cuerpo = ollama.cuerpos_chat()[-1]
        assert cuerpo["think"] is False
        assert cuerpo["format"] == "json"
        assert cuerpo["options"]["temperature"] == 0.1

    def test_json_con_esquema(self, cliente, ollama):
        esquema = {"type": "object", "properties": {"a": {"type": "string"}}}
        cliente.chat_json("x", esquema=esquema)
        assert ollama.cuerpos_chat()[-1]["format"] == esquema


class TestStream:
    def test_filtra_pensamiento_y_registra_tokens(self, config):
        ollama = OllamaFalso(respuesta_chat=lambda c: "<think>oculto</think>Hola mundo",
                             prompt_tokens=lambda c: 1234)
        cliente = ClienteOllama(config, transporte=ollama)
        recibido = []
        resp = cliente.chat_stream([{"role": "user", "content": "x" * 5000}],
                                   al_recibir=recibido.append)
        assert resp.texto == "Hola mundo"
        assert "".join(recibido) == "Hola mundo"
        assert resp.prompt_tokens == 1234
        assert cliente.ultimo_prompt_tokens == 1234
        assert cliente.tokens.muestras == 1

    def test_error_en_el_flujo_se_lanza(self, config):
        class Transporte(OllamaFalso):
            def post(self, url, json=None, timeout=None, stream=False, **kw):
                return RespuestaFalsa(200, lineas=[{"error": "sin memoria"}])
        cliente = ClienteOllama(config, transporte=Transporte())
        with pytest.raises(ErrorOllama, match="sin memoria"):
            cliente.chat_stream([{"role": "user", "content": "x"}], al_recibir=lambda t: None)

    def test_404_explica_como_descargar(self, config):
        class Transporte(OllamaFalso):
            def post(self, url, json=None, timeout=None, stream=False, **kw):
                return RespuestaFalsa(404, {})
        cliente = ClienteOllama(config, transporte=Transporte())
        with pytest.raises(ErrorOllama, match="ollama pull"):
            cliente.chat([{"role": "user", "content": "x"}])

    def test_ollama_caido(self, cliente, ollama):
        ollama.caido = True
        with pytest.raises(ErrorOllama):
            cliente.chat([{"role": "user", "content": "x"}])
        with pytest.raises(ErrorOllama):
            cliente.listar_modelos()


class TestEmbeddings:
    def test_vectores_normalizados(self, cliente):
        m = cliente.embeber(["uno", "dos tres"])
        assert m.shape == (2, 3)
        assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
        assert cliente.dimension == 3

    def test_por_lotes(self, cliente, ollama):
        cliente.embeber([f"t{i}" for i in range(40)], lote=16)
        embeds = [p for p in ollama.peticiones if p.get("url", "").endswith("/api/embed")]
        assert [len(p["json"]["input"]) for p in embeds] == [16, 16, 8]

    def test_vector_nulo_es_error(self, config):
        cliente = ClienteOllama(config, transporte=OllamaFalso(vector=lambda t: [0.0, 0.0]))
        with pytest.raises(ErrorEmbeddings):
            cliente.embeber(["x"])

    def test_numero_de_vectores_incorrecto(self, config):
        class Transporte(OllamaFalso):
            def post(self, url, json=None, timeout=None, stream=False, **kw):
                return RespuestaFalsa(200, {"embeddings": [[1.0]]})
        cliente = ClienteOllama(config, transporte=Transporte())
        with pytest.raises(ErrorEmbeddings):
            cliente.embeber(["a", "b"])

    def test_sondeo_de_dimension(self, cliente):
        assert cliente.sondear_dimension() == 3

    def test_opciones_del_embebedor(self, cliente, ollama, config):
        cliente.embeber(["x"])
        cuerpo = ollama.peticiones[-1]["json"]
        assert cuerpo["keep_alive"] == config.keep_alive_emb
        assert cuerpo["options"]["num_ctx"] == config.emb_num_ctx


class TestComprobarEntorno:
    def test_orden_precarga_antes_de_embeber(self, config, ollama, cliente):
        from rag_mini import comprobar_entorno
        assert comprobar_entorno(config, cliente, escribir=lambda s: None)
        urls = [p["url"].rsplit("/", 1)[-1] for p in ollama.peticiones]
        assert urls.index("chat") < urls.index("embed")

    def test_falta_modelo_por_etiqueta(self, config):
        from rag_mini import comprobar_entorno
        ollama = OllamaFalso(modelos=["qwen3.5:4b", "bge-m3:latest"])
        salida = []
        assert not comprobar_entorno(config, ClienteOllama(config, transporte=ollama),
                                     escribir=salida.append)
        assert any("ollama pull qwen3.5:4b-q8_0" in s for s in salida)
