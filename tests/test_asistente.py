"""Tests del orquestador en modo directo, sin Ollama."""

from rag.asistente import Asistente
from rag.cli import ESPECIFICACIONES


def _asistente(config, cliente):
    salida = []
    return Asistente(config, cliente, escribir=salida.append), salida


def test_responde_y_guarda_solo_la_pregunta(config, cliente, capsys):
    asistente, _ = _asistente(config, cliente)
    texto = asistente.responder("que es python")
    assert texto == "respuesta de prueba"
    assert asistente.historial == [
        {"role": "user", "content": "que es python"},
        {"role": "assistant", "content": "respuesta de prueba"},
    ]
    assert "respuesta de prueba" in capsys.readouterr().out


def test_aviso_de_contexto_casi_lleno(config, ollama, cliente, capsys):
    ollama.prompt_tokens = lambda c: int(config.num_ctx * 0.9)
    asistente, salida = _asistente(config, cliente)
    asistente.responder("hola")
    assert any("ventana de contexto" in s for s in salida)


def test_error_de_ollama_no_rompe_la_sesion(config, ollama, cliente):
    ollama.caido = True
    asistente, salida = _asistente(config, cliente)
    assert asistente.responder("hola") == ""
    assert asistente.historial == []
    assert any("conexion" in s.lower() or "problema" in s.lower() for s in salida)


def test_cada_comando_tiene_manejador(config, cliente):
    asistente, _ = _asistente(config, cliente)
    manejadores = asistente.manejadores()
    assert set(manejadores) == {e.nombre for e in ESPECIFICACIONES}


def test_ajustes_numericos(config, cliente):
    asistente, salida = _asistente(config, cliente)
    asistente.cmd_umbral("0.5")
    assert config.umbral == 0.5
    asistente.cmd_vecinos("2")
    assert config.vecinos == 2
    asistente.cmd_vecinos("9")
    assert config.vecinos == 2
    assert any("entre" in s for s in salida)


def test_guardar_sin_respuesta_y_con_respuesta(config, cliente, capsys):
    asistente, salida = _asistente(config, cliente)
    asistente.cmd_guardar("")
    assert any("Todavia no hay" in s for s in salida)
    asistente.responder("que es python")
    asistente.cmd_guardar("md")
    guardados = list(config.ruta_respuestas.glob("*.md"))
    assert len(guardados) == 1
    asistente.cmd_guardar("todo")
    assert list(config.ruta_respuestas.glob("historial_*.txt"))


def test_sin_material_no_hay_reglas_de_material(config, ollama, cliente, capsys):
    asistente, _ = _asistente(config, cliente)
    asistente.responder("hola")
    sistema = ollama.cuerpos_chat()[-1]["messages"][0]["content"]
    assert "material" not in sistema
    assert "material" in asistente.prompt_sistema("documentos")
    assert "pagina" in asistente.prompt_sistema("documentos")
    assert "direccion web" in asistente.prompt_sistema("internet")


def _con_documentos(config, ollama, cliente, respuesta):
    from rag.indice import indexar
    config.documentos.mkdir(parents=True, exist_ok=True)
    (config.documentos / "redes.txt").write_text("TCP garantiza la entrega. " * 30)
    indexar(config, cliente, escribir=lambda s: None)
    ollama.respuesta_chat = lambda cuerpo: respuesta
    asistente, salida = _asistente(config, cliente)
    asistente.modo = "documentos"
    return asistente, salida


def test_documentos_envia_material_y_verifica_citas(config, ollama, cliente, capsys):
    asistente, salida = _con_documentos(
        config, ollama, cliente, "TCP es fiable [Archivo: redes.txt] y [inventado.pdf, p. 9].")
    asistente.responder("que garantiza TCP")
    mensaje = ollama.cuerpos_chat()[-1]["messages"][-1]["content"]
    assert "[Archivo: redes.txt]" in mensaje
    assert "Pregunta: que garantiza TCP" in mensaje
    assert any("inventado.pdf" in s and "no corresponde" in s for s in salida)
    assert not any("redes.txt" in s and "no corresponde" in s for s in salida)
    assert [p.archivo for p in asistente.ultimas_fuentes] == ["redes.txt"]
    # El historial guarda la pregunta limpia, no el material.
    assert asistente.historial[0]["content"] == "que garantiza TCP"


def test_documentos_sin_coincidencias_avisa(config, ollama, cliente, capsys):
    asistente, salida = _con_documentos(config, ollama, cliente, "respuesta")
    config.umbral = 1.01  # ninguna similitud puede alcanzarlo
    config.bm25_min = 1e9
    asistente.responder("astronomia")
    assert any("No se encontro nada relacionado" in s for s in salida)
    assert asistente.ultimas_fuentes == []


def test_historial_se_recorta_por_tokens(config, ollama, cliente, capsys):
    asistente, salida = _asistente(config, cliente)
    asistente.historial = [m for i in range(12) for m in (
        {"role": "user", "content": f"p{i}"},
        {"role": "assistant", "content": "x" * 8000})]
    asistente.depurar = True
    asistente.responder("hola")
    enviados = ollama.cuerpos_chat()[-1]["messages"]
    assert cliente.tokens.tokens_mensajes(enviados) + config.num_predict <= config.num_ctx
    assert any("descartado" in s for s in salida)
