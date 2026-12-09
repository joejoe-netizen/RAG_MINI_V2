"""Tests de las utilidades puras de texto."""

from rag.texto import (FiltroPensamiento, extraer_json, limpiar_pensamiento,
                       recortar_en_frontera, sin_tildes, tokenizar_bm25)


def _filtrar(trozos):
    filtro = FiltroPensamiento()
    salida = "".join(filtro.procesar(t) for t in trozos)
    return salida + filtro.cerrar()


class TestFiltroPensamiento:
    def test_texto_sin_etiquetas_pasa_intacto(self):
        assert _filtrar(["Hola ", "mundo", "."]) == "Hola mundo."

    def test_bloque_completo_en_un_trozo(self):
        assert _filtrar(["<think>razono</think>Respuesta"]) == "Respuesta"

    def test_etiqueta_de_apertura_partida(self):
        assert _filtrar(["Antes <thi", "nk>oculto</think> despues"]) == "Antes  despues"

    def test_etiqueta_de_cierre_partida(self):
        assert _filtrar(["<think>oculto</th", "ink>visible"]) == "visible"

    def test_etiquetas_partidas_caracter_a_caracter(self):
        texto = "a<think>xyz</think>b"
        assert _filtrar(list(texto)) == "ab"

    def test_pensamiento_sin_cerrar_se_descarta(self):
        assert _filtrar(["visible<think>nunca se cierra"]) == "visible"

    def test_no_retiene_texto_indefinidamente(self):
        filtro = FiltroPensamiento()
        emitido = filtro.procesar("Una frase larga sin etiquetas")
        # Solo se retiene una cola menor que la etiqueta de apertura.
        assert len("Una frase larga sin etiquetas") - len(emitido) < len("<think>")

    def test_limpiar_pensamiento_no_incremental(self):
        assert limpiar_pensamiento("<think>x</think> hola ") == "hola"
        assert limpiar_pensamiento("resto</think>final") == "final"
        assert limpiar_pensamiento("") == ""


class TestRecortarEnFrontera:
    def test_texto_corto_no_se_toca(self):
        assert recortar_en_frontera("Hola.", 100) == "Hola."

    def test_limite_cero(self):
        assert recortar_en_frontera("Hola.", 0) == ""

    def test_corta_en_fin_de_frase(self):
        texto = "Primera frase completa. Segunda frase que no cabe entera."
        assert recortar_en_frontera(texto, 40) == "Primera frase completa."

    def test_reconoce_interrogacion_y_exclamacion(self):
        texto = "Pregunta larga aqui? Sigue una exclamacion! Y un resto que no cabe."
        assert recortar_en_frontera(texto, 50) == "Pregunta larga aqui? Sigue una exclamacion!"

    def test_sin_frase_corta_en_palabra(self):
        texto = "palabra " * 20
        recorte = recortar_en_frontera(texto, 30)
        assert len(recorte) <= 30
        assert not recorte.endswith("pal")
        assert recorte.split()[-1] == "palabra"

    def test_nunca_supera_el_limite(self):
        texto = "Frase uno. " * 50
        for limite in (5, 17, 60, 333):
            assert len(recortar_en_frontera(texto, limite)) <= limite


class TestTokenizacion:
    def test_conserva_codigos(self):
        tokens = tokenizar_bm25("El ramo HARDE1302 y la RFC-5246 usan num_ctx")
        assert "harde1302" in tokens
        assert "rfc-5246" in tokens
        assert "num_ctx" in tokens

    def test_quita_palabras_vacias_con_tilde(self):
        assert tokenizar_bm25("Según él, más o menos") == ["menos"]

    def test_tildes_no_impiden_coincidir(self):
        assert tokenizar_bm25("configuración") == tokenizar_bm25("configuracion")

    def test_sin_tildes(self):
        assert sin_tildes("Árbol Ñandú") == "arbol nandu"


class TestExtraerJson:
    def test_json_directo(self):
        assert extraer_json('{"a": 1}') == {"a": 1}

    def test_json_con_fences_y_pensamiento(self):
        assert extraer_json('<think>x</think>```json\n{"a": 2}\n```') == {"a": 2}

    def test_json_rodeado_de_texto(self):
        assert extraer_json('Aqui va: {"a": 3} fin') == {"a": 3}

    def test_no_json(self):
        assert extraer_json("lo siento") is None
        assert extraer_json("[1, 2]") is None
