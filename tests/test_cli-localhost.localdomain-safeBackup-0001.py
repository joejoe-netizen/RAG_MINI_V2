"""Tests del interprete de comandos (D4)."""

import pytest

from rag.cli import ESPECIFICACIONES, analizar_numero, bucle, interpretar, texto_ayuda


class TestPreguntasNoSonComandos:
    @pytest.mark.parametrize("entrada", [
        "guardar datos en SQLite con Django",
        "umbral de pobreza en Chile",
        "proporcion aurea en arquitectura",
        "vecinos mas cercanos en machine learning",
        "indexar una tabla en PostgreSQL",
        "traduce este parrafo y explicame la gramatica",
        "prompt engineering para modelos pequenos",
        "ayuda con un error de numpy",
        "salir de un bucle while en python",
        "documentos necesarios para el pasaporte",
        "nuevo iPhone",
    ])
    def test_texto_sin_barra_es_pregunta(self, entrada):
        assert interpretar(entrada) is None

    def test_entrada_vacia(self):
        assert interpretar("") is None
        assert interpretar("   ") is None


class TestComandos:
    def test_salir_sin_barra_es_la_unica_excepcion(self):
        assert interpretar("salir") == interpretar("/salir")
        assert interpretar("Salir ").nombre == "salir"
        assert interpretar("exit") is None
        assert interpretar("ayuda") is None

    def test_comando_simple(self):
        c = interpretar("/documentos")
        assert c.nombre == "documentos" and not c.error

    def test_nombre_sin_distinguir_mayusculas(self):
        assert interpretar("/AYUDA").nombre == "ayuda"

    def test_indexar_todo(self):
        c = interpretar("/indexar todo")
        assert (c.nombre, c.argumentos, c.error) == ("indexar", "todo", "")
        assert interpretar("/indexar").argumentos == ""

    def test_indexar_con_opcion_desconocida(self):
        assert interpretar("/indexar algo").error

    @pytest.mark.parametrize("formato", ["txt", "md", "json", "todo", "MD"])
    def test_guardar_formatos_validos(self, formato):
        c = interpretar(f"/guardar {formato}")
        assert not c.error
        assert c.argumentos == formato.lower()

    def test_guardar_formato_desconocido_da_error(self):
        c = interpretar("/guardar pdf")
        assert c.error and "pdf" in c.error

    def test_comando_desconocido_da_error(self):
        c = interpretar("/volar")
        assert c.error and "desconocido" in c.error.lower()

    def test_barra_sola_da_error(self):
        assert interpretar("/").error

    def test_comando_sin_argumentos_rechaza_argumentos(self):
        assert interpretar("/nuevo ahora").error
        assert interpretar("/directo que es python").error

    def test_argumento_requerido(self):
        assert interpretar("/en").error
        assert interpretar("/olvidar").error

    def test_prompt_sin_argumentos_abre_la_ventana(self):
        # Sin texto ya no es un error: Asistente.cmd_prompt abre la ventana.
        c = interpretar("/prompt")
        assert c.nombre == "prompt" and not c.error and c.argumentos == ""

    def test_argumentos_literales(self):
        c = interpretar('/prompt simple Una carta con "comillas"')
        assert c.argumentos == 'simple Una carta con "comillas"'

    def test_en_conserva_prefijo_y_pregunta(self):
        c = interpretar("/en apuntes/redes.pdf que es TCP")
        assert c.argumentos == "apuntes/redes.pdf que es TCP"

    def test_ajustes_numericos_con_y_sin_valor(self):
        assert interpretar("/umbral").argumentos == ""
        assert interpretar("/umbral 0.4").argumentos == "0.4"

    def test_todos_los_comandos_del_encargo_existen(self):
        nombres = {e.nombre for e in ESPECIFICACIONES}
        for requerido in ("ayuda", "salir", "directo", "internet", "documentos",
                          "indexar", "guardar", "umbral", "proporcion", "vecinos",
                          "hibrido", "razonar", "depurar", "conoceme", "perfil",
                          "prompt", "traducir", "nuevo", "archivos", "memoria",
                          "olvidar", "en", "resumir", "fuentes", "historial", "retomar",
                          "voz", "callar"):
            assert requerido in nombres

    def test_ayuda_lista_los_comandos(self):
        texto = texto_ayuda()
        assert "/indexar [todo]" in texto
        assert "/guardar [txt|md|json|todo]" in texto
        assert "/razonar" not in texto_ayuda(pensamiento_disponible=False)
        assert "/voz" in texto and "/callar" in texto


class TestAnalizarNumero:
    def test_valido_con_coma(self):
        assert analizar_numero("0,4", 0, 1) == (0.4, "")

    def test_fuera_de_rango(self):
        valor, error = analizar_numero("7", 0, 1)
        assert valor is None and error

    def test_no_numero(self):
        assert analizar_numero("mucho", 0, 1)[0] is None

    def test_entero_rechaza_decimales(self):
        assert analizar_numero("1.7", 0, 3, entero=True)[0] is None
        assert analizar_numero("2", 0, 3, entero=True)[0] == 2.0


class TestBucle:
    def test_despacha_preguntas_comandos_y_errores(self):
        entradas = iter(["hola", "/volar", "/nuevo", "guardar datos en SQLite", "/salir"])
        preguntas, salida, llamados = [], [], []
        manejadores = {
            "nuevo": lambda a: llamados.append("nuevo"),
            "salir": lambda a: True,
        }
        bucle(manejadores, preguntas.append, lambda: "> ",
              leer=lambda _: next(entradas), escribir=salida.append)
        assert preguntas == ["hola", "guardar datos en SQLite"]
        assert llamados == ["nuevo"]
        assert any("desconocido" in s.lower() for s in salida)

    def test_fin_de_entrada_termina(self):  # sin manejador de salida
        def leer(_):
            raise EOFError
        salida = []
        bucle({}, lambda p: None, lambda: "> ", leer=leer, escribir=salida.append)
        assert any("Hasta luego" in s for s in salida)

    def test_al_entrada_recibe_toda_entrada_no_vacia(self):
        entradas = iter(["hola", "", "   ", "/nuevo", "/volar", "/salir"])
        vistas = []
        bucle({"nuevo": lambda a: None, "salir": lambda a: True}, lambda p: None,
              lambda: "> ", leer=lambda _: next(entradas), escribir=lambda s: None,
              al_entrada=vistas.append)
        assert vistas == ["hola", "/nuevo", "/volar", "/salir"]
