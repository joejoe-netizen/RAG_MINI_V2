"""Tests del generador de prompts (D10, D11, M8) y del comando /prompt."""

import json
from typing import Dict

import pytest

from perfil.gestor import GestorPerfil
from prompts.generador import (ESQUEMA_COMPLETO, ESQUEMA_SIMPLE, MODO_COMPLETO, MODO_SIMPLE,
                               GeneradorPrompts, a_texto_plano, clasificar_peticion,
                               es_peticion_tecnica, json_schema, puntuar_peticion,
                               rol_es_generico, separar_modo, verbos_de_construccion)
from rag.texto import normalizar


def llm_de_prueba(_prompt: str, _sistema: str, _esquema=None) -> str:
    """
    Reproduce dos vicios del modelo real: un 'peticion_original' reescrito con
    comillas escapadas y una clave que no pertenece a ningun esquema.
    """
    return json.dumps({
        "rol": "Divulgador tecnico", "tarea": "Explicar el lenguaje y sus usos",
        "contexto": "Consulta conceptual", "audiencia": "Persona con nociones basicas",
        "idioma": "espanol", "extension_aproximada": "3 a 4 parrafos",
        "requisitos": ["Cubrir los usos mas habituales"], "restricciones": ["No incluir codigo"],
        "formato_salida": "Texto corrido", "criterios_aceptacion": ["Menciona tres ambitos"],
        "peticion_original": "El usuario pide \\\"una descripcion\\\"",
        "pasos_sugeridos": ["Paso inventado"],
    }, ensure_ascii=False)


class TestClasificadorD10:
    EJEMPLO_DEL_ENCARGO = ("explícame cómo funciona un pipeline de RAG con Python y cómo se "
                           "integra con Ollama")

    def test_ejemplo_del_encargo_es_simple(self):
        assert clasificar_peticion(self.EJEMPLO_DEL_ENCARGO) == MODO_SIMPLE

    def test_se_integra_no_es_verbo_de_construccion(self):
        assert verbos_de_construccion(normalizar(self.EJEMPLO_DEL_ENCARGO)) == []

    def test_pipeline_pesa_como_vocabulario_no_como_verbo(self):
        puntos, desglose = puntuar_peticion("un pipeline de datos para ventas")
        assert desglose["verbos"] == []
        assert desglose["tecnicos"] == 1

    def test_sin_dobles_conteos(self):
        # 'api' y 'funcion' cuentan una sola vez, en el vocabulario tecnico.
        _, desglose = puntuar_peticion("una api con una funcion")
        assert desglose["tecnicos"] == 2 and desglose["verbos"] == []

    def test_un_programa_es_sustantivo(self):
        assert verbos_de_construccion(normalizar("describe un programa de radio")) == []
        assert verbos_de_construccion(normalizar("programa un bot de telegram")) == ["programa"]

    def test_conceptual_al_inicio_con_imperativo_de_construccion(self):
        assert clasificar_peticion(
            "explica el algoritmo de Dijkstra y despues implementalo en Python con pruebas "
            "unitarias y type hints") == MODO_COMPLETO

    def test_conceptual_tardia_no_decide_sola(self):
        assert clasificar_peticion("crea un script en python y explica que es cada parte") == \
            MODO_COMPLETO

    # Casos de las docstrings y pruebas de la version 1.
    @pytest.mark.parametrize("peticion", [
        "dame descripcion de lo que es el lenguaje Python y sus maneras mas comunes de uso",
        "que es una closure", "explicame la diferencia entre TCP y UDP",
        "resume la teoria de la relatividad", "hablame de la guerra civil espanola",
        "para que sirve un indice en una base de datos",
        "como funciona una funcion lambda en python",
    ])
    def test_conceptuales(self, peticion):
        assert clasificar_peticion(peticion) == MODO_SIMPLE

    @pytest.mark.parametrize("peticion", [
        "crea un script en python que renombre archivos por fecha",
        "implementa una clase Cache LRU con type hints y pruebas unitarias",
        "refactoriza este modulo para que sea mas modular",
        "disena una API REST para gestionar una biblioteca con paginacion",
        "escribeme una funcion que valide RUT chilenos",
    ])
    def test_construccion(self, peticion):
        assert clasificar_peticion(peticion) == MODO_COMPLETO

    def test_vacia_y_determinista(self):
        assert clasificar_peticion("") == MODO_SIMPLE
        assert len({clasificar_peticion(self.EJEMPLO_DEL_ENCARGO) for _ in range(5)}) == 1

    def test_tecnica(self):
        assert es_peticion_tecnica("un pipeline de datos")
        assert es_peticion_tecnica("crea una carta") is True
        assert not es_peticion_tecnica("hablame de la revolucion francesa")


class TestSelectorDeModo:
    @pytest.mark.parametrize("entrada,resto,modo", [
        ("simple explica que es una closure", "explica que es una closure", "simple"),
        ("completo una API REST con autenticacion", "una API REST con autenticacion", "completo"),
        ("simple y llanamente, explica que es una closure", None, None),
        ("completo el informe trimestral de ventas", None, None),
        ("una carta de renuncia", None, None),
        ("simple", "", "simple"),
    ])
    def test_separar_modo(self, entrada, resto, modo):
        obtenido_resto, obtenido_modo = separar_modo(entrada)
        assert obtenido_modo == modo
        assert obtenido_resto == (entrada if resto is None else resto)


class TestJsonSchema:
    def test_esquema_completo(self):
        esquema = json_schema(ESQUEMA_COMPLETO)
        assert esquema["additionalProperties"] is False
        assert set(esquema["required"]) == set(ESQUEMA_COMPLETO)
        assert esquema["properties"]["requisitos"] == {"type": "array", "items": {"type": "string"}}
        assert esquema["properties"]["tarea"] == {"type": "string"}

    def test_se_envia_el_esquema_del_modo(self):
        capturado = {}

        def espia(prompt, sistema, esquema):
            capturado["esquema"] = esquema
            return llm_de_prueba(prompt, sistema)

        GeneradorPrompts(espia).generar("que es una closure")
        assert set(capturado["esquema"]["properties"]) == set(ESQUEMA_SIMPLE)


class TestGenerador:
    PETICION = 'dame descripcion de lo que es el lenguaje "Python" y sus usos'

    def test_peticion_original_literal(self):
        data = GeneradorPrompts(llm_de_prueba).generar(self.PETICION)
        assert data["peticion_original"] == self.PETICION

    def test_claves_inventadas_se_descartan(self):
        assert "pasos_sugeridos" not in GeneradorPrompts(llm_de_prueba).generar(self.PETICION)

    def test_esquema_simple(self):
        data = GeneradorPrompts(llm_de_prueba).generar(self.PETICION, modo=MODO_SIMPLE)
        assert "criterios_aceptacion" not in data and "requisitos" not in data

    def test_fallback(self):
        data = GeneradorPrompts(lambda p, s, e: "lo siento").generar(self.PETICION)
        assert data["peticion_original"] == self.PETICION and "_nota" in data

    def test_fallo_del_modelo_no_rompe(self):
        def falla(*a):
            raise RuntimeError("ollama caido")
        assert "_nota" in GeneradorPrompts(falla).generar(self.PETICION)

    def test_una_sola_cabecera_de_perfil(self):
        capturado = {}

        def espia(prompt, sistema, esquema):
            capturado["prompt"] = prompt
            return llm_de_prueba(prompt, sistema)

        GeneradorPrompts(espia).generar(self.PETICION, "Perfil del usuario. X:\n- dato")
        assert capturado["prompt"].count("Perfil del usuario") == 1

    def test_reglas_de_alcance(self):
        capturado = {}

        def espia(prompt, sistema, esquema):
            capturado["sistema"] = sistema.lower()
            return llm_de_prueba(prompt, sistema)

        GeneradorPrompts(espia).generar(self.PETICION)
        for frase in ("no amplies el alcance", "tutorial", "dominio concreto", "deja el campo"):
            assert frase in capturado["sistema"]


class TestRoles:
    @pytest.mark.parametrize("rol", ["Experto tecnico", "Asistente", "Consultor senior", ""])
    def test_genericos(self, rol):
        assert rol_es_generico(rol)

    @pytest.mark.parametrize("rol", ["Divulgador tecnico", "Experto en compiladores de Python"])
    def test_especificos(self, rol):
        assert not rol_es_generico(rol)

    def test_rol_generico_se_elimina(self):
        data = GeneradorPrompts(lambda p, s, e: json.dumps({"rol": "Experto tecnico"})
                                ).generar("que es una closure")
        assert "rol" not in data and "ROL:" not in a_texto_plano(data)


class TestTextoPlano:
    def test_secciones_sin_json(self):
        texto = a_texto_plano(GeneradorPrompts(llm_de_prueba).generar("crea un script",
                                                                      modo=MODO_COMPLETO))
        for titulo in ("TAREA:", "CRITERIOS DE ACEPTACION:", "PETICION ORIGINAL DEL USUARIO:"):
            assert titulo in texto
        assert "{" not in texto and "  - No incluir codigo" in texto

    def test_vacio(self):
        assert a_texto_plano({}) == ""


class TestComandoPrompt:
    """Recorrido completo: linea de terminal -> interprete -> /prompt -> archivos."""

    ENTRADAS = [
        "dame descripcion de lo que es el lenguaje Python y sus maneras mas comunes de uso",
        "simple explica que es una closure",
        "simple y llanamente, explica que es una closure",
        "completo el informe trimestral de ventas",
        'una carta con "comillas" y una coma, ademas de acentos: camión',
        "espacios    interiores    respetados",
    ]

    @pytest.fixture
    def asistente(self, config, cliente, tmp_path, capsys):
        from rag.asistente import Asistente
        perfil = GestorPerfil(tmp_path / "p.db")
        a = Asistente(config, cliente, escribir=lambda s: None, perfil=perfil)
        a.generador_prompts = GeneradorPrompts(llm_de_prueba)
        yield a
        perfil.cerrar()

    def _ejecutar(self, asistente, linea_terminal: str) -> Dict:
        from rag.cli import interpretar
        carpeta = asistente.config.ruta_respuestas
        if carpeta.exists():
            for archivo in carpeta.glob("prompt_*"):
                archivo.unlink()
        comando = interpretar(linea_terminal)
        assert comando.nombre == "prompt" and not comando.error
        asistente.cmd_prompt(comando.argumentos)
        generados = sorted(carpeta.glob("prompt_*.json"))
        assert len(generados) == 1
        return json.loads(generados[0].read_text(encoding="utf-8"))

    def test_peticion_original_identica_a_la_entrada(self, asistente):
        for entrada in self.ENTRADAS:
            assert self._ejecutar(asistente, f"/prompt {entrada}")["peticion_original"] == entrada

    def test_selector_guia_pero_no_contamina(self, asistente):
        data = self._ejecutar(asistente, "/prompt simple explica que es una closure")
        assert data["_modo"] == MODO_SIMPLE
        assert data["peticion_original"] == "simple explica que es una closure"

    def test_txt_y_json_con_la_misma_peticion(self, asistente):
        entrada = "dame descripcion de lo que es el lenguaje Python"
        data = self._ejecutar(asistente, f"/prompt {entrada}")
        txt = next(asistente.config.ruta_respuestas.glob("prompt_*.txt")).read_text("utf-8")
        assert entrada in txt and data["peticion_original"] == entrada

    def test_perfil_con_destino_prompt(self, asistente):
        pid = asistente.perfil.conn.execute(
            "SELECT id FROM preguntas WHERE texto = ?",
            ("Hay informacion que prefieres que nunca guarde sobre ti?",)).fetchone()["id"]
        asistente.perfil.guardar_respuesta(pid, "nada sobre mi salud")
        capturado = {}

        def espia(prompt, sistema, esquema):
            capturado["prompt"] = prompt
            return llm_de_prueba(prompt, sistema)

        asistente.generador_prompts = GeneradorPrompts(espia)
        asistente.cmd_prompt("que es una closure")
        assert "salud" not in capturado["prompt"]


def test_marcas_conceptuales_contiguas_cuentan_una_vez():
    from prompts.generador import marcas_conceptuales
    assert len(marcas_conceptuales(normalizar("explica que es una closure"))) == 1
    assert len(marcas_conceptuales(normalizar("que es X y cual es la diferencia con Y"))) == 2
