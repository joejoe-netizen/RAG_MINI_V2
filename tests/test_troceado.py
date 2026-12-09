"""Tests del troceador (D6, M5, puntuacion)."""

import pytest

from rag.troceado import (Troceador, cabecera_contextual, limite_duro_caracteres,
                          partir_frases, partir_por_limite, texto_para_embeber)

LIMITE = limite_duro_caracteres(2048)


def parrafo(n_palabras: int, palabra: str = "dato") -> str:
    return " ".join([palabra] * (n_palabras - 1)) + " fin."


class TestLimite:
    def test_limite_por_debajo_del_contexto_del_embebedor(self):
        assert LIMITE < 2048 * 4
        assert limite_duro_caracteres(512) < limite_duro_caracteres(2048)

    def test_partir_por_limite_nunca_excede(self):
        texto = ("Frase de prueba numero uno. " * 300) + ("x" * 5000)
        trozos = partir_por_limite(texto, 800)
        assert all(len(t) <= 800 for t in trozos)
        assert "".join(trozos).replace(" ", "") == texto.replace(" ", "")

    def test_parrafo_gigante_sin_puntuacion(self):
        texto = " ".join(["palabra"] * 3000)
        fragmentos = Troceador(LIMITE).trocear(texto, ".txt")
        assert len(fragmentos) > 1
        assert all(len(f.texto) <= LIMITE for f in fragmentos)

    @pytest.mark.parametrize("limite", [300, 700, 2000])
    def test_todos_los_tipos_respetan_el_limite(self, limite):
        troceador = Troceador(limite)
        prosa = "\n\n".join(parrafo(90) for _ in range(20))
        codigo_py = "\n".join(f"def f{i}():\n    return {i} + {i}\n" for i in range(200))
        codigo_js = "\n".join(f"const v{i} = {i};" for i in range(800))
        for fragmentos in (troceador.trocear(prosa, ".txt"),
                           troceador.trocear(codigo_py, ".py", es_codigo=True),
                           troceador.trocear(codigo_js, ".js", es_codigo=True)):
            assert fragmentos
            assert all(len(f.texto) <= limite for f in fragmentos)


class TestProsa:
    def test_paginas_de_inicio_y_fin(self):
        texto = "\n\n".join(["[[PAG:1]]", parrafo(100), "[[PAG:2]]", parrafo(100),
                             "[[PAG:3]]", parrafo(100)])
        fragmentos = Troceador(LIMITE).trocear(texto, ".pdf")
        assert fragmentos[0].pagina == 1
        assert fragmentos[-1].pagina_fin == 3
        assert all("[[PAG" not in f.texto for f in fragmentos)
        assert any(f.pagina != f.pagina_fin for f in fragmentos)

    def test_conserva_interrogacion_y_exclamacion(self):
        assert partir_frases("Que es TCP? Es un protocolo! Fin.") == [
            "Que es TCP?", "Es un protocolo!", "Fin."]
        texto = " ".join(["Pregunta larga numero uno sin fin aparente?"] * 40)
        fragmentos = Troceador(LIMITE).trocear(texto, ".txt")
        unido = " ".join(f.texto for f in fragmentos)
        assert "?" in unido and ". Pregunta" not in unido

    def test_secciones(self):
        texto = "\n\n".join([
            "# Introduccion", parrafo(80),
            "## 2.3 Protocolos", parrafo(80),
            "MARCO TEORICO", parrafo(80),
        ])
        fragmentos = Troceador(LIMITE).trocear(texto, ".md")
        secciones = [f.seccion for f in fragmentos]
        assert secciones == ["Introduccion", "2.3 Protocolos", "MARCO TEORICO"]

    def test_seccion_numerada_en_texto_plano(self):
        texto = "\n\n".join(["3.1 Arquitectura general", parrafo(70)])
        assert Troceador(LIMITE).trocear(texto, ".txt")[0].seccion == "3.1 Arquitectura general"

    def test_documento_corto_se_conserva(self):
        fragmentos = Troceador(LIMITE).trocear("Una carta breve.", ".txt")
        assert [f.texto for f in fragmentos] == ["Una carta breve."]

    def test_perfil_academico(self):
        texto = "Resumen. Introduccion. Resultados. Conclusiones [1] [2].\n\n" + parrafo(50)
        assert Troceador(LIMITE).trocear(texto, ".pdf")[0].tipo == "academico"

    def test_solapamiento(self):
        texto = "\n\n".join(f"Parrafo {i}. " + parrafo(60) for i in range(10))
        fragmentos = Troceador(LIMITE).trocear(texto, ".txt")
        assert len(fragmentos) > 2
        for a, b in zip(fragmentos, fragmentos[1:]):
            assert a.texto.split("\n\n")[-1] == b.texto.split("\n\n")[0]


class TestCodigo:
    CLASE_GRANDE = "\n".join(
        ["import os", "", "class Gestor:", '    """Clase enorme."""', "    ATRIBUTO = 1", ""]
        + sum(([f"    @property" if i % 5 == 0 else f"    # metodo {i}",
                f"    def metodo_{i}(self, x):",
                *[f"        valor_{j} = x * {j} + self.ATRIBUTO  # calculo {j}" for j in range(12)],
                "        return x", ""] for i in range(30)), [])
        + ["", "def suelta():", "    return 1"])

    def test_clase_grande_se_parte_por_metodos(self):
        limite = 1500
        fragmentos = Troceador(limite).trocear(self.CLASE_GRANDE, ".py", es_codigo=True)
        assert len(fragmentos) > 5
        assert all(len(f.texto) <= limite for f in fragmentos)
        # Ningun metodo queda partido: su definicion y su return estan en el
        # mismo fragmento, y aparece en uno solo.
        for i in range(30):
            con_def = [f for f in fragmentos if f"def metodo_{i}(" in f.texto]
            assert len(con_def) == 1
            cuerpo = con_def[0].texto.split(f"def metodo_{i}(", 1)[1]
            assert "valor_11 = x * 11" in cuerpo and "return x" in cuerpo

    def test_seccion_de_los_metodos(self):
        fragmentos = Troceador(1500).trocear(self.CLASE_GRANDE, ".py", es_codigo=True)
        secciones = {f.seccion for f in fragmentos}
        assert any(s and s.startswith("class Gestor > def metodo_") for s in secciones) \
            or "class Gestor" in secciones
        assert "def suelta" in " ".join(s or "" for s in secciones) or \
            any("def suelta" in f.texto for f in fragmentos)

    def test_decorador_va_con_su_funcion(self):
        codigo = "x = 1\n\n@decorador\ndef f():\n    return 2\n"
        fragmentos = Troceador(LIMITE).trocear(codigo, ".py", es_codigo=True)
        texto = "\n".join(f.texto for f in fragmentos)
        assert "@decorador\ndef f():" in texto

    def test_funcion_gigante_se_parte_por_lineas(self):
        codigo = "def enorme():\n" + "\n".join(f"    a{i} = {i}" for i in range(2000))
        fragmentos = Troceador(800).trocear(codigo, ".py", es_codigo=True)
        assert all(len(f.texto) <= 800 for f in fragmentos)
        assert all(f.seccion == "def enorme" for f in fragmentos)


class TestCabecera:
    def test_cabecera_contextual(self):
        assert cabecera_contextual("apuntes/redes.pdf", "2.3 Protocolos") == \
            "apuntes/redes.pdf › 2.3 Protocolos"
        assert cabecera_contextual("a.txt", None) == "a.txt"

    def test_texto_para_embeber_lleva_cabecera_y_fragmento(self):
        assert texto_para_embeber("a.txt", "Uno", "cuerpo") == "a.txt › Uno\n\ncuerpo"
