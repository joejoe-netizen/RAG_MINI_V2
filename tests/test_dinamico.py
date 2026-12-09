"""Tests del perfil dinamico (F1): preguntas propuestas, hechos, /memoria."""

import hashlib
import json
import re

import numpy as np
import pytest

from perfil.comportamiento import Comportamiento
from perfil.dinamico import (categoria_sensible, evidencia_literal, extraer_hechos,
                             proponer_preguntas, validar_propuesta)
from perfil.gestor import GestorPerfil
from perfil.interaccion import sesion_conoceme, sesion_memoria
from rag.texto import sin_tildes


def embebedor(textos):
    """Bolsa de palabras con hash: textos con las mismas palabras son muy similares."""
    salida = []
    for t in textos:
        v = np.zeros(128, dtype="float32")
        for palabra in re.findall(r"[a-z0-9]+", sin_tildes(t)):
            if len(palabra) > 2:
                v[int(hashlib.md5(palabra.encode()).hexdigest(), 16) % 128] += 1
        v[127] += 0.01
        salida.append(v / np.linalg.norm(v))
    return np.stack(salida)


@pytest.fixture
def gestor(tmp_path):
    g = GestorPerfil(tmp_path / "p.db")
    yield g
    g.cerrar()


def propuesta(**cambios):
    base = {"categoria": "tecnico", "pregunta": "Que base de datos usas en Django?",
            "declaracion": "Base de datos que usa el usuario con Django: {respuesta}",
            "motivo": "su consulta sobre Django"}
    base.update(cambios)
    return base


class TestValidacion:
    def test_valida(self):
        assert validar_propuesta(propuesta()) is None

    @pytest.mark.parametrize("cambio,motivo", [
        ({"declaracion": "Base de datos del usuario"}, "{respuesta}"),
        ({"declaracion": "Que base de datos usa? {respuesta}"}, "signos"),
        ({"declaracion": "Base de datos que prefieres: {respuesta}"}, "segunda persona"),
        ({"declaracion": "Tu base de datos: {respuesta}"}, "segunda persona"),
        ({"categoria": "memoria"}, "enum"),
        ({"categoria": "salud"}, "enum"),
        ({"pregunta": "Y?"}, "longitud"),
        ({"motivo": "x" * 200}, "longitud"),
    ])
    def test_rechazos(self, cambio, motivo):
        assert motivo in validar_propuesta(propuesta(**cambio))


class TestProponer:
    def llamada(self, propuestas):
        def llamar(prompt, sistema, esquema):
            llamar.prompt = prompt
            llamar.esquema = esquema
            return json.dumps({"preguntas": propuestas})
        return llamar

    def test_guarda_las_validas_con_origen_y_motivo(self, gestor):
        llamada = self.llamada([propuesta(), propuesta(declaracion="Tu BD: {respuesta}",
                                                       pregunta="Otra pregunta distinta?")])
        ids = proponer_preguntas(gestor, llamada, embebedor, ["como uso Django con Postgres"], 2)
        assert len(ids) == 1
        pregunta = gestor.pregunta_por_id(ids[0])
        assert pregunta["origen"] == "modelo" and pregunta["motivo"] == "su consulta sobre Django"
        assert "como uso Django con Postgres" in llamada.prompt
        assert llamada.esquema["properties"]["preguntas"]["maxItems"] == 2
        assert "memoria" not in llamada.esquema["properties"]["preguntas"]["items"][
            "properties"]["categoria"]["enum"]

    def test_descarta_duplicados_semanticos_incluidas_descartadas(self, gestor):
        # Casi identica a una del catalogo.
        casi = propuesta(pregunta="Cual es tu lenguaje de programacion principal ahora?",
                         declaracion="Lenguaje principal del usuario: {respuesta}")
        assert proponer_preguntas(gestor, self.llamada([casi]), embebedor, ["x"], 2) == []
        # Parecida a una descartada.
        id_desc = gestor.agregar_pregunta("tecnico", "Usas Docker en tus proyectos?",
                                          "Docker: {respuesta}", origen="modelo")
        gestor.descartar(id_desc)
        docker = propuesta(pregunta="Usas Docker en tus proyectos personales?",
                           declaracion="Uso de Docker por el usuario: {respuesta}")
        assert proponer_preguntas(gestor, self.llamada([docker]), embebedor, ["x"], 2) == []

    def test_duplicados_entre_las_propias_propuestas(self, gestor):
        a = propuesta(pregunta="Que base de datos usas con Django normalmente?")
        b = propuesta(pregunta="Que base de datos usas con Django habitualmente?")
        assert len(proponer_preguntas(gestor, self.llamada([a, b]), embebedor, ["x"], 2)) == 1

    def test_fallos_devuelven_lista_vacia(self, gestor):
        def falla(*a):
            raise RuntimeError("caido")
        assert proponer_preguntas(gestor, falla, embebedor, ["x"], 2) == []
        assert proponer_preguntas(gestor, lambda *a: "basura", embebedor, ["x"], 2) == []

    def test_conoceme_pregunta_primero_las_del_modelo_con_motivo(self, gestor):
        ids = proponer_preguntas(gestor, self.llamada([propuesta()]), embebedor, ["x"], 1)
        salida = []
        entradas = iter(["PostgreSQL", "listo"])
        sesion_conoceme(gestor, 4, 30, 7, None, lambda _: next(entradas), salida.append,
                        prioritarias=ids)
        assert salida.index("(surge de: su consulta sobre Django)") < \
            salida.index("Que base de datos usas en Django?")
        assert gestor.valores_facetas() is not None
        assert any(f["texto"] == "Que base de datos usas en Django?"
                   for f in gestor.respuestas_actuales())


class TestHechos:
    MENSAJES = ["Estoy migrando mi proyecto de Django a PostgreSQL 16",
                "uso neovim con lazy.nvim para todo",
                "tengo diabetes y a veces me cuesta concentrarme",
                "mi esposa trabaja en un banco"]

    def llamada(self, hechos):
        def llamar(prompt, sistema, esquema):
            llamar.prompt = prompt
            return json.dumps({"hechos": hechos})
        return llamar

    HECHOS = [
        {"clave": "base_de_datos", "categoria": "tecnico", "valor": "PostgreSQL 16",
         "evidencia": "migrando mi proyecto de Django a PostgreSQL 16"},
        {"clave": "editor_habitual", "categoria": "tecnico", "valor": "neovim",
         "evidencia": "uso neovim con lazy.nvim"},
        {"clave": "lenguaje", "categoria": "tecnico", "valor": "Rust",
         "evidencia": "programo todo en Rust"},  # inventada
        {"clave": "condicion", "categoria": "contexto", "valor": "diabetes",
         "evidencia": "tengo diabetes"},
        {"clave": "trabajo_esposa", "categoria": "contexto", "valor": "banco",
         "evidencia": "mi esposa trabaja en un banco"},
    ]

    def test_salvaguardas(self, gestor):
        r = extraer_hechos(gestor, self.llamada(self.HECHOS), self.MENSAJES, Comportamiento())
        assert sorted(g["clave"] for g in r.guardados) == ["base_de_datos", "editor_habitual"]
        motivos = {d["clave"]: d["motivo"] for d in r.descartados}
        assert "evidencia" in motivos["lenguaje"]
        assert "salud" in motivos["condicion"]
        assert "terceros" in motivos["trabajo_esposa"] or "finanzas" in motivos["trabajo_esposa"]
        assert all(h["estado"] == "pendiente" for h in gestor.listar_hechos())

    def test_guardado_automatico_autorizado(self, gestor):
        extraer_hechos(gestor, self.llamada(self.HECHOS[:1]), self.MENSAJES,
                       Comportamiento(deduccion="deducir_automatico"))
        assert gestor.listar_hechos()[0]["estado"] == "confirmado"

    def test_solo_declarado_desactiva(self, gestor):
        def no_llamar(*a):
            raise AssertionError("no deberia llamarse")
        r = extraer_hechos(gestor, no_llamar, self.MENSAJES,
                           Comportamiento(deduccion="solo_declarado"))
        assert r.omitida and not gestor.listar_hechos()

    def test_temas_prohibidos(self, gestor):
        r = extraer_hechos(gestor, self.llamada(self.HECHOS[:2]), self.MENSAJES,
                           Comportamiento(temas_prohibidos=["neovim"]), embebedor)
        assert [g["clave"] for g in r.guardados] == ["base_de_datos"]
        assert "no guardar" in r.descartados[0]["motivo"]

    def test_reemplazo_mueve_al_historial(self, gestor):
        extraer_hechos(gestor, self.llamada(self.HECHOS[:1]), self.MENSAJES, Comportamiento())
        nuevo = dict(self.HECHOS[0], valor="PostgreSQL 17",
                     evidencia="ahora uso PostgreSQL 17")
        extraer_hechos(gestor, self.llamada([nuevo]), ["ahora uso PostgreSQL 17"],
                       Comportamiento())
        assert gestor.listar_hechos()[0]["valor"] == "PostgreSQL 17"
        assert [h["valor"] for h in gestor.historial_hecho("base_de_datos")] == ["PostgreSQL 16"]

    def test_evidencia_literal(self):
        assert evidencia_literal("Uso NEOVIM  con lazy", ["uso neovim con lazy.nvim"])
        assert not evidencia_literal("uso vim", ["uso neovim con lazy.nvim"])
        assert not evidencia_literal("uso", ["uso neovim"])  # demasiado corta

    @pytest.mark.parametrize("texto,categoria", [
        ("mi contrasena es 1234", "credenciales"), ("mi sueldo es alto", "finanzas"),
        ("voy a terapia", "salud"), ("mi hermano programa", "terceros"),
    ])
    def test_sensibles(self, texto, categoria):
        assert categoria_sensible(texto) == categoria
        assert categoria_sensible("uso neovim y django") is None


class TestMemoria:
    def test_aceptar_rechazar_editar(self, gestor):
        for clave in ("a_uno", "b_dos", "c_tres", "d_cuatro"):
            gestor.guardar_hecho(clave, "tecnico", f"valor {clave}", "ev")
        entradas = iter(["a", "r", "e", "valor corregido", "l"])
        salida = []
        cuenta = sesion_memoria(gestor, lambda _: next(entradas), salida.append)
        assert cuenta == {"aceptados": 1, "rechazados": 1, "editados": 1}
        estados = {h["clave"]: (h["estado"], h["valor"], h["origen"])
                   for h in gestor.listar_hechos()}
        assert estados["a_uno"][0] == "confirmado"
        assert estados["b_dos"][0] == "rechazado"
        assert estados["c_tres"] == ("confirmado", "valor corregido", "usuario")
        assert estados["d_cuatro"][0] == "pendiente"

    def test_rechazado_no_reaparece(self, gestor):
        gestor.guardar_hecho("x_y", "tecnico", "v", "ev")
        gestor.cambiar_estado_hecho("x_y", "rechazado")
        assert gestor.guardar_hecho("x_y", "tecnico", "v", "ev") == "igual"
        assert gestor.listar_hechos(["pendiente"]) == []


class TestEnElAsistente:
    def test_extraccion_cada_n_turnos_y_al_salir(self, config, ollama, cliente, tmp_path, capsys):
        from rag.asistente import Asistente
        config.extraer_cada = 2
        perfil = GestorPerfil(tmp_path / "p.db")
        a = Asistente(config, cliente, escribir=lambda s: None, perfil=perfil)
        extracciones = []

        def responder(cuerpo):
            if cuerpo.get("format"):
                extracciones.append(cuerpo["messages"][-1]["content"])
                return json.dumps({"hechos": []})
            return "respuesta"
        ollama.respuesta_chat = responder
        a.responder("uno")
        assert extracciones == []
        a.responder("dos")
        assert len(extracciones) == 1 and "- uno" in extracciones[0]
        a.responder("tres")
        a.cmd_salir("")
        assert len(extracciones) == 2 and "- tres" in extracciones[1]
        assert "- uno" not in extracciones[1]
        perfil.cerrar()

    def test_olvidar(self, config, cliente, tmp_path):
        from rag.asistente import Asistente
        perfil = GestorPerfil(tmp_path / "p.db")
        perfil.guardar_hecho("editor", "tecnico", "vim")
        salida = []
        a = Asistente(config, cliente, escribir=salida.append, perfil=perfil)
        a.cmd_olvidar("editor")
        a.cmd_olvidar("editor")
        assert "Se borro 'editor'" in salida[0] and "No hay ningun dato" in salida[1]
        perfil.cerrar()
