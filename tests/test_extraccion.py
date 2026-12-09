"""Tests de extraccion y limpieza de documentos (D7, M6)."""

from pathlib import Path

import docx
import pytest

from rag.extraccion import (extensiones_admitidas, extraer, extraer_docx,
                            limpiar_paginas_pdf, quitar_cabeceras_y_pies, unir_lineas)
from rag.texto import detectar_titulo


class TestUnirLineas:
    def test_une_palabra_cortada_con_guion(self):
        assert unir_lineas("la configu-\nracion de red") == "la configuracion de red"

    def test_no_une_guion_ante_mayuscula(self):
        # "Norte-" + "Sur" es un compuesto, no una palabra cortada.
        assert "Norte- Sur" in unir_lineas("eje Norte-\nSur del pais")

    def test_une_lineas_de_un_parrafo(self):
        texto = ("El protocolo TCP garantiza la entrega ordenada\n"
                 "de los segmentos mediante numeros de secuencia\n"
                 "y acuses de recibo.")
        assert unir_lineas(texto) == (
            "El protocolo TCP garantiza la entrega ordenada de los segmentos "
            "mediante numeros de secuencia y acuses de recibo.")

    def test_linea_corta_con_punto_cierra_parrafo(self):
        texto = ("Una linea larga de un parrafo que ocupa todo el ancho de la pagina\n"
                 "y termina aqui.\n"
                 "Otro parrafo empieza en esta linea que tambien es bastante larga\n"
                 "y sigue.")
        parrafos = unir_lineas(texto).split("\n\n")
        assert len(parrafos) == 2
        assert parrafos[0].endswith("termina aqui.")

    def test_titulo_es_parrafo_propio(self):
        texto = "texto previo sin punto\n2.3 Protocolos de enlace\nEl enlace se establece"
        parrafos = unir_lineas(texto).split("\n\n")
        assert "2.3 Protocolos de enlace" in parrafos

    def test_vinetas_no_se_funden(self):
        texto = "Pasos a seguir en orden\n- instalar\n- configurar"
        assert "\n- instalar\n- configurar" in unir_lineas(texto)


class TestCabecerasYPies:
    def _paginas(self, n=5):
        temas = ["enrutamiento", "conmutacion", "direccionamiento", "transporte",
                 "aplicacion", "seguridad", "enlace"]
        return [f"Universidad X - Apuntes de Redes\nContenido propio sobre {temas[i]}.\n"
                f"Detalle de {temas[i]} y {temas[i + 1]}.\nPagina {i + 1} de {n}"
                for i in range(n)]

    def test_quita_cabecera_y_numero_de_pagina(self):
        limpias = quitar_cabeceras_y_pies(self._paginas())
        for pagina in limpias:
            assert "Universidad X" not in pagina
            assert "Pagina" not in pagina
            assert "Contenido propio" in pagina

    def test_con_pocas_paginas_no_toca_nada(self):
        paginas = self._paginas(2)
        assert quitar_cabeceras_y_pies(paginas) == paginas

    def test_linea_repetida_en_el_cuerpo_se_conserva(self):
        cuerpo = "a\nb\nc\nLa definicion clave\nd\ne\nf"
        paginas = [f"cab {i}\n{cuerpo}\npie" for i in range(5)]
        limpias = quitar_cabeceras_y_pies(paginas)
        assert all("La definicion clave" in p for p in limpias)

    def test_marcadores_de_pagina(self):
        texto = limpiar_paginas_pdf(["uno", "", "tres"])
        assert texto == "[[PAG:1]]\n\nuno\n\n[[PAG:3]]\n\ntres"


class TestTitulos:
    @pytest.mark.parametrize("linea,esperado", [
        ("## Configuracion de red", "Configuracion de red"),
        ("2.3 Protocolos de enlace", "2.3 Protocolos de enlace"),
        ("INTRODUCCION", "INTRODUCCION"),
        ("MARCO TEORICO", "MARCO TEORICO"),
    ])
    def test_detecta(self, linea, esperado):
        assert detectar_titulo(linea) == esperado

    @pytest.mark.parametrize("linea", [
        "HARDE1302", "3. se abre el archivo y se lee.", "Texto normal de un parrafo.",
        "", "OK",
    ])
    def test_no_detecta(self, linea):
        assert detectar_titulo(linea) is None


class TestDocx:
    def test_tablas_en_orden_y_titulos(self, tmp_path: Path):
        documento = docx.Document()
        documento.add_heading("Tarifas", level=2)
        documento.add_paragraph("Antes de la tabla.")
        tabla = documento.add_table(rows=2, cols=3)
        for i, fila in enumerate([("Plan", "Precio", "Datos"), ("Basico", "10", "5 GB")]):
            for j, valor in enumerate(fila):
                tabla.cell(i, j).text = valor
        documento.add_paragraph("Despues de la tabla.")
        ruta = tmp_path / "t.docx"
        documento.save(ruta)

        texto = extraer_docx(ruta)
        assert texto.split("\n\n") == [
            "## Tarifas", "Antes de la tabla.",
            "Plan | Precio | Datos\nBasico | 10 | 5 GB", "Despues de la tabla."]

    def test_celdas_combinadas_no_se_duplican(self, tmp_path: Path):
        documento = docx.Document()
        tabla = documento.add_table(rows=1, cols=3)
        combinada = tabla.cell(0, 0).merge(tabla.cell(0, 1))
        combinada.text = "Unida"
        tabla.cell(0, 2).text = "Sola"
        ruta = tmp_path / "c.docx"
        documento.save(ruta)
        assert extraer_docx(ruta) == "Unida | Sola"


class TestExtraer:
    def test_doc_sin_conversion_se_omite_con_aviso(self, tmp_path: Path):
        ruta = tmp_path / "viejo.doc"
        ruta.write_bytes(b"\xd0\xcf\x11\xe0binario")
        resultado = extraer(ruta, convertir=False)
        assert resultado.omitido
        assert ".doc" in resultado.avisos[0]

    def test_txt_latin1(self, tmp_path: Path):
        ruta = tmp_path / "a.txt"
        ruta.write_bytes("configuración".encode("latin-1"))
        assert extraer(ruta).texto == "configuración"

    def test_archivo_danado_no_lanza(self, tmp_path: Path):
        ruta = tmp_path / "roto.pdf"
        ruta.write_bytes(b"no soy un pdf")
        resultado = extraer(ruta)
        assert resultado.omitido and resultado.avisos

    def test_extensiones_de_codigo_solo_si_se_piden(self):
        assert ".py" not in extensiones_admitidas(False)
        assert ".py" in extensiones_admitidas(True)
        assert ".doc" in extensiones_admitidas(False)
