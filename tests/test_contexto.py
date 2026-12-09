"""Tests del presupuesto de tokens y del armado del material (D3)."""

from rag.contexto import (CABECERA_MATERIAL, calcular_presupuesto, formatear_material,
                          recortar_historial)
from rag.ollama_cliente import CalibradorTokens
from rag.recuperacion import Pasaje


def turnos(n, largo=4000):
    mensajes = []
    for i in range(n):
        mensajes.append({"role": "user", "content": f"pregunta {i}"})
        mensajes.append({"role": "assistant", "content": f"respuesta {i} " + "x" * largo})
    return mensajes


def pasaje(archivo, texto, pagina=None, fin=None):
    return Pasaje(archivo, texto, pagina, fin, None, [0], [])


class TestPresupuesto:
    def test_caso_del_encargo_cabe_en_la_ventana(self):
        p = calcular_presupuesto(16384, 1536, 600, 50, 256, con_material=True)
        assert p.respuesta + p.sistema + p.pregunta + p.margen + p.material + p.historial \
            <= 16384
        assert p.material == int(16384 * 0.45)
        assert p.historial > 0

    def test_sin_material_todo_para_el_historial(self):
        p = calcular_presupuesto(16384, 1536, 600, 50, 256, con_material=False)
        assert p.material == 0
        assert p.historial == 16384 - 1536 - 600 - 50 - 256

    def test_modo_pensante_reduce_el_material(self):
        normal = calcular_presupuesto(8192, 1536, 600, 50, 256, True)
        pensando = calcular_presupuesto(8192, 4096, 600, 50, 256, True)
        assert pensando.material < normal.material

    def test_nunca_negativo(self):
        p = calcular_presupuesto(2048, 4096, 600, 50, 256, True)
        assert p.material == 0 and p.historial == 0


class TestHistorial:
    def test_diez_turnos_largos_se_recortan(self):
        historial = turnos(10, largo=6000)  # unos 1500 tokens por respuesta
        conservado, descartados = recortar_historial(historial, 5000, CalibradorTokens())
        assert descartados > 0
        assert conservado[-1]["content"].startswith("respuesta 9")
        assert CalibradorTokens().tokens_mensajes(conservado) <= 5000

    def test_por_pares_y_empieza_por_usuario(self):
        historial = [{"role": "assistant", "content": "suelta"}] + turnos(3, 100)
        conservado, _ = recortar_historial(historial, 10_000, CalibradorTokens())
        assert conservado[0]["role"] == "user"
        assert len(conservado) == 6

    def test_presupuesto_cero(self):
        assert recortar_historial(turnos(2), 0, CalibradorTokens()) == ([], 2)

    def test_usa_la_calibracion(self):
        historial = turnos(4, 2000)
        cal_generosa = CalibradorTokens(6.0)
        cal_estricta = CalibradorTokens(2.0)
        a, _ = recortar_historial(historial, 1500, cal_generosa)
        b, _ = recortar_historial(historial, 1500, cal_estricta)
        assert len(a) > len(b)


class TestMaterial:
    def test_etiquetas_y_separadores(self):
        texto, usados = formatear_material(
            [pasaje("apuntes/redes.pdf", "TCP. " * 100, 14, 15), pasaje("b.txt", "Otro. " * 80)],
            10_000)
        assert texto.startswith(CABECERA_MATERIAL)
        assert "[Archivo: apuntes/redes.pdf, p. 14-15]" in texto
        assert "[Archivo: b.txt]" in texto
        assert len(usados) == 2

    def test_respeta_el_presupuesto_y_recorta_en_frase(self):
        largo = "Frase completa numero uno. " * 200
        texto, usados = formatear_material([pasaje("a.txt", largo), pasaje("b.txt", largo)], 2000)
        assert len(texto) <= 2000
        assert texto.endswith(".")
        assert [u.archivo for u in usados] == ["a.txt"]
        assert len(usados[0].texto) < len(largo)

    def test_presupuesto_insuficiente(self):
        assert formatear_material([pasaje("a.txt", "x " * 500)], 100) == ("", [])
