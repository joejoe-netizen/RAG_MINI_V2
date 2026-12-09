"""Tests de verificacion de citas (M7)."""

from rag.citas import extraer_citas, verificar
from rag.recuperacion import Pasaje


def pasaje(archivo, pagina=None, fin=None):
    return Pasaje(archivo, "texto", pagina, fin, None, [0], [])


ENVIADOS = [pasaje("apuntes/redes.pdf", 14, 15), pasaje("otros/notas.txt")]


def test_extrae_formas_habituales():
    citas = extraer_citas("Dato [Archivo: apuntes/redes.pdf, p. 14] y otro [notas.txt] "
                          "y [redes.pdf, pags. 14-15].")
    assert [(c.archivo, c.pagina, c.pagina_fin) for c in citas] == [
        ("apuntes/redes.pdf", 14, 14), ("notas.txt", None, None), ("redes.pdf", 14, 15)]


def test_ignora_corchetes_que_no_son_citas():
    assert extraer_citas("lista[0], [3.5], [np.array] y [nota importante]") == []


def test_citas_correctas_no_avisan():
    respuesta = ("TCP es fiable [Archivo: apuntes/redes.pdf, p. 15]. "
                 "Ver tambien [redes.pdf, p. 14] y [notas.txt].")
    assert verificar(respuesta, ENVIADOS) == ([], 3)


def test_archivo_no_enviado():
    avisos, total = verificar("Segun [Archivo: manual.pdf, p. 3].", ENVIADOS)
    assert total == 1
    assert avisos == ["Aviso: la cita [Archivo: manual.pdf, p. 3] no corresponde a "
                      "ningun fragmento consultado."]


def test_pagina_fuera_de_rango():
    avisos, _ = verificar("Dato [Archivo: apuntes/redes.pdf, p. 40].", ENVIADOS)
    assert len(avisos) == 1


def test_varias_citas_en_un_corchete():
    avisos, total = verificar("Dato [redes.pdf, p. 14; manual.pdf, p. 2].", ENVIADOS)
    assert total == 2 and len(avisos) == 1


def test_pagina_en_documento_sin_paginas_se_acepta():
    assert verificar("[Archivo: otros/notas.txt, p. 2]", ENVIADOS)[0] == []


def test_la_misma_cita_repetida_avisa_una_vez():
    avisos, _ = verificar("[x.pdf] y otra vez [x.pdf]", ENVIADOS)
    assert len(avisos) == 1
