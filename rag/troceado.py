"""
troceado.py
Division del texto en fragmentos: prosa, texto academico y codigo (D6, M5).

Se conserva el diseno de la version 1: fragmentos pequenos para BUSCAR, donde
conviene que el vector represente un solo asunto, y vecinos para REDACTAR.
Las configuraciones de tamano (en palabras) son las mismas.

Cambios:

1. LIMITE DURO PARA TODOS LOS TIPOS (D6).
   max_size era una referencia, no un limite: un parrafo de 2000 palabras
   sin puntuacion o una clase Python de 600 lineas producian un fragmento
   enorme que el embebedor truncaba en silencio ('truncate': True), de modo
   que la mayor parte de su texto nunca llegaba al vector. Ahora ningun
   fragmento supera limite_caracteres, calculado por debajo de
   RAG_EMB_NUM_CTX. Una clase grande se parte por metodos, y un metodo
   grande por lineas.

2. SECCIONES (M5).
   Se detectan los titulos (Markdown, numeracion "2.3 Titulo", lineas cortas
   en mayusculas) y cada fragmento guarda la seccion en la que empieza. Antes
   de embeber se antepone "ruta › seccion" al texto: un fragmento que dice
   "se configura con el parametro X" no menciona de que trata, y la cabecera
   se lo dice al vector. El texto que llega al generador sigue siendo el
   fragmento limpio.

3. PAGINAS DE INICIO Y FIN.
   Cada fragmento guarda la pagina en la que empieza y en la que termina,
   para poder etiquetar los pasajes con un rango ("p. 14-15", M4).

4. PUNTUACION ORIGINAL.
   _split_into_sentences partia con re.split(r"[.!?]+\\s+") y volvia a unir
   con ". ", de modo que toda pregunta y exclamacion se convertia en punto.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from rag.texto import detectar_titulo

MARCADOR_PAGINA = re.compile(r"^\[\[PAG:(\d+)\]\]$")

# Caracteres por token supuestos para el embebedor al fijar el limite duro.
# Es deliberadamente pesimista: bge-m3 usa el tokenizador de XLM-RoBERTa, que
# en prosa espanola ronda los 4 caracteres por token pero en codigo, tablas y
# texto con muchos numeros baja a 2,5 o menos. El limite debe valer para el
# peor caso, no para el promedio.
CARACTERES_POR_TOKEN_EMB = 2.5

# Tokens reservados para la cabecera contextual (ruta y seccion) y para los
# tokens especiales del modelo.
RESERVA_CABECERA_TOKENS = 96

SEPARADOR_CABECERA = " › "

CONFIGURACIONES: Dict[str, Dict[str, int]] = {
    "texto": {"objetivo": 220, "maximo": 340, "minimo": 60, "solapamiento": 50},
    "codigo": {"objetivo": 300, "maximo": 480, "minimo": 40, "solapamiento": 60},
    "academico": {"objetivo": 200, "maximo": 300, "minimo": 55, "solapamiento": 45},
}

PATRONES_ACADEMICOS = (
    r"\b(?:Abstract|Resumen|Introduction|Introduccion|Introducción)\b",
    r"\b(?:Methodology|Metodologia|Metodología|Results|Resultados)\b",
    r"\b(?:Conclusion|Conclusiones|Bibliography|Bibliografia|Bibliografía)\b",
    r"\[\d+\]",
)


def limite_duro_caracteres(emb_num_ctx: int) -> int:
    """Caracteres maximos de un fragmento para que quepa en el embebedor."""
    return max(500, int((emb_num_ctx - RESERVA_CABECERA_TOKENS) * CARACTERES_POR_TOKEN_EMB))


def cabecera_contextual(ruta_relativa: str, seccion: Optional[str]) -> str:
    """'apuntes/redes.pdf › 2.3 Protocolos', o solo la ruta si no hay seccion."""
    return ruta_relativa + (SEPARADOR_CABECERA + seccion if seccion else "")


def texto_para_embeber(ruta_relativa: str, seccion: Optional[str], texto: str) -> str:
    """Texto que se envia al embebedor: cabecera contextual y fragmento."""
    return f"{cabecera_contextual(ruta_relativa, seccion)}\n\n{texto}"


@dataclass
class Fragmento:
    """Un fragmento listo para indexar."""

    texto: str
    tipo: str
    pagina: Optional[int] = None
    pagina_fin: Optional[int] = None
    seccion: Optional[str] = None

    @property
    def palabras(self) -> int:
        return len(self.texto.split())


def _palabras(texto: str) -> int:
    return len(texto.split())


# ============================================================
# PARTICION POR LIMITE DURO
# ============================================================

def partir_frases(texto: str) -> List[str]:
    """
    Divide en frases conservando la puntuacion original.

    Se corta DESPUES del signo, con una busqueda hacia atras, en lugar de
    consumirlo como separador.
    """
    return [f.strip() for f in re.split(r"(?<=[.!?])\s+", texto) if f.strip()]


def partir_por_limite(texto: str, limite: int, separador: str = " ") -> List[str]:
    """
    Parte un texto en trozos de como maximo 'limite' caracteres.

    Intenta respetar frases; si una frase sola ya excede el limite, la parte
    por palabras; si una palabra sola lo excede (una cadena base64, una URL
    enorme), por caracteres. Nunca devuelve un trozo mayor que el limite.
    """
    if len(texto) <= limite:
        return [texto]

    unidades: List[str] = []
    for frase in partir_frases(texto):
        if len(frase) <= limite:
            unidades.append(frase)
            continue
        for palabra in frase.split():
            if len(palabra) <= limite:
                unidades.append(palabra)
            else:
                unidades.extend(palabra[i:i + limite] for i in range(0, len(palabra), limite))

    trozos: List[str] = []
    actual = ""
    for unidad in unidades:
        candidato = f"{actual}{separador}{unidad}" if actual else unidad
        if len(candidato) <= limite:
            actual = candidato
        else:
            trozos.append(actual)
            actual = unidad
    if actual:
        trozos.append(actual)
    return trozos


def partir_lineas_por_limite(lineas: Sequence[str], limite: int,
                             palabras_max: int) -> List[List[str]]:
    """
    Agrupa lineas de codigo en bloques que no superen el limite de caracteres
    ni el de palabras. Prefiere cortar en una linea en blanco cercana al
    final del bloque para no separar una instruccion de su comentario.
    """
    bloques: List[List[str]] = []
    actual: List[str] = []
    caracteres = 0
    palabras = 0
    for linea_codigo in lineas:
        trozos = ([linea_codigo] if len(linea_codigo) <= limite
                  else [linea_codigo[i:i + limite] for i in range(0, len(linea_codigo), limite)])
        for trozo in trozos:
            if actual and (caracteres + len(trozo) + 1 > limite
                           or palabras + _palabras(trozo) > palabras_max):
                corte = len(actual)
                for i in range(len(actual) - 1, max(0, len(actual) - 15), -1):
                    if not actual[i].strip():
                        corte = i + 1
                        break
                bloques.append(actual[:corte])
                actual = actual[corte:]
                caracteres = sum(len(l) + 1 for l in actual)
                palabras = sum(_palabras(l) for l in actual)
            actual.append(trozo)
            caracteres += len(trozo) + 1
            palabras += _palabras(trozo)
    if actual:
        bloques.append(actual)
    return [b for b in bloques if any(l.strip() for l in b)]


# ============================================================
# TROCEADOR
# ============================================================

class Troceador:
    """Divide el texto en fragmentos coherentes antes de indexarlos."""

    def __init__(self, limite_caracteres: int) -> None:
        self.limite = limite_caracteres

    def trocear(self, texto: str, extension: str = "", es_codigo: bool = False) -> List[Fragmento]:
        """Punto de entrada: elige la estrategia segun el tipo de contenido."""
        if es_codigo:
            if extension.lower() == ".py":
                return self._trocear_python(texto)
            return self._trocear_codigo_generico(texto)
        tipo = "academico" if self._es_academico(texto) else "texto"
        return self._trocear_prosa(texto, tipo)

    @staticmethod
    def _es_academico(texto: str) -> bool:
        puntos = sum(len(re.findall(p, texto, re.IGNORECASE)) for p in PATRONES_ACADEMICOS)
        return puntos > 3

    # --------------------------------------------------------
    # Prosa
    # --------------------------------------------------------

    def _parrafos(self, texto: str, palabras_max: int) -> List[str]:
        """
        Divide en parrafos. Un parrafo de mas de 120 palabras se agrupa por
        frases en bloques de unas 70, como en la version 1, y cualquier bloque
        que siga superando el limite duro se parte por la fuerza.
        """
        texto = re.sub(r"\r\n|\r", "\n", texto)
        salida: List[str] = []
        for parrafo in re.split(r"\n\s*\n", texto):
            parrafo = parrafo.strip()
            if not parrafo:
                continue
            if MARCADOR_PAGINA.match(parrafo):
                salida.append(parrafo)
                continue
            if _palabras(parrafo) > 120:
                bloques = self._agrupar_frases(parrafo)
            else:
                bloques = [parrafo]
            for bloque in bloques:
                salida.extend(partir_por_limite(bloque, min(self.limite,
                                                            palabras_max * 12)))
        return salida

    @staticmethod
    def _agrupar_frases(texto: str, palabras_grupo: int = 70) -> List[str]:
        grupos: List[str] = []
        actual: List[str] = []
        cuenta = 0
        for frase in partir_frases(texto):
            n = _palabras(frase)
            if actual and cuenta + n > palabras_grupo:
                grupos.append(" ".join(actual))
                actual, cuenta = [], 0
            actual.append(frase)
            cuenta += n
        if actual:
            grupos.append(" ".join(actual))
        return grupos

    def _trocear_prosa(self, texto: str, tipo: str) -> List[Fragmento]:
        """
        Trocea prosa respetando fronteras de parrafo, con solapamiento medido
        en palabras. Cada parrafo lleva anotada su pagina y la seccion vigente,
        y el fragmento hereda las del primer y ultimo parrafo.
        """
        config = CONFIGURACIONES[tipo]
        fragmentos: List[Fragmento] = []
        actual: List[Tuple[str, Optional[int], Optional[str]]] = []
        pagina_actual: Optional[int] = None
        seccion_actual: Optional[str] = None

        def palabras_de(elementos) -> int:
            return sum(_palabras(p) for p, _, _ in elementos)

        def caracteres_de(elementos) -> int:
            return sum(len(p) + 2 for p, _, _ in elementos)

        def emitir(elementos) -> None:
            fragmentos.append(Fragmento(
                texto="\n\n".join(p for p, _, _ in elementos),
                tipo=tipo,
                pagina=elementos[0][1],
                pagina_fin=elementos[-1][1],
                seccion=elementos[0][2],
            ))

        for parrafo in self._parrafos(texto, config["maximo"]):
            marca = MARCADOR_PAGINA.match(parrafo)
            if marca:
                pagina_actual = int(marca.group(1))
                continue

            titulo = detectar_titulo(parrafo.split("\n", 1)[0])
            if titulo:
                seccion_actual = titulo

            n = _palabras(parrafo)
            excede_objetivo = (palabras_de(actual) + n > config["objetivo"]
                               and palabras_de(actual) >= config["minimo"])
            excede_limite = caracteres_de(actual) + len(parrafo) + 2 > self.limite
            # Un titulo abre fragmento nuevo si el actual ya tiene cuerpo: asi
            # la seccion de cada fragmento es la suya y no la del anterior.
            abre_seccion = bool(titulo) and palabras_de(actual) >= config["minimo"]

            if actual and (excede_objetivo or excede_limite or abre_seccion):
                emitir(actual)
                cola = [] if abre_seccion else self._cola(actual, config["solapamiento"])
                # El solapamiento nunca puede hacer que el siguiente fragmento
                # nazca ya por encima del limite duro.
                while cola and caracteres_de(cola) + len(parrafo) + 2 > self.limite:
                    cola.pop(0)
                actual = cola

            actual.append((parrafo, pagina_actual, seccion_actual))

        if actual:
            # Un resto por debajo del minimo se une al fragmento anterior si
            # cabe; un documento corto entero se conserva aunque sea pequeno
            # (la version 0 lo descartaba y nunca llegaba al indice).
            union_cabe = (fragmentos and palabras_de(actual) < config["minimo"]
                          and len(fragmentos[-1].texto) + caracteres_de(actual) <= self.limite)
            if union_cabe:
                anterior = fragmentos[-1]
                nuevos = [p for p, _, _ in actual
                          if p not in anterior.texto.split("\n\n")]
                if nuevos:
                    anterior.texto += "\n\n" + "\n\n".join(nuevos)
                anterior.pagina_fin = actual[-1][1] or anterior.pagina_fin
            else:
                emitir(actual)
        return fragmentos

    @staticmethod
    def _cola(elementos: List, palabras_objetivo: int) -> List:
        """
        Ultimos parrafos que suman aproximadamente el solapamiento pedido.
        Se conserva al menos uno siempre que quepa, para que una frase partida
        entre dos fragmentos siga siendo recuperable desde cualquiera.
        """
        if palabras_objetivo <= 0:
            return []
        cola: List = []
        total = 0
        for elemento in reversed(elementos):
            n = _palabras(elemento[0])
            if cola and total + n > palabras_objetivo:
                break
            cola.insert(0, elemento)
            total += n
            if total >= palabras_objetivo:
                break
        return cola

    # --------------------------------------------------------
    # Codigo
    # --------------------------------------------------------

    _INICIO_BLOQUE_PY = re.compile(r"^(?:async\s+def|def|class)\s+(\w+)")

    def _bloques_python(self, lineas: List[str], contexto: str) -> List[Tuple[List[str], str]]:
        """
        Divide lineas de Python en bloques (lineas, seccion).

        Los decoradores se unen a la definicion que decoran, que la version 1
        dejaba colgando al final del fragmento anterior. Un bloque que supera
        el limite se subdivide: si contiene definiciones anidadas (una clase
        con metodos), por esas definiciones, con la cabecera de la clase como
        bloque propio; si no, por lineas.
        """
        config = CONFIGURACIONES["codigo"]
        no_vacias = [l for l in lineas if l.strip()]
        if not no_vacias:
            return []
        base = min(len(l) - len(l.lstrip()) for l in no_vacias)

        bloques: List[Tuple[List[str], str]] = []
        sueltas: List[str] = []
        i = 0
        while i < len(lineas):
            linea_codigo = lineas[i]
            sangria = len(linea_codigo) - len(linea_codigo.lstrip())
            limpia = linea_codigo.strip()
            es_inicio = sangria == base and (limpia.startswith("@")
                                            or self._INICIO_BLOQUE_PY.match(limpia))
            if not es_inicio:
                sueltas.append(linea_codigo)
                i += 1
                continue

            if any(l.strip() for l in sueltas):
                bloques.append((sueltas, contexto))
            sueltas = []

            # Decoradores y definicion.
            inicio = i
            while i < len(lineas) and lineas[i].strip().startswith("@"):
                i += 1
            if i >= len(lineas):
                sueltas = lineas[inicio:]
                break
            cabecera = self._INICIO_BLOQUE_PY.match(lineas[i].strip())
            nombre = ""
            if cabecera:
                clase = lineas[i].strip().split()[0]
                nombre = f"{'class' if clase == 'class' else 'def'} {cabecera.group(1)}"
            i += 1
            while i < len(lineas):
                siguiente = lineas[i]
                if siguiente.strip() and len(siguiente) - len(siguiente.lstrip()) <= base:
                    break
                i += 1
            bloque = lineas[inicio:i]
            # Las lineas en blanco finales pertenecen al hueco, no al bloque.
            while bloque and not bloque[-1].strip():
                bloque.pop()
                i -= 1
            i = max(i, inicio + 1)

            seccion = f"{contexto} > {nombre}" if contexto and nombre else (nombre or contexto)
            texto = "\n".join(bloque)
            if (len(texto) <= self.limite and _palabras(texto) <= config["maximo"]):
                bloques.append((bloque, seccion))
                continue

            # Bloque demasiado grande: se busca el cuerpo anidado.
            cuerpo_desde = next((k for k, l in enumerate(bloque)
                                 if k > 0 and l.strip() and (
                                     l.strip().startswith("@")
                                     or self._INICIO_BLOQUE_PY.match(l.strip()))), None)
            if cuerpo_desde is not None:
                if any(l.strip() for l in bloque[:cuerpo_desde]):
                    for trozo in partir_lineas_por_limite(bloque[:cuerpo_desde], self.limite,
                                                         config["maximo"]):
                        bloques.append((trozo, seccion))
                bloques.extend(self._bloques_python(bloque[cuerpo_desde:], seccion))
            else:
                for trozo in partir_lineas_por_limite(bloque, self.limite, config["maximo"]):
                    bloques.append((trozo, seccion))

        if any(l.strip() for l in sueltas):
            bloques.append((sueltas, contexto))

        # Las lineas sueltas grandes (un modulo sin funciones) tambien se
        # someten al limite.
        acotados: List[Tuple[List[str], str]] = []
        for bloque, seccion in bloques:
            texto = "\n".join(bloque)
            if len(texto) > self.limite or _palabras(texto) > config["maximo"]:
                acotados.extend((t, seccion) for t in
                                partir_lineas_por_limite(bloque, self.limite, config["maximo"]))
            else:
                acotados.append((bloque, seccion))
        return acotados

    @staticmethod
    def _seccion_comun(secciones: Sequence[str]) -> Optional[str]:
        """Prefijo comun de rutas 'class A > def b' al empaquetar varios bloques."""
        partes = [s.split(" > ") if s else [] for s in secciones]
        if not partes:
            return None
        comun: List[str] = []
        for nivel in zip(*partes):
            if all(n == nivel[0] for n in nivel):
                comun.append(nivel[0])
            else:
                break
        return " > ".join(comun) or None

    def _trocear_python(self, codigo: str) -> List[Fragmento]:
        """
        Empaqueta los bloques de Python en fragmentos de tamano objetivo.

        Un bloque nunca se parte al empaquetar (ya viene acotado por el
        limite); solo se decide donde empieza el fragmento siguiente.
        """
        config = CONFIGURACIONES["codigo"]
        bloques = self._bloques_python(codigo.split("\n"), "")
        fragmentos: List[Fragmento] = []
        actual: List[Tuple[List[str], str]] = []

        def texto_de(elementos) -> str:
            return "\n".join("\n".join(b) for b, _ in elementos)

        for bloque, seccion in bloques:
            candidato = texto_de(actual + [(bloque, seccion)])
            if actual and (_palabras(candidato) > config["objetivo"]
                           or len(candidato) > self.limite):
                fragmentos.append(Fragmento(texto_de(actual), "codigo",
                                            seccion=self._seccion_comun([s for _, s in actual])))
                actual = []
            actual.append((bloque, seccion))
        if actual:
            fragmentos.append(Fragmento(texto_de(actual), "codigo",
                                        seccion=self._seccion_comun([s for _, s in actual])))
        return [f for f in fragmentos if f.texto.strip()]

    def _trocear_codigo_generico(self, codigo: str) -> List[Fragmento]:
        """Codigo de otros lenguajes: por lineas, con el mismo limite duro."""
        config = CONFIGURACIONES["codigo"]
        return [Fragmento("\n".join(bloque), "codigo")
                for bloque in partir_lineas_por_limite(codigo.split("\n"), self.limite,
                                                       config["objetivo"])]
