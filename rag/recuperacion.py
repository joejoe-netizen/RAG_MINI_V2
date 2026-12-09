"""
recuperacion.py
Busqueda en los documentos: via densa, via lexica (BM25), fusion RRF, puerta
de relevancia, consulta multiple, filtro por ruta y fusion de vecinos en
pasajes.

Cambios de fondo respecto de la version 1:

D1. SIN CORTE PROPORCIONAL SOBRE RRF.
    _filtrar_por_proporcion aplicaba RAG_PROPORCION (0,70) sobre
    puntuaciones RRF. Con k=60, un fragmento primero en ambas vias puntua
    2/61 = 0,0328 y el corte queda en 0,0230; uno hallado solo por BM25 en
    primera posicion puntua 1/61 = 0,0164 y se descartaba. En la practica
    solo sobrevivian los fragmentos hallados por las dos vias, lo que anulaba
    el motivo de tener BM25 (codigos, siglas, nombres propios). Ademas, RRF
    codifica posicion y no relevancia: un corte relativo sobre el no tiene
    sentido. Ahora, con fusion o via lexica se toma el top_k en orden RRF, y
    el corte proporcional solo se aplica cuando todas las listas son densas,
    sobre el coseno.

D2. PUERTA DE RELEVANCIA EXPLICITA.
    En la version 1 el sistema casi nunca podia decir "no encontre nada":
    BM25 aportaba candidatos en cuanto coincidia una sola palabra de
    contenido. Ahora la decision de si hay material relevante es una puerta
    separada de la ordenacion. Se abre si:
      - el mejor coseno de la via densa alcanza RAG_UMBRAL, o
      - la mejor puntuacion BM25 alcanza RAG_BM25_MIN.
    Con reranker activo, la puerta es la probabilidad del mejor candidato
    frente a RAG_RERANK_MIN, y ademas solo se envian los que la superan.

    RAG_UMBRAL cumple tambien su papel anterior de prefiltro de la via
    densa: un fragmento con coseno inferior no entra en la fusion. Asi, si la
    puerta se abre por una coincidencia lexica exacta, la via densa no
    rellena el resto del top_k con fragmentos que no tratan el tema.

M3. CONSULTA MULTIPLE.
    Cuando se reescribe la consulta se busca con la original Y con la
    reescrita, y las cuatro listas (dos densas, dos lexicas) se fusionan por
    RRF. Si la reescritura se desvia, la original compensa.

M4. PASAJES.
    Los fragmentos contiguos del mismo archivo (aciertos y vecinos) se unen en
    un unico pasaje, se elimina el solapamiento que el troceador repite entre
    fragmentos consecutivos y se etiqueta con el rango de paginas.

F2. FILTRO POR RUTA.
    La busqueda puede restringirse a los fragmentos cuya ruta relativa
    empieza por un prefijo (un archivo o una carpeta).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rag.config import Config
from rag.indice import Indice
from rag.ollama_cliente import ClienteOllama, ErrorEmbeddings, ErrorOllama
from rag.texto import sin_tildes, tokenizar_bm25

# BM25 es opcional. Sin el, la busqueda es solo densa y el arranque avisa.
try:
    from rank_bm25 import BM25Okapi
    BM25_DISPONIBLE = True
except ImportError:
    BM25Okapi = None
    BM25_DISPONIBLE = False

# Constante de RRF. 60 es el valor del articulo original (Cormack et al.,
# 2009) y el habitual: amortigua el peso de las primeras posiciones para que
# una sola via no domine la fusion.
RRF_K = 60

ESTADO_OK = "ok"
ESTADO_SIN_DOCUMENTOS = "sin_documentos"
ESTADO_SIN_COINCIDENCIAS = "sin_coincidencias"
ESTADO_SIN_RUTA = "sin_ruta"
ESTADO_ERROR_EMBEDDINGS = "error_embeddings"


# ============================================================
# ESTRUCTURAS
# ============================================================

@dataclass
class Candidato:
    """Un fragmento candidato con las puntuaciones de cada via."""

    indice: int
    coseno: Optional[float] = None
    bm25: Optional[float] = None
    rrf: Optional[float] = None
    rerank: Optional[float] = None


@dataclass
class Puerta:
    """Decision de la puerta de relevancia y su explicacion para depurar."""

    abierta: bool
    motivo: str


@dataclass
class ResultadoBusqueda:
    estado: str
    seleccionados: List[Candidato] = field(default_factory=list)
    candidatos: List[Candidato] = field(default_factory=list)
    puerta: Optional[Puerta] = None
    criterio: str = ""
    consultas: List[str] = field(default_factory=list)
    mensaje: str = ""
    sugerencias: List[str] = field(default_factory=list)


@dataclass
class Pasaje:
    """Fragmentos contiguos de un archivo unidos en un solo texto (M4)."""

    archivo: str
    texto: str
    pagina: Optional[int]
    pagina_fin: Optional[int]
    seccion: Optional[str]
    indices: List[int]
    candidatos: List[Candidato]

    @property
    def paginas(self) -> str:
        """'14', '14-15' o cadena vacia si el documento no tiene paginas."""
        if self.pagina is None:
            return ""
        if self.pagina_fin is None or self.pagina_fin == self.pagina:
            return str(self.pagina)
        return f"{self.pagina}-{self.pagina_fin}"

    @property
    def etiqueta(self) -> str:
        """Etiqueta de cita: 'Archivo: apuntes/redes.pdf, p. 14-15'."""
        return f"Archivo: {self.archivo}" + (f", p. {self.paginas}" if self.paginas else "")


# ============================================================
# FUNCIONES PURAS
# ============================================================

def fusionar_rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> Dict[int, float]:
    """
    Reciprocal Rank Fusion.

    Combina varias ordenaciones usando solo la POSICION de cada documento,
    nunca su puntuacion: un coseno de bge-m3 y una puntuacion BM25 no viven en
    la misma escala, y normalizarlas para sumarlas introduciria mas
    arbitrariedad de la que resuelve.
    """
    puntos: Dict[int, float] = {}
    for ranking in rankings:
        for posicion, idx in enumerate(ranking):
            puntos[idx] = puntos.get(idx, 0.0) + 1.0 / (k + posicion + 1)
    return puntos


def evaluar_puerta(coseno_max: Optional[float], bm25_max: Optional[float],
                   umbral: float, bm25_min: float,
                   rerank_max: Optional[float] = None,
                   rerank_min: Optional[float] = None) -> Puerta:
    """
    Decide si la consulta tiene material relevante (D2).

    Si se paso rerank_max (el reranker funciono), decide solo el reranker:
    es el juicio mas fiable de los tres, porque ve pregunta y fragmento
    juntos. Si no, basta con que una de las dos vias alcance su umbral.
    """
    if rerank_max is not None and rerank_min is not None:
        abierta = rerank_max >= rerank_min
        signo = ">=" if abierta else "<"
        return Puerta(abierta, f"reranker: probabilidad max {rerank_max:.3f} {signo} "
                               f"{rerank_min:.2f} -> {'abierta' if abierta else 'cerrada'}")

    partes: List[str] = []
    abierta = False
    if coseno_max is None:
        partes.append("coseno: sin candidatos")
    else:
        abre = coseno_max >= umbral
        abierta |= abre
        partes.append(f"coseno max {coseno_max:.3f} {'>=' if abre else '<'} {umbral:.2f}"
                      + (" (abre)" if abre else ""))
    if bm25_max is None:
        partes.append("BM25: sin via lexica")
    else:
        abre = bm25_max >= bm25_min
        abierta |= abre
        partes.append(f"BM25 max {bm25_max:.2f} {'>=' if abre else '<'} {bm25_min:.2f}"
                      + (" (abre)" if abre else ""))
    return Puerta(abierta, "; ".join(partes) + f" -> {'abierta' if abierta else 'cerrada'}")


def corte_proporcional(candidatos: Sequence[Candidato], proporcion: float) -> List[Candidato]:
    """
    Corte relativo al mejor coseno. Solo tiene sentido en modo denso: el
    coseno es una medida de relevancia con escala estable, a diferencia de
    RRF, que solo codifica posiciones.
    """
    con_coseno = [c for c in candidatos if c.coseno is not None]
    if not con_coseno:
        return []
    mejor = max(c.coseno for c in con_coseno)
    return [c for c in con_coseno if c.coseno >= mejor * proporcion]


def normalizar_prefijo(prefijo: str) -> str:
    """Quita './', barras sobrantes y comillas del prefijo escrito por el usuario."""
    limpio = prefijo.strip().strip("'\"").replace("\\", "/")
    while limpio.startswith("./"):
        limpio = limpio[2:]
    return limpio.strip("/")


def coincide_prefijo(archivo: str, prefijo: str) -> bool:
    """
    Indica si una ruta relativa esta bajo el prefijo.

    'apuntes' coincide con 'apuntes/redes.pdf' pero no con 'apuntes2/x.pdf':
    un prefijo de carpeta exige la barra. Un prefijo sin barra final tambien
    puede ser un archivo completo o el comienzo de su nombre ('apuntes/red').
    """
    if not prefijo:
        return True
    return archivo == prefijo or archivo.startswith(prefijo + "/") or (
        "/" not in archivo[len(prefijo):] and archivo.startswith(prefijo))


def unir_sin_solapamiento(a: str, b: str) -> str:
    """
    Une dos fragmentos consecutivos eliminando el texto que se repite.

    El troceador arrastra los ultimos parrafos de un fragmento al principio
    del siguiente. Primero se busca ese solapamiento por parrafos completos;
    si no lo hay (por ejemplo, porque el troceador partio un parrafo largo),
    se busca el sufijo de 'a' mas largo que sea prefijo de 'b'.
    """
    if not a:
        return b
    if not b:
        return a
    pa, pb = a.split("\n\n"), b.split("\n\n")
    for n in range(min(len(pa), len(pb)), 0, -1):
        if pa[-n:] == pb[:n]:
            resto = pb[n:]
            return a if not resto else a + "\n\n" + "\n\n".join(resto)
    for n in range(min(len(a), len(b), 3000), 19, -1):
        if a.endswith(b[:n]):
            return a + b[n:]
    return a + "\n\n" + b


def necesita_reescritura(pregunta: str, hay_historial: bool) -> bool:
    """
    Decide si merece la pena reescribir la pregunta con el historial (M3).

    La version 1 disparaba la reescritura con "esta", "este" y "tambien", que
    aparecen en muchas preguntas autonomas ("esta funcion es segura?", "se
    puede usar tambien en Windows?"), y con cualquier pregunta de 12 palabras
    o menos. Costaba una llamada extra al modelo casi en cada turno. Ahora se
    reescribe solo si:
      - hay una marca anaforica inequivoca (eso, ello, lo anterior, dicho...);
      - la pregunta empieza como continuacion ("y ...", "pero ...",
        "entonces ...");
      - o es tan corta (3 palabras o menos) que no puede ser autonoma, salvo
        que contenga un identificador (letras con digitos como "REDES1303",
        o siglas como "TCP"): una busqueda de un codigo es autonoma por
        definicion, y reescribirla con el tema anterior la desvia (observado
        en la prueba real de la fase 3).
    """
    if not hay_historial:
        return False
    texto = sin_tildes(pregunta).strip(" ¿?¡!.").strip()
    if not texto:
        return False
    if re.search(r"\b(eso|esos|esas|ello|aquello|lo anterior|lo mismo|el mismo|la misma|"
                 r"dicho|dicha|dichos|dichas|anterior|anteriormente|ahi|alli)\b", texto):
        return True
    if re.match(r"^(y|e|o|pero|entonces|osea|o sea)\b", texto):
        return True
    if re.search(r"\b\w*\d\w*\b|\b[A-Z]{2,}\b", pregunta):
        return False
    return len(texto.split()) <= 3


# Segmentos que son instrucciones sobre la FORMA de la respuesta, no sobre lo
# que se busca: "Una frase.", "responde en dos frases", "sin markdown",
# "brevemente". Se comparan contra el segmento entero (sin tildes ni signos).
_UNIDADES = (r"(frase|frases|linea|lineas|palabra|palabras|parrafo|parrafos|punto|puntos|"
             r"vineta|vinetas|oracion|oraciones)")
_VERBOS_RESPUESTA = (r"(responde|responda|respondeme|contesta|conteste|contestame|explicalo|"
                     r"explicamelo|dimelo|hazlo|escribelo|resumelo|resumemelo|hazme)")
INSTRUCCIONES_FORMATO = re.compile(
    r"^(y |e )?(por favor )?(" + _VERBOS_RESPUESTA + r" )?"
    r"(("
    r"((en|con) )?(una|un|dos|tres|cuatro|cinco|pocas|pocos|\d+) " + _UNIDADES
    + r"( (como maximo|maximo|o menos|como mucho))?"
    r"|(se )?(breve|conciso|concisa|corto|corta|claro|clara)"
    r"|(de forma|de manera) (breve|concisa|corta|resumida|detallada|clara|sencilla)"
    r"|brevemente|resumidamente|en resumen"
    r"|(en|con) (espanol|ingles|markdown|texto plano|vinetas|una lista|lista|pocas palabras)"
    r"|sin (markdown|emojis|formato|codigo|rodeos)"
    r"))?( por favor)?$")


def consulta_de_busqueda(pregunta: str) -> str:
    """
    Pregunta sin las instrucciones de formato de la respuesta.

    Se usa para BUSCAR (vias densa y lexica y reranker); para GENERAR se usa
    siempre la pregunta completa, para que el modelo cumpla la instruccion.
    Motivo medido en la prueba real con bge-reranker-v2-m3: frente a la
    tabla de tarifas, "Cuanto cuesta el plan Pro?" puntua 0,46 y "Cuanto
    cuesta el plan Pro? Una frase." puntua 0,035. El cross-encoder juzga si
    el documento responde a la consulta ENTERA, instruccion incluida, y la
    puerta (RAG_RERANK_MIN) se cerraba sobre un documento correcto. En BM25
    las palabras "frase" o "parrafos" solo anaden ruido.

    Si al quitar las instrucciones no queda nada, se devuelve la pregunta
    original.
    """
    segmentos = re.split(r"([.;:!?,¿¡()]+)", pregunta)
    conservados: List[str] = []
    for i in range(0, len(segmentos), 2):
        texto = segmentos[i]
        separador = segmentos[i + 1] if i + 1 < len(segmentos) else ""
        normal = re.sub(r"\s+", " ", sin_tildes(texto)).strip()
        if normal and INSTRUCCIONES_FORMATO.match(normal):
            continue
        conservados.append(texto + separador)
    limpia = "".join(conservados).strip(" ,;:")
    # Signos sueltos que quedan al quitar un segmento final ("Pro? ." -> "Pro?").
    limpia = re.sub(r"([?!.])[\s.,;:]+$", r"\1", limpia).strip()
    return limpia if re.search(r"\w", limpia) else pregunta.strip()


def reescribir_consulta(cliente: ClienteOllama, pregunta: str,
                        historial: Sequence[Dict[str, str]]) -> Optional[str]:
    """
    Convierte una pregunta dependiente del contexto en una autonoma.

    Devuelve None si no se pudo reescribir o si el resultado no es fiable.
    Se RECUPERA con la reescrita (y con la original, M3) y se GENERA siempre
    con la pregunta original: responder a la reescrita produce respuestas a
    una pregunta que nadie hizo.
    """
    turnos = list(historial)[-4:]
    resumen = "\n".join(
        f"{'Usuario' if t['role'] == 'user' else 'Asistente'}: {t['content'][:400]}"
        for t in turnos)
    instruccion = (
        f"Conversacion previa:\n{resumen}\n\nPregunta nueva: {pregunta}\n\n"
        "Reescribe la pregunta nueva de forma que se entienda por si sola, "
        "sustituyendo pronombres y referencias por los terminos concretos de la "
        "conversacion. Devuelve unicamente la pregunta reescrita, sin comillas ni "
        "explicaciones.")
    try:
        reescrita = cliente.completar(
            instruccion, "Reformulas preguntas para un buscador. No las respondes.",
            pensar=False, opciones_extra={"temperature": 0.1, "num_predict": 96})
    except ErrorOllama:
        return None
    reescrita = reescrita.strip().strip('"').strip()
    # Una reescritura desproporcionada es una explicacion o una respuesta, no
    # una pregunta: se descarta y se busca solo con la original.
    if not reescrita or len(reescrita) > max(200, len(pregunta) * 6):
        return None
    if reescrita.lower() == pregunta.strip().lower():
        return None
    return reescrita


# ============================================================
# BUSCADOR
# ============================================================

class Buscador:
    """
    Busca en un Indice. Se reconstruye cuando cambia el indice o cuando se
    activa o desactiva la via lexica.
    """

    def __init__(self, indice: Indice, config: Config, cliente: ClienteOllama,
                 reranker: Optional[object] = None) -> None:
        self.indice = indice
        self.config = config
        self.cliente = cliente
        self.reranker = reranker
        self.bm25 = None
        if config.hibrido and BM25_DISPONIBLE and indice.fragmentos:
            # La seccion se incluye en el texto lexico: un titulo como
            # "2.3 Protocolos de enlace" es vocabulario del fragmento aunque
            # el cuerpo no lo repita.
            corpus = [tokenizar_bm25(f"{f.get('seccion') or ''} {f['texto']}")
                      for f in indice.fragmentos]
            # BM25Okapi falla con un corpus en el que todos los documentos
            # estan vacios; en ese caso simplemente no hay via lexica.
            if any(corpus):
                self.bm25 = BM25Okapi(corpus)
        self._posiciones = {(f["archivo"], f["posicion"]): i
                            for i, f in enumerate(indice.fragmentos)}

    @property
    def usa_bm25(self) -> bool:
        return self.bm25 is not None

    # --------------------------------------------------------

    def mascara(self, prefijo: Optional[str]) -> Optional[np.ndarray]:
        """Filas del indice cuya ruta coincide con el prefijo; None = todas."""
        if not prefijo:
            return None
        prefijo = normalizar_prefijo(prefijo)
        return np.array([coincide_prefijo(f["archivo"], prefijo)
                         for f in self.indice.fragmentos], dtype=bool)

    def rutas_parecidas(self, prefijo: str, maximo: int = 5) -> List[str]:
        """Rutas indexadas parecidas a un prefijo que no coincide con nada."""
        rutas = sorted({f["archivo"] for f in self.indice.fragmentos})
        carpetas = sorted({r.rsplit("/", 1)[0] for r in rutas if "/" in r})
        objetivo = normalizar_prefijo(prefijo)
        parecidas = difflib.get_close_matches(objetivo, rutas + carpetas, n=maximo, cutoff=0.4)
        if not parecidas:
            base = objetivo.rsplit("/", 1)[-1].lower()
            parecidas = [r for r in rutas if base and base in r.lower()][:maximo]
        return parecidas

    def buscar(self, consultas: Sequence[str], prefijo: Optional[str] = None) -> ResultadoBusqueda:
        """
        Recupera, fusiona, aplica la puerta y selecciona el top_k.

        'consultas' contiene la pregunta original y, si la hubo, la reescrita.
        """
        consultas = [c for c in consultas if c and c.strip()]
        if self.indice.vacio:
            return ResultadoBusqueda(ESTADO_SIN_DOCUMENTOS, consultas=consultas)

        mascara = self.mascara(prefijo)
        if mascara is not None and not mascara.any():
            return ResultadoBusqueda(
                ESTADO_SIN_RUTA, consultas=consultas,
                mensaje=f"Ningun documento indexado coincide con '{prefijo}'.",
                sugerencias=self.rutas_parecidas(prefijo or ""))

        try:
            vectores = self.cliente.embeber(list(consultas))
        except ErrorEmbeddings as e:
            # Se distingue explicitamente de "no hay coincidencias": decirle
            # al usuario que sus documentos no contienen nada cuando lo que
            # fallo fue el embebedor es el diagnostico erroneo mas costoso.
            return ResultadoBusqueda(ESTADO_ERROR_EMBEDDINGS, consultas=consultas, mensaje=str(e))

        k = min(self.config.candidatos, len(self.indice.fragmentos))
        similitudes = self.indice.vectores @ vectores.T          # (fragmentos, consultas)
        if mascara is not None:
            similitudes[~mascara, :] = -np.inf

        coseno: Dict[int, float] = {}
        lexico: Dict[int, float] = {}
        rankings_densos: List[List[int]] = []
        rankings_lexicos: List[List[int]] = []
        coseno_max: Optional[float] = None
        bm25_max: Optional[float] = None

        for j, consulta in enumerate(consultas):
            columna = similitudes[:, j]
            orden = np.argsort(-columna)[:k]
            validos = [int(i) for i in orden if np.isfinite(columna[i])]
            if validos:
                mejor = float(columna[validos[0]])
                coseno_max = mejor if coseno_max is None else max(coseno_max, mejor)
            for i in validos:
                coseno[i] = max(coseno.get(i, -1.0), float(columna[i]))
            ranking = [i for i in validos if columna[i] >= self.config.umbral]
            if ranking:
                rankings_densos.append(ranking)

            if self.bm25 is not None:
                tokens = tokenizar_bm25(consulta)
                if tokens:
                    puntuaciones = np.asarray(self.bm25.get_scores(tokens), dtype="float64")
                    if mascara is not None:
                        puntuaciones = np.where(mascara, puntuaciones, 0.0)
                    orden_lex = np.argsort(-puntuaciones)[:k]
                    ranking_lex = [int(i) for i in orden_lex if puntuaciones[i] > 0]
                    if ranking_lex:
                        mejor_lex = float(puntuaciones[ranking_lex[0]])
                        bm25_max = mejor_lex if bm25_max is None else max(bm25_max, mejor_lex)
                        for i in ranking_lex:
                            lexico[i] = max(lexico.get(i, 0.0), float(puntuaciones[i]))
                        rankings_lexicos.append(ranking_lex)
                elif bm25_max is None:
                    bm25_max = 0.0

        if self.bm25 is not None and bm25_max is None:
            bm25_max = 0.0

        # ----- Ordenacion -----
        if rankings_lexicos:
            puntos = fusionar_rrf(rankings_densos + rankings_lexicos)
            orden_final = sorted(puntos, key=lambda i: puntos[i], reverse=True)
            criterio = "fusion" if rankings_densos else "lexico"
        elif rankings_densos:
            puntos = fusionar_rrf(rankings_densos) if len(rankings_densos) > 1 else {}
            orden_final = sorted({i for r in rankings_densos for i in r},
                                 key=lambda i: coseno[i], reverse=True)
            criterio = "denso"
        else:
            puntos = {}
            orden_final = []
            criterio = "denso"

        candidatos = [Candidato(i, coseno.get(i), lexico.get(i), puntos.get(i))
                      for i in orden_final[:self.config.candidatos]]

        # ----- Reranker y puerta -----
        rerank_max = None
        if self.reranker is not None and getattr(self.reranker, "disponible", False) and candidatos:
            # Se reordena con la consulta mas autonoma: la reescrita si existe.
            consulta_rerank = consultas[-1]
            probabilidades = self.reranker.probabilidades(
                consulta_rerank, [self.indice.fragmentos[c.indice]["texto"] for c in candidatos])
            if probabilidades is not None:
                for c, p in zip(candidatos, probabilidades):
                    c.rerank = float(p)
                candidatos.sort(key=lambda c: c.rerank, reverse=True)
                rerank_max = candidatos[0].rerank
                criterio = "reranker"

        puerta = evaluar_puerta(coseno_max, bm25_max, self.config.umbral, self.config.bm25_min,
                                rerank_max, self.config.rerank_min if rerank_max is not None else None)

        if not puerta.abierta or not candidatos:
            return ResultadoBusqueda(ESTADO_SIN_COINCIDENCIAS, candidatos=candidatos,
                                     puerta=puerta, criterio=criterio, consultas=consultas)

        if criterio == "reranker":
            seleccion = [c for c in candidatos if c.rerank >= self.config.rerank_min]
        elif criterio == "denso":
            seleccion = corte_proporcional(candidatos, self.config.proporcion)
        else:
            seleccion = list(candidatos)
        seleccion = seleccion[:self.config.top_k]

        return ResultadoBusqueda(ESTADO_OK if seleccion else ESTADO_SIN_COINCIDENCIAS,
                                 seleccionados=seleccion, candidatos=candidatos, puerta=puerta,
                                 criterio=criterio, consultas=consultas)

    # --------------------------------------------------------

    def pasajes(self, seleccionados: Sequence[Candidato], vecinos: int) -> List[Pasaje]:
        """
        Expande cada acierto con sus vecinos y une los contiguos (M4).

        El orden de los pasajes es el de relevancia de su mejor acierto;
        dentro de cada pasaje, el orden natural del documento, para que el
        modelo lea el material como texto seguido y no como recortes.
        """
        fragmentos = self.indice.fragmentos
        intervalos: Dict[str, List[List]] = {}
        for rango, candidato in enumerate(seleccionados):
            f = fragmentos[candidato.indice]
            inicio = max(0, f["posicion"] - vecinos)
            fin = min(f["total"] - 1, f["posicion"] + vecinos)
            intervalos.setdefault(f["archivo"], []).append([inicio, fin, rango, [candidato]])

        grupos: List[Tuple[int, str, int, int, List[Candidato]]] = []
        for archivo, lista in intervalos.items():
            lista.sort(key=lambda x: x[0])
            fusionados: List[List] = []
            for inicio, fin, rango, cands in lista:
                if fusionados and inicio <= fusionados[-1][1] + 1:
                    ultimo = fusionados[-1]
                    ultimo[1] = max(ultimo[1], fin)
                    ultimo[2] = min(ultimo[2], rango)
                    ultimo[3].extend(cands)
                else:
                    fusionados.append([inicio, fin, rango, list(cands)])
            for inicio, fin, rango, cands in fusionados:
                grupos.append((rango, archivo, inicio, fin, cands))

        grupos.sort(key=lambda g: g[0])
        pasajes: List[Pasaje] = []
        for _, archivo, inicio, fin, cands in grupos:
            indices = [self._posiciones[(archivo, p)] for p in range(inicio, fin + 1)
                       if (archivo, p) in self._posiciones]
            if not indices:
                continue
            texto = ""
            paginas: List[int] = []
            for i in indices:
                f = fragmentos[i]
                texto = unir_sin_solapamiento(texto, f["texto"])
                paginas.extend(p for p in (f.get("pagina"), f.get("pagina_fin")) if p is not None)
            pasajes.append(Pasaje(
                archivo=archivo, texto=texto,
                pagina=min(paginas) if paginas else None,
                pagina_fin=max(paginas) if paginas else None,
                seccion=fragmentos[indices[0]].get("seccion"),
                indices=indices, candidatos=sorted(cands, key=lambda c: seleccionados.index(c))))
        return pasajes


def lineas_depuracion(resultado: ResultadoBusqueda, indice: Indice, config: Config,
                      maximo: int = 15) -> List[str]:
    """
    Detalle de la busqueda para el modo depurar.

    Se muestran todas las escalas por separado (coseno, BM25, RRF, reranker)
    porque no son comparables y confundirlas lleva a ajustar el parametro
    equivocado. Un fragmento con coseno bajo y marca OK no es un error: es un
    acierto de la via lexica.
    """
    lineas = [f"   [depurar] consultas: {' | '.join(resultado.consultas)}",
              f"   [depurar] criterio = {resultado.criterio}, top_k = {config.top_k}"
              + (f", proporcion = {config.proporcion:.2f}" if resultado.criterio == "denso" else "")]
    if resultado.puerta:
        lineas.append(f"   [depurar] puerta: {resultado.puerta.motivo}")
    elegidos = {c.indice for c in resultado.seleccionados}

    def num(valor: Optional[float], formato: str) -> str:
        return format(valor, formato) if valor is not None else "   -  "

    for c in resultado.candidatos[:maximo]:
        f = indice.fragmentos[c.indice]
        marca = "OK " if c.indice in elegidos else "no "
        paginas = f", p. {f['pagina']}" if f.get("pagina") else ""
        extracto = " ".join(f["texto"].split())[:60]
        lineas.append(f"   [{marca}cos={num(c.coseno, '.3f')} bm25={num(c.bm25, '6.2f')} "
                      f"rrf={num(c.rrf, '.4f')}"
                      + (f" rr={num(c.rerank, '.3f')}" if c.rerank is not None else "")
                      + f"] {f['archivo']}{paginas}: {extracto}")
    return lineas
