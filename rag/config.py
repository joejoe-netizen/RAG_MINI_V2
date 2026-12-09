"""
config.py
Configuracion unica de RAG_Mini V2, cargada desde variables de entorno.

En la version 1 la configuracion eran constantes de modulo repartidas por
RAG_Mini.py y leidas en el momento de importar. Eso tenia dos problemas: no
habia validacion (RAG_TOP_K=0 o RAG_PROPORCION=7 se aceptaban y fallaban mucho
despues con un sintoma que no apuntaba a la causa) y los tests no podian
cambiar un valor sin tocar os.environ antes de importar. Ahora hay una sola
dataclass, construida con Config.desde_entorno(), que se valida al arrancar y
se pasa explicitamente a cada modulo.

Variables de entorno reconocidas (valor por defecto entre parentesis):

  Ollama y modelos
    OLLAMA_URL              direccion de Ollama                     (http://localhost:11434)
    RAG_MODELO              modelo generador                        (qwen3.5:4b-q8_0)
    RAG_EMBEDDINGS          modelo de embeddings                    (bge-m3)
    RAG_NUM_CTX             ventana de contexto del generador       (16384)
    RAG_NUM_BATCH           lote de evaluacion del generador        (256)
    RAG_NUM_PREDICT         tokens maximos de respuesta             (1536)            NUEVA
    RAG_NUM_PREDICT_PENSAR  tokens maximos con modo pensante        (4096)            NUEVA
    RAG_THINK               1 activa el modo pensante               (0)
    RAG_KEEP_ALIVE          permanencia del generador               (30m)
    RAG_KEEP_ALIVE_EMB      permanencia del embebedor               (30m)
    RAG_EMB_NUM_CTX         contexto del embebedor                  (2048)
    RAG_PRECARGA            1 precarga el generador al arrancar     (1)

  Recuperacion
    RAG_UMBRAL              puerta densa: coseno minimo             (0.35)
    RAG_BM25_MIN            puerta lexica: BM25 minimo              (3.0, provisional) NUEVA
    RAG_PROPORCION          corte relativo, SOLO en modo denso      (0.70)
    RAG_TOP_K               fragmentos enviados al modelo           (6)
    RAG_CANDIDATOS          candidatos recuperados por via          (30)
    RAG_VECINOS             vecinos anadidos a cada fragmento       (1)
    RAG_HIBRIDO             1 activa BM25 junto a la via densa      (1)
    RAG_REESCRIBIR          1 activa la reescritura de consulta     (1)
    RAG_RERANK              1 activa el reranker cross-encoder      (0)
    RAG_RERANK_MODELO       modelo del reranker                     (BAAI/bge-reranker-v2-m3)
    RAG_RERANK_DISPOSITIVO  cpu o cuda                              (cpu)
    RAG_RERANK_MIN          puerta con reranker: probabilidad       (0.2)             NUEVA
    RAG_MARGEN_TOKENS       margen de seguridad del presupuesto     (256)             NUEVA
    RAG_AVISO_CONTEXTO      fraccion de num_ctx que dispara aviso   (0.85)            NUEVA

  Documentos
    RAG_DOCUMENTOS          carpeta de documentos                   (./documentos)    NUEVA
    RAG_INDEXAR_CODIGO      1 indexa tambien archivos de codigo     (0)               NUEVA
    RAG_CONVERTIR_DOC       1 convierte .doc a .docx con soffice    (0)               NUEVA

  Perfil y memoria
    RAG_PERFIL_N            declaraciones del perfil por consulta   (6)               NUEVA
    RAG_PREGUNTAS_SESION    preguntas por sesion de /conoceme       (4)               NUEVA
    RAG_PREGUNTAS_DINAMICAS preguntas propuestas por el modelo      (2)               NUEVA
    RAG_COOLDOWN_DIAS       dias antes de repetir una pregunta      (30)              NUEVA
    RAG_SALTAR_DIAS         dias antes de repetir una saltada       (7)               NUEVA
    RAG_EXTRAER_CADA        turnos entre extracciones de hechos     (10)              NUEVA

  Internet
    RAG_PAGINAS_WEB         paginas descargadas por busqueda        (3)               NUEVA

  Interfaz
    RAG_DEPURAR             1 arranca en modo depurar               (0)

  Voz (Piper en CPU, reproduccion con aplay; se cambia en la sesion con /voz)
    RAG_VOZ                 1 lee las respuestas en voz alta        (1)               NUEVA
    RAG_VOZ_MODELO          voz de Piper (.onnx, con su .onnx.json) (ver VOZ_MODELO)  NUEVA
    RAG_VOZ_VELOCIDAD       length_scale: >1 mas lento, <1 mas rapido (1.0)           NUEVA

Las rutas relativas se resuelven respecto de la carpeta del programa y no del
directorio actual. En la version 1 se usaba Path("documentos"), de modo que
lanzar el programa desde otra carpeta creaba un indice y un perfil nuevos y
vacios sin avisar.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Mapping, Optional

# Carpeta raiz del programa: la que contiene rag_mini.py.
CARPETA_PROGRAMA = Path(__file__).resolve().parent.parent

VALORES_VERDADEROS = ("1", "true", "si", "yes", "on")
VALORES_FALSOS = ("0", "false", "no", "off", "")


# Voz por defecto. Se usa desde su ubicacion; no se copia al programa.
VOZ_MODELO = Path("/home/ejb/proyectos/texto_a_audio/voces/es_MX-claude-high.onnx")


class ErrorConfiguracion(ValueError):
    """Una variable de entorno no se puede interpretar."""


def _leer_bool(entorno: Mapping[str, str], nombre: str, defecto: bool) -> bool:
    """
    Interpreta una variable booleana.

    Un valor que no es ni verdadero ni falso se rechaza en vez de tomarse como
    falso: RAG_RERANK con 'si' acentuado desactivaba en silencio el reranker en la
    version 1.
    """
    bruto = entorno.get(nombre)
    if bruto is None:
        return defecto
    valor = bruto.strip().lower()
    if valor in VALORES_VERDADEROS:
        return True
    if valor in VALORES_FALSOS:
        return False
    raise ErrorConfiguracion(f"{nombre}={bruto!r}: se esperaba 1 o 0.")


def _leer_int(entorno: Mapping[str, str], nombre: str, defecto: int) -> int:
    bruto = entorno.get(nombre)
    if bruto is None or not bruto.strip():
        return defecto
    try:
        return int(bruto.strip())
    except ValueError:
        raise ErrorConfiguracion(f"{nombre}={bruto!r}: se esperaba un numero entero.") from None


def _leer_float(entorno: Mapping[str, str], nombre: str, defecto: float) -> float:
    bruto = entorno.get(nombre)
    if bruto is None or not bruto.strip():
        return defecto
    try:
        return float(bruto.strip().replace(",", "."))
    except ValueError:
        raise ErrorConfiguracion(f"{nombre}={bruto!r}: se esperaba un numero.") from None


def _leer_str(entorno: Mapping[str, str], nombre: str, defecto: str) -> str:
    bruto = entorno.get(nombre)
    if bruto is None or not bruto.strip():
        return defecto
    return bruto.strip()


def _leer_ruta(entorno: Mapping[str, str], nombre: str, defecto: Path) -> Path:
    bruto = entorno.get(nombre)
    if bruto is None or not bruto.strip():
        return defecto
    ruta = Path(bruto.strip()).expanduser()
    return ruta if ruta.is_absolute() else (CARPETA_PROGRAMA / ruta)


@dataclass
class Config:
    """
    Parametros de ejecucion. Los valores por defecto son los de la version 1
    salvo en las variables nuevas.

    Los parametros de muestreo del generador no se leen del entorno: estan
    calibrados para qwen3.5 y su motivo se explica en ollama_cliente.py.
    """

    # ----- Ollama y modelos -----
    ollama_url: str = "http://localhost:11434"
    modelo: str = "qwen3.5:4b-q8_0"
    modelo_embeddings: str = "bge-m3"
    num_ctx: int = 16384
    num_batch: int = 256
    num_predict: int = 1536
    num_predict_pensar: int = 4096
    think: bool = False
    keep_alive: str = "30m"
    keep_alive_emb: str = "30m"
    emb_num_ctx: int = 2048
    precarga: bool = True

    # ----- Recuperacion -----
    umbral: float = 0.35
    # Valor PROVISIONAL. Una puntuacion BM25 depende del tamano del corpus y
    # de la longitud media de los fragmentos, de modo que no hay un numero
    # universal. 3.0 corresponde aproximadamente a un termino poco frecuente
    # que aparece una vez en un fragmento de longitud media. Debe calibrarse
    # con eval/evaluar.py sobre el corpus real.
    bm25_min: float = 3.0
    proporcion: float = 0.70
    top_k: int = 6
    candidatos: int = 30
    vecinos: int = 1
    hibrido: bool = True
    reescribir: bool = True
    rerank: bool = False
    rerank_modelo: str = "BAAI/bge-reranker-v2-m3"
    rerank_dispositivo: str = "cpu"
    rerank_min: float = 0.2
    margen_tokens: int = 256
    aviso_contexto: float = 0.85

    # ----- Documentos -----
    documentos: Path = field(default_factory=lambda: CARPETA_PROGRAMA / "documentos")
    indexar_codigo: bool = False
    convertir_doc: bool = False

    # ----- Perfil y memoria -----
    perfil_n: int = 6
    preguntas_sesion: int = 4
    preguntas_dinamicas: int = 2
    cooldown_dias: int = 30
    saltar_dias: int = 7
    extraer_cada: int = 10

    # ----- Internet -----
    paginas_web: int = 3

    # ----- Interfaz -----
    depurar: bool = False

    # ----- Voz -----
    voz: bool = True
    voz_modelo: Path = field(default_factory=lambda: VOZ_MODELO)
    voz_velocidad: float = 0.7

    # ----- Rutas internas (no configurables por entorno) -----
    carpeta: Path = field(default_factory=lambda: CARPETA_PROGRAMA)

    @property
    def ruta_indice(self) -> Path:
        return self.carpeta / "vector_index"

    @property
    def ruta_respuestas(self) -> Path:
        return self.carpeta / "respuestas"

    @property
    def ruta_perfil(self) -> Path:
        return self.carpeta / "perfil_usuario.db"

    @property
    def ruta_sesiones(self) -> Path:
        return self.carpeta / "sesiones.db"

    # --------------------------------------------------------

    @classmethod
    def desde_entorno(cls, entorno: Optional[Mapping[str, str]] = None) -> "Config":
        """
        Construye la configuracion a partir de las variables de entorno.

        Recibe el entorno como parametro para que los tests no tengan que
        modificar os.environ. Lanza ErrorConfiguracion si alguna variable no
        se puede interpretar; los rangos se comprueban aparte con validar().
        """
        e = os.environ if entorno is None else entorno
        d = cls()
        return cls(
            ollama_url=_leer_str(e, "OLLAMA_URL", d.ollama_url).rstrip("/"),
            modelo=_leer_str(e, "RAG_MODELO", d.modelo),
            modelo_embeddings=_leer_str(e, "RAG_EMBEDDINGS", d.modelo_embeddings),
            num_ctx=_leer_int(e, "RAG_NUM_CTX", d.num_ctx),
            num_batch=_leer_int(e, "RAG_NUM_BATCH", d.num_batch),
            num_predict=_leer_int(e, "RAG_NUM_PREDICT", d.num_predict),
            num_predict_pensar=_leer_int(e, "RAG_NUM_PREDICT_PENSAR", d.num_predict_pensar),
            think=_leer_bool(e, "RAG_THINK", d.think),
            keep_alive=_leer_str(e, "RAG_KEEP_ALIVE", d.keep_alive),
            keep_alive_emb=_leer_str(e, "RAG_KEEP_ALIVE_EMB", d.keep_alive_emb),
            emb_num_ctx=_leer_int(e, "RAG_EMB_NUM_CTX", d.emb_num_ctx),
            precarga=_leer_bool(e, "RAG_PRECARGA", d.precarga),
            umbral=_leer_float(e, "RAG_UMBRAL", d.umbral),
            bm25_min=_leer_float(e, "RAG_BM25_MIN", d.bm25_min),
            proporcion=_leer_float(e, "RAG_PROPORCION", d.proporcion),
            top_k=_leer_int(e, "RAG_TOP_K", d.top_k),
            candidatos=_leer_int(e, "RAG_CANDIDATOS", d.candidatos),
            vecinos=_leer_int(e, "RAG_VECINOS", d.vecinos),
            hibrido=_leer_bool(e, "RAG_HIBRIDO", d.hibrido),
            reescribir=_leer_bool(e, "RAG_REESCRIBIR", d.reescribir),
            rerank=_leer_bool(e, "RAG_RERANK", d.rerank),
            rerank_modelo=_leer_str(e, "RAG_RERANK_MODELO", d.rerank_modelo),
            rerank_dispositivo=_leer_str(e, "RAG_RERANK_DISPOSITIVO", d.rerank_dispositivo),
            rerank_min=_leer_float(e, "RAG_RERANK_MIN", d.rerank_min),
            margen_tokens=_leer_int(e, "RAG_MARGEN_TOKENS", d.margen_tokens),
            aviso_contexto=_leer_float(e, "RAG_AVISO_CONTEXTO", d.aviso_contexto),
            documentos=_leer_ruta(e, "RAG_DOCUMENTOS", d.documentos),
            indexar_codigo=_leer_bool(e, "RAG_INDEXAR_CODIGO", d.indexar_codigo),
            convertir_doc=_leer_bool(e, "RAG_CONVERTIR_DOC", d.convertir_doc),
            perfil_n=_leer_int(e, "RAG_PERFIL_N", d.perfil_n),
            preguntas_sesion=_leer_int(e, "RAG_PREGUNTAS_SESION", d.preguntas_sesion),
            preguntas_dinamicas=_leer_int(e, "RAG_PREGUNTAS_DINAMICAS", d.preguntas_dinamicas),
            cooldown_dias=_leer_int(e, "RAG_COOLDOWN_DIAS", d.cooldown_dias),
            saltar_dias=_leer_int(e, "RAG_SALTAR_DIAS", d.saltar_dias),
            extraer_cada=_leer_int(e, "RAG_EXTRAER_CADA", d.extraer_cada),
            paginas_web=_leer_int(e, "RAG_PAGINAS_WEB", d.paginas_web),
            depurar=_leer_bool(e, "RAG_DEPURAR", d.depurar),
            voz=_leer_bool(e, "RAG_VOZ", d.voz),
            voz_modelo=_leer_ruta(e, "RAG_VOZ_MODELO", d.voz_modelo),
            voz_velocidad=_leer_float(e, "RAG_VOZ_VELOCIDAD", d.voz_velocidad),
        )

    def validar(self) -> List[str]:
        """
        Comprueba rangos y coherencia. Devuelve la lista de problemas, vacia si
        todo es correcto.

        Se valida al arrancar porque un valor fuera de rango no falla donde se
        lee sino mucho despues: un top_k de 0 producia "no se encontro nada"
        en todas las consultas, que es exactamente el sintoma de un corpus que
        no trata el tema.
        """
        errores: List[str] = []

        def rango(nombre: str, valor: float, minimo: float, maximo: float) -> None:
            if not minimo <= valor <= maximo:
                errores.append(f"{nombre}={valor} fuera de rango [{minimo}, {maximo}].")

        rango("RAG_NUM_CTX", self.num_ctx, 2048, 262144)
        rango("RAG_NUM_BATCH", self.num_batch, 32, 4096)
        rango("RAG_NUM_PREDICT", self.num_predict, 64, 32768)
        rango("RAG_NUM_PREDICT_PENSAR", self.num_predict_pensar, 64, 32768)
        rango("RAG_EMB_NUM_CTX", self.emb_num_ctx, 256, 8192)
        rango("RAG_UMBRAL", self.umbral, 0.0, 1.0)
        rango("RAG_BM25_MIN", self.bm25_min, 0.0, 100.0)
        rango("RAG_PROPORCION", self.proporcion, 0.0, 1.0)
        rango("RAG_TOP_K", self.top_k, 1, 50)
        rango("RAG_CANDIDATOS", self.candidatos, 1, 500)
        rango("RAG_VECINOS", self.vecinos, 0, 3)
        rango("RAG_RERANK_MIN", self.rerank_min, 0.0, 1.0)
        rango("RAG_MARGEN_TOKENS", self.margen_tokens, 0, 8192)
        rango("RAG_AVISO_CONTEXTO", self.aviso_contexto, 0.1, 1.0)
        rango("RAG_PERFIL_N", self.perfil_n, 0, 50)
        rango("RAG_PREGUNTAS_SESION", self.preguntas_sesion, 1, 50)
        rango("RAG_PREGUNTAS_DINAMICAS", self.preguntas_dinamicas, 0, 10)
        rango("RAG_COOLDOWN_DIAS", self.cooldown_dias, 0, 3650)
        rango("RAG_SALTAR_DIAS", self.saltar_dias, 0, 3650)
        rango("RAG_EXTRAER_CADA", self.extraer_cada, 0, 1000)
        rango("RAG_PAGINAS_WEB", self.paginas_web, 0, 10)
        rango("RAG_VOZ_VELOCIDAD", self.voz_velocidad, 0.5, 2.0)

        if self.candidatos < self.top_k:
            errores.append(f"RAG_CANDIDATOS ({self.candidatos}) no puede ser menor "
                           f"que RAG_TOP_K ({self.top_k}).")
        if self.num_predict >= self.num_ctx // 2:
            errores.append(f"RAG_NUM_PREDICT ({self.num_predict}) ocupa la mitad o mas "
                           f"de RAG_NUM_CTX ({self.num_ctx}); no quedaria sitio para "
                           "el material.")
        if self.num_predict_pensar >= self.num_ctx:
            errores.append(f"RAG_NUM_PREDICT_PENSAR ({self.num_predict_pensar}) no cabe "
                           f"en RAG_NUM_CTX ({self.num_ctx}).")
        if self.rerank_dispositivo not in ("cpu", "cuda"):
            errores.append(f"RAG_RERANK_DISPOSITIVO={self.rerank_dispositivo!r}: "
                           "se esperaba cpu o cuda.")
        if not self.ollama_url.startswith(("http://", "https://")):
            errores.append(f"OLLAMA_URL={self.ollama_url!r}: debe empezar por http:// "
                           "o https://.")
        return errores

    def resumen(self) -> List[str]:
        """Lineas breves para la cabecera: solo lo que el usuario suele ajustar."""
        return [
            f"Contexto:   num_ctx {self.num_ctx}, respuesta hasta {self.num_predict} tokens",
            f"Puerta:     coseno >= {self.umbral:.2f} o BM25 >= {self.bm25_min:.1f}"
            + (f", reranker >= {self.rerank_min:.2f}" if self.rerank else ""),
            f"Envio:      top_k {self.top_k}, vecinos {self.vecinos}, "
            f"candidatos {self.candidatos}",
            f"Documentos: {self.documentos}",
        ]

    def como_diccionario(self) -> dict:
        """Todos los valores, para --comprobar y para los informes de eval/."""
        return {f.name: (str(getattr(self, f.name)) if isinstance(getattr(self, f.name), Path)
                         else getattr(self, f.name))
                for f in fields(self)}
