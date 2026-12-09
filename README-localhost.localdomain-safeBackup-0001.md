# RAG_Mini V2

Asistente conversacional local en terminal sobre Ollama: responde con lo que sabe el modelo,
con sus documentos o con Internet, aprende sus preferencias y genera prompts para otras IA.

- Generador: `qwen3.5:4b-q8_0`. Embeddings: `bge-m3`. Pensado para una GPU de 8 GB de VRAM.
- Búsqueda híbrida (densa + BM25) con fusión RRF, puerta de relevancia, reranker opcional,
  consulta múltiple, pasajes con vecinos y verificación de citas.
- Perfil de usuario en SQLite con normalización de respuestas, preguntas propuestas por el
  modelo y extracción de datos declarados en la conversación.
- Sesiones persistentes, resumen de documentos completos y lectura de páginas web.
- Lectura en voz alta de las respuestas con Piper (CPU), sin retrasar nunca el texto.

Las diferencias con la versión 1 están en [CAMBIOS.md](CAMBIOS.md).

## Instalación

Requiere Python 3.12 o superior, [uv](https://docs.astral.sh/uv/) y
[Ollama](https://ollama.com) en marcha.

```bash
cd RAG_MINI_V2
uv venv --python 3.13
uv pip install -r requirements.txt

ollama pull qwen3.5:4b-q8_0
ollama pull bge-m3

.venv/bin/python rag_mini.py --comprobar   # comprueba Ollama, modelos y dependencias
.venv/bin/python rag_mini.py               # sesion interactiva
.venv/bin/python rag_mini.py --depurar     # con el detalle de la busqueda
```

### Dependencias opcionales

Ninguna es imprescindible: si falta, el programa avisa al arrancar y sigue funcionando sin
esa función.

| Paquete | Para qué | Sin él |
|---|---|---|
| `rank-bm25` | vía léxica (códigos, siglas, nombres propios) | búsqueda solo densa |
| `ddgs` | modo internet | el modo internet responde con el conocimiento del modelo |
| `pymupdf` | extracción de PDF con mejor orden de lectura | se usa `pypdf` |
| `trafilatura` | leer las páginas web completas | se usan los fragmentos de DDGS |
| `sentence-transformers` | reranker cross-encoder (`RAG_RERANK=1`) | sin reordenación |
| `piper-tts==1.4.2` | lectura en voz alta (`RAG_VOZ=1`); además requiere `aplay` y una voz `.onnx` | solo texto |

`requirements.txt` ya las incluye todas; para prescindir de alguna, comente su línea.

El reranker descarga `BAAI/bge-reranker-v2-m3` (unos 2,3 GB) de Hugging Face la primera vez que
se usa y lo carga en unos segundos por sesión (en CPU por defecto). El aviso "unauthenticated
requests to the HF Hub" es inofensivo; desaparece definiendo `HF_TOKEN`.

`.doc` (Word 97-2003) no se lee directamente. Con `RAG_CONVERTIR_DOC=1` y LibreOffice
(`soffice`) instalado, se convierte a `.docx` en la carpeta del índice; sus archivos no se tocan.

## Uso

Todo lo que no empieza por `/` es una pregunta. `salir` sin barra también cierra.

| Comando | Qué hace |
|---|---|
| `/directo` `/internet` `/documentos` | cambia el modo de respuesta |
| `/en <archivo o carpeta> <pregunta>` | busca solo en esa ruta (con espacios: entre comillas) |
| `/indexar` · `/indexar todo` | indexa lo nuevo o modificado · reconstruye el índice |
| `/resumir <archivo>` | resume un documento completo |
| `/fuentes` | pasajes exactos y puntuaciones de la última respuesta |
| `/conoceme` | preguntas para conocer sus preferencias |
| `/perfil` | lo que el asistente sabe de usted y su origen |
| `/memoria` | revisa los datos aprendidos de la conversación |
| `/olvidar <clave>` | borra un dato aprendido y su historial |
| `/prompt [simple\|completo] <petición>` | crea un prompt para otra IA |
| `/prompt` (sin texto) | abre una ventana con contexto opcional y pregunta por separado |
| `/guardar [txt\|md\|json\|todo]` | guarda la última respuesta o la conversación |
| `/archivos` | lista lo guardado en `respuestas/` |
| `/historial` · `/retomar <id>` | sesiones anteriores · continuar una |
| `/nuevo` | conversación nueva |
| `/depurar` | muestra búsqueda, puerta, presupuesto y perfil inyectado |
| `/umbral` `/bm25min` `/proporcion` `/vecinos` `[valor]` | ajustes de búsqueda |
| `/hibrido` · `/razonar` | activa o desactiva BM25 · modo pensante |
| `/voz` | activa o desactiva la lectura en voz alta |
| `/callar` | detiene la lectura de la respuesta actual (la voz sigue activa) |
| `/traducir <texto> al <idioma>` | traducción breve (MyMemory) |
| `/ayuda` · `/salir` | lista de comandos · salir |

En `/conoceme` puede responder, o escribir `saltar` (se la vuelve a hacer en
`RAG_SALTAR_DIAS` días), `nunca` (no se la vuelve a hacer) o `listo`.

## Configuración

Todo se configura con variables de entorno; la configuración se valida al arrancar y un
valor fuera de rango detiene el programa con un mensaje claro. Las rutas relativas se
resuelven desde la carpeta del programa, no desde el directorio actual.

```bash
RAG_TOP_K=8 RAG_UMBRAL=0.45 .venv/bin/python rag_mini.py
```

| Variable | Defecto | Descripción |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | dirección de Ollama |
| `RAG_MODELO` | `qwen3.5:4b-q8_0` | generador |
| `RAG_EMBEDDINGS` | `bge-m3` | embebedor |
| `RAG_NUM_CTX` | `16384` | ventana de contexto del generador |
| `RAG_NUM_BATCH` | `256` | lote de evaluación |
| `RAG_NUM_PREDICT` | `1536` | tokens máximos de respuesta |
| `RAG_NUM_PREDICT_PENSAR` | `4096` | tokens máximos en modo pensante |
| `RAG_THINK` | `0` | modo pensante al arrancar |
| `RAG_KEEP_ALIVE` · `RAG_KEEP_ALIVE_EMB` | `30m` · `30m` | permanencia en memoria del generador y del embebedor |
| `RAG_EMB_NUM_CTX` | `2048` | contexto del embebedor; fija también el tamaño máximo de fragmento |
| `RAG_PRECARGA` | `1` | precarga el generador antes del primer embedding |
| `RAG_UMBRAL` | `0.35` | puerta de relevancia: coseno mínimo (y prefiltro de la vía densa) |
| `RAG_BM25_MIN` | `3.0` | puerta de relevancia: BM25 mínimo (provisional, calibrar) |
| `RAG_PROPORCION` | `0.70` | corte relativo al mejor coseno, solo en modo denso |
| `RAG_TOP_K` | `6` | fragmentos enviados al modelo |
| `RAG_CANDIDATOS` | `30` | candidatos por vía antes de fusionar |
| `RAG_VECINOS` | `1` | fragmentos contiguos añadidos a cada acierto |
| `RAG_HIBRIDO` | `1` | vía léxica BM25 |
| `RAG_REESCRIBIR` | `1` | reescritura de preguntas de seguimiento |
| `RAG_RERANK` | `0` | reranker cross-encoder |
| `RAG_RERANK_MODELO` | `BAAI/bge-reranker-v2-m3` | modelo del reranker |
| `RAG_RERANK_DISPOSITIVO` | `cpu` | `cpu` o `cuda` |
| `RAG_RERANK_MIN` | `0.2` | puerta con reranker: probabilidad mínima |
| `RAG_MARGEN_TOKENS` | `256` | margen de seguridad del presupuesto de tokens |
| `RAG_AVISO_CONTEXTO` | `0.85` | avisa si el prompt supera esta fracción de `num_ctx` |
| `RAG_DOCUMENTOS` | `./documentos` | carpeta de documentos (se recorre con subcarpetas) |
| `RAG_INDEXAR_CODIGO` | `0` | indexa también archivos de código |
| `RAG_CONVERTIR_DOC` | `0` | convierte `.doc` con LibreOffice |
| `RAG_PERFIL_N` | `6` | declaraciones del perfil inyectadas por relevancia |
| `RAG_PREGUNTAS_SESION` | `4` | preguntas del catálogo por `/conoceme` |
| `RAG_PREGUNTAS_DINAMICAS` | `2` | preguntas propuestas por el modelo por `/conoceme` |
| `RAG_COOLDOWN_DIAS` | `30` | días antes de repetir una pregunta respondida |
| `RAG_SALTAR_DIAS` | `7` | días antes de repetir una pregunta saltada |
| `RAG_EXTRAER_CADA` | `10` | turnos entre extracciones de datos (0 = solo al salir) |
| `RAG_PAGINAS_WEB` | `3` | páginas descargadas por búsqueda |
| `RAG_DEPURAR` | `0` | arranca en modo depurar |
| `RAG_VOZ` | `1` | lee las respuestas en voz alta (se cambia en la sesión con `/voz`) |
| `RAG_VOZ_MODELO` | `/home/ejb/proyectos/texto_a_audio/voces/es_MX-claude-high.onnx` | voz de Piper; necesita su `.onnx.json` al lado |
| `RAG_VOZ_VELOCIDAD` | `1.0` | `length_scale` de Piper (0,5 a 2): mayor que 1 habla más despacio |

### Ventana de /prompt

`/prompt` sin texto abre una ventana (PySide6) con dos campos: **Contexto (opcional)**, para
pegar o cargar un `.txt`/`.md`, y **Pregunta**. Ctrl+Enter envía, Esc cancela. El resultado
aparece en la terminal y se guarda en `respuestas/` como siempre.

- El prompt se genera solo a partir de la pregunta. El modelo no lee el contexto: solo sabe
  que irá adjunto. La salida tiene dos bloques, `[CONTEXTO DE REFERENCIA]` (el texto tal
  cual) y `[PROMPT]`; sin contexto es idéntica a la de `/prompt <petición>`.
- El JSON añade la clave `contexto_referencia` (vacía si no hubo contexto). La clave
  `contexto` sigue siendo el campo del esquema completo.
- Con "Conservar para la siguiente pregunta" el contexto se precarga la próxima vez. Solo
  vive en memoria durante la sesión: no pasa al perfil ni a la memoria aprendida.
- Sin entorno gráfico o sin PySide6, `/prompt` lo avisa y pide la petición en la terminal.

### Voz

Con `RAG_VOZ=1` (valor por defecto) las respuestas se leen en voz alta mientras se escriben.
La voz se sintetiza con Piper en CPU (no usa la GPU ni cambia nada de Ollama) y se reproduce
con `aplay`, que va a la salida predeterminada de PipeWire.

- El texto nunca espera a la voz: la lectura empieza con la primera frase completa (en torno
  a 1 s tras la pregunta) y el indicador queda disponible mientras se habla.
- Se leen las respuestas finales (modos directo, internet y documentos, `/en` y `/resumir`).
  No se leen avisos, menús, depuración, `/prompt`, `/traducir`, `/conoceme`, `/memoria` ni
  lo que se guarda o exporta.
- Se omiten los bloques de código, las tablas, las URL, las citas como `[1]` o
  `[Archivo: …, p. 3]` y los emojis; del Markdown se conserva solo el texto.
- Cualquier entrada no vacía (pregunta o comando) corta al instante la lectura en curso.
  Escribir sin pulsar Enter no la interrumpe. `/callar` la detiene sin hacer otra cosa.
- Si falta `piper-tts`, la voz o `aplay`, se avisa una vez al arrancar y se sigue solo con
  texto. `--comprobar` indica si la voz está disponible.

### Usar los documentos de la versión 1

V2 no copia sus documentos. Para usar la misma carpeta:

```bash
RAG_DOCUMENTOS=../RAG_MINI/documentos .venv/bin/python rag_mini.py
```

y dentro del programa escriba `/indexar todo`. V2 crea su propio índice en
`RAG_MINI_V2/vector_index/` y no toca el de la versión 1.

## Evaluación de la recuperación (`eval/`)

`eval/evaluar.py` mide la recuperación sin usar el generador: qué pasajes llegarían al
modelo para cada pregunta.

1. Copie `eval/preguntas_ejemplo.json` (por ejemplo a `eval/mis_preguntas.json`) y
   sustituya las entradas por preguntas reales sobre sus documentos:

   ```json
   {"pregunta": "Que funciones cumple la capa de transporte?",
    "archivo": "apuntes/redes.pdf", "pagina": 3}
   {"pregunta": "Quien gano el mundial de 1986?", "negativa": true}
   ```

   `archivo` es la ruta relativa dentro de `RAG_DOCUMENTOS` (vale también solo el nombre
   o una carpeta); `pagina` es opcional. Las negativas son preguntas cuya respuesta **no**
   está en sus documentos. Conviene al menos 20 positivas y 5 negativas.

2. Indexe (`/indexar todo`) y ejecute:

   ```bash
   .venv/bin/python eval/evaluar.py --preguntas eval/mis_preguntas.json
   .venv/bin/python eval/evaluar.py --preguntas eval/mis_preguntas.json \
       --umbral 0.35,0.45,0.55 --bm25-min 2,3,5 --top-k 4,6,8 --vecinos 0,1
   RAG_RERANK=1 .venv/bin/python eval/evaluar.py --rerank-min 0.1,0.2,0.3
   ```

Métricas: **recall@k** (el pasaje correcto llega al modelo), **MRR** (en qué posición),
**negativas** (la puerta dice "no encontré nada" cuando debe) y **puerta+** (la puerta se
abre en las positivas). La tabla se ordena por la media de recall y negativas, y al final
se indica la mejor combinación como variables de entorno.

`RAG_BM25_MIN` tiene un valor provisional y `RAG_UMBRAL` conserva el de la versión 1: con
`bge-m3`, fragmentos que no tratan el tema pueden superar un coseno de 0,35. Calíbrelos con
su propio conjunto antes de fiarse de los valores por defecto.

## Datos y archivos

| Archivo | Contenido |
|---|---|
| `perfil_usuario.db` | perfil (se migra solo al abrirlo; conserva todas las respuestas) |
| `sesiones.db` | conversaciones |
| `vector_index/` | índice: `embeddings.npy`, `fragmentos.json`, `index_meta.json` |
| `respuestas/` | respuestas, conversaciones y prompts guardados |

## Tests

```bash
.venv/bin/python -m pytest
```

Ningún test necesita Ollama ni red: el cliente se sustituye por un simulador. Tampoco
producen sonido ni cargan una voz: la voz se prueba con dobles de motor y reproductor, y
`tests/conftest.py` impide iniciar `aplay` aunque `RAG_VOZ=1`.
