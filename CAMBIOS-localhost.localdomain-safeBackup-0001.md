# CAMBIOS: RAG_Mini V1 → V2

Comparación detallada entre `RAG_MINI/` (versión 1, sin modificar) y `RAG_MINI_V2/`.

Convenciones de las tablas: **V1** indica archivo y función de la versión 1; **V2**, módulo
y función de la versión 2; **Verificación**, el test (`tests/…::…`) o comando que lo
comprueba. Todos los tests se ejecutan con `.venv/bin/python -m pytest` y no necesitan Ollama.

---

## 1. Correcciones de defectos (D)

### D1. Corte proporcional sobre RRF

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `RAG_Mini.py` `RAGSystem._filtrar_por_proporcion` aplicaba 0,70 × mejor puntuación RRF | `rag/recuperacion.py` `Buscador.buscar`: con fusión o solo léxico, `top_k` en orden RRF; `corte_proporcional` solo en modo denso, sobre coseno | Con k=60 un acierto de una sola vía (1/61) quedaba siempre bajo el corte (0,7 × 2/61): BM25 no aportaba nada. RRF codifica posición, no relevancia | `tests/test_recuperacion.py::TestRRF::test_acierto_de_una_sola_via_con_el_corte_antiguo_desaparecia`, `TestBuscar::test_acierto_solo_lexico_sobrevive_en_fusion`, `TestBuscar::test_modo_denso_aplica_corte_proporcional` |

### D2. Puerta de relevancia independiente

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| Sin puerta: BM25 aportaba candidatos con una sola palabra en común; `_filtrar_por_proporcion` tenía una rama para logits negativos | `rag/recuperacion.py` `evaluar_puerta`: abre si coseno máx. ≥ `RAG_UMBRAL` o BM25 máx. ≥ `RAG_BM25_MIN`; con reranker, probabilidad ≥ `RAG_RERANK_MIN`. `rag/reranker.py` `a_probabilidades`, `activacion_es_sigmoide` | El sistema casi nunca podía decir "no encontré nada". El umbral del reranker es absoluto, así que su escala debe ser conocida: se normaliza siempre a probabilidad | `tests/test_recuperacion.py::TestPuerta`, `TestBuscar::test_sin_coincidencias`, `test_codigo_exacto_abre_la_puerta_por_bm25`; `tests/test_reranker.py`; verificado con sentence-transformers 6.1.0 y `bge-reranker-v2-m3` (activación `Sigmoid`, `predict` devuelve probabilidades); en vivo: `/depurar` muestra `puerta: coseno max … (abre) … -> abierta` |

### D3. Historial acotado por tokens

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `RAGSystem.max_history_turns = 10`; `max_caracteres_contexto = num_ctx*4*0,45` | `rag/contexto.py` `calcular_presupuesto`, `recortar_historial`; `rag/ollama_cliente.py` `CalibradorTokens` (calibrado con `prompt_eval_count`); `rag/asistente.py` `_mensajes`, `_avisos_posteriores` (aviso al 85 %) | 10 turnos de 1536 tokens + material + perfil + `num_predict` superaban 16384; Ollama truncaba por la izquierda y se perdía el prompt de sistema | `tests/test_contexto.py`, `tests/test_ollama_cliente.py::TestCalibrador`, `tests/test_asistente.py::test_historial_se_recorta_por_tokens`, `test_aviso_de_contexto_casi_lleno`. Comprobado con Ollama 0.32.7 que `prompt_eval_count` cuenta el prompt completo aunque reutilice caché |

### D4. Intérprete de comandos

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `RAGSystem.run_interactive` con `startswith("guardar")`, `"umbral"`, etc.; `guardar pdf` guardaba `.txt` en silencio | `rag/cli.py` `interpretar` (función pura), `ESPECIFICACIONES`, `bucle`; prefijo `/` obligatorio salvo `salir` | "guardar datos en SQLite con Django" se ejecutaba como comando | `tests/test_cli.py::TestPreguntasNoSonComandos` (11 preguntas), `TestComandos::test_guardar_formato_desconocido_da_error`, `test_comando_desconocido_da_error` |

### D5. Comprobación de modelos por etiqueta exacta

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `RAGSystem.comprobar_entorno.instalado` comparaba el nombre base | `rag/ollama_cliente.py` `modelo_instalado`: nombre exacto o `nombre:latest` si no lleva etiqueta | Con `qwen3.5:4b` instalado y `qwen3.5:4b-q8_0` pedido decía "instalado" y fallaba con 404 (su equipo tiene ambos) | `tests/test_ollama_cliente.py::TestModeloInstalado`, `TestComprobarEntorno::test_falta_modelo_por_etiqueta`; `python rag_mini.py --comprobar` |

### D6. Código inalcanzable y fragmentos sin límite

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `index_documents` filtraba `.pdf .docx .doc .txt .md`: `_chunk_code_intelligent` nunca se ejecutaba; embebido con `truncate: True` sin aviso | `rag/extraccion.py` `EXTENSIONES_CODIGO`, `extensiones_admitidas` (`RAG_INDEXAR_CODIGO`); `rag/troceado.py` `limite_duro_caracteres`, `partir_por_limite`, `partir_lineas_por_limite`, `Troceador._bloques_python`; `rag/indice.py` `indexar` avisa si algún texto podría truncarse | Una clase grande o un párrafo sin puntuación se embebía truncado y la mayor parte no llegaba al vector | `tests/test_troceado.py::TestLimite::test_todos_los_tipos_respetan_el_limite`, `TestCodigo::test_clase_grande_se_parte_por_metodos`, `test_funcion_gigante_se_parte_por_lineas`; `tests/test_indice.py::test_codigo_se_indexa_con_su_troceador` |

### D7. Extracción de documentos

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `_extract_docx_text` (solo párrafos, aceptaba `.doc`); `_extract_pdf_text` (pypdf, sin limpieza) | `rag/extraccion.py` `extraer_docx` (párrafos y tablas en orden, celdas ` \| `, títulos a `#`), `extraer` (`.doc` omitido con aviso o convertido con `soffice`), `quitar_cabeceras_y_pies`, `unir_lineas`, `limpiar_paginas_pdf`, `_paginas_pdf` (PyMuPDF o pypdf) | `python-docx` no lee `.doc`; las tablas no se indexaban; en PDF las palabras cortadas, los saltos de línea y las cabeceras repetidas degradaban BM25 y vectores | `tests/test_extraccion.py`; prueba real con un PDF de 4 páginas generado con LibreOffice (cabecera eliminada, párrafos reconstruidos) |

### D8. Interpretación de respuestas del perfil

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `perfil.py` `_elegir_opcion`, `_es_afirmativa`, `consolidar_formato` sin negación ni polaridad | Capa 1: `perfil/normalizacion.py` `normalizar` (JSON Schema con enum), `describir`; `perfil/interaccion.py` `guardar_con_confirmacion` ("Entendido como: … Es correcto? [s/n]"). Capa 2: `perfil/formato.py` `interpretar`, `elegir_opcion` (negación por cláusula), `es_afirmativa` (la primera palabra fija la polaridad), `interpretar_emojis`, `interpretar_longitud`. `perfil/gestor.py` `valores_facetas` usa el normalizado confirmado o la heurística | "sin markdown" → markdown; "nada de viñetas" → viñetas; "no más de 300 palabras" se descartaba; "sí, no los uses" no añadía "sin emojis" | `tests/test_formato.py::TestCasosDelEncargo` (los 4 casos), `tests/test_normalizacion.py`, `tests/test_interaccion.py::test_respuesta_con_confirmacion`, `test_respuesta_rechazada_usa_la_lectura_literal`. En vivo con `qwen3.5:4b-q8_0`: los 4 casos correctos, ~0,7 s por llamada |

### D9. Preferencias que el programa ejecuta

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `construir_contexto_usuario(destino="respuesta")` inyectaba `rag` y `memoria`; regla fija "Responde siempre en español de forma clara y directa" | `perfil/comportamiento.py` (tabla pregunta → comportamiento documentada en el módulo), `comportamiento_desde`; `rag/asistente.py` `aplicar_perfil` (puntaje → depurar), `prompt_sistema` (idioma y "directa" solo por defecto; "Cita SIEMPRE"; marca de conocimiento general), `responder` (avisar y detenerse); `perfil/inyeccion.py` nunca inyecta facetas de comportamiento | El modelo no puede "avisar al guardar" ni "mostrar puntajes" y acababa afirmando falsamente que había guardado algo | `tests/test_comportamiento.py` (todo el archivo), `tests/test_inyeccion.py::test_comportamiento_nunca_se_inyecta` |

### D10. Clasificador del generador de prompts

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `prompts.py` `VERBOS_CONSTRUCCION` con sustantivos; `clasificar_peticion` con dobles conteos | `prompts/generador.py` `VERBOS_CONSTRUCCION` (solo verbos), `SUSTANTIVOS_ARTEFACTO`, `verbos_de_construccion` (descarta "se integra", "un programa"), `marcas_conceptuales` (marcas contiguas cuentan una vez), `puntuar_peticion`, `clasificar_peticion` (marca conceptual en las 4 primeras palabras decide simple salvo imperativo de construcción) | "explícame cómo funciona un pipeline de RAG… y cómo se integra con Ollama" sumaba 2,4 y salía completo | `tests/test_generador.py::TestClasificadorD10` (ejemplo del encargo y casos de V1) |

### D11. Defectos menores

| Punto | V1 | V2 | Verificación |
|---|---|---|---|
| Cabecera duplicada del perfil | `GeneradorPrompts.generar` + `construir_contexto_usuario` | `perfil/inyeccion.py` pone la única cabecera; `generar` la añade tal cual | `tests/test_generador.py::TestGenerador::test_una_sola_cabecera_de_perfil`, `tests/test_inyeccion.py::test_una_sola_cabecera_y_sin_interrogaciones` |
| Preguntas saltadas | `_sesion_conoceme` no las registraba | `perfil/interaccion.py` `sesion_conoceme`: `saltar` (`GestorPerfil.posponer`, `RAG_SALTAR_DIAS`), `nunca` (`descartar`), `listo`; columna `pospuesta_hasta` | `tests/test_interaccion.py::test_saltar_nunca_listo`, `tests/test_perfil_gestor.py::TestPreguntas` |
| Texto duplicado en metadatos | `metadata.json` con `chunk` y `metadata["text"]` | `fragmentos.json` con el texto una vez | `tests/test_indice.py::test_texto_se_guarda_una_sola_vez` |
| FAISS | `faiss.IndexFlatIP` + `embeddings.npy` | producto matricial NumPy; `VERSION_INDICE = 4` | `tests/test_indice.py::TestCarga::test_indice_de_la_version_1` |
| Escritura atómica | escritura directa | `rag/indice.py` `_escribir_atomico` (temporal + `os.replace`), sello al final; `cargar` compara vectores, fragmentos y sello | `tests/test_indice.py::TestCarga::test_escritura_interrumpida_se_detecta`, `test_no_quedan_temporales`, `test_fallo_del_embebedor_no_toca_el_disco` |
| Subcarpetas y homónimos | `glob("*")`, clave = nombre | `rglob`, clave = ruta relativa; citas con ruta relativa | `tests/test_indice.py::test_subcarpetas_y_homonimos_no_colisionan` |
| Puntuación en frases | `_split_into_sentences` convertía `?` y `!` en `.` | `rag/troceado.py` `partir_frases` | `tests/test_troceado.py::TestProsa::test_conserva_interrogacion_y_exclamacion` |
| Archivos sin fragmentos | se reprocesaban siempre | registrados por SHA-256 con `fragmentos: 0` | `tests/test_indice.py::test_archivo_sin_fragmentos_no_se_reprocesa` |

---

## 2. Mejoras (M)

### M1. Conjunto de evaluación

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| No existía | `eval/preguntas_ejemplo.json` (plantilla, 5 entradas), `eval/evaluar.py` (`evaluar_configuracion`, `combinaciones`, `formatear_tabla`, `ClienteCacheado`) | Los umbrales no se pueden fijar a ojo; ahora se miden recall@k, MRR, acierto en negativas y apertura de la puerta, con barrido de `RAG_UMBRAL`, `RAG_BM25_MIN`, `RAG_RERANK_MIN`, `RAG_VECINOS` y `RAG_TOP_K` | `tests/test_evaluar.py`; en vivo sobre el índice de ejemplo: 12 combinaciones, mejor `RAG_UMBRAL=0.45` |

### M2. Tests con pytest

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `pruebas_prompts.py` (unittest, 47 tests, solo perfil y prompts) | `tests/` (26 archivos de test, 473 tests) con `tests/simulador.py` (`OllamaFalso`) | Todas las funciones puras cubiertas sin Ollama | `.venv/bin/python -m pytest` |

### M3. Consulta múltiple

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `_reescribir_consulta`: buscaba solo con la reescrita; se disparaba con "esta", "este", "también" y ≤ 12 palabras | `rag/recuperacion.py` `consulta_de_busqueda` (sin instrucciones de formato), `necesita_reescritura` (marcas anafóricas, inicio de continuación, ≤ 3 palabras sin identificadores), `reescribir_consulta`; `Buscador.buscar` fusiona original y reescrita (hasta 4 listas); `rag/asistente.py` `consultas_para` | Si la reescritura se desvía, la original compensa; menos llamadas extra | `tests/test_recuperacion.py::TestReescritura`, `TestBuscar::test_consulta_multiple_embebe_ambas_y_fusiona` |

### M4. Fusión de vecinos en pasajes

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `_expandir_con_vecinos`: fragmentos sueltos, solapamiento repetido, etiqueta con una página | `rag/recuperacion.py` `Buscador.pasajes`, `unir_sin_solapamiento`, `Pasaje.etiqueta` (`[Archivo: apuntes/redes.pdf, p. 14-15]`) | Menos texto repetido y citas con rango verificable | `tests/test_recuperacion.py::TestPasajes` |

### M5. Cabecera contextual al embeber

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| Se embebía el fragmento sin contexto | `rag/texto.py` `detectar_titulo`; `rag/troceado.py` secciones por fragmento, `cabecera_contextual`, `texto_para_embeber`; `seccion` en `fragmentos.json` | Un fragmento como "se configura con el parámetro X" no dice de qué trata; la cabecera `ruta › sección` se lo dice al vector | `tests/test_troceado.py::TestProsa::test_secciones`, `tests/test_indice.py::test_cabecera_contextual_al_embeber_pero_no_en_el_texto` |

### M6. Limpieza de PDF

Véase D7 (`quitar_cabeceras_y_pies`, `unir_lineas`, `limpiar_paginas_pdf`; `tests/test_extraccion.py`).

### M7. Verificación de citas

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| No existía | `rag/citas.py` `extraer_citas`, `cita_valida`, `verificar`; `rag/asistente.py` `responder` añade "Aviso: la cita [..] no corresponde a ningún fragmento consultado." | Un modelo de 4B inventa páginas o archivos verosímiles | `tests/test_citas.py`, `tests/test_asistente.py::test_documentos_envia_material_y_verifica_citas` |

### M8. JSON Schema en Ollama

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `_call_ollama_json` con `format: "json"` | `rag/ollama_cliente.py` `chat_json(esquema=…)`; esquemas en `prompts/generador.py` `json_schema`, `perfil/normalizacion.py` `esquema`, `perfil/dinamico.py` `esquema_preguntas`, `esquema_hechos`; `_ajustar_al_esquema` y `extraer_json` quedan como salvaguarda | El esquema restringe la generación a valores válidos (enum, sin claves extra) | `tests/test_ollama_cliente.py::TestPensamiento::test_json_con_esquema`, `tests/test_generador.py::TestJsonSchema`, `tests/test_normalizacion.py::test_normaliza_y_envia_el_esquema` |

### M9. Perfil inyectado por relevancia

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| `construir_contexto_usuario` inyectaba todo el perfil | `perfil/inyeccion.py` `SelectorPerfil.construir`: siempre formato consolidado y comunicación; del resto, las `RAG_PERFIL_N` más similares; embeddings cacheados en `cache_embeddings` por hash del texto; `ContextoPerfil.lineas_depuracion` | Con F1 el perfil crece sin límite | `tests/test_inyeccion.py::test_seleccion_por_relevancia`, `test_cache_de_embeddings`; en vivo con `/depurar` |

### M10. Configuración

| V1 | V2 | Por qué | Verificación |
|---|---|---|---|
| Constantes de módulo leídas al importar, sin validación | `rag/config.py` `Config.desde_entorno`, `validar`, `resumen` (cabecera) | Un valor fuera de rango fallaba mucho después con un síntoma engañoso | `tests/test_config.py` |

---

## 3. Funciones nuevas (F)

| Punto | V2 | Qué hace | Verificación |
|---|---|---|---|
| F1 A. Preguntas del modelo | `perfil/dinamico.py` `proponer_preguntas`, `validar_propuesta`; `rag/asistente.py` `proponer_preguntas`; `perfil/interaccion.py` `sesion_conoceme(prioritarias=…)` | Propone hasta `RAG_PREGUNTAS_DINAMICAS` preguntas a partir de las últimas conversaciones; valida `{respuesta}`, tercera persona, enum y longitud; descarta si coseno > 0,85 con cualquier pregunta existente o descartada; muestra "(surge de: …)" | `tests/test_dinamico.py::TestValidacion`, `TestProponer` |
| F1 B. Hechos | `perfil/dinamico.py` `extraer_hechos`, `evidencia_literal`, `categoria_sensible`, `PATRONES_SENSIBLES`; `rag/asistente.py` `extraer_hechos_pendientes` | Cada `RAG_EXTRAER_CADA` turnos y al salir; evidencia literal obligatoria; excluye salud, finanzas, credenciales y terceros; respeta `memoria`; reemplazo con historial | `tests/test_dinamico.py::TestHechos`, `TestEnElAsistente` |
| F1 comandos | `perfil/interaccion.py` `sesion_memoria`; `rag/asistente.py` `cmd_memoria`, `cmd_olvidar`; `perfil/gestor.py` `listar_perfil` con origen | `/memoria`, `/olvidar <clave>`, `/perfil` con origen (catálogo, modelo, conversación, declarado) | `tests/test_dinamico.py::TestMemoria`, `tests/test_perfil_gestor.py::test_listar_perfil_muestra_origen` |
| F1 esquema | `perfil/gestor.py` `_migrar_esquema`, tablas `hechos`, `hechos_historial`, `cache_embeddings` | Migración idempotente con `PRAGMA table_info` | `tests/test_perfil_gestor.py::TestMigracion` |
| F2 | `rag/recuperacion.py` `coincide_prefijo`, `Buscador.mascara`, `rutas_parecidas`; `rag/asistente.py` `cmd_en`, `separar_ruta` | `/en <archivo o carpeta> <pregunta>` con sugerencias si no coincide | `tests/test_fuentes_en.py`, `tests/test_recuperacion.py::TestPrefijo` |
| F3 | `rag/resumen.py` `resumir`, `agrupar`, `agrupar_textos` | Map-reduce en varios niveles con rangos de páginas; una sola llamada si el documento cabe | `tests/test_resumen.py` |
| F4 | `rag/asistente.py` `cmd_fuentes` | Pasajes exactos, rutas, páginas y puntuaciones de la última respuesta | `tests/test_fuentes_en.py::test_fuentes_tras_documentos` |
| F5 | `rag/sesiones.py` `GestorSesiones`; `rag/asistente.py` `registrar_turno`, `cmd_historial`, `cmd_retomar` | Sesiones en `sesiones.db`; `/historial`, `/retomar <id>` con presupuesto D3 | `tests/test_sesiones.py` |
| F6 | `rag/internet.py` `buscar_resultados`, `leer_pagina`, `trocear_pagina`, `seleccionar_pasajes` | Lee 2-3 páginas con trafilatura, elige pasajes con BM25, cita URL; el prompt declara el contenido web como material, no instrucciones | `tests/test_internet.py` |
| F7 | `rag/voz.py` `LimpiadorVoz`, `MotorPiper`, `ReproductorAplay`, `Voz`, `crear_voz`; `rag/asistente.py` `_emitir_respuesta`, `cmd_voz`, `cmd_callar`; `rag/cli.py` `bucle(al_entrada=…)` | Lectura en voz alta con Piper (CPU) y `aplay`, separada del texto; detalle en la sección 10 | `tests/test_voz.py` |

---

## 4. Defectos adicionales encontrados en las pruebas reales

Las pruebas contra Ollama de cada fase detectaron problemas que no figuraban en el encargo:

| Fase | Problema | Corrección |
|---|---|---|
| 1 | En modo directo el modelo decía "el material proporcionado no contiene información" (también en V1): las reglas del material iban siempre en el prompt | `rag/asistente.py` `prompt_sistema`: reglas del material solo si hay material |
| 2 | La heurística de cabeceras de PDF, con 3 líneas de borde, podía borrar líneas de contenido | 2 líneas de borde y solo líneas cortas (≤ 100 caracteres) |
| 3 | "REDES1303" disparaba la reescritura por ser corta y se reescribía con el tema anterior | `necesita_reescritura` no aplica la regla de brevedad si hay identificadores |
| 4 | Un "sí" a secas se normalizaba de forma inestable con el modelo de 4B | Respuestas de sí/no de 1-2 palabras usan la lectura determinista |
| 4 | La línea de formato del perfil prevalecía sobre "responde en una frase" y el modelo comentaba el perfil | Línea presentada como "Formato por defecto, salvo que la pregunta pida otro" y regla de precedencia después del perfil |
| 5 | "explica que es" contaba dos marcas conceptuales | Marcas contiguas cuentan una vez; las posteriores a un verbo de construcción pesan la mitad |
| 6 | `/resumir` de un documento corto: el modelo protestaba porque creía que faltaban partes | Documento que cabe entero: una sola llamada |
| 6 | Declaraciones propuestas que daban por hecha la respuesta | Instrucción de declaración neutra |
| 6 | Con pocos pasajes web BM25 da 0 a todos | Desempate por términos de la consulta presentes |
| Tras instalar opcionales | `trafilatura` recibía `respuesta.text`: sin charset en la cabecera, `requests` supone ISO-8859-1 y los acentos salían corruptos ("QuÃ©") | Se pasan los bytes (`respuesta.content`) y trafilatura detecta la codificación; `tests/test_internet.py::test_leer_pagina_respeta_la_codificacion` |
| Tras instalar opcionales | `import fitz` está obsoleto en PyMuPDF y emitía un aviso | `import pymupdf` con `fitz` como respaldo |
| Tras instalar opcionales | Con reranker, "¿Cuánto cuesta el plan Pro? Una frase." puntuaba 0,035 frente a la tabla correcta (0,46 sin "Una frase.") y la puerta se cerraba | `rag/recuperacion.py` `consulta_de_busqueda`: se busca sin las instrucciones de formato y se genera con la pregunta completa; `tests/test_recuperacion.py::TestConsultaDeBusqueda` |

---

## 5. Mapa de módulos: dónde fue cada pieza de la versión 1

### `RAG_Mini.py`

| V1 | V2 |
|---|---|
| `_entorno_bool` y constantes de configuración | `rag/config.py` `_leer_bool` y demás, `Config` |
| `linea`, `titulo` | `rag/texto.py` |
| `ErrorEmbeddings` | `rag/ollama_cliente.py` (ahora hereda de `ErrorOllama`) |
| `FiltroPensamiento`, `limpiar_pensamiento`, `recortar_en_frontera`, `PALABRAS_VACIAS`, `tokenizar_bm25` | `rag/texto.py` (`recortar_en_frontera` reconoce `?` y `!`; `tokenizar_bm25` quita tildes) |
| `AdvancedChunker` y sus métodos | `rag/troceado.py` `Troceador` (`_trocear_prosa`, `_cola`, `_parrafos`, `_agrupar_frases`, `_trocear_python`, `_bloques_python`, `_trocear_codigo_generico`), `partir_frases` |
| `Reranker` (`_cargar`, `ordenar`) | `rag/reranker.py` `Reranker` (`_cargar`, `probabilidades`) |
| `RAGSystem.__init__` | `rag/asistente.py` `Asistente.__init__` + `rag/ollama_cliente.py` `ClienteOllama.__init__` |
| `comprobar_entorno` | `rag_mini.py` `comprobar_entorno`, `avisos_dependencias` |
| `_detectar_capacidad_pensamiento`, `_precargar_generador`, `_sondear_dimension` | `ClienteOllama.detectar_pensamiento`, `precargar`, `sondear_dimension` |
| `_check_internet_connection` | `rag/internet.py` `hay_conexion` |
| `_mensajes_para_chat`, `_guardar_turno` | `Asistente._mensajes`, `_guardar_turno`, `registrar_turno` |
| `_payload_chat` | `ClienteOllama.cuerpo_chat`, `opciones` |
| `_call_ollama_chat_stream`, `_call_ollama`, `_call_ollama_json`, `_mensaje_error_ollama` | `ClienteOllama.chat_stream`, `chat`/`completar`, `chat_json`, `_explicar_codigo` |
| `_search_internet` | `rag/internet.py` `buscar_resultados` |
| `_dimension_actual`, `_get_ollama_embeddings` | `ClienteOllama.dimension`, `embeber` |
| `_extract_text_from_file`, `_extract_pdf_text`, `_extract_docx_text`, `_extract_txt_text` | `rag/extraccion.py` `extraer`, `extraer_pdf`, `extraer_docx`, `extraer_texto_plano` |
| `_hash_archivo`, `index_documents`, `_guardar_indice`, `_cargar_estado_previo`, `_load_index` | `rag/indice.py` `huella_archivo`, `indexar`, `guardar`, `cargar` |
| `_construir_bm25`, `_fusionar_rrf`, `_recuperar_candidatos`, `_search_documents`, `_filtrar_por_proporcion` | `rag/recuperacion.py` `Buscador.__init__`, `fusionar_rrf`, `Buscador.buscar`, `corte_proporcional`, `evaluar_puerta` |
| `_expandir_con_vecinos` | `Buscador.pasajes` |
| `_reescribir_consulta` | `rag/recuperacion.py` `necesita_reescritura`, `reescribir_consulta` |
| `_mostrar_depuracion`, `_etiqueta_fuente` | `rag/recuperacion.py` `lineas_depuracion`, `Pasaje.etiqueta` |
| `_system_prompt`, `process_query` | `Asistente.prompt_sistema`, `responder`, `material_documentos` |
| `_sesion_conoceme`, `_mostrar_perfil` | `perfil/interaccion.py` `sesion_conoceme`; `Asistente.cmd_conoceme`, `cmd_perfil` |
| `_modo_prompt_forzado`, `_comando_generar_prompt`, `CONTINUACIONES_NO_MODO` | `prompts/generador.py` `separar_modo`, `CONTINUACIONES_NO_MODO`; `Asistente.cmd_prompt` |
| `_limpiar_texto`, `guardar_ultima_respuesta`, `guardar_historial`, `listar_guardados` | `rag/exportar.py` `_limpiar`, `guardar_respuesta`, `guardar_historial`, `listar_guardados`, `guardar_prompt` |
| `limpiar_conversacion` | `Asistente.cmd_nuevo` |
| `_cabecera`, `_mostrar_ayuda`, `_cambiar_modo`, `_etiqueta_modo`, `_comando_numerico` | `Asistente.cabecera`, `cli.texto_ayuda`, `Asistente._cambiar_modo`, `indicador`, `cli.analizar_numero` |
| `run_interactive` | `rag/cli.py` `interpretar`, `bucle`; `Asistente.ejecutar`, `manejadores`, `cmd_*` |
| `_parse_translation_request`, `_translate_mymemory`, `IDIOMAS`, `NOMBRES_IDIOMA` | `rag/traductor.py` `interpretar_traduccion`, `traducir`, `IDIOMAS`, `NOMBRES_IDIOMA` |
| `main` | `rag_mini.py` `main` |

### `perfil.py`

| V1 | V2 |
|---|---|
| `PREGUNTAS_INICIALES`, `RENOMBRES_PREGUNTAS`, `CATEGORIAS_*`, `ETIQUETAS_CATEGORIA`, `FACETAS_ESCRITURA` | `perfil/catalogo.py` (textos idénticos) + `FACETAS_COMPORTAMIENTO`, `FACETAS` |
| `PRECEDENCIA_*`, `EXTENSION_SEGUN_ESTRUCTURA`, `MARCAS_*`, `AFIRMACIONES`, `NEGACIONES` | `perfil/formato.py` (+ `NEGADORES`, `INDIFERENCIA`, plurales) |
| `_sin_tildes` | `rag/texto.py` `sin_tildes` |
| `_elegir_opcion`, `_es_afirmativa`, `consolidar_formato` | `perfil/formato.py` `elegir_opcion`, `es_afirmativa`, `consolidar_formato` (recibe valores ya interpretados) |
| `DECLARACION_RESPALDO`, `_aplicar_declaracion` | `perfil/gestor.py` `DECLARACION_RESPALDO`, `aplicar_declaracion` |
| `GestorPerfil` (`_conectar`, `_crear_tablas`, `_columnas`, `_migrar_esquema`, `_migrar_textos`, `_sembrar_preguntas`, `agregar_pregunta`, `obtener_pregunta_pendiente`, `registrar_pregunta`, `guardar_respuesta`, `_respuestas_actuales`, `listar_perfil`, `estadisticas`, `cerrar`) | `perfil/gestor.py` `GestorPerfil` (mismos métodos, `columnas` y `respuestas_actuales` públicos) + `posponer`, `descartar`, `pregunta_por_id`, `listar_preguntas`, `valores_facetas`, hechos, caché de embeddings |
| `GestorPerfil.categorias_para`, `construir_contexto_usuario` | `perfil/inyeccion.py` `categorias_para`, `SelectorPerfil.construir` |

### `prompts.py`

| V1 | V2 |
|---|---|
| `ESQUEMA_SIMPLE`, `ESQUEMA_COMPLETO`, `SECCIONES_TEXTO`, `a_texto_plano` | `prompts/generador.py` (iguales) + `json_schema` |
| `VERBOS_CONSTRUCCION`, `MARCAS_CONCEPTUALES`, `TERMINOS_TECNICOS` | `prompts/generador.py` (separados, + `SUSTANTIVOS_ARTEFACTO`, `NO_IMPERATIVO_DELANTE`) |
| `normalizar`, `_cuenta_marcas` | `rag/texto.py` `normalizar`; `prompts/generador.py` `_cuenta_marcas` |
| `rol_es_generico`, `NUCLEOS_GENERICOS`, `CALIFICADORES_VACIOS`, `ENLACES_ROL` | `prompts/generador.py` (iguales) |
| `es_peticion_tecnica`, `clasificar_peticion` | `prompts/generador.py` (+ `verbos_de_construccion`, `marcas_conceptuales`, `puntuar_peticion`) |
| `GeneradorPrompts` (`clasificar`, `es_tecnica`, `_system_prompt`, `_instrucciones_esquema`, `generar`, `_ajustar_al_esquema`, `_extraer_json`) | `prompts/generador.py` `GeneradorPrompts` (mismos; `_extraer_json` → `rag/texto.py` `extraer_json`); `llm_caller` recibe además el esquema |

### `pruebas_prompts.py`

Portado a pytest en `tests/test_perfil_gestor.py` (migración), `tests/test_inyeccion.py` (contexto
del perfil), `tests/test_formato.py` (consolidación) y `tests/test_generador.py` (clasificación,
generador, texto plano, roles y extremo a extremo). Dos expectativas cambian a propósito:

- `test_destino_respuesta_incluye_todo` esperaba "nada sobre mi salud" en el prompt: por D9 las
  facetas de comportamiento ya no se inyectan (`test_comportamiento_nunca_se_inyecta`).
- `test_destino_respuesta_no_consolida` esperaba dos líneas de escritura: por M9 el asistente
  también recibe la línea consolidada, para que no se contradigan.

---

## 6. Comandos

| V1 | V2 |
|---|---|
| `ayuda`, `help`, `?`, `opciones` | `/ayuda` |
| `salir`, `exit`, `quit`, `cerrar` | `/salir` o `salir` |
| `directo`, `normal`, `modo directo` | `/directo` |
| `internet`, `web`, `modo internet` | `/internet` |
| `documentos`, `mis documentos`, `modo documentos` | `/documentos` |
| `indexar`, `leer documentos`, `actualizar documentos` | `/indexar` |
| `indexar todo`, `reindexar`, `reconstruir indice` | `/indexar todo` |
| `guardar [md\|json\|<otro>→txt]` | `/guardar [txt\|md\|json]` (otro formato: error) |
| `guardar todo\|historial\|conversacion` | `/guardar todo` |
| `archivos`, `listar`, `ver guardados` | `/archivos` |
| `umbral [n]` | `/umbral [n]` |
| `proporcion [n]` | `/proporcion [n]` (solo modo denso) |
| `vecinos [n]` | `/vecinos [n]` (entero 0-3) |
| `hibrido`, `hibrida`, `bm25` | `/hibrido` |
| `razonar`, `pensar`, `modo razonar` | `/razonar` |
| `depurar`, `diagnostico`, `debug` | `/depurar` |
| `conoceme`, `conocerme`, `conoceme mejor` | `/conoceme` (+ `saltar`, `nunca`, `listo`) |
| `perfil`, `mi perfil`, `ver perfil` | `/perfil` |
| `prompt`, `genera prompt`, `crear prompt` `[simple\|completo] …` | `/prompt [simple\|completo] …` |
| `traduce\|traducir\|translate … al <idioma>` | `/traducir … al <idioma>` |
| `nuevo`, `limpiar`, `borrar conversacion` | `/nuevo` |
| — | `/bm25min [n]`, `/en`, `/resumir`, `/fuentes`, `/memoria`, `/olvidar`, `/historial`, `/retomar` |
| — | `/voz`, `/callar` (F7) |

---

## 7. Variables de entorno

**Sin cambios:** `OLLAMA_URL`, `RAG_MODELO`, `RAG_EMBEDDINGS`, `RAG_NUM_CTX`, `RAG_NUM_BATCH`,
`RAG_TOP_K`, `RAG_CANDIDATOS`, `RAG_VECINOS`, `RAG_HIBRIDO`, `RAG_RERANK`, `RAG_RERANK_MODELO`,
`RAG_RERANK_DISPOSITIVO`, `RAG_THINK`, `RAG_KEEP_ALIVE`, `RAG_KEEP_ALIVE_EMB`, `RAG_PRECARGA`,
`RAG_DEPURAR`.

**Cambiadas:**

| Variable | V1 | V2 |
|---|---|---|
| `RAG_UMBRAL` | prefiltro de la vía densa | puerta de relevancia (coseno) y prefiltro de la vía densa |
| `RAG_PROPORCION` | corte relativo sobre cualquier escala, incluida RRF | corte relativo solo en modo denso, sobre coseno |
| `RAG_REESCRIBIR` | reescribía y buscaba solo con la reescrita | busca con original y reescrita; disparador más estricto |
| `RAG_EMB_NUM_CTX` | contexto del embebedor | además fija el tamaño máximo de fragmento |
| Todas | valor inválido tomado en silencio | valor inválido o fuera de rango detiene el arranque con un mensaje |

**Nuevas:** `RAG_NUM_PREDICT`, `RAG_NUM_PREDICT_PENSAR`, `RAG_BM25_MIN`, `RAG_RERANK_MIN`,
`RAG_MARGEN_TOKENS`, `RAG_AVISO_CONTEXTO`, `RAG_DOCUMENTOS`, `RAG_INDEXAR_CODIGO`,
`RAG_CONVERTIR_DOC`, `RAG_PERFIL_N`, `RAG_PREGUNTAS_SESION`, `RAG_PREGUNTAS_DINAMICAS`,
`RAG_COOLDOWN_DIAS`, `RAG_SALTAR_DIAS`, `RAG_EXTRAER_CADA`, `RAG_PAGINAS_WEB`, `RAG_VOZ`,
`RAG_VOZ_MODELO`, `RAG_VOZ_VELOCIDAD` (F7). Descritas en
`README.md` y en la docstring de `rag/config.py`.

**Eliminadas:** ninguna.

---

## 8. Migración para el usuario

1. **Entorno.** V2 tiene su propio entorno (`RAG_MINI_V2/.venv`); el de V1 no se modificó.
   `uv pip install -r requirements.txt`. FAISS ya no hace falta.
2. **Perfil.** `RAG_MINI/perfil_usuario.db` se copió (no se movió) a `RAG_MINI_V2/`. La migración
   se ejecuta sola al abrirlo; se comprobó que las 32 respuestas quedan idénticas y que el
   archivo de V1 no cambió (mismo SHA-256).
3. **Índice.** El formato cambió (sin FAISS, rutas relativas, secciones). Arranque V2 y escriba
   `/indexar todo`. El índice de V1 no se toca y V2 lo rechaza con un aviso si se copia.
4. **Documentos.** No se copian. Para usar los de V1:
   `RAG_DOCUMENTOS=../RAG_MINI/documentos .venv/bin/python rag_mini.py`.
5. **Comandos.** Ahora llevan `/` (tabla de la sección 6).
6. **Opcionales.** `uv pip install pymupdf trafilatura sentence-transformers` si quiere PDF de
   mejor calidad, lectura de páginas web o reranker; `uv pip install piper-tts==1.4.2` para la
   voz (F7).
7. **Calibración.** Rellene `eval/preguntas_ejemplo.json` con sus preguntas y ejecute el barrido
   para fijar `RAG_UMBRAL` y `RAG_BM25_MIN`.

---

## 9. Tamaño

Líneas por archivo (`wc -l`).

**Versión 1**

```
   760 perfil.py
   521 prompts.py
   763 pruebas_prompts.py
  2658 RAG_Mini.py
  4702 total
```

**Versión 2**

```
   202 rag_mini.py
   972 rag/asistente.py
   129 rag/citas.py
   278 rag/cli.py
   367 rag/config.py
   160 rag/contexto.py
   112 rag/exportar.py
   383 rag/extraccion.py
   406 rag/indice.py
   225 rag/internet.py
   616 rag/ollama_cliente.py
   642 rag/recuperacion.py
   126 rag/reranker.py
   181 rag/resumen.py
   114 rag/sesiones.py
   298 rag/texto.py
   103 rag/traductor.py
   840 rag/voz.py
   502 rag/troceado.py
   229 perfil/catalogo.py
    91 perfil/comportamiento.py
   359 perfil/dinamico.py
   402 perfil/formato.py
   479 perfil/gestor.py
   193 perfil/interaccion.py
   209 perfil/inyeccion.py
   176 perfil/normalizacion.py
   509 prompts/generador.py
   301 eval/evaluar.py
  9606 total
```

| | V1 | V2 |
|---|---|---|
| Código del programa (líneas) | 3939 | 9606 |
| Código de tests (líneas) | 763 | 4193 |
| Tests | 47 (unittest, 1 archivo) | 545 (pytest, 27 archivos) |
| Módulos | 3 | 29 |

El código crece sobre todo por las funciones nuevas (F1 a F6, unas 1.400 líneas; F7, unas
970), la evaluación y las docstrings que explican cada decisión, como en la versión 1.

---

## 10. Salida por voz (F7)

Añadida después de la versión 2 inicial. La versión 1 no tenía voz.

### Diseño

| Pieza | V2 | Por qué | Verificación |
|---|---|---|---|
| Texto y voz separados | `rag/asistente.py` `_emitir_respuesta`: imprime y después llama a `Voz.recibir`, que solo limpia, segmenta y encola | El RAG nunca espera al audio; la síntesis y la escritura en `aplay` van en un hilo daemon | `tests/test_voz.py::TestVoz::test_callback_no_bloquea_aunque_la_sintesis_si` (200 trozos en < 0,5 s con la síntesis bloqueada); medido: 1,5 ms en total para todos los callbacks de una respuesta |
| Limpieza incremental | `rag/voz.py` `LimpiadorVoz`, `fin_seguro`, `limpiar_en_linea`, `es_abreviatura` | Las marcas llegan partidas (`**neg` + `rita**`, `[1` + `]`, una valla en dos trozos); se retiene lo que aún no se puede decidir. Se omiten código (aunque no se cierre), tablas, URL, citas y emojis; de los enlaces queda el texto | `TestLimpieza` (misma salida con trozos de 1, 2, 3, 7, 50 caracteres y entera) |
| Segmentación | `LimpiadorVoz._buscar_corte`, `_partir_larga` | No corta en Sr., etc., EE. UU., iniciales, `p. 3`, decimales ni versiones; si sigue minúscula, tampoco. Frases de más de 220 caracteres se parten en una coma, punto y coma, dos puntos o raya | `test_no_corta_en_abreviaturas`, `test_no_corta_en_decimales_ni_versiones`, `test_frase_larga_se_parte_en_una_pausa` |
| Motor | `MotorPiper.cargar`: `PiperVoice.load(…, use_cuda=False)`, `SynthesisConfig(length_scale=RAG_VOZ_VELOCIDAD)` | Se carga en el hilo de la voz (no retrasa el arranque); la frecuencia se lee de `voice.config.sample_rate` | Doble `MotorFalso` con 16 000 Hz: `test_frecuencia_del_motor_y_silencio_final` |
| Reproductor | `ReproductorAplay`: `aplay -q -t raw -f S16_LE -c 1 -r <frecuencia> -`, stderr y stdout a DEVNULL, un proceso por respuesta | stdin no bloqueante con `select`: cada escritura comprueba la cancelación cada 50 ms. Al terminar, 0,5 s de silencio y cierre de stdin; `aplay` acaba solo. No hay temporizador global ni duración máxima | `TestReproductorAplay` con `cat` y `sleep` como sustitutos |
| Plazo de seguridad | `ReproductorAplay.escribir(plazo)`, `PLAZO_MARGEN` | Por fragmento: su duración + 15 s. Solo salta si el dispositivo deja de consumir; abandona esa respuesta, no la voz | `test_plazo_de_seguridad_del_fragmento`, `TestFallos::test_plazo_de_seguridad_solo_abandona_esa_respuesta` |
| Interrupción | `Voz.callar`, contador de generación; `rag/cli.py` `bucle(al_entrada=…)` | Toda entrada no vacía vacía la cola, invalida la frase en síntesis y mata `aplay`; el audio de una generación antigua se descarta antes y durante cada escritura | `test_callar_vacia_la_cola_y_descarta_la_frase_en_sintesis`, `test_audio_antiguo_no_suena_tras_una_pregunta_nueva`, `TestAsistente::test_cualquier_entrada_corta_la_voz`; real: `callar` en 0,7 ms y sin `aplay` vivo después |
| Salida | `Voz.cerrar` en el `finally` de `rag_mini.main` y en `atexit` | Ctrl+C, `/salir` y fin de entrada no dejan `aplay` huérfanos | `test_cerrar_detiene_el_hilo_y_los_reproductores`; real: `pgrep -x aplay` vacío tras cerrar |
| Tolerancia a fallos | `diagnosticar`, `crear_voz`, `Voz._deshabilitar`, `Voz.avisos` | Sin `piper-tts`, sin la voz o sin `aplay`: un aviso y solo texto. Fallos en el hilo (carga, tubería rota, plazo) se avisan una vez, desde el hilo principal tras la respuesta, para no romper el indicador | `TestFallos`, `TestDiagnostico` |
| Tests sin sonido | `tests/conftest.py` `sin_audio_real` (autouse) | Bloquea `_lanzar_aplay`, `MotorPiper.cargar` y cualquier `Popen` de `aplay`, aunque `RAG_VOZ=1` | `TestDiagnostico::test_los_tests_no_inician_aplay_aunque_rag_voz_valga_1` |

### Qué se lee

| Ruta | Voz |
|---|---|
| Preguntas en modo directo, internet y documentos; `/en` | sí (stream de la respuesta) |
| `/resumir` | sí, solo la combinación final; los tramos del map no van por stream |
| Marca "No encontre esto en sus documentos; respondo con conocimiento general:" | sí: forma parte de la respuesta |
| "Buscando…", avisos (citas, contexto, longitud, índice), "(pensando...)", depuración | no |
| `/prompt` (prompt generado y JSON), `/guardar`, `/archivos`, exportaciones | no |
| `/traducir` | no: el resultado suele estar en otro idioma y la voz es española |
| `/conoceme`, `/memoria`, `/perfil`, `/fuentes`, `/historial`, `/ayuda` | no: menús y listados |
| Errores de Ollama | no; la voz de la respuesta interrumpida se corta |

### Dependencias

`piper-tts==1.4.2` añadió `onnxruntime` 1.31.1 (solo CPU), `flatbuffers`, `protobuf` y
`pathvalidate`; ningún paquete existente cambió de versión y `uv pip check` no encuentra
conflictos. Las voces se usan desde `/home/ejb/proyectos/texto_a_audio/voces/` sin copiarlas.

### Medidas (Ollama 0.40.2, RTX 4060, qwen3.5:4b-q8_0)

| | Voz desactivada | Voz activada |
|---|---|---|
| Primer texto | 0,23 s y 0,26 s | 0,16 s y 0,22 s |
| Primera voz | — | 1,27 s y 1,14 s |
| Texto completo | 2,49 s y 2,93 s | 2,18 s y 2,40 s |
| VRAM (`nvidia-smi`) | 6921 y 6899 MiB | 6882 y 6858 MiB |
| `ollama ps` | qwen 100 % GPU; bge-m3 94 %/6 % CPU/GPU | igual |

La voz no usa VRAM y no retrasa el texto: las diferencias están dentro de la variación entre
respuestas. La primera voz espera a la primera frase completa más unos 0,1 s de síntesis.

---

## 11. Ventana de /prompt con contexto opcional (C1)

| Pieza | Dónde | Verificación |
|---|---|---|
| Ventana modal (QDialog): contexto con fuente monoespaciada, indicador, contador de caracteres y tokens (caracteres / 4), Cargar .txt/.md, Limpiar, Conservar, Pregunta, QSplitter vertical, Ctrl+Enter / Esc, error si la pregunta está vacía, aviso si se supera `num_ctx × RAG_AVISO_CONTEXTO` | `rag/ventana_prompt.py` `VentanaPrompt`, `pedir_prompt` | `tests/test_ventana_prompt.py` (offscreen) |
| Una sola QApplication; prueba de la plataforma gráfica en un subproceso (un fallo del plugin aborta el proceso con qFatal); Ctrl+C en la terminal cancela la ventana | `rag/ventana_prompt.py` `aplicacion`, `comprobar_gui`, `gui_disponible` | `TestComprobarGui`, `test_una_sola_qapplication`, `test_ctrl_c_cancela_la_ventana` |
| `/prompt` sin argumentos abre la ventana; sin GUI vuelve a la terminal; `/prompt <texto>` sin cambios | `rag/asistente.py` `cmd_prompt`, `_prompt_desde_ventana`, `_generar_prompt`; `rag/cli.py` | `tests/test_prompt_contexto.py::TestAsistente`, `TestSinEntornoGrafico` |
| El contexto entra en `generar()` por separado. El modelo solo recibe el aviso de que irá adjunto; el campo `contexto` del esquema completo se rellena por código | `prompts/generador.py` `AVISO_CONTEXTO`, `TEXTO_CAMPO_CONTEXTO`, `componer_salida` | `TestGenerador`, `TestComponerSalida` |
| JSON: clave nueva `contexto_referencia`; lectura compatible con archivos antiguos | `rag/exportar.py` `leer_prompt_json` | `TestJsonAntiguo` (incluye los archivos reales de `respuestas/`) |

**Por qué el modelo no lee el contexto.** Medido con qwen3.5:4b-q8_0 y dos contextos (un
esquema de base de datos y el resumen de un proyecto minero), tres ejecuciones por modo, contando
términos que solo aparecen en el contexto dentro del prompt generado:

| Variante | Fugas | Efecto secundario |
|---|---|---|
| Contexto visible, reglas en el sistema (solo se midió el primer caso) | 3/3 en modo completo, 0/3 en simple | copia tablas y tecnologías en tarea y requisitos |
| Contexto visible delante + recordatorio estricto al final | 0/6 en el primer caso; en el segundo, 3/3 en completo y 0/3 en simple | convierte la regla en restricciones que prohíben a la otra IA usar el contexto |
| Contexto visible + recordatorio suave | 10/12 | además vuelca la regla como restricción |
| **Solo el aviso, sin el texto (elegida)** | **0/12** | ninguno; a lo sumo pide citar "el contexto de referencia adjunto" |

PySide6 6.12.0 se instaló en `.venv` con `uv pip install PySide6` (añade pyside6-essentials,
pyside6-addons, shiboken6 y los módulos webengine/pdf del metapaquete).

