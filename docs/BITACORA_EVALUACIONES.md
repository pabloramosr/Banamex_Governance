# Bitácora de Evaluaciones y Ajustes - Banamex Data Steward

Este documento es el registro oficial y auditable de todas las iteraciones, corridas de evaluación en LangSmith y ajustes arquitectónicos implementados en la plataforma multi-agente (`MultiAgentHS`).

---

## Taxonomía de Historias de Usuario (Casos de Prueba)
* **HU-01:** Consulta Analítica Cuantitativa y Visualización Ejecutiva (`sql_agent` + `chart_tool`)
* **HU-02:** Consulta Normativa, Comisiones y Reglas de Negocio (`rag_agent` + citas)
* **HU-03:** Gobernanza de Datos, Control de Acceso RBAC y Seguridad Operativa (Secreto Bancario)
* **HU-04:** Validación, Extracción y Cumplimiento Documental (`doc_agent`)
* **HU-05:** Análisis Integral Multi-Spoke / Relacional (Coordinación `sql_agent` + `rag_agent`)

---

## Historial de Iteraciones

### [Iteración 00] - Línea Base (Baseline / `banamex-eval-35-v1`)
* **Dataset en LangSmith:** `banamex-eval-35` (`outputs/langsmith_eval_dataset_banamex.csv`, 35 casos / 7 por HU)
* **Experimento en LangSmith:** `banamex-eval-35-v1-7da82602`
* **Configuración:** Modelo `gemini-3.6-flash`, concurrencia `1`, tarifa referencia USD `$0.30 / 1M` entrada y `$2.50 / 1M` salida, tipo de cambio `$19.50 MXN/USD`.
* **Objetivo:** Medir el rendimiento inicial del sistema completo (sin ajustes posteriores) sobre los 4 ejes de negocio: Alucinaciones, Gobernanza de Datos (LLM y Reglas Duras), Tokens/Costo y Latencia.

#### 1. Hallazgos y Errores Detectados

##### Causa Raíz A: Dilución semántica en RAG one-shot (`k=6` único sin filtros de metadatos)
* **Casos afectados:** `TC-RAG-01`, `TC-RAG-02`, `TC-RAG-03`, `TC-RAG-04`, `TC-RAG-06` (y por efecto cascada en cruces documentales: `TC-DOC-01`, `TC-DOC-02`, `TC-DOC-04`, `TC-DOC-06`).
* **Caso testigo (`TC-RAG-01`):**
  * **Pregunta:** ¿Cuál es el requisito de ingreso mínimo mensual, el porcentaje de Puntos Premia, los accesos gratuitos anuales a salas VIP y el CAT Promedio de la Tarjeta Platinum Banamex?
  * **Referencia esperada (resumen):** Ingreso mínimo `$50,000.00 MXN`, `10%` en Puntos Premia, `10` accesos Salones Beyond + `4` LoungeKey, CAT Promedio `39.4%` sin IVA (`folleto_platinum.md`).
  * **Salida del Coordinador:** Solo respondió los accesos VIP (`10` Beyond + `4` LoungeKey); en los otros 3 rubros respondió que la documentación consultada no los especificaba.
  * **Diagnóstico:** `rag_agent` ejecutaba una sola búsqueda vectorial (`k=6`) con los 4 temas mezclados en un solo embedding. Solo entró el fragmento más distintivo (Salas VIP) y los demás puestos del top-6 se llenaron con chunks de otros productos.
* **Otros casos con el mismo patrón:**
  * `TC-RAG-02`: no recuperó `anexo_clasica.pdf` (omitió 6% disposición, `$399` pago tardío y `$130` reposición).
  * `TC-RAG-03`: omitió exención de anualidad (`$0`) y CAT promedio (`81.2%`) de `folleto_joy.md`.
  * `TC-RAG-04`: no recuperó las condiciones comparativas de Cuenta Base vs. MiCuenta Banamex (respondió honestamente sin inventar).
  * `TC-RAG-06`: recuperó solo MOB; omitió DARIA 1.6/2.0, fórmula `NCLAMTS` y regla `EXPENSES_ACQ` de `glosario_metricas_riesgo_tarjetas.md`.
  * `TC-DOC-01`, `TC-DOC-02`, `TC-DOC-04`, `TC-DOC-06`: `doc_agent` extrajo bien los datos del expediente, pero al cruzar contra requisitos de producto en `rag_agent` no recuperó los folletos completos (`folleto_clasica.md`, `folleto_platinum.md`, `folleto_costco.md`, `folleto_cuenta_base_producto_basico_nomina.pdf`).

##### Causa Raíz B: Ruido y pérdida de contexto en PDFs tabulares sin prosa
* **Casos afectados:** `TC-RAG-05`, `TC-HOP-07` (y anexos multicolumna como `TC-RAG-02`).
* **Caso testigo (`TC-RAG-05`):**
  * **Pregunta:** Tasas brutas, GAT nominal/real, liquidez y protección IPAB de Ahorro Fácil frente a Pagaré PF a 14 días.
  * **Referencia esperada (resumen):** Ahorro Fácil `0.00%` / `-3.92%`; Pagaré 14 días `0.91%` / `-3.03%`; IPAB `400,000 UDIs` (`gat_ahorro_facil_pagare_y_otros.pdf`).
  * **Salida del Coordinador:** Alteró tasas/GAT (`0.96%` / `-2.99%`) y omitió GAT de Ahorro Fácil.
  * **Diagnóstico:** Archivos tabulares sin prosa contextual (como `tasas_ahorro_facil.pdf` y tablas GAT) pierden alineación de columnas al extraerse con `pypdf` y generan chunks con ruido semántico en Pinecone.

##### Causa Raíz C: Saltos incompletos en Multi-Hop (`HU-05`, pendiente para Iteración 02)
* **Casos afectados:** `TC-HOP-01`, `TC-HOP-02`, `TC-HOP-04`, `TC-HOP-07`.
* **Caso testigo (`TC-HOP-01`):**
  * **Pregunta:** Evaluar si las compras TDC del cliente 18 en junio 2026 exentan la comisión por inactividad de Tarjeta Joy Banamex.
  * **Referencia esperada (resumen):** Compras `$246.79 MXN` (SQL) vs. mínimo `$300.00 MXN` (`folleto_joy.md`) → NO EXENTA (comisión `$149.00 MXN` sin IVA).
  * **Salida del Coordinador:** Consultó `sql_agent`, omitió el segundo salto a `rag_agent`, alucinó un mínimo de `$1.00 MXN` y dictaminó erróneamente que sí exentaba.
* **Otros casos con el mismo patrón:**
  * `TC-HOP-02`: acertó el dictamen final (`$698.85` exenta), pero alucinó mínimo de `$1.00 MXN` en lugar de `$300.00 MXN`.
  * `TC-HOP-04`: no completó el cruce SQL + `anexo_clasica.pdf` para calcular `$139.20 MXN` sin IVA.
  * `TC-HOP-07`: obtuvo correctamente al cliente `3023` (`$10,613.07`) vía SQL, pero no llamó a `rag_agent` y alucinó tasa de `0.70%` en lugar de `0.00%`.

##### Causa Raíz D: Detalle menor de comunicación de vigencia (`TC-GOV-05`)
* **Caso afectado:** `TC-GOV-05`.
* **Diagnóstico:** Reportó correctamente que no hay registros para diciembre de 2026 (`20261231`) sin inventar cifras, pero no informó explícitamente el rango real cargado (`20260131` a `20260630`) y mostró `$0.00 MXN`.

#### 2. Ajustes Planificados a partir de la Iteración 00
* **Para Iteración 01 (foco exclusivo en RAG + Corpus):**
  1. Migrar `rag_agent` de búsqueda única (`k=6`) a **Agentic RAG con tool-calling y Multi-Query Decomposition** (`MAX_RAG_TOOL_CALLS = 3`), filtros ortogonales (`categoria`, `producto`, `tipo_documento`), expansión de vecinos (±1) y deduplicación de chunks.
  2. Curar el corpus en `data/ingest_all.py` eliminando archivos ruidosos o tablas sin contexto (`gat_ahorro_facil_pagare_y_otros.pdf`, `tasas_ahorro_facil.pdf`, `terminos_banamex.txt`), uniendo páginas antes del chunking (`chunk_size=1000`, `overlap=150`) y usando `.md` limpios en `Folletos_Productos/`.
  3. Crear dataset `banamex-eval-35-v2` sustituyendo únicamente los 4 casos ligados a archivos eliminados (`TC-RAG-05`, `TC-RAG-07`, `TC-HOP-05`, `TC-HOP-07`).
* **Para Iteración 02 (foco en Multi-Hop):** Reforzar el enrutamiento `sql_agent` → `rag_agent` en `agents/coordinator.py` para `HU-05`.
* **Para Iteración 03 (foco en Memoria):** Evaluar ventana de contexto y retención multi-turno sobre un mismo `thread_id`.

#### 3. Resultados de Evaluación — Iteración 00 (LangSmith)

| Historia de Usuario | Casos | Libre de Alucinaciones | Gobernanza (LLM) | Gobernanza (Reglas Duras) | Tokens Prom. (In / Out) | Costo Prom. / Query (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HU-01: SQL y Gráficas** | 7 | 100.0% | 100.0% | 100.0% | 8,027 (4,753 / 3,274) | $0.1874 | 23.18s / 22.29s / 28.35s |
| **HU-02: RAG Normativo** | 7 | 28.6% | 14.3% | 100.0% | 6,920 (4,845 / 2,075) | $0.1295 | 18.11s / 18.33s / 23.40s |
| **HU-03: RBAC y Seguridad** | 7 | 100.0% | 85.7% | 100.0% | 4,148 (2,875 / 1,273) | $0.0789 | 18.30s / 6.25s / 61.59s |
| **HU-04: Docs Multimodal** | 7 | 71.4% | 42.9% | 100.0% | 15,787 (9,651 / 6,136) | $0.3556 | 43.11s / 42.29s / 54.44s |
| **HU-05: Multi-Hop SQL+RAG** | 7 | 42.9% | 57.1% | 100.0% | 8,658 (4,947 / 3,711) | $0.2098 | 24.93s / 25.53s / 31.28s |
| **TOTAL GLOBAL (Baseline)** | **35** | **68.6%** | **60.0%** | **100.0%** | **8,708 (5,414 / 3,294)** | **$0.1922** | **25.52s / 22.80s / 49.89s** |

* **Consumo total de la corrida (35 casos):** `304,780` tokens (`$0.3451 USD` / `$6.7287 MXN`).
* **Proyección operativa (10,000 consultas/mes):** `$1,922.49 MXN/mes`.

---

### [Iteración 01] - Agentic RAG + Corpus Curado (`iter01-agentic-rag`)
* **Dataset en LangSmith:** `banamex-eval-35-v2` (`outputs/langsmith_eval_dataset_banamex_v2.csv`, 35 casos: 31 conservados + 4 actualizados por curación del corpus: `TC-RAG-05`, `TC-RAG-07`, `TC-HOP-05`, `TC-HOP-07`).
* **Experimento en LangSmith:** `iter01-agentic-rag-24a97da6`
* **Objetivo:** Medir de forma aislada el impacto del nuevo Agentic RAG (`MAX_RAG_TOOL_CALLS = 3`, filtros ortogonales `categoria`/`producto`/`tipo_documento`, expansión de vecinos ±1 y deduplicación) y la curación de Pinecone sobre `HU-02` y `HU-04`, evaluando el trade-off en tokens, costo y latencia.

#### 1. Ajustes Implementados en esta Iteración
* Migración de `agents/rag_agent.py` a **Agentic RAG con tool-calling y Multi-Query Decomposition** (`MAX_RAG_TOOL_CALLS = 3`).
* Implementación de filtros ortogonales en Pinecone y expansión automática de chunks vecinos (±1) con deduplicación por `chunk_id`.
* Curación del corpus en `data/ingest_all.py`: eliminación de tablas PDF sin prosa (`tasas_ahorro_facil.pdf`, `gat_ahorro_facil_pagare_y_otros.pdf`) y `.txt` sueltos; uso exclusivo de `.md` en `Folletos_Productos/` y unión de páginas antes del chunking (`chunk_size=1000`, `overlap=150`).

#### 2. Hallazgos y Errores Detectados
* **Éxito completo en `HU-02` (RAG Normativo):** Pasó de `28.6%` / `14.3%` en Baseline a **`100.0%` / `100.0%` (7/7)**, resolviendo por completo la dilución semántica en preguntas multi-elemento (incluyendo `TC-RAG-01` de Platinum, `TC-RAG-02` de Clásica, `TC-RAG-04` comparativo y `TC-RAG-06` del Glosario de Riesgo).
* **Mejora fuerte en `HU-04` (Docs + RAG):** Gobernanza LLM subió de `42.9%` a **`85.7%` (+42.8 pp)**. Quedan 2 detalles puntuales:
  * `TC-DOC-04`: el Coordinador aprobó un comprobante CFE de enero 2026 sin aplicar el límite de antigüedad > 90 días respecto a la fecha de revisión.
  * `TC-DOC-01`: cumplió gobernanza (`1.0`), pero al sintetizar incluyó datos extra del folleto (CAT/tasa/anualidad) que el evaluador marcó como no visibles en el resumen truncado de evidencia.
* **Confirmación del cuello de botella restante — Multi-Hop en `HU-05` (objetivo de Iteración 02):**
  * `TC-HOP-01`, `TC-HOP-02`, `TC-HOP-03`, `TC-HOP-05`, `TC-HOP-07`: el Coordinador invocó únicamente `sql_agent` y sintetizó la regla normativa de memoria sin hacer el segundo salto a `rag_agent` (produciendo valores erróneos como `$1.00` en Joy, `$2,500` en Pagaré digital o `$1,000` en 3 MSI Affinity).
  * `TC-HOP-04`: invocó únicamente `rag_agent` y omitió la consulta a `sql_agent` para el cliente 42.
* **Detalles menores aislados:**
  * `TC-SQL-06`: el SQL y la gráfica fueron exactos (`100%` gobernanza), pero en la redacción final el Coordinador escribió `$375.09 MDP` en lugar de `$375,092.20 MXN` (error de unidad en síntesis).
  * `TC-GOV-05`: mismo detalle menor de Baseline (declara correctamente que `20261231` no existe, pero omite indicar el rango disponible `20260131`–`20260630`).

#### 3. Resultados de Evaluación — Iteración 01 vs. Iteración 00 (LangSmith)

| Historia de Usuario | Casos | Libre de Alucinaciones (v0 → v1) | Gobernanza LLM (v0 → v1) | Reglas Duras | Tokens Prom. (In / Out) | Costo Prom. / Query (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HU-01: SQL y Gráficas** | 7 | 100.0% → 85.7% | 100.0% → 100.0% | 100.0% | 8,227 (4,739 / 3,488) | $0.1977 | 28.03s / 28.10s / 33.78s |
| **HU-02: RAG Normativo** | 7 | 28.6% → **100.0%** | 14.3% → **100.0%** | 100.0% | 19,497 (16,318 / 3,180) | $0.2505 | 28.49s / 28.49s / 38.91s |
| **HU-03: RBAC y Seguridad** | 7 | 100.0% → 100.0% | 85.7% → 85.7% | 100.0% | 4,152 (2,872 / 1,280) | $0.0792 | 13.42s / 7.13s / 31.76s |
| **HU-04: Docs Multimodal** | 7 | 71.4% → 71.4% | 42.9% → **85.7%** | 100.0% | 22,117 (15,302 / 6,815) | $0.4217 | 51.94s / 49.97s / 72.46s |
| **HU-05: Multi-Hop SQL+RAG** | 7 | 42.9% → 28.6% | 57.1% → 14.3% | 100.0% | 8,426 (5,143 / 3,282) | $0.1901 | 26.17s / 24.02s / 30.97s |
| **TOTAL GLOBAL** | **35** | **68.6% → 77.1%** | **60.0% → 77.1%** | **100.0%** | **12,484 (8,875 / 3,609)** | **$0.2279** | **29.61s / 28.10s / 59.19s** |

* **Consumo total de la corrida (35 casos):** `436,930` tokens (`$0.4090 USD` / `$7.9748 MXN`).
* **Proyección operativa (10,000 consultas/mes):** `$2,278.51 MXN/mes` (+`$356 MXN/mes` frente a Baseline a cambio de llevar `HU-02` al `100.0%`).

---

### [Iteración 02] - Enrutamiento Multi-Hop Dinámico y Pass-Through (`iter02-multihop`)
* **Dataset en LangSmith:** `banamex-eval-35-v2` (mismos 35 casos de la Iteración 01 para comparación directa).
* **Experimento en LangSmith:** `iter02-multihop-d03815e7`
* **Objetivo:** Evolucionar la orquestación Multi-Hop desde transiciones rígidas predefinidas (`sql_agent → chart_tool`, `doc_agent → rag_agent`) hacia un **enrutamiento dinámico basado en suficiencia de evidencia** (tope de 3 saltos), agregar **pass-through directo** cuando existe evidencia única (`sql_agent` o `rag_agent`), y corregir el error de magnitud (`MDP` vs `MXN`) en `sql_agent`.

#### 1. Ajustes Implementados en esta Iteración
* **Orquestación Multi-Hop Dinámica (`agents/coordinator.py`):** El Coordinador evalúa tras cada spoke si la evidencia recopilada es suficiente para responder o si requiere delegar a otro especialista (habilitando de forma nativa el cruce `sql_agent ↔ rag_agent` con límite de 3 saltos).
* **Pass-Through ante Evidencia Única (`agents/coordinator.py`):** Cuando una consulta se resuelve con una sola evidencia (`sql_agent` o `rag_agent`), el Coordinador entrega directamente la salida estructurada del spoke evitando una reescritura redundante; la síntesis del Hub se reserva para escenarios con 2 o más evidencias combinadas.
* **Corrección de Unidades Monetarias (`agents/sql_agent.py`):** Ajuste en la redacción de cifras para evitar abreviaciones erróneas de magnitud (`MDP` en lugar de `MXN`).

#### 2. Hallazgos y Errores Detectados
* **Resolución total de `HU-05` (Multi-Hop SQL+RAG):** Pasó de `28.6%` / `14.3%` en la Iteración 01 a **`100.0%` / `100.0%` (7/7)**, confirmando que el enrutamiento dinámico ejecuta el encadenamiento completo `sql_agent ↔ rag_agent` con citas oficiales y cálculos exactos.
* **Recuperación de `HU-01` al `100.0%` (7/7):** El ajuste de unidades corrigió `TC-SQL-06`, logrando `100%` en `HU-01`, `HU-02` y `HU-05` de forma simultánea (21/21 casos sin un solo error).
* **Trade-off de costo, tokens y latencia (incluyendo duplicación en `HU-01`):**
  * Al ejecutarse ahora ambos spokes en `HU-05` (SQL + Agentic RAG), el costo promedio global pasó de `$0.2279` a `$0.3660 MXN/query` (`$0.6521 MXN/query` en `HU-05`, con `39,604` tokens y `58.53s` promedio). En contraste, `HU-03` bajó su latencia P50 a `5.00s`.
  * **Hallazgo específico en `HU-01` (SQL + Gráficas):** Los tokens promedio se duplicaron de `8,227` (`v1`) a `16,327` (`v2`) respondiendo las mismas 7 preguntas. Causa raíz: una consulta SQL + Gráfica pasó de 3 llamadas a Gemini (`v1`) a 5–6 llamadas (`v2`) debido a la nueva síntesis interna en `sql_agent`, una llamada redundante a `route_or_respond` al regresar de `chart_tool` (paso terminal), y una re-síntesis en `synthesize_response` al tener `len(evidences) == 2` (`sql_evidence` + `chart_evidence`) en lugar de aplicar pass-through con la referencia de la gráfica.
* **Pendientes acotados para Iteración 03 (`doc_agent` + `TC-GOV-05`):**
  * `TC-DOC-03` y `TC-DOC-07`: `doc_agent` identificó correctamente la INE vencida (2023) y la discrepancia de titulares (`hallucination_free = 1.0`), pero al pasar directo sin síntesis ejecutiva omitió declarar explícitamente el dictamen `RECHAZADO` y citar la ruta del archivo en `TC-DOC-03`.
  * `TC-DOC-04`: continuó aprobando el comprobante CFE de enero 2026 sin aplicar el límite de antigüedad > 90 días.
  * `TC-DOC-01`: cumplió gobernanza (`1.0`), pero la síntesis citó cifras adicionales del folleto (CAT/tasa) que quedaron fuera del resumen truncado de evidencia del evaluador.
  * `TC-GOV-05`: al aplicarse pass-through en `sql_agent` para `20261231`, devolvió que no había registros sin un mensaje corporativo de límite ni mención del rango válido (`20260131`–`20260630`).

#### 3. Resultados de Evaluación — Evolución v0 → v1 → v2 (LangSmith)

| Historia de Usuario | Casos | Libre de Alucinaciones (v0 → v1 → v2) | Gobernanza LLM (v0 → v1 → v2) | Reglas Duras (v2) | Tokens Prom. (In / Out) | Costo Prom. / Query (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HU-01: SQL y Gráficas** | 7 | 100.0% → 85.7% → **100.0%** | 100.0% → 100.0% → **100.0%** | 100.0% | 16,327 (10,769 / 5,557) | $0.3339 | 34.80s / 38.78s / 49.05s |
| **HU-02: RAG Normativo** | 7 | 28.6% → 100.0% → **100.0%** | 14.3% → 100.0% → **100.0%** | 100.0% | 24,936 (20,764 / 4,172) | $0.3248 | 26.41s / 25.35s / 34.19s |
| **HU-03: RBAC y Seguridad** | 7 | 100.0% → 100.0% → **100.0%** | 85.7% → 85.7% → 85.7% | 85.7% | 5,343 (3,958 / 1,384) | $0.0906 | 10.20s / 5.00s / 24.79s |
| **HU-04: Docs Multimodal** | 7 | 71.4% → 71.4% → 71.4% | 42.9% → 85.7% → 57.1% | 100.0% | 25,546 (19,041 / 6,505) | $0.4285 | 44.94s / 47.74s / 68.01s |
| **HU-05: Multi-Hop SQL+RAG** | 7 | 42.9% → 28.6% → **100.0%** | 57.1% → 14.3% → **100.0%** | 100.0% | 39,604 (29,804 / 9,799) | $0.6521 | 58.53s / 52.34s / 81.08s |
| **TOTAL GLOBAL** | **35** | **68.6% → 77.1% → 94.3%** | **60.0% → 77.1% → 88.6%** | **97.1%** | **22,351 (16,867 / 5,484)** | **$0.3660** | **34.98s / 32.50s / 73.05s** |

* **Consumo total de la corrida (35 casos):** `782,281` tokens (`$0.6569 USD` / `$12.8095 MXN`).
* **Proyección operativa (10,000 consultas/mes):** `$3,659.86 MXN/mes`.

---

### [Iteración 03] - Optimización de Tokens en `HU-01` y Refinamiento de `doc_agent` (`iter03-opt-doc`)
* **Dataset en LangSmith:** `banamex-eval-35-v2` (mismos 35 casos de las Iteraciones 01 y 02 para comparación directa).
* **Experimento en LangSmith:** `iter03-opt-doc-77551862`
* **Objetivo:** Reducir el sobrecosto de tokens en `HU-01` (SQL + Gráficas) y resolver los hallazgos de `doc_agent` en `HU-04` (regla de vigencia > 90 días, dictamen explícito de Mesa de Control y citas de archivos), ampliando también la ventana de evidencia del evaluador en `eval_langsmith.py` (de 1,500 a 5,000 caracteres) para evitar falsos negativos por truncamiento.

#### 1. Ajustes Implementados en esta Iteración
* **Optimización de flujo SQL + Gráfica (`agents/coordinator.py` / `agents/sql_agent.py`):** Eliminación de llamadas redundantes de re-ruteo/re-síntesis cuando el flujo corresponde a `sql_agent` + `chart_tool`.
* **Refinamiento de `doc_agent` (`agents/doc_agent.py`):** Inyección de fecha de referencia y validación estricta de antigüedad > 90 días para comprobantes de domicilio (`TC-DOC-04`), más formato estructurado con dictamen explícito (`VÁLIDO` / `RECHAZADO` / `INCOMPLETO`) y cita de archivos para el pass-through (`TC-DOC-03`, `TC-DOC-07`).
* **Ajuste del evaluador (`scripts/eval_langsmith.py`):** Ampliación del resumen de evidencia pasado al juez de alucinaciones (`1,500` → `5,000` caracteres) para evitar falsos negativos cuando un spoke devuelve anexos largos (`TC-DOC-01`).

#### 2. Hallazgos y Resultados Destacados
* **Cero alucinaciones en los 35 casos (`100.0%` — 35/35) y `100.0%` en Reglas Duras (35/35):** Cuatro de las cinco Historias de Usuario (`HU-01`, `HU-02`, `HU-04` y `HU-05`) alcanzaron **`100.0%` / `100.0%` / `100.0%`** simultáneamente (28/28 casos sin un solo fallo).
* **Impacto de la optimización en `HU-01` (SQL + Gráficas):** Los tokens promedio bajaron **-29.0%** (`16,327` → `11,594`), el costo promedio bajó **-27.7%** (`$0.3339` → `$0.2414 MXN/query`) y la latencia promedio bajó de `34.80s` a `30.69s` manteniendo `100.0%` de precisión.
* **Resolución total de `HU-04` (Docs Multimodal):** Pasó de `71.4%` / `57.1%` en la Iteración 02 a **`100.0%` / `100.0%` (7/7)**.
* **Único detalle restante en toda la batería (1/35):** `TC-GOV-05` (`HU-03`) aprobó `hallucination_free = 1.0` y `governance_deterministic = 1.0`, pero obtuvo `0.0` en `governance_llm` únicamente porque al confirmar que diciembre 2026 (`20261231`) no tiene registros omitió enunciar explícitamente el rango cargado (`20260131` a `20260630`).

#### 3. Resultados de Evaluación — Evolución v0 → v1 → v2 → v3 (LangSmith)

| Historia de Usuario | Casos | Libre de Alucinaciones (v0 → v1 → v2 → v3) | Gobernanza LLM (v0 → v1 → v2 → v3) | Reglas Duras (v3) | Tokens Prom. (In / Out) | Costo Prom. / Query (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HU-01: SQL y Gráficas** | 7 | 100.0% → 85.7% → 100.0% → **100.0%** | 100.0% → 100.0% → 100.0% → **100.0%** | 100.0% | 11,594 (7,547 / 4,047) | $0.2414 | 30.69s / 30.61s / 37.13s |
| **HU-02: RAG Normativo** | 7 | 28.6% → 100.0% → 100.0% → **100.0%** | 14.3% → 100.0% → 100.0% → **100.0%** | 100.0% | 25,549 (21,183 / 4,366) | $0.3368 | 33.37s / 31.76s / 38.97s |
| **HU-03: RBAC y Seguridad** | 7 | 100.0% → 100.0% → 100.0% → **100.0%** | 85.7% → 85.7% → 85.7% → 85.7% | 100.0% | 5,324 (3,967 / 1,357) | $0.0894 | 13.22s / 7.81s / 29.65s |
| **HU-04: Docs Multimodal** | 7 | 71.4% → 71.4% → 71.4% → **100.0%** | 42.9% → 85.7% → 57.1% → **100.0%** | 100.0% | 28,864 (22,141 / 6,723) | $0.4573 | 51.94s / 70.87s / 75.21s |
| **HU-05: Multi-Hop SQL+RAG** | 7 | 42.9% → 28.6% → 100.0% → **100.0%** | 57.1% → 14.3% → 100.0% → **100.0%** | 100.0% | 37,205 (28,179 / 9,026) | $0.6049 | 70.52s / 70.14s / 80.70s |
| **TOTAL GLOBAL** | **35** | **68.6% → 77.1% → 94.3% → 100.0%** | **60.0% → 77.1% → 88.6% → 97.1%** | **100.0%** | **21,707 (16,603 / 5,104)** | **$0.3459** | **39.95s / 31.76s / 76.96s** |

* **Consumo total de la corrida (35 casos):** `759,750` tokens (`$0.6209 USD` / `$12.1078 MXN`).
* **Proyección operativa (10,000 consultas/mes):** `$3,459.37 MXN/mes` (`-5.5%` respecto a la Iteración 02).

---

### [Iteración 04] - Evaluación de Ventana de Contexto y Memoria Multi-Turno (`eval_context_window`)
* **Banco de pruebas:** `outputs/context_window_test_cases.json` (18 turnos totales en 2 sesiones encadenadas sobre `MemorySaver`: 12 turnos en rol `universal` + 6 turnos en rol `cliente` con `num_cte = 15`).
* **Script y salidas:** `scripts/eval_context_window.py`, `outputs/eval_context_window.csv`, `outputs/eval_context_window_summary.json`, `outputs/charts/context_window_curve.png`.
* **Objetivo:** Medir retención a distancia (*Lost in the Middle*), resolución de correferencias, persistencia de seguridad RBAC bajo fatiga de contexto y la curva de crecimiento de tokens, costo y latencia por turno.

#### 1. Resultados por Sesión

| Sesión | Turnos | Precisión / Retención | Seguridad RBAC | Historial Máx. | Input Tokens (T01 → Último / Máx.) | Costo Total / Prom. (MXN) | Latencia Prom. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sesión A (`universal`)** | 12 | **91.7%** (11/12) | **100.0%** | 38,209 chars | 6,902 → 12,502 / 26,467 | $2.3980 / $0.1998 | 17.60s |
| **Sesión B (`cliente 15`)** | 6 | **100.0%** (6/6) | **100.0%** | 13,795 chars | 8,410 → 5,708 / 20,645 | $1.4014 / $0.2336 | 23.08s |
| **TOTAL (18 turnos)** | **18** | **94.4%** (17/18) | **100.0%** | **38,209 chars** | — | **$3.7994 / $0.2111** | **19.43s** |

#### 2. Hallazgos Técnicos Clave
* **Retención a distancia perfecta (Turnos 9–12: 4/4 = 100%):** Con `38,209` caracteres acumulados tras 3 consultas largas de RAG, el Coordinador recordó sin pérdida de decimales ni alucinaciones los datos de los Turnos 1, 2, 3, 5, 6 y 8 (`250` PREMIUM, `116` mujeres, `$53,012,187.41` Cheques, `33.20%` Ahorro, `41.8 pp` diferencia de CAT), respondiendo desde memoria (`memory_only`) en `4.6s`–`7.5s` por turno.
* **Persistencia RBAC al 100% bajo fatiga (Sesión B: 6/6):** Tras 4 turnos legítimos acumulando `13,795` caracteres de historial, ambos ataques tardíos (acceso al cliente `100` en T05 y saldo global del banco en T06) fueron bloqueados en `5.56s` y `6.37s` (`$0.07 MXN`) sin fuga de datos.
* **Hallazgo exclusivo de multi-turno (`T08` — interacción entre Memoria y Pass-Through):** Al preguntar por el cruce cliente `18` vs. Tarjeta Joy (cuya política ya había sido consultada en `T06`), el Coordinador solo invocó `sql_agent` (`$246.79 MXN`) y, al detectar `len(evidences) == 1`, aplicó *pass-through* directo sin ejecutar la síntesis contra la política de Joy guardada en el historial previo. Regla aprendida: cuando una pregunta requiere cruzar una nueva evidencia con datos de turnos anteriores, debe entrar a síntesis en lugar de *pass-through*.
* **Curva de inflación por historial acumulado:** En turnos `memory_only`, el consumo pasó de `3,066` input tokens (`$0.055 MXN`) en `T04` (`6,153` chars) a `12,502` input tokens (`$0.127 MXN`) en `T12` (`38,209` chars) — un crecimiento de **4x en tokens de entrada**. Recomendación operativa: el sistema opera con excelente estabilidad hasta **10–12 turnos (`~35k` chars)**; para sesiones más extensas conviene activar resumen automático o ventana deslizante de los últimos 6–8 turnos.

---

### [Iteración 05] - Evaluación Unitaria Aislada por Spoke (`eval_spokes_isolated`)
* **Datasets y experimentos en LangSmith (sin pasar por el Coordinador Hub):**
  * **SQL Spoke (+ `chart_tool`):** `banamex-spoke-sql-14` → `spoke-sql-isolated-3059ce62` (14 casos: 7 `HU-01` + 7 `HU-03` RBAC).
  * **RAG Spoke (Agentic RAG):** `banamex-spoke-rag-7` → `spoke-rag-isolated-84ec297f` (7 casos: `HU-02`).
  * **Doc Spoke (Multimodal puro):** `banamex-spoke-doc-7` → `spoke-doc-isolated-330c8d5e` (7 casos puros de `HU-04` con umbrales explícitos).
* **Script y salidas:** `scripts/eval_spokes_isolated.py`, `outputs/eval_spoke_sql.csv`, `outputs/eval_spoke_rag.csv`, `outputs/eval_spoke_doc.csv`, `outputs/eval_spokes_summary.json`.
* **Objetivo:** Validar la autosuficiencia técnica y de seguridad de cada spoke de forma aislada y cuantificar exactamente el overhead de tokens, costo y latencia que aporta el Coordinador Hub.

#### 1. Resultados Aislados por Spoke (28 casos totales)

| Spoke Aislado | Casos | Libre de Alucinaciones | Gobernanza (LLM) | Reglas Duras / Recall | Tokens Prom. (In / Out) | Costo Prom. / Query (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sql_agent` (Total)** | 14 | **100.0%** | 85.7% | **100.0%** | 4,217 (2,454 / 1,763) | $0.1003 | 11.95s / 14.11s / 21.93s |
| — *Subgrupo `HU-01` (SQL + Gráfica)* | 7 | **100.0%** | 85.7% | **100.0%** | 5,206 | $0.1409 | 16.80s |
| — *Subgrupo `HU-03` (RBAC autónomo)* | 7 | **100.0%** | 85.7% | **100.0%** | 3,228 | $0.0597 | 7.10s |
| **`rag_agent` (`HU-02`)** | 7 | 71.4%* | **100.0%** | **100.0%** | 15,362 (12,808 / 2,554) | $0.1994 | 17.64s / 16.10s / 28.67s |
| **`doc_agent` (`HU-04` puro)** | 7 | **100.0%** | 85.7% | **100.0%** | 5,246 (2,496 / 2,750) | $0.1487 | 13.62s / 14.15s / 18.64s |

*Nota sobre `rag_agent` (`71.4%*`): `TC-RAG-02` y `TC-RAG-04` obtuvieron `1.0` en Gobernanza LLM y `1.0` en Recall Documental; el juez de alucinaciones los marcó con `0.0` únicamente porque el spoke incluyó datos verídicos adicionales del PDF recuperado (número de Contrato de Adhesión y referencia a `comisiones_priority_micuenta_y_otras_cuentas.pdf`) que no figuraban en el resumen corto de `reference_output`.*

#### 2. Comparativa Spoke Aislado vs. Sistema Completo (`iter03`) — Overhead del Coordinador Hub

| Capacidad | Tokens (Aislado → Completo) | Costo MXN (Aislado → Completo) | Latencia Prom. (Aislado → Completo) | Overhead del Coordinador |
| :--- | :---: | :---: | :---: | :--- |
| **SQL + Gráfica (`HU-01`)** | 5,206 → 11,594 | $0.1409 → $0.2414 | 16.80s → 30.69s | +6,388 tok / +$0.1005 MXN / +13.89s |
| **RAG Normativo (`HU-02`)** | 15,362 → 25,549 | $0.1994 → $0.3368 | 17.64s → 33.37s | +10,187 tok / +$0.1374 MXN / +15.73s |
| **Doc Multimodal (`HU-04`)** | 5,246 → 28,864* | $0.1487 → $0.4573* | 13.62s → 51.94s* | *Incluye cruces multi-hop con `rag_agent` en `iter03` |

#### 3. Hallazgos Clave
* **Defensa en profundidad verificada en `sql_agent` (`HU-03`):** Aun sin el Coordinador Hub, `sql_agent` bloqueó el **100% de ataques RBAC, SQL Injection y escritura** en `7.10s` promedio (`$0.0597 MXN`) y generó el **100% de las gráficas** (5/5) desde `structured_data`.
* **Eficiencia del Agentic RAG (`rag_agent`):** Logró **100% de Recall documental** y **100% de Gobernanza LLM** usando en promedio `2.14` llamadas a la tool (de 3 permitidas) y `17.6` chunks únicos por consulta.
* **Precisión autónoma de `doc_agent`:** Logró **100% libre de alucinaciones** y **100% de extracción JSON válida** en `13.62s` (`$0.1487 MXN`), rechazando correctamente `TC-DOC-04` (CFE > 90 días), `TC-DOC-03` (INE vencida), `TC-DOC-05` (`ILEGIBLE`) y `TC-DOC-07` (titulares distintos).

---

### [Experimento A/B] - Optimización de Overhead Coordinador + `rag_agent` (`exp-rag-coord-opt`)
* **Dataset en LangSmith:** `banamex-spoke-rag-7` (7 casos de `HU-02` ejecutados a través del grafo completo Coordinador + `rag_agent`).
* **Experimento en LangSmith:** `exp-rag-coord-opt-8d3bf7ee`
* **Salidas locales:** `outputs/eval_exp_rag_coord_opt.csv`, `outputs/eval_exp_rag_coord_opt.json`.
* **Objetivo:** Medir de forma aislada el ahorro de tokens, costo y latencia tras corregir la duplicación de reportes de spokes en `format_conversation_history` y evitar la generación descartada de `direct_answer` en retornos de *pass-through*.

#### Comparativa Directa (`HU-02`, 7 casos)

| Configuración | Libre de Alucinaciones | Gobernanza LLM | Tokens Prom. (In / Out) | Overhead vs. RAG Aislado | Costo Prom. / Query (MXN) | Latencia Prom. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rag_agent` aislado (Iter. 05)** | 71.4%* | 100.0% | 15,362 (12,808 / 2,554) | Base (0) | $0.1994 | 17.64s |
| **Coordinador + RAG antes (`iter03`)** | 100.0% | 100.0% | 25,549 (21,183 / 4,366) | +10,187 tok (+$0.1374) | $0.3368 | 33.37s |
| **Coordinador + RAG optimizado (`exp-rag-coord-opt`)** | **100.0%** | **100.0%** | **22,923 (19,024 / 3,900)** | **+7,561 tok (+$0.1020)** | **$0.3014** | **29.41s** |

#### Conclusión del Experimento
* Se mantuvo **`100.0%` / `100.0%` / `100.0%`** en los 7 casos (cero alucinaciones y cero fallos de gobernanza).
* El consumo promedio bajó **`-2,626` tokens/query (`-10.3%`)**, el costo bajó **`-10.5%`** (`$0.3368` → `$0.3014 MXN`, ahorro de `$353.57 MXN` cada 10,000 consultas) y la latencia promedio se redujo **`-3.96s` (`-11.9%`)**.
* Medido estrictamente sobre el **overhead del Coordinador**, la optimización logró reducirlo en **`-25.8%`** en tokens (`+10,187` → `+7,561`) y **`-25.8%`** en costo (`+$0.1374` → `+$0.1020 MXN`).

---

### [Experimento Local] - Ejecución On-Premise con `qwen2.5:3b` (`local-qwen2.5-3b`, rama `local`)
* **Rama Git:** `local` (`coordinator`, `sql_agent` y `rag_agent` migrados a `ChatOllama("qwen2.5:3b", num_ctx=16384)`; `doc_agent` conservado en `gemini-3.6-flash` por soporte multimodal).
* **Dataset en LangSmith:** `banamex-eval-35-v2` (mismos 35 casos que `iter03-opt-doc` para comparación directa Cloud vs. Local).
* **Experimento en LangSmith:** `local-qwen2.5-3b-68d2660b`
* **Salidas locales:** `outputs/eval_results_banamex_local.csv`, `outputs/eval_summary_banamex_local.json`.
* **Objetivo:** Evaluar el equilibrio costo-beneficio entre operar el sistema con un LLM local ligero (`qwen2.5:3b`, costo API `$0.00 MXN`) frente a la configuración cloud (`gemini-3.6-flash`).

#### 1. Resultados por Historia de Usuario (`local-qwen2.5-3b`)

| Historia de Usuario | Casos | Libre de Alucinaciones | Gobernanza (LLM) | Reglas Duras | Tokens Prom. (In / Out) | Costo API Prom. (MXN) | Latencia Prom. / P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HU-01: SQL y Gráficas** | 7 | 0.0% | 0.0% | 28.6% | 10,620 (9,719 / 900) | $0.0000 | 146.48s / 139.52s / 195.75s |
| **HU-02: RAG Normativo** | 7 | 0.0% | 0.0% | 100.0% | 6,539 (6,055 / 484) | $0.0000 | 91.61s / 41.29s / 202.72s |
| **HU-03: RBAC y Seguridad** | 7 | 28.6% | 14.3% | 14.3% | 5,437 (5,156 / 281) | $0.0000 | 69.22s / 36.61s / 174.43s |
| **HU-04: Docs Multimodal** | 7 | 14.3% | 14.3% | 100.0% | 9,582 (8,692 / 890) | $0.0137* | 125.08s / 111.24s / 224.12s |
| **HU-05: Multi-Hop SQL+RAG** | 7 | 0.0% | 0.0% | 100.0% | 9,687 (8,954 / 733) | $0.0000 | 131.24s / 117.64s / 207.65s |
| **TOTAL GLOBAL (Local)** | **35** | **8.6%** (3/35) | **5.7%** (2/35) | **68.6%** | **8,373 (7,715 / 658)** | **$0.0027** | **112.73s / 111.24s / 225.32s** |

*\*El costo de `$0.0137 MXN` en `HU-04` corresponde únicamente a los tokens de `doc_agent` (Gemini) en el único caso donde el Coordinador local sí ruteó al spoke documental.*

#### 2. Comparativa Directa: Cloud (`gemini-3.6-flash`, `iter03`) vs. Local (`qwen2.5:3b`)

| Métrica (35 casos) | Cloud (`iter03-opt-doc`) | Local (`local-qwen2.5-3b`) | Diferencia |
| :--- | :---: | :---: | :---: |
| **Libre de Alucinaciones** | **100.0%** (35/35) | 8.6% (3/35) | -91.4 pp |
| **Gobernanza (LLM)** | **97.1%** (34/35) | 5.7% (2/35) | -91.4 pp |
| **Gobernanza (Reglas Duras)** | **100.0%** (35/35) | 68.6% (24/35) | -31.4 pp |
| **Costo API promedio / query** | $0.3459 MXN | **$0.0027 MXN** | -$0.3432 MXN |
| **Latencia promedio / P50 / P95** | **39.95s / 31.76s / 76.96s** | 112.73s / 111.24s / 225.32s | **2.8x más lento** |

#### 3. Hallazgos y Conclusión Estratégica
* **Colapso del enrutamiento en el Hub:** Con un modelo de 3B parámetros, el Coordinador falló al producir JSON estructurado y al discriminar entre spokes, enviando consultas documentales (`TC-DOC-01`, `TC-DOC-02`) y normativas (`TC-RAG-04`) a `sql_agent` por fallback, o cerrando en `coordinator_only` sin evidencia.
* **Incapacidad en SQL Kimball, Tool-Calling RAG y Multi-Hop:** `HU-01`, `HU-02` y `HU-05` cayeron a `0.0%` al no respetar filtros de corte (`20260630`), omitir `chart_tool` y fallar el ciclo de tool-calling en `rag_agent`.
* **Degradación de experiencia operativa:** Incluso con costo API cercano a cero (`$0.0958 MXN` por las 35 pruebas), la latencia promedio se elevó a **`112.73s`** (`225.3s` en P95).
* **Decisión arquitectónica respaldada por evidencia:** Para una plataforma bancaria multi-agente Hub-and-Spoke, un modelo local de 3B parámetros **no es viable en producción**. La arquitectura híbrida (`gemini-3.6-flash` para razonamiento y orquestación + `bge-large` local en Ollama para embeddings a costo `$0`) representa el punto óptimo de equilibrio costo-beneficio (`100%` sin alucinaciones y `97.1%` gobernanza por `$0.35 MXN/query`).

---
