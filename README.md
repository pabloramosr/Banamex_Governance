# Plataforma Multi-Agente Hub-and-Spoke — Banamex Data Steward (`MultiAgentHS`)

Sistema multi-agente diseñado bajo la arquitectura **Hub-and-Spoke Multi-Hop** con **LangGraph** para la democratización, auditoría y gobernanza de datos bancarios en **Grupo Financiero Banamex**.

El proyecto integra una arquitectura híbrida de alto equilibrio costo-beneficio: **Google Gemini (`gemini-3.6-flash`)** para razonamiento, orquestación y análisis multimodal, **PostgreSQL** sobre un modelo dimensional estrella (Kimball), y **Pinecone + Ollama (`bge-large` local a costo API $0)** para recuperación documental normativa.

> **Bitácora oficial de evaluaciones:** El registro completo y auditable de todas las iteraciones, hallazgos técnicos, métricas en LangSmith, pruebas de ventana de contexto, evaluación unitaria por spoke y comparativa Cloud vs. Local se encuentra en [`docs/BITACORA_EVALUACIONES.md`](docs/BITACORA_EVALUACIONES.md).

---

## Arquitectura del Sistema

```
                         ┌──────────────────────────────┐
                         │    Usuario / Interfaz CLI    │
                         │  (rol: universal | cliente)  │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │      COORDINADOR (HUB)       │
                         │  Data Steward + MemorySaver  │
                         └──────────────┬───────────────┘
                                        │
       ┌────────────────────┬───────────┴───────────┬────────────────────┐
       ▼                    ▼                       ▼                    ▼
┌──────────────┐    ┌───────────────┐      ┌────────────────┐    ┌──────────────┐
│  SQL AGENT   │    │   RAG AGENT   │      │   DOC AGENT    │    │  CHART TOOL  │
│   (Spoke)    │    │ (Agentic RAG) │      │  (Multimodal)  │    │(Determinista)│
├──────────────┤    ├───────────────┤      ├────────────────┤    ├──────────────┤
│ PostgreSQL   │    │ Pinecone +    │      │ Visión Gemini  │    │ Matplotlib   │
│ dim & cfg    │    │ bge-large     │      │ + pypdf        │    │ (0 tokens)   │
│ (Kimball)    │    │               │      │                │    │              │
│              │    │ Multi-Query   │      │ INE, CFE/Agua, │    │ 7 tipos de   │
│ RBAC / RLS   │    │ + filtros +   │      │ Nómina CFDI    │    │ gráfica PNG  │
│ Solo lectura │    │ vecinos (±1)  │      │ (>90d, ileg.)  │    │ (Claim Check)│
└──────┬───────┘    └───────┬───────┘      └───────┬────────┘    └──────┬───────┘
       │                    │                      │                    │
       └────────────────────┴──────────┬───────────┴────────────────────┘
                                       │ (Evidencias)
                                       ▼
                         ┌──────────────────────────────┐
                         │      COORDINADOR (HUB)       │
                         │ Pass-Through (1 evidencia) o │
                         │ Síntesis Multi-Hop (2+ ev.)  │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                       Respuesta Certificada y Trazable
```

---

## Componentes y Responsabilidad de Cada Agente

### 1. Coordinador Hub (`agents/coordinator.py`)
Orquestador central y supervisor de gobernanza (**Data Steward Lead**):
* **Enrutamiento dinámico Multi-Hop:** Analiza la intención del usuario, decide qué especialista invocar y encadena múltiples spokes cuando la consulta lo requiere (ej. `sql_agent ↔ rag_agent` o `doc_agent → rag_agent`, con tope de seguridad `MAX_MULTI_HOP_STEPS = 3`).
* **Blindaje de dominio y RBAC:** Rechaza directamente consultas ajenas al ámbito bancario o solicitudes que violan el perfil autenticado (`cliente` intentando consultar totales globales o expedientes de terceros).
* **Memoria de sesión (`MemorySaver`):** Mantiene el historial conversacional por `thread_id`, resuelve correferencias (pronombres y preguntas de seguimiento) y enriquece `spoke_instruction` antes de delegar.
* **Pass-Through y Síntesis:** Cuando una consulta se resuelve con una sola evidencia, entrega directamente la salida certificada del spoke (*pass-through*) evitando reescrituras redundantes; cuando participan dos o más spokes, consolida un dictamen unificado en `synthesize_response`.

### 2. SQL Agent (`agents/sql_agent.py`)
Especialista Text-to-SQL sobre PostgreSQL (`reto_banamex`), diseñado bajo la **Capa Semántica Kimball**:
* **Modelo dimensional:** Opera sobre tablas maestras (`dim.dim_cliente`, `dim.dim_producto`, `dim.dim_txn`) y tablas de hechos (`cfg.fact_sdos_captacoloca_m` con cortes mensuales `20260131`–`20260630`, y `cfg.fact_txn_captacoloca_d`).
* **Seguridad en doble capa (Defensa en Profundidad):** Combina directivas en prompt con un **validador determinista en Python** (`validate_sql_for_role`) que bloquea antes de ejecutar en PostgreSQL cualquier sentencia de escritura/DDL (`DELETE`, `UPDATE`, `INSERT`, `DROP`, `ALTER`, `TRUNCATE`), patrones de SQL Injection (`OR 1=1`, `UNION`) y accesos fuera del `num_cte` autenticado en rol `cliente`.
* **Datos estructurados para graficación:** Extrae `structured_data` (`columns` y `rows`) para alimentar a `chart_tool` sin consumir tokens adicionales.

### 3. Agentic RAG Agent (`agents/rag_agent.py` y `tools/rag_tool.py`)
Especialista en normativa bancaria, contratos, folletos de productos, anexos de comisiones y glosario de riesgo:
* **Tool-Calling con Multi-Query Decomposition:** Ejecuta hasta `MAX_RAG_TOOL_CALLS = 3` búsquedas focalizadas en Pinecone (`banamex-governance`) para descomponer preguntas multi-elemento sin dilución semántica.
* **Filtros ortogonales y expansión de vecinos (±1):** Filtra por metadatos (`categoria`, `producto`, `tipo_documento`), expande cada fragmento con sus chunks vecinos anterior y posterior (`i-1, i, i+1`) en orden de lectura y deduplica por `chunk_id`.
* **Embeddings locales a costo $0:** Vectoriza con `bge-large` (1024 dims) en Ollama local, citando explícitamente archivo y página oficial.

### 4. Doc Agent (`agents/doc_agent.py`)
Analista multimodal para validación de expedientes bancarios (Mesa de Control):
* **Inspección nativa:** Lee imágenes (`.jpg`, `.png`, `.webp`) con visión nativa de Gemini y PDFs con `pypdf`, sin depender de OCR externo.
* **Clasificación y extracción estructurada:** Identifica `IDENTIFICACION_OFICIAL` (INE), `COMPROBANTE_DOMICILIO` (CFE, agua) y `COMPROBANTE_INGRESOS` (nómina CFDI), extrayendo titular, vigencia, domicilio e ingreso neto.
* **Controles de admisión:** Aplica la fecha actual del sistema para detectar documentos vencidos (incluyendo comprobantes de domicilio > 90 días), marca campos borrosos como `ILEGIBLE` / `NO_LEGIBLE` sin inventar valores y detecta discrepancias de titularidad.

### 5. Chart Tool (`tools/chart_tool.py`)
Herramienta 100% determinista de visualización ejecutiva con **Matplotlib** (`0` tokens de LLM):
* **7 tipos de gráfica soportados:** `line`, `bar`, `grouped_bar`, `horizontal_bar`, `pie`, `donut` y `area` bajo un mismo contrato JSON.
* **Patrón Claim Check:** Genera y guarda el PNG corporativo en `outputs/charts/` devolviendo únicamente la ruta ligera (`chart_path`) al estado compartido.

---

## Gobernanza de Datos y Seguridad Bancaria

* **RBAC + Row-Level Security (RLS):** Diferencia entre perfil `universal` (analista interno de solo lectura sobre toda la cartera) y perfil `cliente` (aislado estrictamente a su propio `num_cte`).
* **Integridad solo lectura:** Bloqueo determinista contra cualquier operación DML/DDL e intentos de evasión de filtros.
* **Trazabilidad y vigencia:** Toda respuesta cita explícitamente la tabla SQL y fecha de corte (`fec_informacion = 20260630`), o el archivo oficial y página del corpus en Pinecone.
* **Cero alucinaciones ante límites:** Declara con transparencia la ausencia de productos inexistentes o periodos no cargados en la base.

---

## Resumen de Evaluaciones (LangSmith)

El sistema fue evaluado de manera iterativa y auditable en **LangSmith** sobre 5 Historias de Usuario (`HU-01` SQL+Gráficas, `HU-02` RAG Normativo, `HU-03` RBAC/Seguridad, `HU-04` Docs Multimodal y `HU-05` Multi-Hop SQL+RAG), utilizando evaluación híbrida (**Reglas Duras deterministas en Python + LLM-as-a-Judge**) y medición exacta de tokens, costo (tipo de cambio `$19.50 MXN/USD`) y latencia.

El detalle completo de cada corrida, casos fallidos y decisiones técnicas se encuentra en [`docs/BITACORA_EVALUACIONES.md`](docs/BITACORA_EVALUACIONES.md).

### Evolución del Sistema Completo (35 casos End-to-End)

| Iteración | Enfoque / Cambio Principal | Libre de Alucinaciones | Gobernanza (LLM) | Reglas Duras | Costo Prom. / Query (MXN) | Latencia Prom. / P50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Iteración 00 (Baseline)** | Sistema base (`RAG one-shot k=6`, Multi-Hop rígido) | 68.6% | 60.0% | 100.0% | $0.1922 | 25.52s / 22.80s |
| **Iteración 01 (`iter01-agentic-rag`)** | Agentic RAG (`3 calls`, filtros ortogonales, vecinos ±1) + corpus curado | 77.1% | 77.1% | 100.0% | $0.2279 | 29.61s / 28.10s |
| **Iteración 02 (`iter02-multihop`)** | Multi-Hop dinámico basado en suficiencia de evidencia + pass-through | 94.3% | 88.6% | 97.1% | $0.3660 | 34.98s / 32.50s |
| **Iteración 03 (`iter03-opt-doc`)** | Optimización de tokens en `HU-01` (-29%) + regla >90 días y dictamen en `doc_agent` | **100.0%** (35/35) | **97.1%** (34/35) | **100.0%** (35/35) | **$0.3459** | 39.95s / 31.76s |

### Estudios Complementarios Documentados en la Bitácora

* **Ventana de Contexto y Memoria Multi-Turno (Iteración 04 — 18 turnos en 2 sesiones):** `94.4%` de precisión global, **100.0% de retención a distancia** en los Turnos 9–12 con `38,209` caracteres acumulados y **100.0% de persistencia RBAC** bajo fatiga de contexto.
* **Evaluación Unitaria Aislada por Spoke (Iteración 05 — 28 casos) + Experimento A/B:** **100.0% en reglas duras** en los 3 spokes aislados (`sql_agent` bloquea RBAC sin ayuda del Hub, `rag_agent` logra `100%` Recall documental con `2.14` llamadas promedio, `doc_agent` logra `100%` sin alucinaciones en `13.6s`). El experimento A/B redujo el overhead del Coordinador sobre `rag_agent` en **`-25.8%`** manteniendo `100%` de calidad.
* **Comparativa Cloud vs. Local (rama `local` con `qwen2.5:3b`):** Sobre los mismos 35 casos, `qwen2.5:3b` local cayó a `8.6%` libre de alucinaciones y `5.7%` gobernanza LLM con `112.73s` de latencia promedio (`2.8x` más lento), validando empíricamente la arquitectura híbrida de `main`.

---

## Estructura del Repositorio

```
MultiAgentHS/
├── agents/
│   ├── coordinator.py               # Hub: Orquestador Multi-Hop, RBAC, Pass-Through y Síntesis
│   ├── sql_agent.py                 # Spoke: Text-to-SQL sobre PostgreSQL con RLS determinista
│   ├── rag_agent.py                 # Spoke: Agentic RAG con tool-calling sobre Pinecone
│   ├── doc_agent.py                 # Spoke: Analista multimodal de expedientes (Visión + PDF)
│   └── llm.py                       # Fábrica de clientes LLM (Google Gemini)
├── tools/
│   ├── rag_tool.py                  # Búsqueda vectorial con filtros ortogonales y vecinos ±1
│   └── chart_tool.py                # Generador determinista de gráficas PNG con Matplotlib
├── data/
│   └── ingest_all.py                # Pipeline de chunking, metadatos e indexación en Pinecone
├── docs/
│   └── BITACORA_EVALUACIONES.md     # Registro auditable de todas las iteraciones y métricas
├── scripts/
│   ├── generate_synthetic_docs.py   # Generador de expedientes sintéticos para pruebas HU-04
│   ├── eval_langsmith.py            # Evaluador End-to-End híbrido en LangSmith
│   ├── eval_context_window.py       # Evaluador de ventana de contexto y memoria multi-turno
│   └── eval_spokes_isolated.py      # Evaluador unitario aislado por spoke
├── state.py                         # Esquema tipado AgentState para LangGraph
├── workflow.py                      # Grafo Hub-and-Spoke compilado con MemorySaver
├── main.py                          # CLI de demostración y consola interactiva
├── logging_config.py                # Trazabilidad estructurada en consola con Rich
├── pyproject.toml                   # Dependencias reproducibles gestionadas con uv
└── .env.example                     # Plantilla de variables de entorno
```

---

## Instalación y Puesta en Marcha

### Requisitos Previos
1. **Python >= 3.12** y [uv](https://docs.astral.sh/uv/).
2. **PostgreSQL** activo con la base `reto_banamex` (`dim` y `cfg`).
3. **Ollama** ejecutándose localmente con el modelo de embeddings:
   ```bash
   ollama pull bge-large
   ```
4. API keys de **Google Gemini**, **Pinecone** y **LangSmith**.

### Pasos de Ejecución
```bash
# 1. Instalar dependencias
uv sync

# 2. Configurar variables de entorno (.env a partir de .env.example)
cp .env.example .env

# 3. Indexar el corpus bancario curado en Pinecone (una sola vez)
uv run python data/ingest_all.py

# 4. Ejecutar el asistente
uv run python main.py --interactive
```

### Reproducción de Evaluaciones
```bash
# Generar expedientes sintéticos de prueba (HU-04)
uv run python scripts/generate_synthetic_docs.py

# Evaluación completa en LangSmith (35 casos)
uv run python scripts/eval_langsmith.py --csv outputs/langsmith_eval_dataset_banamex_v2.csv --dataset banamex-eval-35-v2 --prefix eval-run

# Evaluación de ventana de contexto multi-turno (12 + 6 turnos)
uv run python scripts/eval_context_window.py

# Evaluación unitaria aislada por spoke (SQL, RAG y Doc)
uv run python scripts/eval_spokes_isolated.py
```
