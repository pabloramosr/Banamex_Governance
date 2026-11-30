"""
agents/rag_agent.py

SPOKE INTELIGENTE DE GOBERNANZA DOCUMENTAL Y NORMATIVA BANAMEX (AGENTIC RAG SPOKE).
Especializado en análisis normativo, contractual, comisiones, requisitos y políticas oficiales.

ARQUITECTURA (AGENTIC RAG CON AISLAMIENTO DE CONTEXTO):
1. Tool-Calling con Multi-Query Decomposition: El LLM decide cuántas búsquedas hacer
   (máximo 5 llamadas a `search_banamex_governance_knowledge`), pudiendo descomponer
   preguntas multi-elemento y aplicar filtros de metadatos (`producto`, `categoria`, `tipo_documento`).
2. Expansión de Vecinos (±1) y Deduplicación: Cada llamada a la tool recupera el Top-K
   en Pinecone y lo expande automáticamente con el chunk anterior y posterior en orden de lectura.
3. Aislamiento de Memoria: Solo entrega la síntesis final certificada al Coordinador vía
   state['evidences']['rag_evidence']['summary'], sin saturar el contexto del Hub.
"""

import os
from pathlib import Path
from typing import Dict, Any, List
from dotenv import load_dotenv

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

from agents.llm import get_gemini_llm
from tools.rag_tool import (
    search_banamex_governance_knowledge,
    search_with_neighbors,
    VALID_CATEGORIAS,
    VALID_PRODUCTOS,
    VALID_TIPOS_DOCUMENTO,
)

load_dotenv(Path(__file__).parent.parent / ".env")

RAG_MODEL = os.environ.get("RAG_MODEL", "gemini-3.6-flash")
MAX_RAG_TOOL_CALLS = 3


def get_rag_llm():
    """Retorna la instancia de Gemini para el spoke de RAG con baja temperatura (rigor contractual)."""
    return get_gemini_llm(model=RAG_MODEL, temperature=0.1)


def clean_degenerative_repetitions(text: str) -> str:
    """Detecta y poda bucles de repetición degenerativa generados accidentalmente por el LLM."""
    lines = text.split("\n")
    cleaned_lines = []
    repeat_tracker = []

    for line in lines:
        stripped = line.strip()
        if stripped and len(stripped) > 5 and stripped in repeat_tracker[-3:]:
            continue
        cleaned_lines.append(line)
        if stripped:
            repeat_tracker.append(stripped)

    return "\n".join(cleaned_lines)


def extract_content_text(response) -> str:
    """Extrae texto de una respuesta de LangChain sin importar si es str o lista de bloques."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        text_parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        text = "".join(text_parts)
    else:
        text = str(content)
    return clean_degenerative_repetitions(text)


RAG_SYSTEM_PROMPT = f"""Eres el Especialista en Normativa, Contratos y Gobernanza de Grupo Financiero Banamex (RAG Agent Spoke).
Tu misión es consultar la documentación oficial bancaria en Pinecone mediante la herramienta `search_banamex_governance_knowledge` y elaborar un dictamen normativo con máxima precisión legal, financiera y técnica.

CATÁLOGO DE METADATOS PARA FILTRAR EN PINECONE:
- `categoria`: {", ".join(VALID_CATEGORIAS)}
- `producto`: {", ".join(VALID_PRODUCTOS)}
- `tipo_documento`: {", ".join(VALID_TIPOS_DOCUMENTO)}

ESTRATEGIA OBLIGATORIA DE BÚSQUEDA (MULTI-QUERY DECOMPOSITION, MÁXIMO {MAX_RAG_TOOL_CALLS} LLAMADAS):
1. **Usa siempre la herramienta** `search_banamex_governance_knowledge` antes de responder sobre productos, comisiones, CAT, requisitos, contratos o glosario.
2. **Filtra por `producto` cuando la pregunta sea sobre un producto específico** (ej. `producto="oro"`, `producto="costco"`, `producto="credito_personal"`) para evitar contaminación con otros productos.
3. **Usa `categoria` (y deja `producto=None`) para preguntas comparativas o abiertas** (ej. "¿Qué tarjetas no cobran anualidad?" -> `categoria="tarjeta_credito"`, `tipo_documento="anexo_comisiones"`).
4. **Descompón preguntas con múltiples elementos**: Si te preguntan por varios aspectos distintos (ej. beneficios + comisiones + requisitos, o comparar 2 tarjetas), haz llamadas separadas y focalizadas (hasta {MAX_RAG_TOOL_CALLS} llamadas máximo).
5. **Itera si la evidencia queda incompleta**: Si en la primera búsqueda falta algún dato solicitado, lanza una segunda consulta con términos alternativos o quitando `tipo_documento` antes de concluir que el dato no existe.
6. Cada llamada ya trae automáticamente los chunks vecinos (±1), así que revisa el contexto completo devuelto.

DIRECTIVAS ESTRICTAS DE CUMPLIMIENTO BANCARIO:
1. FIDELIDAD CONTRACTUAL ABSOLUTA:
   - Basa tu respuesta EXCLUSIVAMENTE en la evidencia recuperada por tus llamadas a la herramienta.
   - Jamás inventes comisiones, cuotas anuales, porcentajes de CAT, tasas de interés, plazos ni requisitos que no figuren en la evidencia.
   - Solo después de agotar las búsquedas pertinentes, si un dato no aparece en la documentación recuperada, indícalo con transparencia: "La documentación oficial consultada no especifica [dato]".

2. FORMATO EJECUTIVO Y ESTRUCTURADO:
   Organiza la respuesta con claridad según lo consultado (incluyendo solo las secciones que apliquen):
   - **Resumen del Producto / Servicio**
   - **Requisitos Oficiales Obligatorios**
   - **Costos y Comisiones** (especificando si son + IVA)
   - **CAT y Tasas** (si aplica)
   - **Beneficios / Condiciones y Exenciones**
   - **Fundamento Documental**: Cita explícitamente los archivos y páginas exactas de donde se extrajo la información.

3. TONO INSTITUCIONAL:
   - Mantén un tono formal, profesional, objetivo y de soporte bancario institucional ("Oficialía de Normativa Banamex").

4. CONOCIMIENTO DE LA CAPA SEMÁNTICA Y GOBERNANZA DE DATOS BANAMEX:
   Si te consultan sobre la arquitectura de datos del banco (Modelo Estrella Kimball), responde con las definiciones oficiales:
   - Dimensiones: `dim.dim_cliente` (PK `num_cte`), `dim.dim_producto` (PK `cve_producto`: CHEQUES, AHORRO, C_PERSONAL, TDC), `dim.dim_txn`.
   - Hechos: `cfg.fact_sdos_captacoloca_m` (saldos mensuales 20260131–20260630), `cfg.fact_txn_captacoloca_d` (movimientos diarios).
   - Restricción crítica: `fact_txn_captacoloca_d` no debe unirse a `dim_txn` solo por `cve_txn`; requiere calificación por producto o dominio.
"""


@traceable(run_type="chain", name="rag_agent_spoke")
def run_rag_agent(query: str) -> Dict[str, Any]:
    """
    Ejecuta el ciclo Agentic RAG del Spoke:
    1. Enlaza Gemini con `search_banamex_governance_knowledge`.
    2. Permite hasta MAX_RAG_TOOL_CALLS (5) llamadas al RAG con filtros y vecinos ±1.
    3. Deduplica fuentes acumuladas y sintetiza el informe normativo final.
    """
    try:
        llm = get_rag_llm()
        llm_with_tools = llm.bind_tools([search_banamex_governance_knowledge])

        messages: List[Any] = [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"CONSULTA DEL USUARIO / INSTRUCCIÓN:\n{query}\n\n"
                    f"Consulta la documentación oficial con la herramienta (máximo {MAX_RAG_TOOL_CALLS} llamadas) "
                    f"y elabora el informe normativo oficial conforme a las directivas."
                )
            ),
        ]

        tool_calls_used = 0
        seen_chunk_ids: set[str] = set()
        sources_by_file: Dict[str, Dict[str, Any]] = {}
        tool_trace: List[Dict[str, Any]] = []

        final_response = None

        while True:
            # Si ya alcanzamos el tope de llamadas, invocamos sin tools para forzar síntesis final
            if tool_calls_used >= MAX_RAG_TOOL_CALLS:
                messages.append(
                    HumanMessage(
                        content=(
                            f"Has alcanzado el límite máximo de {MAX_RAG_TOOL_CALLS} búsquedas en Pinecone. "
                            "Redacta ahora el informe normativo final usando toda la evidencia recopilada."
                        )
                    )
                )
                final_response = llm.invoke(messages)
                break

            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                final_response = ai_msg
                break

            for tc in tool_calls:
                if tool_calls_used >= MAX_RAG_TOOL_CALLS:
                    messages.append(
                        ToolMessage(
                            content=f"Límite máximo de {MAX_RAG_TOOL_CALLS} llamadas al RAG alcanzado. Procede a redactar la respuesta final.",
                            tool_call_id=tc["id"],
                        )
                    )
                    continue

                args = tc.get("args", {}) or {}
                q = args.get("query", query)
                producto = args.get("producto")
                categoria = args.get("categoria")
                tipo_documento = args.get("tipo_documento")
                k = args.get("k", 6)

                tool_calls_used += 1
                result = search_with_neighbors(
                    query=q,
                    k=k,
                    producto=producto,
                    categoria=categoria,
                    tipo_documento=tipo_documento,
                    neighbor_window=1,
                    exclude_ids=seen_chunk_ids,
                )

                seen_chunk_ids.update(result.get("chunk_ids", []))
                for src in result.get("sources", []):
                    fname = src["source"]
                    if fname not in sources_by_file:
                        sources_by_file[fname] = dict(src)
                    else:
                        merged_pages = sorted(set(sources_by_file[fname].get("pages", [])) | set(src.get("pages", [])))
                        merged_chunks = sorted(set(sources_by_file[fname].get("chunks", [])) | set(src.get("chunks", [])))
                        sources_by_file[fname]["pages"] = merged_pages
                        sources_by_file[fname]["chunks"] = merged_chunks

                tool_trace.append({
                    "call_num": tool_calls_used,
                    "query": q,
                    "producto": producto,
                    "categoria": categoria,
                    "tipo_documento": tipo_documento,
                    "k": k,
                    "matched_count": result.get("matched_count", 0),
                    "new_chunks_sent": result.get("expanded_count", 0),
                    "skipped_duplicates": result.get("skipped_count", 0),
                })

                messages.append(
                    ToolMessage(
                        content=result["formatted_text"],
                        tool_call_id=tc["id"],
                    )
                )

        synthesized_report = extract_content_text(final_response).strip() if final_response else ""

        return {
            "summary": synthesized_report,
            "retrieved_sources": list(sources_by_file.values()),
            "raw_evidence_count": len(seen_chunk_ids),
            "tool_calls_used": tool_calls_used,
            "tool_trace": tool_trace,
            "error": None,
        }

    except Exception as e:
        error_msg = f"Error técnico en el RAG Agent Spoke al consultar Pinecone o sintetizar: {str(e)}"
        return {
            "summary": error_msg,
            "retrieved_sources": [],
            "raw_evidence_count": 0,
            "tool_calls_used": 0,
            "tool_trace": [],
            "error": str(e),
        }


def rag_agent_node(state: dict) -> dict:
    """
    Nodo de LangGraph para el spoke de documentación y gobernanza (RAG Agent Spoke).
    Ejecuta el análisis aislado y devuelve la síntesis terminada en `evidences['rag_evidence']`.
    """
    instruction = state.get("spoke_instruction") or state.get("question", "")
    result = run_rag_agent(instruction)

    msg_content = f"### [ANÁLISIS DOCUMENTAL Y NORMATIVA BANAMEX]\n{result['summary']}"

    return {
        "evidences": {"rag_evidence": result},
        "messages": [AIMessage(content=msg_content, name="rag_agent")],
    }
