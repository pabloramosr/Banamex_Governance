"""
tools/rag_tool.py

Herramienta determinista (Tool) para búsqueda y recuperación semántica sobre
el corpus oficial de gobernanza, contratos y comisiones de Banamex en Pinecone.

Características:
- Embeddings locales con Ollama ('bge-large', 1024 dims).
- Filtrado opcional por metadatos ortogonales (`producto`, `categoria`, `tipo_documento`).
- Expansión de vecinos (±1 chunk: i-1, i, i+1) vía fetch directo por ID secuencial en Pinecone.
- Deduplicación y ordenamiento en orden natural de lectura `(source, chunk_index)`.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv(Path(__file__).parent.parent / ".env")

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
INDEX_NAME = os.environ.get("INDEX_NAME", "banamex-governance")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-large")

# Catálogo oficial de metadatos válidos (fuente única de verdad para el RAG Agent)
VALID_CATEGORIAS = (
    "tarjeta_credito",
    "cuentas_nomina_ahorro",
    "creditos",
    "riesgo",
)

VALID_PRODUCTOS = (
    # Tarjetas de crédito
    "affinity", "beyond", "bsmart", "clasica", "conquista", "costco",
    "descubre", "explora", "homedepot", "joy", "lacomer", "lineup",
    "oro", "platinum", "teleton",
    # Cuentas, nómina y ahorro
    "cuenta_switch", "cuentas_debito", "cuenta_base_nomina",
    "ahorro_pagare", "nomina_portabilidad",
    # Créditos
    "credito_hipotecario", "credito_nomina", "credito_personal",
    # Riesgo
    "glosario_riesgo",
)

VALID_TIPOS_DOCUMENTO = (
    "folleto",
    "anexo_comisiones",
    "contrato",
    "ficha_web",
    "ley_transparencia",
    "glosario",
)

# Inicialización diferida de clientes pesados (sin fijar k ni filtros en un singleton)
_embeddings: Optional[OllamaEmbeddings] = None
_pinecone_index = None
_vector_store: Optional[PineconeVectorStore] = None


def _get_embeddings() -> OllamaEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return _embeddings


def _get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is None:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _pinecone_index = pc.Index(INDEX_NAME)
    return _pinecone_index


def get_retriever(k: int = 6, filter_dict: Optional[Dict[str, Any]] = None):
    """Retorna un retriever de LangChain con `k` y `filter` configurables por llamada."""
    global _vector_store
    if _vector_store is None:
        _vector_store = PineconeVectorStore(
            index_name=INDEX_NAME,
            embedding=_get_embeddings(),
        )
    search_kwargs: Dict[str, Any] = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict
    return _vector_store.as_retriever(search_kwargs=search_kwargs)


def _normalize_filter_value(val: Optional[str], valid_values: Tuple[str, ...]) -> Optional[str]:
    if not val:
        return None
    cleaned = val.strip().lower()
    if cleaned in valid_values:
        return cleaned
    return None


def _build_pinecone_filter(
    producto: Optional[str] = None,
    categoria: Optional[str] = None,
    tipo_documento: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    filt: Dict[str, Any] = {}
    prod = _normalize_filter_value(producto, VALID_PRODUCTOS)
    cat = _normalize_filter_value(categoria, VALID_CATEGORIAS)
    tipo = _normalize_filter_value(tipo_documento, VALID_TIPOS_DOCUMENTO)

    if prod:
        filt["producto"] = {"$eq": prod}
    if cat:
        filt["categoria"] = {"$eq": cat}
    if tipo:
        filt["tipo_documento"] = {"$eq": tipo}

    return filt or None


def search_with_neighbors(
    query: str,
    k: int = 6,
    producto: Optional[str] = None,
    categoria: Optional[str] = None,
    tipo_documento: Optional[str] = None,
    neighbor_window: int = 1,
    exclude_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """
    Consulta Pinecone con filtros opcionales de metadatos y expande cada chunk
    recuperado con sus vecinos `i - neighbor_window .. i + neighbor_window`,
    deduplicando (intra-llamada y contra `exclude_ids` de llamadas previas)
    y ordenando los pasajes por `(source, chunk_index)`.
    """
    k = max(1, min(int(k), 12))
    excluded = exclude_ids or set()
    # Over-fetch al deduplicar: si ya vimos N chunks, pedimos k + N candidatos a Pinecone
    # para poder tomar hasta `k` semillas NUEVAS en vez de estrellarnos contra las mismas k repetidas.
    fetch_k = min(k + len(excluded), 50)

    embeddings = _get_embeddings()
    index = _get_pinecone_index()

    query_vec = embeddings.embed_query(query)
    pinecone_filter = _build_pinecone_filter(
        producto=producto,
        categoria=categoria,
        tipo_documento=tipo_documento,
    )

    res = index.query(
        vector=query_vec,
        top_k=fetch_k,
        include_metadata=True,
        filter=pinecone_filter,
    )
    matches = getattr(res, "matches", None) or res.get("matches", [])

    # Si el filtro combinado fue demasiado restrictivo (ej. producto + tipo sin documento),
    # relajamos tipo_documento una sola vez antes de declarar vacío.
    relaxed_note = ""
    if not matches and pinecone_filter and "tipo_documento" in pinecone_filter:
        relaxed_filter = {key: val for key, val in pinecone_filter.items() if key != "tipo_documento"}
        res = index.query(
            vector=query_vec,
            top_k=fetch_k,
            include_metadata=True,
            filter=relaxed_filter or None,
        )
        matches = getattr(res, "matches", None) or res.get("matches", [])
        if matches:
            relaxed_note = (
                f"[Nota: no hubo resultados exactos con tipo_documento='{tipo_documento}'; "
                f"se amplió la búsqueda al resto de documentos del filtro.]\n\n"
            )

    if not matches:
        return {
            "formatted_text": (
                "No se encontró evidencia documental relevante en Pinecone para esta consulta "
                f"(filtros aplicados: {pinecone_filter or 'ninguno'})."
            ),
            "sources": [],
            "matched_count": 0,
            "expanded_count": 0,
            "skipped_count": 0,
            "chunk_ids": [],
        }

    # 1. Tomar hasta `k` chunks semilla NUEVOS (omitiendo los ya vistos en llamadas previas)
    #    y calcular IDs de vecinos (±1) no vistos todavía.
    chunks_by_id: Dict[str, Dict[str, Any]] = {}
    doc_best_score: Dict[str, float] = {}
    neighbor_ids_to_fetch: set[str] = set()
    skipped_count = 0
    selected_seeds = 0

    for m in matches:
        vec_id = m.id if hasattr(m, "id") else m["id"]
        if vec_id in excluded:
            skipped_count += 1
            continue

        if selected_seeds >= k:
            break

        score = float(m.score if hasattr(m, "score") else m.get("score", 0.0))
        meta = dict(m.metadata if hasattr(m, "metadata") else m.get("metadata", {}))

        chunks_by_id[vec_id] = {
            "id": vec_id,
            "score": score,
            "is_direct_match": True,
            "metadata": meta,
        }
        selected_seeds += 1

        doc_id = meta.get("doc_id")
        if doc_id:
            doc_best_score[doc_id] = max(doc_best_score.get(doc_id, -1.0), score)
            c_idx = int(meta.get("chunk_index", 0))
            total_c = int(meta.get("total_chunks", c_idx + 1))

            for offset in range(-neighbor_window, neighbor_window + 1):
                if offset == 0:
                    continue
                n_idx = c_idx + offset
                if 0 <= n_idx < total_c:
                    n_id = f"{doc_id}__c{n_idx}"
                    if n_id not in chunks_by_id and n_id not in excluded:
                        neighbor_ids_to_fetch.add(n_id)

    # 2. Fetch directo en lote de todos los vecinos (±1) nuevos sin gasto de embeddings
    if neighbor_ids_to_fetch:
        fetch_ids = sorted(neighbor_ids_to_fetch)
        # Pinecone fetch soporta lotes grandes; agrupamos de 100 por seguridad
        for start in range(0, len(fetch_ids), 100):
            batch_ids = fetch_ids[start : start + 100]
            fetched = index.fetch(ids=batch_ids)
            vectors_map = getattr(fetched, "vectors", None) or fetched.get("vectors", {})
            for n_id, vec_obj in vectors_map.items():
                meta = dict(vec_obj.metadata if hasattr(vec_obj, "metadata") else vec_obj.get("metadata", {}))
                if n_id not in chunks_by_id and n_id not in excluded and meta.get("text"):
                    chunks_by_id[n_id] = {
                        "id": n_id,
                        "score": None,
                        "is_direct_match": False,
                        "metadata": meta,
                    }

    if not chunks_by_id:
        return {
            "formatted_text": (
                "No se encontraron fragmentos nuevos para esta consulta exacta (los resultados "
                "ya estaban en tu contexto previo). Si aún falta información, puedes intentar "
                "otra búsqueda con términos distintos o un filtro diferente; de lo contrario, "
                "redacta la respuesta con la evidencia acumulada."
            ),
            "sources": [],
            "matched_count": selected_seeds,
            "expanded_count": 0,
            "skipped_count": skipped_count,
            "chunk_ids": [],
        }

    dedup_note = ""
    if skipped_count > 0:
        dedup_note = (
            f"[Nota: se omitieron {skipped_count} fragmentos ya entregados en búsquedas anteriores "
            f"y se recuperaron {len(chunks_by_id)} fragmentos nuevos.]\n\n"
        )

    # 3. Agrupar por documento (ordenado por mejor score) y ordenar internamente por chunk_index
    docs_grouped: Dict[str, List[Dict[str, Any]]] = {}
    for item in chunks_by_id.values():
        d_id = item["metadata"].get("doc_id") or item["metadata"].get("source", "desconocido")
        docs_grouped.setdefault(d_id, []).append(item)

    ordered_doc_ids = sorted(
        docs_grouped.keys(),
        key=lambda d_id: doc_best_score.get(d_id, -1.0),
        reverse=True,
    )

    evidence_blocks: List[str] = []
    sources_list: List[Dict[str, Any]] = []

    for block_num, d_id in enumerate(ordered_doc_ids, 1):
        items = sorted(
            docs_grouped[d_id],
            key=lambda it: int(it["metadata"].get("chunk_index", 0)),
        )
        first_meta = items[0]["metadata"]
        source = first_meta.get("source", "Documento no identificado")
        categoria_val = first_meta.get("categoria", "general")
        producto_val = first_meta.get("producto", "general")
        tipo_val = first_meta.get("tipo_documento", "documento")
        pages = sorted({int(it["metadata"].get("page", 1)) for it in items})
        chunk_indices = [int(it["metadata"].get("chunk_index", 0)) for it in items]

        sources_list.append({
            "source": source,
            "pages": pages,
            "categoria": categoria_val,
            "producto": producto_val,
            "tipo": tipo_val,
            "chunks": chunk_indices,
        })

        # Unir pasajes continuos (chunk_index consecutivos) y separar saltos con [...]
        passages: List[str] = []
        prev_idx: Optional[int] = None
        for it in items:
            c_idx = int(it["metadata"].get("chunk_index", 0))
            txt = (it["metadata"].get("text") or "").strip()
            if not txt:
                continue
            if prev_idx is not None and c_idx > prev_idx + 1:
                passages.append("\n[...]\n")
            elif prev_idx is not None:
                passages.append("\n")
            passages.append(txt)
            prev_idx = c_idx

        pages_str = ", ".join(str(p) for p in pages)
        chunks_str = ", ".join(str(c) for c in chunk_indices)
        header = (
            f"[DOCUMENTO #{block_num} | Archivo: {source} | Págs.: {pages_str} | "
            f"Producto: {producto_val} | Tipo: {tipo_val} | Categoría: {categoria_val} | "
            f"Chunks: {chunks_str}]"
        )
        evidence_blocks.append(f"{header}\n{''.join(passages)}")

    formatted_text = relaxed_note + dedup_note + "\n\n---\n\n".join(evidence_blocks)
    return {
        "formatted_text": formatted_text,
        "sources": sources_list,
        "matched_count": selected_seeds,
        "expanded_count": len(chunks_by_id),
        "skipped_count": skipped_count,
        "chunk_ids": sorted(chunks_by_id.keys()),
    }


@tool
def search_banamex_governance_knowledge(
    query: str,
    producto: Optional[str] = None,
    categoria: Optional[str] = None,
    tipo_documento: Optional[str] = None,
    k: int = 6,
) -> str:
    """Busca en el corpus oficial de Banamex en Pinecone con expansión automática de vecinos (±1 chunk).

    Args:
        query: Consulta semántica específica sobre un tema, comisión, requisito o beneficio.
        producto: Filtro opcional por producto exacto (ej. 'oro', 'costco', 'platinum', 'clasica',
            'joy', 'affinity', 'beyond', 'bsmart', 'conquista', 'descubre', 'explora', 'homedepot',
            'lacomer', 'lineup', 'teleton', 'cuenta_switch', 'cuentas_debito', 'cuenta_base_nomina',
            'ahorro_pagare', 'nomina_portabilidad', 'credito_personal', 'credito_nomina',
            'credito_hipotecario', 'glosario_riesgo'). Úsalo cuando la consulta es de un producto puntual.
        categoria: Filtro opcional por línea de negocio ('tarjeta_credito', 'cuentas_nomina_ahorro',
            'creditos', 'riesgo'). Útil para preguntas comparativas dentro de una familia.
        tipo_documento: Filtro opcional ('folleto', 'anexo_comisiones', 'contrato', 'ficha_web',
            'ley_transparencia', 'glosario').
        k: Número de chunks semilla a recuperar antes de expandir vecinos ±1 (default 6, rango 4-10).
    """
    try:
        result = search_with_neighbors(
            query=query,
            k=k,
            producto=producto,
            categoria=categoria,
            tipo_documento=tipo_documento,
            neighbor_window=1,
        )
        return result["formatted_text"]
    except Exception as e:
        return f"Error técnico al consultar el repositorio documental de Banamex: {str(e)}"
