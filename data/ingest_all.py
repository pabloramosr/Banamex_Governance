"""
data/ingest_all.py

Script de Ingesta Oficial y Vectorización del Corpus Bancario Curado de Banamex.
Pipeline estandarizado para indexación en Pinecone (banamex-governance):
- Lee EXCLUSIVAMENTE los documentos depurados en `data/reto_banamex_completo/`.
- En `Folletos_Productos/` solo procesa archivos `.md` (ignora `.pdf`).
- Une las páginas de cada PDF antes de partir en chunks (chunk_size=1000, overlap=150)
  para que el solapamiento y la expansión de vecinos (±1) crucen páginas sin romperse.
- Asigna metadatos ortogonales (`categoria`, `producto`, `tipo_documento`) e IDs
  secuenciales deterministas (`{doc_id}__c{chunk_index}`) para fetch directo de vecinos.
- Embeddings: Ollama 'bge-large' (1024 dimensiones) con paralelismo concurrente.
- Base Vectorial: Pinecone Serverless (AWS us-east-1, métrica cosine, dimensión 1024).
"""

import sys
if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8")
import os
import re
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

from pypdf import PdfReader
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

# Cargar variables de entorno
load_dotenv(Path(__file__).parent.parent / ".env")

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
INDEX_NAME = os.environ.get("INDEX_NAME", "banamex-governance")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-large")

DATA_DIR = Path(__file__).parent
CORPUS_DIR = DATA_DIR / "reto_banamex_completo"

EXCLUDE_EXTS = {".csv", ".zip", ".py", ".sql", ".json", ".png", ".jpg", ".jpeg", ".webp", ".txt"}

# Mapeo explícito de archivos especiales fuera del patrón folleto_/anexo_ de tarjetas
EXPLICIT_METADATA_MAP: dict[str, dict[str, str]] = {
    # Cuentas, Nómina y Ahorro
    "anexo_comisiones_switch.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "cuenta_switch",
        "tipo_documento": "anexo_comisiones",
    },
    "comisiones_priority_micuenta_y_otras_cuentas.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "cuentas_debito",
        "tipo_documento": "anexo_comisiones",
    },
    "folleto_cuenta_base_producto_basico_nomina.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "cuenta_base_nomina",
        "tipo_documento": "folleto",
    },
    "ficha_ahorro_facil_y_pagare.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "ahorro_pagare",
        "tipo_documento": "ficha_web",
    },
    "ficha_comparativa_cuentas_debito.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "cuentas_debito",
        "tipo_documento": "ficha_web",
    },
    "ficha_nomina_y_portabilidad.pdf": {
        "categoria": "cuentas_nomina_ahorro",
        "producto": "nomina_portabilidad",
        "tipo_documento": "ficha_web",
    },
    # Otros Créditos Banamex
    "credito_hipotecario_ley_transparencia.pdf": {
        "categoria": "creditos",
        "producto": "credito_hipotecario",
        "tipo_documento": "ley_transparencia",
    },
    "credito_nomina_contrato.pdf": {
        "categoria": "creditos",
        "producto": "credito_nomina",
        "tipo_documento": "contrato",
    },
    "credito_personal_contrato.pdf": {
        "categoria": "creditos",
        "producto": "credito_personal",
        "tipo_documento": "contrato",
    },
    # Glosario de Riesgo
    "glosario_metricas_riesgo_tarjetas.md": {
        "categoria": "riesgo",
        "producto": "glosario_riesgo",
        "tipo_documento": "glosario",
    },
}


def make_doc_id(filename: str) -> str:
    """Genera un identificador ASCII limpio y estable para un archivo."""
    return re.sub(r"[^a-z0-9_]+", "_", filename.lower()).strip("_")


def ensure_clean_pinecone_index(pc: Pinecone, index_name: str, dimension: int = 1024, recreate: bool = False):
    """
    Garantiza un índice limpio y listo en Pinecone:
    - Si 'recreate=True' o el índice no existe, lo crea con la configuración óptima.
    - Si el índice ya existe, purga todos los vectores previos para evitar mezclas con versiones antiguas.
    """
    existing_indexes = [i.name for i in pc.list_indexes()]

    if recreate and index_name in existing_indexes:
        print(f"🗑️ Eliminando índice existente '{index_name}' por bandera --recreate...", flush=True)
        pc.delete_index(index_name)
        while index_name in [i.name for i in pc.list_indexes()]:
            time.sleep(2)
        existing_indexes.remove(index_name)

    if index_name not in existing_indexes:
        print(f"🚀 Creando índice nuevo '{index_name}' en Pinecone (dim={dimension}, metric='cosine', aws/us-east-1)...", flush=True)
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(2)
        print("✅ Índice creado y listo en Pinecone.", flush=True)
    else:
        print(f"🔄 Índice '{index_name}' activo en Pinecone. Purgando vectores anteriores...", flush=True)
        idx = pc.Index(index_name)
        try:
            idx.delete(delete_all=True)
            print("✅ Vectores antiguos purgados exitosamente. Partiendo de índice en blanco.", flush=True)
        except Exception as e:
            print(f"⚠️ Aviso al purgar vectores: {e}", flush=True)


def infer_doc_metadata(file_path: Path, total_pages: int) -> dict:
    """Asigna metadatos ortogonales limpios (`categoria`, `producto`, `tipo_documento`) por documento."""
    fname = file_path.name.lower()

    if fname in EXPLICIT_METADATA_MAP:
        mapped = EXPLICIT_METADATA_MAP[fname]
        categoria = mapped["categoria"]
        producto = mapped["producto"]
        tipo_documento = mapped["tipo_documento"]
    elif fname.startswith("anexo_") and fname.endswith(".pdf"):
        categoria = "tarjeta_credito"
        producto = fname.removeprefix("anexo_").removesuffix(".pdf")
        tipo_documento = "anexo_comisiones"
    elif fname.startswith("folleto_") and fname.endswith(".md"):
        categoria = "tarjeta_credito"
        producto = fname.removeprefix("folleto_").removesuffix(".md")
        tipo_documento = "folleto"
    else:
        categoria = "general"
        producto = file_path.stem.lower()
        tipo_documento = "documento_bancario"

    return {
        "source": file_path.name,
        "doc_id": make_doc_id(file_path.name),
        "categoria": categoria,
        "producto": producto,
        "tipo_documento": tipo_documento,
        "institucion": "Grupo Financiero Banamex",
        "total_pages": total_pages,
    }


def load_curated_corpus() -> list[Document]:
    """
    Escanea EXCLUSIVAMENTE `data/reto_banamex_completo/`:
    - En `Folletos_Productos/` solo carga `.md` (ignora `.pdf`).
    - Une las páginas de cada PDF con marcadores `[Página X]` para permitir chunking continuo.
    """
    if not CORPUS_DIR.exists():
        raise FileNotFoundError(f"No se encontró la carpeta del corpus: {CORPUS_DIR}")

    raw_docs: list[Document] = []
    processed_files: list[tuple[str, str, str, str, int]] = []
    skipped_files: list[str] = []

    for root, _dirs, files in os.walk(CORPUS_DIR):
        root_path = Path(root)
        in_folletos_dir = "Folletos_Productos" in root_path.parts

        for f in sorted(files):
            f_path = root_path / f
            ext = f_path.suffix.lower()

            if ext in EXCLUDE_EXTS:
                skipped_files.append(f)
                continue

            # En Folletos_Productos solo se leen los .md; los .pdf se ignoran
            if in_folletos_dir and ext == ".pdf":
                skipped_files.append(f)
                continue

            if ext == ".md":
                try:
                    txt = f_path.read_text(encoding="utf-8").strip()
                    if not txt:
                        continue
                    meta = infer_doc_metadata(f_path, total_pages=1)
                    raw_docs.append(Document(page_content=txt, metadata=meta))
                    processed_files.append((f, meta["categoria"], meta["producto"], meta["tipo_documento"], 1))
                except Exception as e:
                    print(f"⚠️ Error al procesar {f}: {e}", flush=True)
                continue

            if ext == ".pdf":
                try:
                    reader = PdfReader(f_path)
                    n_pages = len(reader.pages)
                    page_blocks = []

                    for p_idx, page in enumerate(reader.pages, 1):
                        txt = (page.extract_text() or "").strip()
                        if txt:
                            page_blocks.append(f"[Página {p_idx}]\n{txt}")

                    if not page_blocks:
                        print(f"⚠️ PDF sin texto extraíble: {f}", flush=True)
                        continue

                    full_text = "\n\n".join(page_blocks)
                    meta = infer_doc_metadata(f_path, total_pages=n_pages)
                    raw_docs.append(Document(page_content=full_text, metadata=meta))
                    processed_files.append((f, meta["categoria"], meta["producto"], meta["tipo_documento"], len(page_blocks)))
                except Exception as e:
                    print(f"⚠️ Error al procesar {f}: {e}", flush=True)

    print(f"\n📂 Documentos aceptados para ingesta: {len(processed_files)}")
    for name, cat, prod, tipo, p_count in processed_files:
        print(f"   ✔️ {name:<52} | cat={cat:<21} | prod={prod:<20} | tipo={tipo:<17} ({p_count} págs)")
    print(f"🚫 Archivos ignorados (PDFs de folletos / no soportados): {len(skipped_files)}")

    return raw_docs


def split_with_sequential_metadata(raw_docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    """
    Parte cada documento individualmente en chunks de `chunk_size` caracteres con `chunk_overlap`,
    asignando `chunk_index` secuencial (0..N-1), `total_chunks` y `page` estimada.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    page_marker_re = re.compile(r"\[Página (\d+)\]")
    all_chunks: list[Document] = []

    for doc in raw_docs:
        doc_chunks = splitter.split_documents([doc])
        total_chunks = len(doc_chunks)
        current_page = 1

        for idx, chunk in enumerate(doc_chunks):
            markers = page_marker_re.findall(chunk.page_content)
            if markers:
                current_page = int(markers[0])

            meta = dict(chunk.metadata)
            meta["chunk_index"] = idx
            meta["total_chunks"] = total_chunks
            meta["page"] = current_page
            chunk.metadata = meta
            all_chunks.append(chunk)

            if markers:
                current_page = int(markers[-1])

    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Ingesta y Vectorización en Pinecone del Corpus Curado Banamex")
    parser.add_argument("--recreate", action="store_true", help="Elimina y vuelve a crear el índice en Pinecone desde cero.")
    args = parser.parse_args()

    if not PINECONE_API_KEY:
        raise ValueError("❌ PINECONE_API_KEY no encontrada en .env")

    print("\n" + "=" * 88, flush=True)
    print(" INGESTA DE CORPUS BANCARIO CURADO BANAMEX EN PINECONE (METADATOS + VECINOS ±1)")
    print("=" * 88, flush=True)

    pc = Pinecone(api_key=PINECONE_API_KEY)
    ensure_clean_pinecone_index(pc, INDEX_NAME, dimension=1024, recreate=args.recreate)
    index = pc.Index(INDEX_NAME)

    # 1. Cargar documentos depurados
    print("\n[1/4] Cargando documentos de data/reto_banamex_completo/...", flush=True)
    all_raw_docs = load_curated_corpus()
    print(f"\n  * Total de documentos completos cargados: {len(all_raw_docs)}", flush=True)

    if not all_raw_docs:
        print("❌ No se encontraron documentos válidos para indexar.", flush=True)
        return

    # 2. Particionar en Chunks secuenciales por documento
    print("\n[2/4] Generando chunks secuenciales (chunk_size=1000, overlap=150)...", flush=True)
    chunks = split_with_sequential_metadata(all_raw_docs, chunk_size=1000, chunk_overlap=150)
    total_chunks = len(chunks)
    print(f"  * Total de chunks semánticos listos para indexar: {total_chunks}", flush=True)

    # 3. Inicializar embeddings
    print(f"\n[3/4] Conectando a Ollama ('{EMBEDDING_MODEL}') con concurrencia...", flush=True)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # 4. Upsert en lotes concurrentes a Pinecone
    print(f"\n[4/4] Indexando {total_chunks} chunks en Pinecone ('{INDEX_NAME}')...", flush=True)
    batch_size = 50
    t0 = time.time()

    for i in range(0, total_chunks, batch_size):
        end = min(i + batch_size, total_chunks)
        batch_chunks = chunks[i:end]

        texts = [c.page_content for c in batch_chunks]
        ids = [f"{c.metadata['doc_id']}__c{c.metadata['chunk_index']}" for c in batch_chunks]

        with ThreadPoolExecutor(max_workers=4) as executor:
            vectors = list(executor.map(embeddings.embed_query, texts))

        pinecone_records = []
        for vec_id, vec, c in zip(ids, vectors, batch_chunks):
            meta = dict(c.metadata)
            meta["text"] = c.page_content
            pinecone_records.append({
                "id": vec_id,
                "values": vec,
                "metadata": meta,
            })

        index.upsert(vectors=pinecone_records)

        elapsed = time.time() - t0
        pct = (end / total_chunks) * 100
        speed = end / elapsed if elapsed > 0 else 0
        eta = (total_chunks - end) / speed if speed > 0 else 0
        print(f"  -> [{pct:5.1f}%] {end}/{total_chunks} chunks ({speed:.1f} ch/s, transcurrido: {elapsed:.0f}s, ETA: {eta:.0f}s)...", flush=True)

    print(f"\n🎉 ¡Éxito total! Se indexaron {total_chunks} chunks de {len(all_raw_docs)} documentos en Pinecone ('{INDEX_NAME}').", flush=True)
    print(f"⏱️ Tiempo total: {time.time()-t0:.1f} segundos.\n", flush=True)


if __name__ == "__main__":
    main()
