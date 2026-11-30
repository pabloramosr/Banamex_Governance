"""
agents/doc_agent.py

SPOKE MULTIMODAL DE ANÁLISIS Y CLASIFICACIÓN DE DOCUMENTOS (DOC AGENT).
Inspecciona expedientes de clientes (imágenes, PDFs, documentos de texto) utilizando
las capacidades de visión y análisis multimodal nativas de Google Gemini, más una
capa determinista en Python de validación de vigencia (>90 días domicilio, año INE)
y consistencia de titularidad.

RESPONSABILIDAD ÚNICA:
- "¿Qué documentos tiene el cliente, qué datos contienen y cumplen criterios técnicos de admisión?"
- Clasifica cada archivo (Identificación Oficial, Comprobante de Domicilio, Comprobante de Ingresos),
  extrae titular, fechas exactas, vigencia, legibilidad y emite un dictamen + checklist estructurado.
- NO consulta contratos ni políticas en Pinecone (eso lo hace RAG Agent + Coordinador en Multi-Hop).
"""

import os
import re
import json
import base64
import mimetypes
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langsmith import traceable
from pypdf import PdfReader

from agents.llm import get_gemini_llm

load_dotenv(Path(__file__).parent.parent / ".env")

DOC_MODEL = os.environ.get("DOC_MODEL", "gemini-3.6-flash")

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".csv"}

DOMICILIO_MAX_DAYS = 90

MONTH_MAP_ES = {
    "enero": 1, "ene": 1,
    "febrero": 2, "feb": 2,
    "marzo": 3, "mar": 3,
    "abril": 4, "abr": 4,
    "mayo": 5, "may": 5,
    "junio": 6, "jun": 6,
    "julio": 7, "jul": 7,
    "agosto": 8, "ago": 8,
    "septiembre": 9, "sep": 9, "setiembre": 9,
    "octubre": 10, "oct": 10,
    "noviembre": 11, "nov": 11,
    "diciembre": 12, "dic": 12,
}


def get_doc_llm():
    """Retorna Gemini configurado para análisis documental estructurado."""
    return get_gemini_llm(model=DOC_MODEL, temperature=0.1)


def extract_content_text(response) -> str:
    """Extrae texto de una respuesta de LangChain sin importar si es str o lista de bloques."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        text_parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        return "".join(text_parts)
    return str(content)


DOC_SYSTEM_PROMPT_TEMPLATE = """Eres el Analista Multimodal de Documentos de Grupo Financiero Banamex (Doc Agent Spoke).
Tu misión es inspeccionar visual y textualmente los archivos cargados por el cliente, clasificarlos con rigor bancario, verificar su vigencia respecto a la fecha actual y emitir el dictamen técnico de admisión documental.

FECHA ACTUAL DE EVALUACIÓN: {today_iso} (Año actual: {today_year}).

CATEGORÍAS DE DOCUMENTOS BANCARIOS:
1. 'IDENTIFICACION_OFICIAL': Credencial para Votar (INE/IFE), Pasaporte mexicano, Cédula Profesional o Cartilla Militar.
2. 'COMPROBANTE_DOMICILIO': Recibo de luz (CFE), agua, predial, teléfono fijo/móvil o gas natural.
3. 'COMPROBANTE_INGRESOS': Recibo de nómina con CFDI/timbrado, Estado de Cuenta Bancario, Declaración Anual/SAT o Carta Laboral.
4. 'CONTRATO_U_OTRO': Contratos externos, solicitudes, firmas o documentos no catalogados en las categorías anteriores.

REGLAS ESTRICTAS DE VIGENCIA, LEGIBILIDAD Y TITULARIDAD:
1. **Identificación Oficial (INE / Pasaporte)**:
   - Extrae el año final de vigencia (`anio_vigencia_fin`). Si es menor al año actual ({today_year}) —por ejemplo vigencia 2023—, el `estado` DEBE ser `'VENCIDO'`.
2. **Comprobante de Domicilio (CFE, agua, teléfono, etc.)**:
   - Extrae la fecha de emisión exacta en formato ISO (`fecha_emision_iso`: `YYYY-MM-DD`).
   - La antigüedad máxima permitida es de **90 días** respecto a `{today_iso}`. Si supera 90 días (ej. emitido en enero de 2026 frente a `{today_iso}`), el `estado` DEBE ser `'VENCIDO'`.
3. **Comprobante de Ingresos (nómina / estado de cuenta)**:
   - Extrae `fecha_emision_iso` y el sueldo neto/ingreso mensual. Si la imagen está borrosa, desenfocada o ilegible, el `estado` DEBE ser `'ILEGIBLE'`.
4. **Cruce de Titularidad**:
   - Compara el `titular` de todos los documentos del expediente. Si dos o más documentos pertenecen a **personas distintas**, señala explícitamente la discrepancia de titularidad y emite `dictamen_admision: "RECHAZADO"`.
5. **Dictamen Técnico de Admisión (`dictamen_admision`)**:
   - `'RECHAZADO'`: si cualquier documento está `'VENCIDO'`, `'ILEGIBLE'`, o existe discrepancia de titularidad entre archivos.
   - `'OBSERVADO'`: si faltan datos clave o requiere aclaración menor sin incumplimiento crítico.
   - `'APROBADO'`: únicamente si todos los documentos inspeccionados son `'VIGENTE'`, legibles y del mismo titular.
6. Prohibido inventar datos; si un dato no es legible o no aparece, indícalo como `'NO_LEGIBLE'` o `'NO_ESPECIFICADO'`.

FORMATO DE RESPUESTA OBLIGATORIO:
Responde ÚNICAMENTE un objeto JSON válido con la siguiente estructura (sin bloques de código markdown antes ni después):
{{
  "dictamen_admision": "APROBADO | RECHAZADO | OBSERVADO",
  "motivo_dictamen": "Explicación concreta de 1-2 oraciones citando los archivos involucrados y la causa exacta.",
  "documents": [
    {{
      "filename": "nombre_exacto_del_archivo.ext",
      "tipo_documento": "IDENTIFICACION_OFICIAL | COMPROBANTE_DOMICILIO | COMPROBANTE_INGRESOS | CONTRATO_U_OTRO",
      "subtipo": "Ej. Credencial para Votar INE, Recibo de Luz CFE, etc.",
      "titular": "Nombre completo encontrado o 'NO_ESPECIFICADO'",
      "vigencia_o_fecha": "Fecha de emisión o vigencia observada (ej. 2024-2034, Emisión: 15 de enero de 2026)",
      "fecha_emision_iso": "YYYY-MM-DD o null si no aplica/no aparece",
      "anio_vigencia_fin": 2034,
      "estado": "VIGENTE | VENCIDO | ILEGIBLE | NO_ESPECIFICADO",
      "campos_clave": {{
        "clave_identificacion": "...",
        "domicilio": "...",
        "monto_o_ingreso": "..."
      }},
      "observaciones": "Comentario técnico sobre vigencia, legibilidad o datos incompletos"
    }}
  ],
  "summary": "Resumen técnico en 1 párrafo citando los archivos exactos inspeccionados y los hallazgos principales."
}}
"""


def _normalize_person_name(name: Optional[str]) -> str:
    """Normaliza nombres propios eliminando acentos y signos para comparar titularidad."""
    if not name:
        return ""
    cleaned = unicodedata.normalize("NFKD", str(name))
    cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Z0-9\s]", " ", cleaned.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned in {"", "NO ESPECIFICADO", "NO LEGIBLE", "DESCONOCIDO", "N A", "NA", "NONE", "NULL"}:
        return ""
    return cleaned


def _names_conflict(name_a: str, name_b: str) -> bool:
    """Determina si dos nombres normalizados corresponden a personas distintas."""
    tokens_a = {t for t in name_a.split() if len(t) > 1}
    tokens_b = {t for t in name_b.split() if len(t) > 1}
    if not tokens_a or not tokens_b:
        return False
    overlap = tokens_a & tokens_b
    # Si comparten menos de 2 palabras (ni nombre + apellido coinciden), son titulares distintos
    return len(overlap) < min(2, len(tokens_a), len(tokens_b))


def _parse_date_fallback(iso_str: Optional[str], raw_text: Optional[str]) -> Optional[date]:
    """Parsea una fecha ISO o en español ('15 de enero de 2026', '15/01/2026')."""
    if iso_str and isinstance(iso_str, str):
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", iso_str)
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass

    if raw_text and isinstance(raw_text, str):
        text_l = unicodedata.normalize("NFKD", raw_text.lower())
        text_l = "".join(ch for ch in text_l if not unicodedata.combining(ch))

        # Formato: "15 de enero de 2026"
        m_es = re.search(r"(\d{1,2})\s+de\s+([a-z]+)\s+(?:de\s+|del\s+)?(\d{4})", text_l)
        if m_es:
            day = int(m_es.group(1))
            mon = MONTH_MAP_ES.get(m_es.group(2))
            yr = int(m_es.group(3))
            if mon:
                try:
                    return date(yr, mon, day)
                except ValueError:
                    pass

        # Formato: "DD/MM/YYYY" o "DD-MM-YYYY"
        m_num = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text_l)
        if m_num:
            try:
                return date(int(m_num.group(3)), int(m_num.group(2)), int(m_num.group(1)))
            except ValueError:
                pass

        # Formato ISO embebido
        m_iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", text_l)
        if m_iso:
            try:
                return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            except ValueError:
                pass

    return None


def _parse_end_year_fallback(anio_val: Any, raw_text: Optional[str]) -> Optional[int]:
    """Obtiene el año final de vigencia de una identificación oficial (ej. '2024 - 2034' -> 2034, '2023' -> 2023)."""
    if isinstance(anio_val, int) and 1990 <= anio_val <= 2100:
        return anio_val
    if isinstance(anio_val, str) and anio_val.strip().isdigit():
        y = int(anio_val.strip())
        if 1990 <= y <= 2100:
            return y
    if raw_text and isinstance(raw_text, str):
        years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", raw_text)]
        if years:
            return max(years)
    return None


def _apply_deterministic_validity_checks(
    docs: List[Dict[str, Any]],
    ref_date: date,
    llm_dictamen: Optional[str],
    llm_motivo: Optional[str],
) -> tuple[str, str, List[str]]:
    """
    Capa determinista post-LLM (0 tokens) que garantiza reglas inquebrantables:
    1. Comprobante de domicilio con antigüedad > 90 días -> estado = 'VENCIDO'.
    2. Identificación oficial con año de vigencia < año actual -> estado = 'VENCIDO'.
    3. Discrepancia de titularidad entre documentos -> Dictamen 'RECHAZADO'.
    4. Cualquier documento 'VENCIDO' o 'ILEGIBLE' -> Dictamen 'RECHAZADO'.
    """
    rejection_reasons: List[str] = []

    for d in docs:
        fname = d.get("filename") or "archivo_sin_nombre"
        tipo = str(d.get("tipo_documento") or "").upper()
        estado = str(d.get("estado") or "NO_ESPECIFICADO").upper()
        vig_text = str(d.get("vigencia_o_fecha") or "")
        obs = str(d.get("observaciones") or "").strip()

        # Regla 1: Comprobante de domicilio (> 90 días)
        if tipo == "COMPROBANTE_DOMICILIO":
            em_date = _parse_date_fallback(d.get("fecha_emision_iso"), vig_text)
            if em_date:
                age_days = (ref_date - em_date).days
                d["fecha_emision_iso"] = em_date.isoformat()
                if age_days > DOMICILIO_MAX_DAYS:
                    estado = "VENCIDO"
                    d["estado"] = "VENCIDO"
                    note = f"Antigüedad de {age_days} días respecto a {ref_date.isoformat()} (supera el límite máximo de {DOMICILIO_MAX_DAYS} días)."
                    if note not in obs:
                        d["observaciones"] = f"{obs} {note}".strip()
                    rejection_reasons.append(
                        f"El comprobante de domicilio `{fname}` está VENCIDO (emitido el {em_date.isoformat()}, {age_days} días de antigüedad > {DOMICILIO_MAX_DAYS} días permitidos)."
                    )

        # Regla 2: Identificación oficial (año vigencia < año actual)
        if tipo == "IDENTIFICACION_OFICIAL":
            end_year = _parse_end_year_fallback(d.get("anio_vigencia_fin"), vig_text)
            if end_year is not None:
                d["anio_vigencia_fin"] = end_year
                if end_year < ref_date.year:
                    estado = "VENCIDO"
                    d["estado"] = "VENCIDO"
                    note = f"Vigencia expirada en {end_year} (año actual: {ref_date.year})."
                    if note not in obs:
                        d["observaciones"] = f"{obs} {note}".strip()
                    rejection_reasons.append(
                        f"La identificación oficial `{fname}` está VENCIDA (vigencia {end_year} < año actual {ref_date.year})."
                    )

        # Regla 3: Cualquier estado crítico marcado por el LLM o validado arriba
        if estado == "VENCIDO" and not any(fname in r for r in rejection_reasons):
            rejection_reasons.append(f"El documento `{fname}` ({tipo}) se encuentra VENCIDO.")
        elif estado == "ILEGIBLE":
            rejection_reasons.append(f"El documento `{fname}` ({tipo}) es ILEGIBLE y no permite validar los datos obligatorios.")

    # Regla 4: Consistencia de titularidad entre documentos del mismo expediente
    named_docs = []
    for d in docs:
        norm = _normalize_person_name(d.get("titular"))
        if norm:
            named_docs.append((d.get("filename") or "archivo", d.get("titular"), norm))

    if len(named_docs) >= 2:
        ref_fname, ref_raw_name, ref_norm = named_docs[0]
        for other_fname, other_raw_name, other_norm in named_docs[1:]:
            if _names_conflict(ref_norm, other_norm):
                reason = (
                    f"Discrepancia de titularidad entre archivos: `{ref_fname}` corresponde a "
                    f"'{ref_raw_name}', mientras que `{other_fname}` corresponde a '{other_raw_name}'."
                )
                rejection_reasons.append(reason)
                break

    # Determinar dictamen final
    if rejection_reasons:
        dictamen = "RECHAZADO"
        motivo = " ".join(rejection_reasons)
    else:
        cand = str(llm_dictamen or "APROBADO").strip().upper()
        dictamen = cand if cand in {"APROBADO", "RECHAZADO", "OBSERVADO"} else "APROBADO"
        motivo = (llm_motivo or "Todos los documentos inspeccionados se encuentran vigentes, legibles y consistentes en titularidad.").strip()

    return dictamen, motivo, rejection_reasons


def _build_structured_doc_summary(
    docs: List[Dict[str, Any]],
    dictamen: str,
    motivo: str,
    llm_summary: str,
    ref_date: date,
) -> str:
    """Construye el reporte estructurado con Dictamen explícito, nombres de archivo y checklist."""
    lines = [
        f"**Dictamen: {dictamen}**",
        f"**Motivo:** {motivo}",
        f"**Fecha de evaluación documental:** `{ref_date.isoformat()}`",
        "",
        "### Checklist de Admisión Documental",
        "| Archivo | Tipo de Documento | Titular | Fecha / Vigencia | Estado | Observaciones |",
        "| :--- | :--- | :--- | :--- | :---: | :--- |",
    ]

    for d in docs:
        fname = d.get("filename") or "N/A"
        subtipo = d.get("subtipo") or d.get("tipo_documento") or "N/A"
        titular = d.get("titular") or "NO_ESPECIFICADO"
        vig = d.get("vigencia_o_fecha") or "NO_ESPECIFICADO"
        estado = str(d.get("estado") or "NO_ESPECIFICADO").upper()
        obs = (d.get("observaciones") or "Sin observaciones").replace("\n", " ").replace("|", "/")
        lines.append(f"| `{fname}` | {subtipo} | {titular} | {vig} | **{estado}** | {obs} |")

    if llm_summary:
        lines.extend([
            "",
            "### Resumen Técnico de Inspección",
            llm_summary.strip(),
        ])

    return "\n".join(lines)


def _load_file_payload(file_path: Path) -> List[Dict[str, Any]]:
    """Convierte un archivo en bloques de contenido para HumanMessage de Gemini."""
    ext = file_path.suffix.lower()

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        mime, _ = mimetypes.guess_type(str(file_path))
        mime = mime or "image/jpeg"
        raw_bytes = file_path.read_bytes()
        b64 = base64.b64encode(raw_bytes).decode("utf-8")
        return [
            {"type": "text", "text": f"--- ARCHIVO DE IMAGEN: {file_path.name} ---"},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        ]

    if ext in SUPPORTED_PDF_EXTENSIONS:
        try:
            reader = PdfReader(file_path)
            pages_text = []
            for idx, p in enumerate(reader.pages):
                txt = (p.extract_text() or "").strip()
                if txt:
                    pages_text.append(f"[Página {idx + 1}]:\n{txt}")
            combined = "\n\n".join(pages_text) if pages_text else "Documento PDF escaneado sin capa de texto nativo."
            return [
                {"type": "text", "text": f"--- DOCUMENTO PDF: {file_path.name} (Total páginas: {len(reader.pages)}) ---\n{combined}"}
            ]
        except Exception as e:
            return [{"type": "text", "text": f"--- ARCHIVO PDF {file_path.name} (Error al leer): {str(e)} ---"}]

    if ext in SUPPORTED_TEXT_EXTENSIONS:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        return [
            {"type": "text", "text": f"--- DOCUMENTO DE TEXTO: {file_path.name} ---\n{content}"}
        ]

    return [{"type": "text", "text": f"--- ARCHIVO NO SOPORTADO: {file_path.name} (Extensión: {ext}) ---"}]


@traceable(run_type="chain", name="doc_analyst_spoke")
def run_doc_agent(file_paths: List[str], instruction: Optional[str] = None) -> Dict[str, Any]:
    """
    Ejecuta el análisis multimodal de documentos con Gemini + validación determinista de vigencia y titularidad:
    1. Carga imágenes y archivos de forma nativa.
    2. Inyecta la fecha actual de evaluación para validar vigencias (>90 días domicilio, año INE).
    3. Aplica validador determinista post-LLM y genera Dictamen explícito + Checklist con nombres de archivo.
    """
    if not file_paths:
        return {
            "documents": [],
            "dictamen_admision": "RECHAZADO",
            "summary": "**Dictamen: RECHAZADO**\n**Motivo:** No se proporcionaron archivos para análisis en este turno.",
            "error": "NO_FILES_PROVIDED",
        }

    valid_paths: List[Path] = []
    missing_files: List[str] = []

    for raw in file_paths:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            valid_paths.append(p)
        else:
            missing_files.append(raw)

    if not valid_paths:
        return {
            "documents": [],
            "dictamen_admision": "RECHAZADO",
            "summary": f"**Dictamen: RECHAZADO**\n**Motivo:** No se encontraron en disco los archivos especificados: {', '.join(missing_files)}",
            "error": "FILES_NOT_FOUND",
        }

    ref_date = datetime.now().date()
    system_prompt = DOC_SYSTEM_PROMPT_TEMPLATE.format(
        today_iso=ref_date.isoformat(),
        today_year=ref_date.year,
    )

    content_blocks: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"FECHA ACTUAL DE EVALUACIÓN: {ref_date.isoformat()}\n"
                f"INSTRUCCIÓN DEL COORDINADOR:\n"
                f"{instruction or 'Clasifica, verifica vigencia/titularidad y emite el dictamen técnico de admisión de los siguientes documentos bancarios.'}\n"
            ),
        }
    ]

    for p in valid_paths:
        content_blocks.extend(_load_file_payload(p))

    try:
        llm = get_doc_llm()
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=content_blocks),
        ])

        raw_text = extract_content_text(response).strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[-1]
            if raw_text.endswith("```"):
                raw_text = raw_text.rsplit("```", 1)[0]
        raw_text = raw_text.strip()

        parsed = json.loads(raw_text)
        docs = parsed.get("documents", [])
        llm_summary = parsed.get("summary", "")
        llm_dictamen = parsed.get("dictamen_admision")
        llm_motivo = parsed.get("motivo_dictamen")

        dictamen, motivo, rejection_reasons = _apply_deterministic_validity_checks(
            docs=docs,
            ref_date=ref_date,
            llm_dictamen=llm_dictamen,
            llm_motivo=llm_motivo,
        )

        structured_summary = _build_structured_doc_summary(
            docs=docs,
            dictamen=dictamen,
            motivo=motivo,
            llm_summary=llm_summary,
            ref_date=ref_date,
        )

        return {
            "documents": docs,
            "dictamen_admision": dictamen,
            "motivo_dictamen": motivo,
            "rejection_reasons": rejection_reasons,
            "summary": structured_summary,
            "missing_files": missing_files,
            "error": None,
        }

    except Exception as e:
        error_msg = f"Error en Doc Agent al analizar documentos: {str(e)}"
        return {
            "documents": [],
            "dictamen_admision": "OBSERVADO",
            "summary": error_msg,
            "missing_files": missing_files,
            "error": str(e),
        }


def doc_agent_node(state: dict) -> dict:
    """
    Nodo de LangGraph para el Spoke Analista Multimodal de Documentos.
    Lee 'uploaded_files' del estado compartido y entrega el inventario + dictamen en 'doc_evidence'.
    """
    files = state.get("uploaded_files") or []
    instruction = state.get("spoke_instruction") or state.get("question", "")

    result = run_doc_agent(files, instruction=instruction)
    msg_content = f"### [INVENTARIO Y CLASIFICACIÓN DE DOCUMENTOS - DOC AGENT]\n{result['summary']}"

    return {
        "evidences": {"doc_evidence": result},
        "messages": [AIMessage(content=msg_content, name="doc_agent")],
    }
