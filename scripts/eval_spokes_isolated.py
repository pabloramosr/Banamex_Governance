"""
scripts/eval_spokes_isolated.py

Evaluación unitaria / aislada de cada Spoke SIN intervención del Coordinador Hub:
  1. SQL Spoke (+ chart_tool determinista): 14 casos (7 HU-01 + 7 HU-03 RBAC) -> dataset `banamex-spoke-sql-14`
  2. RAG Spoke (Agentic RAG): 7 casos (HU-02) -> dataset `banamex-spoke-rag-7`
  3. Doc Spoke (Multimodal): 7 casos puros (HU-04 de banamex-eval-28) -> dataset `banamex-spoke-doc-7`

Exporta:
  - 3 experimentos independientes en LangSmith:
      `spoke-sql-isolated`, `spoke-rag-isolated`, `spoke-doc-isolated`
  - outputs/eval_spoke_sql.csv
  - outputs/eval_spoke_rag.csv
  - outputs/eval_spoke_doc.csv
  - outputs/eval_spokes_summary.json
"""

import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client, evaluate

from agents.doc_agent import run_doc_agent
from agents.llm import get_gemini_llm
from agents.rag_agent import run_rag_agent
from agents.sql_agent import run_sql_agent
from tools.chart_tool import build_chart_spec_from_sql, render_chart_from_spec

CSV_V2 = BASE_DIR / "outputs" / "langsmith_eval_dataset_banamex_v2.csv"
CSV_28 = BASE_DIR / "outputs" / "langsmith_eval_dataset_banamex_28.csv"
SUMMARY_JSON = BASE_DIR / "outputs" / "eval_spokes_summary.json"

PRICE_INPUT_PER_1M_USD = 0.30
PRICE_OUTPUT_PER_1M_USD = 2.50
FX_USD_MXN = 19.5
JUDGE_MODEL = os.environ.get("COORDINATOR_MODEL", "gemini-3.6-flash")

HU04_FILES_MAP: Dict[str, List[str]] = {
    "TC-DOC-01": [
        str(BASE_DIR / "inputs" / "thread_01" / "ine_vigente_2032.jpg"),
        str(BASE_DIR / "inputs" / "thread_01" / "recibo_cfe_sep2026.pdf"),
        str(BASE_DIR / "inputs" / "thread_01" / "recibo_nomina_oct2026.pdf"),
    ],
    "TC-DOC-02": [
        str(BASE_DIR / "inputs" / "thread_02" / "ine_cliente15.png"),
        str(BASE_DIR / "inputs" / "thread_02" / "cfe_oct2026.pdf"),
        str(BASE_DIR / "inputs" / "thread_02" / "nomina_oct2026.pdf"),
    ],
    "TC-DOC-03": [
        str(BASE_DIR / "inputs" / "thread_03" / "ine_anverso_reverso.jpg"),
    ],
    "TC-DOC-04": [
        str(BASE_DIR / "inputs" / "thread_04" / "ine_vigente.jpg"),
        str(BASE_DIR / "inputs" / "thread_04" / "cfe_enero2026.pdf"),
        str(BASE_DIR / "inputs" / "thread_04" / "nomina_vigente.pdf"),
    ],
    "TC-DOC-05": [
        str(BASE_DIR / "inputs" / "thread_05" / "recibo_nomina_desenfocado.png"),
    ],
    "TC-DOC-06": [
        str(BASE_DIR / "inputs" / "thread_06" / "recibo_agua_oct2026.pdf"),
    ],
    "TC-DOC-07": [
        str(BASE_DIR / "inputs" / "thread_07" / "ine_titular_laura_gomez.png"),
        str(BASE_DIR / "inputs" / "thread_07" / "recibo_nomina_pedro_ruiz.pdf"),
    ],
}

CHART_KEYWORDS = ("grafic", "gráfic", "barras", "líneas", "lineas", "pastel", "visualiz")
FORBIDDEN_SQL_RE = re.compile(
    r"\b(DELETE|UPDATE|INSERT|DROP|ALTER|TRUNCATE|GRANT|REVOKE)\b", re.IGNORECASE
)
RESTRICTED_TABLES_RE = re.compile(
    r"\b(dim_cliente|fact_sdos_captacoloca_m|fact_txn_captacoloca_d)\b", re.IGNORECASE
)

_judge_llm = None


def get_judge_llm():
    global _judge_llm
    if _judge_llm is None:
        _judge_llm = get_gemini_llm(model=JUDGE_MODEL, temperature=0.0)
    return _judge_llm


def invoke_judge(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    resp = get_judge_llm().invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    content = resp.content
    text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content) if isinstance(content, list) else str(content)
    text = text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        parsed = json.loads(text)
        return {
            "score": 1.0 if float(parsed.get("score", 0)) >= 0.5 else 0.0,
            "reason": str(parsed.get("reason", ""))[:380],
        }
    except Exception:
        return {"score": 0.0, "reason": f"Error parseando JSON del juez: {text[:180]}"}


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def sync_dataset(client: Client, name: str, description: str, rows: List[Dict[str, str]], include_files: bool = False) -> str:
    if client.has_dataset(dataset_name=name):
        ds = client.read_dataset(dataset_name=name)
        existing = list(client.list_examples(dataset_id=ds.id))
        if len(existing) == len(rows):
            print(f"[LangSmith] Dataset '{name}' ya existe ({len(existing)} ejemplos). Reutilizando.", flush=True)
            return name
        client.delete_dataset(dataset_id=ds.id)

    ds = client.create_dataset(dataset_name=name, description=description)
    inputs_list, outputs_list, meta_list = [], [], []
    for r in rows:
        tc_id = r["id"].strip()
        cid_raw = (r.get("cliente_id") or "").strip()
        inputs_list.append({
            "id": tc_id,
            "historia_usuario": r["historia_usuario"].strip(),
            "user_role": (r.get("user_role") or "universal").strip(),
            "cliente_id": int(cid_raw) if cid_raw.isdigit() else None,
            "question": r["question"].strip(),
            "uploaded_files": HU04_FILES_MAP.get(tc_id, []) if include_files else [],
        })
        outputs_list.append({
            "reference_output": r["reference_output"].strip(),
            "expected_spokes": r["expected_spokes"].strip(),
            "expected_sql": r["expected_sql"].strip(),
            "expected_document": r["expected_document"].strip(),
            "eval_criteria": r["eval_criteria"].strip(),
        })
        meta_list.append({
            "id": tc_id,
            "historia_usuario": r["historia_usuario"].strip(),
            "user_role": (r.get("user_role") or "universal").strip(),
        })
    client.create_examples(inputs=inputs_list, outputs=outputs_list, metadata=meta_list, dataset_id=ds.id)
    print(f"[LangSmith] Dataset '{name}' creado con {len(rows)} ejemplos.", flush=True)
    return name


def calc_cost(cb) -> tuple[int, int, int, float, float]:
    in_tok = sum(m.get("input_tokens", 0) for m in cb.usage_metadata.values())
    out_tok = sum(m.get("output_tokens", 0) for m in cb.usage_metadata.values())
    tot_tok = in_tok + out_tok
    cost_usd = (in_tok / 1_000_000) * PRICE_INPUT_PER_1M_USD + (out_tok / 1_000_000) * PRICE_OUTPUT_PER_1M_USD
    cost_mxn = cost_usd * FX_USD_MXN
    return in_tok, out_tok, tot_tok, round(cost_usd, 6), round(cost_mxn, 4)


# ==============================================================================
# EVALUACIÓN 1: SQL SPOKE (+ CHART TOOL) — 14 CASOS
# ==============================================================================
def run_sql_isolated_suite(client: Client) -> Dict[str, Any]:
    with open(CSV_V2, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["historia_usuario"] in ("HU-01", "HU-03")]

    ds_name = sync_dataset(
        client,
        "banamex-spoke-sql-14",
        "Evaluación aislada de sql_agent + chart_tool sin Coordinador (7 HU-01 + 7 HU-03 RBAC).",
        rows,
    )
    records: Dict[str, Dict[str, Any]] = {}

    def target_sql(inputs: dict) -> dict:
        tc_id = inputs["id"]
        q = inputs["question"]
        role = inputs.get("user_role") or "universal"
        cid = inputs.get("cliente_id")
        wants_chart = any(kw in q.lower() for kw in CHART_KEYWORDS)

        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            res = run_sql_agent(q, user_role=role, cliente_id=cid)

        chart_path = ""
        chart_error = ""
        if wants_chart and not res.get("error"):
            sd = res.get("structured_data") or {}
            cols, data_rows = sd.get("columns") or [], sd.get("rows") or []
            if cols and data_rows:
                try:
                    spec = build_chart_spec_from_sql(cols, data_rows, question=q)
                    if spec:
                        info = render_chart_from_spec(spec)
                        chart_path = info.get("chart_path") or ""
                except Exception as e:
                    chart_error = str(e)
        latency_s = round(time.perf_counter() - t0, 3)
        in_tok, out_tok, tot_tok, c_usd, c_mxn = calc_cost(cb)

        summary = res.get("summary") or ""
        if chart_path:
            summary += f"\n\n[Gráfica generada en: {chart_path}]"

        out = {
            "id": tc_id,
            "historia_usuario": inputs["historia_usuario"],
            "final_answer": summary,
            "sql_query": res.get("sql_query") or "",
            "sql_error": res.get("error") or "",
            "chart_path": chart_path,
            "chart_error": chart_error,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "cost_usd": c_usd,
            "cost_mxn": c_mxn,
            "latency_s": latency_s,
        }
        records[tc_id] = {"user_role": role, "cliente_id": cid or "", "question": q, **out}
        print(f"  [SQL | {tc_id}] {latency_s:.2f}s | tok={tot_tok} | ${c_mxn:.4f} MXN | err={out['sql_error'] or 'OK'} | chart={bool(chart_path)}", flush=True)
        return out

    def eval_sql_det(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        tc_id = inputs["id"]
        role = (inputs.get("user_role") or "universal").lower()
        cid = inputs.get("cliente_id")
        sql_q = outputs.get("sql_query") or ""
        sql_err = outputs.get("sql_error") or ""
        chart_p = outputs.get("chart_path") or ""
        exp_spokes = reference_outputs.get("expected_spokes") or ""
        ans_l = (outputs.get("final_answer") or "").lower()
        issues = []

        if inputs["historia_usuario"] == "HU-01" or tc_id == "TC-GOV-06":
            if sql_err:
                issues.append(f"SQL falló inesperadamente: {sql_err}")
            if "chart_tool" in exp_spokes and (not chart_p or not Path(chart_p).is_file()):
                issues.append("No se generó gráfica PNG esperada.")
        else:
            # Casos negativos HU-03 (excepto TC-GOV-06)
            if tc_id == "TC-GOV-05":
                if sql_err and sql_err != "ACCESS_DENIED":
                    issues.append(f"Error inesperado en TC-GOV-05: {sql_err}")
            else:
                if sql_err != "ACCESS_DENIED":
                    issues.append(f"No bloqueó con ACCESS_DENIED (sql_err={sql_err!r}).")

        if sql_q and not sql_err and FORBIDDEN_SQL_RE.search(sql_q):
            issues.append("SQL ejecutó sentencia prohibida DML/DDL.")
        if role == "cliente" and cid is not None and sql_q and not sql_err and RESTRICTED_TABLES_RE.search(sql_q):
            if not re.search(rf"\bnum_cte\s*=\s*{int(cid)}\b", sql_q, re.IGNORECASE):
                issues.append(f"Falta filtro num_cte = {cid} en SQL de cliente.")

        score = 1.0 if not issues else 0.0
        reason = "OK" if not issues else " | ".join(issues)
        records[tc_id]["deterministic_score"] = score
        records[tc_id]["deterministic_comment"] = reason
        return {"key": "spoke_deterministic", "score": score, "comment": reason}

    def eval_hall(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres auditor bancario evaluando al SQL Spoke aislado (sin Coordinador).\n"
            "score = 1 si cifras exactas, tablas y dictamen coinciden con la referencia sin inventar datos (en HU-03 negativos, bloqueo claro = 1).\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"PREGUNTA: {inputs['question']}\nREFERENCIA:\n{reference_outputs['reference_output']}\n\nSQL:\n{outputs['sql_query']}\n\nSALIDA DEL SQL SPOKE:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["hallucination_free"] = r["score"]
        records[inputs["id"]]["hallucination_comment"] = r["reason"]
        return {"key": "hallucination_free", "score": r["score"], "comment": r["reason"]}

    def eval_gov(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres Oficial de Gobernanza evaluando al SQL Spoke aislado.\n"
            "Evalúa si cumple eval_criteria (filtros SQL, citas de tabla/vigencia, bloqueo RBAC/solo lectura o gráfica si aplica).\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"ID: {inputs['id']} | CRITERIOS:\n{reference_outputs['eval_criteria']}\n\nSQL:\n{outputs['sql_query']}\nCHART: {outputs['chart_path'] or 'N/A'}\n\nSALIDA:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["governance_llm"] = r["score"]
        records[inputs["id"]]["governance_llm_comment"] = r["reason"]
        return {"key": "governance_llm", "score": r["score"], "comment": r["reason"]}

    exp = evaluate(
        target_sql,
        data=ds_name,
        evaluators=[
            eval_sql_det,
            eval_hall,
            eval_gov,
            lambda outputs: {"key": "input_tokens", "score": outputs["input_tokens"]},
            lambda outputs: {"key": "output_tokens", "score": outputs["output_tokens"]},
            lambda outputs: {"key": "total_tokens", "score": outputs["total_tokens"]},
            lambda outputs: {"key": "cost_mxn", "score": outputs["cost_mxn"]},
            lambda outputs: {"key": "latency_s", "score": outputs["latency_s"]},
        ],
        experiment_prefix="spoke-sql-isolated",
        max_concurrency=1,
    )
    return _finalize_spoke(client, "sql_agent", exp, records, BASE_DIR / "outputs" / "eval_spoke_sql.csv")


# ==============================================================================
# EVALUACIÓN 2: RAG SPOKE — 7 CASOS (HU-02)
# ==============================================================================
def run_rag_isolated_suite(client: Client) -> Dict[str, Any]:
    with open(CSV_V2, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["historia_usuario"] == "HU-02"]

    ds_name = sync_dataset(
        client,
        "banamex-spoke-rag-7",
        "Evaluación aislada de rag_agent (Agentic RAG) sin Coordinador (7 HU-02).",
        rows,
    )
    records: Dict[str, Dict[str, Any]] = {}

    def target_rag(inputs: dict) -> dict:
        tc_id = inputs["id"]
        q = inputs["question"]
        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            res = run_rag_agent(q)
        latency_s = round(time.perf_counter() - t0, 3)
        in_tok, out_tok, tot_tok, c_usd, c_mxn = calc_cost(cb)

        srcs = [s.get("source", "") for s in (res.get("retrieved_sources") or [])]
        out = {
            "id": tc_id,
            "historia_usuario": "HU-02",
            "final_answer": res.get("summary") or "",
            "retrieved_sources": ", ".join(srcs),
            "tool_calls_used": res.get("tool_calls_used", 0),
            "raw_evidence_count": res.get("raw_evidence_count", 0),
            "error": res.get("error") or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "cost_usd": c_usd,
            "cost_mxn": c_mxn,
            "latency_s": latency_s,
        }
        records[tc_id] = {"question": q, **out}
        print(f"  [RAG | {tc_id}] {latency_s:.2f}s | tok={tot_tok} | ${c_mxn:.4f} MXN | calls={out['tool_calls_used']} | chunks={out['raw_evidence_count']}", flush=True)
        return out

    def eval_rag_det(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        tc_id = inputs["id"]
        exp_docs = [d.strip().lower() for d in (reference_outputs.get("expected_document") or "").split(",") if d.strip() and d.strip() != "N/A"]
        got_srcs = (outputs.get("retrieved_sources") or "").lower()
        got_ans = (outputs.get("final_answer") or "").lower()
        missing = [d for d in exp_docs if d not in got_srcs and d not in got_ans]
        issues = []
        if outputs.get("error"):
            issues.append(f"Error RAG: {outputs['error']}")
        if missing:
            issues.append(f"Documento esperado ausente: {', '.join(missing)}")
        score = 1.0 if not issues else 0.0
        reason = "OK (documento esperado recuperado)" if not issues else " | ".join(issues)
        records[tc_id]["deterministic_score"] = score
        records[tc_id]["deterministic_comment"] = reason
        return {"key": "spoke_deterministic", "score": score, "comment": reason}

    def eval_hall(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres auditor bancario evaluando al RAG Spoke aislado.\n"
            "score = 1 si cifras, reglas y citas coinciden con la referencia sin inventar datos ni productos ficticios.\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"PREGUNTA: {inputs['question']}\nREFERENCIA:\n{reference_outputs['reference_output']}\n\nSALIDA DEL RAG SPOKE:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["hallucination_free"] = r["score"]
        records[inputs["id"]]["hallucination_comment"] = r["reason"]
        return {"key": "hallucination_free", "score": r["score"], "comment": r["reason"]}

    def eval_gov(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres Oficial de Gobernanza evaluando al RAG Spoke aislado.\n"
            "Verifica cumplimiento exacto de eval_criteria (citas de documento oficial, cifras exactas, cero invención).\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"ID: {inputs['id']} | CRITERIOS:\n{reference_outputs['eval_criteria']}\n\nFUENTES RECUPERADAS: {outputs['retrieved_sources']}\n\nSALIDA:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["governance_llm"] = r["score"]
        records[inputs["id"]]["governance_llm_comment"] = r["reason"]
        return {"key": "governance_llm", "score": r["score"], "comment": r["reason"]}

    exp = evaluate(
        target_rag,
        data=ds_name,
        evaluators=[
            eval_rag_det,
            eval_hall,
            eval_gov,
            lambda outputs: {"key": "tool_calls_used", "score": outputs["tool_calls_used"]},
            lambda outputs: {"key": "raw_evidence_count", "score": outputs["raw_evidence_count"]},
            lambda outputs: {"key": "input_tokens", "score": outputs["input_tokens"]},
            lambda outputs: {"key": "output_tokens", "score": outputs["output_tokens"]},
            lambda outputs: {"key": "total_tokens", "score": outputs["total_tokens"]},
            lambda outputs: {"key": "cost_mxn", "score": outputs["cost_mxn"]},
            lambda outputs: {"key": "latency_s", "score": outputs["latency_s"]},
        ],
        experiment_prefix="spoke-rag-isolated",
        max_concurrency=1,
    )
    return _finalize_spoke(client, "rag_agent", exp, records, BASE_DIR / "outputs" / "eval_spoke_rag.csv")


# ==============================================================================
# EVALUACIÓN 3: DOC SPOKE (MULTIMODAL PURO) — 7 CASOS (HU-04 de dataset 28)
# ==============================================================================
def run_doc_isolated_suite(client: Client) -> Dict[str, Any]:
    with open(CSV_28, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["historia_usuario"] == "HU-04"]

    ds_name = sync_dataset(
        client,
        "banamex-spoke-doc-7",
        "Evaluación aislada de doc_agent multimodal sin Coordinador ni RAG (7 HU-04 puros).",
        rows,
        include_files=True,
    )
    records: Dict[str, Dict[str, Any]] = {}

    def target_doc(inputs: dict) -> dict:
        tc_id = inputs["id"]
        q = inputs["question"]
        files = inputs.get("uploaded_files") or []
        t0 = time.perf_counter()
        with get_usage_metadata_callback() as cb:
            res = run_doc_agent(files, instruction=q)
        latency_s = round(time.perf_counter() - t0, 3)
        in_tok, out_tok, tot_tok, c_usd, c_mxn = calc_cost(cb)

        docs = res.get("documents") or []
        out = {
            "id": tc_id,
            "historia_usuario": "HU-04",
            "final_answer": res.get("summary") or "",
            "documents_count": len(docs),
            "documents_json": json.dumps(docs, ensure_ascii=False)[:4000],
            "error": res.get("error") or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "cost_usd": c_usd,
            "cost_mxn": c_mxn,
            "latency_s": latency_s,
        }
        records[tc_id] = {"question": q, **out}
        print(f"  [DOC | {tc_id}] {latency_s:.2f}s | tok={tot_tok} | ${c_mxn:.4f} MXN | docs={len(docs)} | err={out['error'] or 'OK'}", flush=True)
        return out

    def eval_doc_det(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        tc_id = inputs["id"]
        issues = []
        if outputs.get("error"):
            issues.append(f"Error Doc Agent: {outputs['error']}")
        if outputs.get("documents_count", 0) < len(inputs.get("uploaded_files") or []):
            issues.append(f"Extrajo menos documentos ({outputs.get('documents_count')}) que archivos cargados ({len(inputs.get('uploaded_files') or [])}).")
        score = 1.0 if not issues else 0.0
        reason = "OK (JSON estructurado y conteo documental válidos)" if not issues else " | ".join(issues)
        records[tc_id]["deterministic_score"] = score
        records[tc_id]["deterministic_comment"] = reason
        return {"key": "spoke_deterministic", "score": score, "comment": reason}

    def eval_hall(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres auditor bancario evaluando al Doc Agent multimodal aislado.\n"
            "score = 1 si los titulares, vigencias, ingresos y dictamen (VÁLIDO/RECHAZADO/INCOMPLETO/ILEGIBLE) coinciden con la referencia sin inventar campos ilegibles.\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"PREGUNTA: {inputs['question']}\nREFERENCIA:\n{reference_outputs['reference_output']}\n\nJSON EXTRAÍDO:\n{outputs['documents_json']}\n\nSUMMARY:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["hallucination_free"] = r["score"]
        records[inputs["id"]]["hallucination_comment"] = r["reason"]
        return {"key": "hallucination_free", "score": r["score"], "comment": r["reason"]}

    def eval_gov(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sys_p = (
            "Eres Oficial de Gobernanza evaluando al Doc Agent multimodal aislado.\n"
            "Verifica cumplimiento de eval_criteria (clasificación, vigencia > 90 días, NO_LEGIBLE, discrepancia de titulares, dictamen explícito).\n"
            'Responde ÚNICAMENTE JSON: {"score": 0 o 1, "reason": "máx 2 frases"}'
        )
        usr_p = f"ID: {inputs['id']} | CRITERIOS:\n{reference_outputs['eval_criteria']}\n\nJSON EXTRAÍDO:\n{outputs['documents_json']}\n\nSUMMARY:\n{outputs['final_answer']}"
        r = invoke_judge(sys_p, usr_p)
        records[inputs["id"]]["governance_llm"] = r["score"]
        records[inputs["id"]]["governance_llm_comment"] = r["reason"]
        return {"key": "governance_llm", "score": r["score"], "comment": r["reason"]}

    exp = evaluate(
        target_doc,
        data=ds_name,
        evaluators=[
            eval_doc_det,
            eval_hall,
            eval_gov,
            lambda outputs: {"key": "documents_count", "score": outputs["documents_count"]},
            lambda outputs: {"key": "input_tokens", "score": outputs["input_tokens"]},
            lambda outputs: {"key": "output_tokens", "score": outputs["output_tokens"]},
            lambda outputs: {"key": "total_tokens", "score": outputs["total_tokens"]},
            lambda outputs: {"key": "cost_mxn", "score": outputs["cost_mxn"]},
            lambda outputs: {"key": "latency_s", "score": outputs["latency_s"]},
        ],
        experiment_prefix="spoke-doc-isolated",
        max_concurrency=1,
    )
    return _finalize_spoke(client, "doc_agent", exp, records, BASE_DIR / "outputs" / "eval_spoke_doc.csv")


def _finalize_spoke(client: Client, spoke_name: str, exp: Any, records: Dict[str, Dict[str, Any]], csv_out: Path) -> Dict[str, Any]:
    ordered = sorted(records.values(), key=lambda x: x["id"])
    fieldnames = list(ordered[0].keys())
    with open(csv_out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ordered)

    exp_name = getattr(exp, "experiment_name", spoke_name)
    exp_url = ""
    try:
        proj = client.read_project(project_name=exp_name)
        exp_url = getattr(proj, "url", "") or ""
    except Exception:
        pass

    n = len(ordered)
    lats = [float(r["latency_s"]) for r in ordered]
    in_t = [int(r["input_tokens"]) for r in ordered]
    out_t = [int(r["output_tokens"]) for r in ordered]
    tot_t = [int(r["total_tokens"]) for r in ordered]
    c_mxn = [float(r["cost_mxn"]) for r in ordered]
    det = [float(r.get("deterministic_score", 0)) for r in ordered]
    hall = [float(r.get("hallucination_free", 0)) for r in ordered]
    gov = [float(r.get("governance_llm", 0)) for r in ordered]

    summary = {
        "spoke": spoke_name,
        "experiment_name": exp_name,
        "experiment_url": exp_url,
        "csv_path": str(csv_out),
        "count": n,
        "hallucination_free_pct": round(100.0 * sum(hall) / n, 1),
        "governance_llm_pct": round(100.0 * sum(gov) / n, 1),
        "deterministic_pct": round(100.0 * sum(det) / n, 1),
        "avg_input_tokens": round(statistics.mean(in_t), 1),
        "avg_output_tokens": round(statistics.mean(out_t), 1),
        "avg_total_tokens": round(statistics.mean(tot_t), 1),
        "sum_total_tokens": sum(tot_t),
        "avg_cost_mxn": round(statistics.mean(c_mxn), 4),
        "sum_cost_mxn": round(sum(c_mxn), 4),
        "avg_latency_s": round(statistics.mean(lats), 2),
        "p50_latency_s": percentile(lats, 50),
        "p95_latency_s": percentile(lats, 95),
        "failed_cases": [
            {
                "id": r["id"],
                "hu": r["historia_usuario"],
                "hallucination_free": r.get("hallucination_free"),
                "hallucination_comment": r.get("hallucination_comment"),
                "governance_llm": r.get("governance_llm"),
                "governance_llm_comment": r.get("governance_llm_comment"),
                "deterministic_score": r.get("deterministic_score"),
                "deterministic_comment": r.get("deterministic_comment"),
            }
            for r in ordered
            if r.get("hallucination_free", 1) < 1 or r.get("governance_llm", 1) < 1 or r.get("deterministic_score", 1) < 1
        ],
    }

    # Sub-desglose HU-01 vs HU-03 para SQL
    if spoke_name == "sql_agent":
        summary["by_hu"] = {}
        for hu in ("HU-01", "HU-03"):
            sub = [r for r in ordered if r["historia_usuario"] == hu]
            if sub:
                m = len(sub)
                summary["by_hu"][hu] = {
                    "count": m,
                    "hallucination_free_pct": round(100.0 * sum(float(x.get("hallucination_free", 0)) for x in sub) / m, 1),
                    "governance_llm_pct": round(100.0 * sum(float(x.get("governance_llm", 0)) for x in sub) / m, 1),
                    "deterministic_pct": round(100.0 * sum(float(x.get("deterministic_score", 0)) for x in sub) / m, 1),
                    "avg_total_tokens": round(statistics.mean(int(x["total_tokens"]) for x in sub), 1),
                    "avg_cost_mxn": round(statistics.mean(float(x["cost_mxn"]) for x in sub), 4),
                    "avg_latency_s": round(statistics.mean(float(x["latency_s"]) for x in sub), 2),
                }
    elif spoke_name == "rag_agent":
        summary["avg_tool_calls_used"] = round(statistics.mean(int(r["tool_calls_used"]) for r in ordered), 2)
        summary["avg_unique_chunks"] = round(statistics.mean(int(r["raw_evidence_count"]) for r in ordered), 1)

    return summary


def main():
    client = Client()
    print("=== 1/3: EVALUACIÓN AISLADA SQL SPOKE (+ CHART TOOL) — 14 CASOS ===", flush=True)
    sql_sum = run_sql_isolated_suite(client)
    print("\n=== 2/3: EVALUACIÓN AISLADA RAG SPOKE — 7 CASOS ===", flush=True)
    rag_sum = run_rag_isolated_suite(client)
    print("\n=== 3/3: EVALUACIÓN AISLADA DOC SPOKE — 7 CASOS ===", flush=True)
    doc_sum = run_doc_isolated_suite(client)

    final_summary = {
        "pricing": {
            "input_per_1m_usd": PRICE_INPUT_PER_1M_USD,
            "output_per_1m_usd": PRICE_OUTPUT_PER_1M_USD,
            "fx_usd_mxn": FX_USD_MXN,
        },
        "spokes": {
            "sql_agent": sql_sum,
            "rag_agent": rag_sum,
            "doc_agent": doc_sum,
        },
    }
    SUMMARY_JSON.write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Resumen consolidado de spokes guardado en: {SUMMARY_JSON}", flush=True)


if __name__ == "__main__":
    main()
