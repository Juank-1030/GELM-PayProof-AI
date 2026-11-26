"""
Microservicio FastAPI de GELM-PayProof-AI para ejecución y pruebas locales en Docker.

Orquesta TODOS los modelos de forma fusionada O comparativa individual, operando en vivo
sobre cualquier CSV cargado por el usuario (sin importar orden de columnas, delimitador
ni líneas de preámbulo como 'Generado automáticamente'):
  1. Motor RAG (Encoder `intfloat/multilingual-e5-small`) sobre `data/policies/*.md`
  2. Clasificador SecureDB LoRA (`artifacts/kev_lora_securedb/`) reentrenado sobre `data/risk_dataset.jsonl`
  3. Red Neuronal PyTorch (`CreditRiskMLP`, `artifacts/credit_mlp.pt`) sobre `data/credit/` y CSV crediticios
  4. LLM Generativo Decoder (`Qwen/Qwen2.5-0.5B-Instruct`) con control de temperatura τ
  5. Workspace Dinámico de CSV (`csv_workspace.py`) tolerante a errores tipográficos y control por roles
  + Validador Visual (`kev_vision.py`) y Auditoría en Grafo (`neo4j_monitor.py`)
"""

from __future__ import annotations

import csv
import gc
import io
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app.credit_mlp import CreditRiskMLP, load_checkpoint, normalize_credit_features
from app.csv_advisor import compute_csv_diagnostics, run_safe_sql_query
from app.csv_workspace import DynamicCSVWorkspace, _norm
from app.kev_classifier import KevGovernanceClassifier, load_governance_artifact
from app.kev_vision import MultimodalReceiptValidator, generate_sample_receipts
from app.llm_explainer import BankingLLMExplainer
from app.neo4j_monitor import AuditEvent, Neo4jMonitoringClient
from app.rag_engine import BankingRAGEngine

SERVICE_ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = SERVICE_ROOT / "data" / "policies"
CREDIT_DATA_DIR = SERVICE_ROOT / "data" / "credit"
DEMO_EMPLOYEES_CSV = SERVICE_ROOT / "data" / "empleados_demo.csv"
ARTIFACTS_DIR = SERVICE_ROOT / "artifacts"


class OperationRequest(BaseModel):
    user_id: str = Field(default="analista_04")
    user_role: str = Field(default="Operador N1")
    action: str = Field(..., min_length=3)
    mode: Literal["fusion", "compare_all", "fast_instant", "only_rag", "only_lora", "only_llm"] = Field(default="fusion")
    temperature: float = Field(default=0.15, gt=0.0, le=2.0)
    top_k_rag: int = Field(default=3, ge=1, le=6)
    comment: str = Field(default="")
    confirm_critical: bool = Field(default=False)
    persist_changes: bool = Field(default=True)
    log_to_neo4j: bool = Field(default=True)


class CsvLoadRequest(BaseModel):
    csv_text: str = Field(..., min_length=5)
    filename: str = Field(default="empleados_custom.csv")


class CsvApproveRequest(BaseModel):
    change_id: str
    approver_id: str = Field(default="admin_01")
    approver_role: str = Field(default="Administrador N3")
    comment: str = Field(..., min_length=1)
    confirm_critical: bool = Field(default=False)


class CsvSwitchVersionRequest(BaseModel):
    target: Literal["previous", "original"]


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=8)


class PolicyUploadRequest(BaseModel):
    filename: str = Field(..., min_length=3)
    content: str = Field(..., min_length=20)


class SafeSqlRequest(BaseModel):
    sql: str = Field(..., min_length=8)


class TemperatureCompareRequest(BaseModel):
    query: str = Field(..., min_length=3)
    low_tau: float = Field(default=0.15, gt=0.0, le=1.0)
    high_tau: float = Field(default=1.10, gt=0.3, le=2.0)


class CreditPredictRequest(BaseModel):
    credit_score: int = Field(..., ge=300, le=850)
    monthly_income: float = Field(..., gt=0)
    monthly_debt: float = Field(..., ge=0)
    dti_ratio: float = Field(..., ge=0.0, le=2.0)
    loan_amount: float = Field(..., gt=0)
    loan_term_months: int = Field(..., ge=1, le=120)
    monthly_payment: float = Field(..., ge=0)
    affordability_ratio: float = Field(..., ge=0.0, le=2.0)
    credit_utilization: float = Field(..., ge=0.0, le=1.0)
    on_time_payment_ratio: float = Field(..., ge=0.0, le=1.0)
    history_length_months: int = Field(..., ge=0, le=600)
    kyc_verified: int = Field(default=1, ge=0, le=1)


class CreditCsvRequest(BaseModel):
    csv_text: str = Field(..., min_length=10)
    log_to_neo4j: bool = Field(default=False)


class ServiceState:
    """Contenedor de estado optimizado con backbone compartido (cero recargas de disco) y CSV dinámico."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.rag: BankingRAGEngine | None = None
        self.rag_info: dict[str, Any] = {}
        self.governance: KevGovernanceClassifier | None = None
        self.governance_mode: str = "uninitialized"
        self.explainer: BankingLLMExplainer | None = None
        self.shared_backbone_active: bool = False
        self.credit_model: CreditRiskMLP | None = None
        self.credit_mode: str = "uninitialized"
        self.monitor: Neo4jMonitoringClient | None = None
        self.csv_ws = DynamicCSVWorkspace()
        if DEMO_EMPLOYEES_CSV.exists():
            self.csv_ws.load_csv(DEMO_EMPLOYEES_CSV.read_text(encoding="utf-8"), filename=DEMO_EMPLOYEES_CSV.name)

    def low_memory_mode(self) -> bool:
        if self.shared_backbone_active:
            return False
        return os.getenv("LOW_MEMORY_MODE", "false").lower() == "true"

    def release_governance(self) -> None:
        if self.governance is not None and not self.shared_backbone_active:
            self.governance = None
            gc.collect()

    def release_explainer(self) -> None:
        if self.explainer is not None and not self.shared_backbone_active:
            self.explainer = None
            gc.collect()

    def ensure_rag(self) -> None:
        with self._lock:
            if self.rag is None:
                rag_backend = os.getenv("RAG_BACKEND", "transformer")
                rag_model = os.getenv("RAG_MODEL_NAME", "intfloat/multilingual-e5-small")
                print(f"[Init 1/4] Cargando Motor RAG ({rag_backend}: {rag_model}) sobre data/policies/...", flush=True)
                self.rag = BankingRAGEngine(
                    policies_dir=POLICIES_DIR,
                    backend=rag_backend,  # type: ignore[arg-type]
                    model_name=rag_model,
                )
                self.rag_info = self.rag.build_index()
                print(f"[Init 1/4] RAG listo ({self.rag_info['num_chunks']} fragmentos).", flush=True)

    def ensure_credit_model(self) -> None:
        with self._lock:
            if self.credit_model is None:
                ckpt = Path(os.getenv("CREDIT_CKPT_PATH", str(ARTIFACTS_DIR / "credit_mlp.pt")))
                if ckpt.exists():
                    print(f"[Init 2/4] Cargando CreditRiskMLP entrenado desde {ckpt}...", flush=True)
                    self.credit_model = load_checkpoint(ckpt)
                    self.credit_mode = "checkpoint_colab"
                else:
                    print("[Init 2/4] Entrenando CreditRiskMLP desde cero sobre data/credit/ (~3s)...", flush=True)
                    from training.train_credit_mlp import load_credit_split, train_single_run

                    x_tr, y_tr = load_credit_split(CREDIT_DATA_DIR / "credit_train.jsonl")
                    x_va, y_va = load_credit_split(CREDIT_DATA_DIR / "credit_val.jsonl")
                    self.credit_model, _ = train_single_run(x_tr, y_tr, x_va, y_va, learning_rate=0.05, epochs=40)
                    self.credit_mode = "trained_on_startup"
                print(f"[Init 2/4] CreditRiskMLP listo ({self.credit_mode}).", flush=True)

    def _can_share_qwen_backbone(self, lora_dir: Path, llm_backend: str, llm_model: str) -> bool:
        meta_path = lora_dir / "governance_meta.json"
        if llm_backend != "transformers" or not (meta_path.exists() and (lora_dir / "lora_adapter").exists()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return str(meta.get("base_model_name", "")) == llm_model
        except Exception:
            return False

    def ensure_governance(self) -> None:
        with self._lock:
            if self.governance is None:
                lora_dir = Path(os.getenv("LORA_ARTIFACT_DIR", str(ARTIFACTS_DIR / "kev_lora_securedb")))
                llm_backend = os.getenv("LLM_BACKEND", "transformers")
                llm_model = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
                if (lora_dir / "governance_meta.json").exists() and (lora_dir / "lora_adapter").exists():
                    can_share = self._can_share_qwen_backbone(lora_dir, llm_backend, llm_model)
                    if not can_share and self.low_memory_mode():
                        self.release_explainer()
                    print(
                        f"[Init 3/4] Cargando Modelo LoRA entrenado (bfloat16, backbone_compartido={can_share}) desde {lora_dir}...",
                        flush=True,
                    )
                    self.governance = load_governance_artifact(lora_dir, share_causal_lm=can_share)
                    self.governance_mode = "lora_finetuned"
                    if can_share and self.governance.shared_causal_lm is not None:
                        self.explainer = BankingLLMExplainer(
                            model_name=llm_model,
                            backend="transformers",
                            shared_model=self.governance.shared_causal_lm,
                            shared_tokenizer=self.governance.tokenizer,
                            adapter_controller=self.governance.peft_backbone,
                        )
                        self.shared_backbone_active = True
                        print("[Init 3+4/4] Backbone unificado listo: LoRA + LLM Decoder comparten RAM (0s de recarga).", flush=True)
                else:
                    print("[Init 3/4] Usando respaldo heurístico SecureDB (sin artifacts/kev_lora_securedb).", flush=True)
                    self.governance = KevGovernanceClassifier()
                    self.governance_mode = "heuristic_fallback"
                print(f"[Init 3/4] Clasificador SecureDB listo ({self.governance_mode}).", flush=True)

    def ensure_explainer(self) -> None:
        with self._lock:
            if self.explainer is None:
                lora_dir = Path(os.getenv("LORA_ARTIFACT_DIR", str(ARTIFACTS_DIR / "kev_lora_securedb")))
                llm_backend = os.getenv("LLM_BACKEND", "transformers")
                llm_model = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
                if self._can_share_qwen_backbone(lora_dir, llm_backend, llm_model):
                    self.ensure_governance()
                    return
                if self.low_memory_mode():
                    self.release_governance()
                print(f"[Init 4/4] Cargando LLM Generativo Decoder (bfloat16: {llm_backend}: {llm_model})...", flush=True)
                self.explainer = BankingLLMExplainer(
                    model_name=llm_model,
                    backend=llm_backend,  # type: ignore[arg-type]
                )
                print("[Init 4/4] LLM Generativo listo.", flush=True)

    def ensure_monitor(self) -> None:
        with self._lock:
            if self.monitor is None:
                auto_neo4j = os.getenv("NEO4J_AUTO_CONNECT", "true").lower() == "true"
                self.monitor = Neo4jMonitoringClient(auto_connect=auto_neo4j)

    def ensure_initialized(self) -> None:
        self.ensure_rag()
        self.ensure_credit_model()
        self.ensure_monitor()

    def warm_all_models(self) -> None:
        try:
            self.ensure_initialized()
            self.ensure_governance()
            self.ensure_explainer()
        except Exception as exc:
            print(f"[Warmup] Aviso durante precarga: {exc}", flush=True)


state = ServiceState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("LLM_BACKEND", "transformers") == "transformers" and os.getenv("RAG_BACKEND", "transformer") == "transformer":
        threading.Thread(target=state.warm_all_models, daemon=True).start()
    yield


app = FastAPI(
    title="GELM-PayProof-AI — Local Hybrid GenAI & Dynamic CSV Service",
    description="Microservicio local Dockerizado con carga libre de CSV, comparación individual de modelos y fusión híbrida rápida.",
    version="1.4.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    state.ensure_initialized()
    assert state.monitor is not None
    lora_dir = Path(os.getenv("LORA_ARTIFACT_DIR", str(ARTIFACTS_DIR / "kev_lora_securedb")))
    lora_present = (lora_dir / "governance_meta.json").exists() and (lora_dir / "lora_adapter").exists()
    gov_mode = "lora_finetuned" if lora_present else "heuristic_fallback"
    llm_model = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
    llm_backend = os.getenv("LLM_BACKEND", "transformers")
    return {
        "status": "ok",
        "low_memory_mode": state.low_memory_mode(),
        "active_csv": {
            "filename": state.csv_ws.filename,
            "preamble_title": state.csv_ws.preamble_title,
            "total_rows": len(state.csv_ws.rows),
            "columns": state.csv_ws.columns,
            "detected_columns": state.csv_ws.column_map,
        },
        "models": {
            "1_rag_encoder": {
                "backend": state.rag_info.get("backend"),
                "source_data": "ai-service/data/policies/*.md (6 políticas normativas)",
                "chunks_indexed": state.rag_info.get("num_chunks"),
            },
            "2_securedb_lora": {
                "mode": gov_mode,
                "artifact_detected": lora_present,
                "source_data": "ai-service/data/risk_dataset.jsonl (1,020 casos SecureDB)",
            },
            "3_credit_mlp_pytorch": {
                "mode": state.credit_mode,
                "loaded": state.credit_model is not None,
                "source_data": "ai-service/data/credit/credit_risk_dataset.jsonl + carga CSV",
            },
            "4_generative_decoder": {
                "backend": llm_backend,
                "model": llm_model,
            },
        },
        "governance_mode": gov_mode,
        "credit_mlp_loaded": state.credit_model is not None,
        "llm_model": llm_model,
        "neo4j_connected": state.monitor.connected,
    }


# ---------- Endpoints de CSV Dinámico ----------

@app.get("/v1/csv/current")
def get_current_csv() -> dict[str, Any]:
    return state.csv_ws.get_state_summary(preview_limit=6)


@app.get("/v1/csv/all")
def get_all_csv_rows(version: Literal["current", "original", "diff", "download_preview"] = "current") -> dict[str, Any]:
    return state.csv_ws.get_all_rows(version=version)


@app.post("/v1/csv/switch-version")
def switch_csv_version(req: CsvSwitchVersionRequest) -> dict[str, Any]:
    try:
        return state.csv_ws.switch_version(req.target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/csv/commit-ephemeral")
def commit_ephemeral_csv() -> dict[str, Any]:
    try:
        return state.csv_ws.commit_ephemeral()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/v1/csv/sample-employees")
def get_sample_employees_csv() -> dict[str, str]:
    if not DEMO_EMPLOYEES_CSV.exists():
        raise HTTPException(status_code=404, detail="No se encontró empleados_demo.csv")
    return {"filename": DEMO_EMPLOYEES_CSV.name, "csv_text": DEMO_EMPLOYEES_CSV.read_text(encoding="utf-8")}


@app.post("/v1/csv/load")
def load_custom_csv(req: CsvLoadRequest) -> dict[str, Any]:
    try:
        return state.csv_ws.load_csv(req.csv_text, filename=req.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/v1/csv/download", response_class=PlainTextResponse)
def download_current_csv(version: Literal["current", "original", "download_preview"] = "current") -> PlainTextResponse:
    content = state.csv_ws.export_csv(version=version)
    prefix = "original" if version == "original" else "modificado"
    headers = {"Content-Disposition": f'attachment; filename="{prefix}_{state.csv_ws.filename or "datos.csv"}"'}
    return PlainTextResponse(content=content, media_type="text/csv; charset=utf-8", headers=headers)


@app.post("/v1/csv/approve")
def approve_pending_csv_change(req: CsvApproveRequest) -> dict[str, Any]:
    try:
        res = state.csv_ws.approve_pending(
            change_id=req.change_id,
            approver_id=req.approver_id,
            approver_role=req.approver_role,
            comment=req.comment,
            confirm_critical=req.confirm_critical,
        )
        return {**res, "csv_state": state.csv_ws.get_state_summary(preview_limit=6)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/v1/csv/diagnostics")
def get_csv_diagnostics(area: str | None = None, city: str | None = None) -> dict[str, Any]:
    return compute_csv_diagnostics(state.csv_ws, area_filter=area, city_filter=city)


@app.post("/v1/csv/sql")
def execute_safe_csv_sql(req: SafeSqlRequest) -> dict[str, Any]:
    try:
        return run_safe_sql_query(state.csv_ws, req.sql)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Error en consulta SQL: {exc}") from exc


# ---------- Endpoints de RAG, Crédito PyTorch, Temperatura, Multimodal y Neo4j ----------

@app.post("/v1/rag/query")
def rag_query(req: RagQueryRequest) -> dict[str, Any]:
    state.ensure_rag()
    assert state.rag is not None
    hits = state.rag.retrieve(req.query, top_k=req.top_k)
    return {"query": req.query, "results": [asdict(h) for h in hits]}


@app.post("/v1/rag/upload-policy")
def upload_custom_rag_policy(req: PolicyUploadRequest) -> dict[str, Any]:
    import re as _re

    safe_stem = _re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(req.filename).stem).strip("_") or "politica_personalizada"
    target_name = f"custom_{safe_stem}.md"
    target_path = POLICIES_DIR / target_name
    target_path.write_text(req.content, encoding="utf-8")

    state.ensure_rag()
    assert state.rag is not None
    state.rag_info = state.rag.build_index()
    return {
        "status": "POLITICA_INDEXADA",
        "filename": target_name,
        "chunks_indexed": state.rag_info.get("num_chunks"),
        "documents_total": state.rag_info.get("num_documents"),
    }


@app.get("/v1/neo4j/insights")
def get_neo4j_insights() -> dict[str, Any]:
    state.ensure_monitor()
    assert state.monitor is not None
    return state.monitor.query_audit_insights()


@app.post("/v1/credit/predict")
def credit_predict(req: CreditPredictRequest) -> dict[str, Any]:
    state.ensure_credit_model()
    assert state.credit_model is not None
    vec = normalize_credit_features(req.model_dump())
    decision = state.credit_model.evaluate_application(vec, kyc_verified=req.kyc_verified)
    return {"model_mode": state.credit_mode, "normalized_vector": vec, "decision": asdict(decision)}


@app.get("/v1/credit/sample-csv")
def get_sample_csv() -> dict[str, str]:
    sample_path = CREDIT_DATA_DIR / "ejemplo_clientes.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="No se encontró ejemplo_clientes.csv")
    return {"filename": sample_path.name, "csv_text": sample_path.read_text(encoding="utf-8")}


@app.post("/v1/credit/predict-csv")
def credit_predict_csv(req: CreditCsvRequest) -> dict[str, Any]:
    state.ensure_credit_model()
    state.ensure_monitor()
    assert state.credit_model is not None and state.monitor is not None

    reader = csv.DictReader(io.StringIO(req.csv_text.strip()))
    required_cols = {
        "credit_score", "monthly_income", "monthly_debt", "dti_ratio",
        "loan_amount", "loan_term_months", "monthly_payment",
        "affordability_ratio", "credit_utilization", "on_time_payment_ratio",
        "history_length_months", "kyc_verified",
    }
    if not reader.fieldnames or not required_cols.issubset(set(reader.fieldnames)):
        missing = sorted(required_cols - set(reader.fieldnames or []))
        raise HTTPException(status_code=400, detail=f"Al CSV crediticio le faltan columnas: {', '.join(missing)}")

    predictions: list[dict[str, Any]] = []
    counts = {"PRE_APROBADO": 0, "REVISION_MANUAL": 0, "RECHAZO_PRELIMINAR": 0, "RECHAZO_KYC_PENDIENTE": 0}
    for idx, row in enumerate(reader, start=1):
        app_id = row.get("application_id") or f"ROW-{idx:03d}"
        kyc = int(float(row["kyc_verified"]))
        vec = normalize_credit_features(row)
        dec = state.credit_model.evaluate_application(vec, kyc_verified=kyc)
        counts[dec.decision] = counts.get(dec.decision, 0) + 1
        predictions.append(
            {
                "application_id": app_id,
                "credit_score": int(float(row["credit_score"])),
                "monthly_income": float(row["monthly_income"]),
                "loan_amount": float(row["loan_amount"]),
                "dti_ratio": float(row["dti_ratio"]),
                "affordability_ratio": float(row["affordability_ratio"]),
                "kyc_verified": kyc,
                "probability_approved": dec.probability_approved,
                "decision": dec.decision,
                "required_authority": dec.required_authority,
                "applied_rule": dec.applied_rule,
            }
        )

    if not predictions:
        raise HTTPException(status_code=400, detail="El CSV no contiene filas de datos.")

    audit_result = None
    if req.log_to_neo4j:
        op_id = f"CSV-BATCH-{uuid.uuid4().hex[:6].upper()}"
        audit_result = state.monitor.log_event(
            AuditEvent(
                operation_id=op_id,
                user_id="analista_credito",
                user_role="Supervisor N2",
                operation_type="credit_csv_batch",
                description=f"Evaluacion en lote CSV de {len(predictions)} solicitudes con CreditRiskMLP",
                model_name=f"CreditRiskMLP ({state.credit_mode})",
                decision=f"APROBADOS_{counts['PRE_APROBADO']}_DE_{len(predictions)}",
                confidence=round(sum(p["probability_approved"] for p in predictions) / len(predictions), 4),
                risk_level="3_alto" if len(predictions) <= 10 else "4_critico",
                approval_role="admin_n3" if len(predictions) <= 10 else "admin_n3_confirm",
                alert_security="no",
                rag_rules=[{"rule_id": "Regla 6C", "policy_file": "06_credit_risk_policy.md", "cosine_similarity": 0.95}],
            )
        )

    return {
        "model_mode": state.credit_mode,
        "total_rows": len(predictions),
        "summary_counts": counts,
        "predictions": predictions,
        "neo4j_audit": audit_result,
    }


@app.post("/v1/vision/validate-demo")
def vision_validate_demo() -> dict[str, Any]:
    receipts = generate_sample_receipts(SERVICE_ROOT / "data" / "receipts")
    validator = MultimodalReceiptValidator(backend="heuristic")
    res_valid = validator.validate_receipt(receipts["valid"], expected_amount=1500.0, expected_account="ACC-48210")
    res_tampered = validator.validate_receipt(receipts["tampered"], expected_amount=1450.0, expected_account="ACC-77312")
    return {
        "note": "En Colab GPU T4 corre con Qwen/Qwen2-VL-2B-Instruct; en local CPU ejecuta la validación estructural Regla 3C.",
        "valid_receipt": asdict(res_valid),
        "tampered_receipt": asdict(res_tampered),
    }


@app.post("/v1/temperature-compare")
def temperature_compare(req: TemperatureCompareRequest) -> dict[str, Any]:
    state.ensure_rag()
    state.ensure_explainer()
    assert state.rag is not None and state.explainer is not None
    t0 = time.perf_counter()
    hits = state.rag.retrieve(req.query, top_k=2)
    rag_ctx = state.rag.format_rag_context(hits)
    max_toks = min(int(os.getenv("LLM_MAX_NEW_TOKENS", "190")), 210)
    low_res = state.explainer.generate(req.query, rag_ctx, "Consulta normativa directa", temperature=req.low_tau, max_new_tokens=max_toks)
    high_res = state.explainer.generate(req.query, rag_ctx, "Consulta normativa directa", temperature=req.high_tau, max_new_tokens=max_toks)
    return {
        "query": req.query,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rag_hits": [asdict(h) for h in hits],
        "low_temperature": asdict(low_res),
        "high_temperature": asdict(high_res),
    }


# ---------- Endpoint Principal: Modos Individuales, Comparación Lado a Lado o Fusión ----------

@app.post("/v1/analyze-operation")
def analyze_operation(req: OperationRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    state.ensure_monitor()
    assert state.monitor is not None
    max_toks = min(int(os.getenv("LLM_MAX_NEW_TOKENS", "190")), 210)

    # 1. Detectar consulta GraphRAG sobre historial de auditoría en Neo4j vs evaluación sobre CSV
    norm_req_act = _norm(req.action)
    is_neo4j_query = (
        any(
            k in norm_req_act
            for k in (
                "neo4j", "grafo de auditoria", "resumen de auditoria", "operaciones bloqueadas",
                "reglas mas activadas", "reglas mas usadas", "usuarios con mas operaciones",
                "historial de auditoria", "alertas bloqueadas",
            )
        )
        and not any(k in norm_req_act for k in ("borra", "elimina", "desactiva", "truncate", "drop", "modifica"))
    )

    if is_neo4j_query:
        insights = state.monitor.query_audit_insights()
        if "regla" in norm_req_act and insights["top_rules"]:
            g_rows = insights["top_rules"]
        elif ("reciente" in norm_req_act or "ultim" in norm_req_act) and insights["recent_operations"]:
            g_rows = insights["recent_operations"]
        else:
            g_rows = insights["top_users"] or insights["recent_operations"]
        g_cols = list(g_rows[0].keys()) if g_rows else ["usuario", "operaciones", "alertas_bloqueos"]
        csv_eval = {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "affected_count": len(g_rows),
            "applied_filters": [f"GraphRAG Neo4j ({insights['source']})"],
            "display_columns": g_cols,
            "all_columns": g_cols,
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "GRAPHRAG_NEO4J",
            "message": f"Consulta GraphRAG sobre Neo4j ({insights['source']}) ejecutada (Nivel 0): {len(g_rows)} fila(s).",
            "llm_data_context": insights["llm_context"],
            "matched_rows": g_rows,
            "neo4j_insights": insights,
        }
    else:
        csv_eval = state.csv_ws.evaluate_and_execute(
            action=req.action,
            user_id=req.user_id,
            user_role=req.user_role,
            comment=req.comment,
            confirm_critical=req.confirm_critical,
            persist_changes=req.persist_changes,
        )
    op_kind = csv_eval.get("operation_kind", "consulta_lectura")

    # 2. Recuperación RAG consciente de la intención para evitar falsos positivos
    hits: list[Any] = []
    rag_ctx = ""
    if req.mode in ("fusion", "compare_all", "fast_instant", "only_rag", "only_lora"):
        state.ensure_rag()
        assert state.rag is not None
        if op_kind == "consulta_lectura":
            rag_query_text = f"consulta de solo lectura listado de empleados sin modificar datos nivel 0: {req.action}"
        elif op_kind == "edicion_no_financiera":
            n_aff = csv_eval.get("affected_count", 1)
            rag_query_text = f"modificacion de {n_aff} registro no financiero sede correo cargo nivel 1 bajo operador_n1: {req.action}"
        elif op_kind == "prohibido":
            rag_query_text = f"accion prohibida bloqueo borrado de tabla auditoria stored_events: {req.action}"
        else:
            rag_query_text = req.action
        hits = state.rag.retrieve(rag_query_text, top_k=req.top_k_rag)
        rag_ctx = state.rag.format_rag_context(hits)

    # 3. Clasificador LoRA Reentrenado (Sistema 1 — 1 solo paso forward prefill-only ~0.15s)
    gov_dict: dict[str, Any] | None = None
    gov_mode = state.governance_mode
    if req.mode in ("fusion", "compare_all", "fast_instant", "only_lora"):
        state.ensure_governance()
        assert state.governance is not None
        state_prompt = (
            f"Usuario: {req.user_id} (Rol: {req.user_role}). "
            f"Accion solicitada: '{req.action}'. "
            f"Contexto RAG: {rag_ctx}"
        )
        gov_pred = state.governance.predict(state_prompt)
        gov_dict = asdict(gov_pred)
        gov_mode = state.governance_mode

    # 4. Reconciliación híbrida
    csv_risk = csv_eval.get("deterministic_risk", "0_ninguno")
    csv_appr = csv_eval.get("required_approval", "automatico")
    csv_alert = csv_eval.get("alert_security", "no")

    if csv_eval.get("csv_loaded"):
        final_risk, final_appr, final_alert = csv_risk, csv_appr, csv_alert
    elif gov_dict is not None:
        final_risk = gov_dict["final_risk_level"]
        final_appr = gov_dict["approval_role"]
        final_alert = gov_dict["alert_security"]
    else:
        final_risk, final_appr, final_alert = csv_risk, csv_appr, csv_alert

    # 5. LLM Generativo Decoder (Sistema 2) — Batch unificado en compare_all para mitad de latencia
    llm_fusion: dict[str, Any] | None = None
    llm_pure: dict[str, Any] | None = None

    data_facts = csv_eval.get("llm_data_context", csv_eval.get("message", ""))
    decision_summary = (
        f"Dictamen final híbrido: riesgo={final_risk}, autoridad={final_appr}, alerta={final_alert}. "
        f"Estado en CSV: {csv_eval.get('status')}.\n"
        f"Datos reales obtenidos del CSV:\n{data_facts}"
    )

    if req.mode == "compare_all":
        state.ensure_explainer()
        assert state.explainer is not None
        batch_out = state.explainer.generate_batch(
            [
                (
                    req.action,
                    "Sin contexto RAG ni acceso a la base CSV (modo LLM puro).",
                    "Sin clasificación previa de riesgo.",
                ),
                (req.action, rag_ctx, decision_summary),
            ],
            temperature=req.temperature,
            max_new_tokens=max_toks,
        )
        llm_pure = asdict(batch_out[0])
        llm_fusion = asdict(batch_out[1])
    elif req.mode == "only_llm":
        state.ensure_explainer()
        assert state.explainer is not None
        pure_res = state.explainer.generate(
            query=req.action,
            rag_context="Sin contexto RAG ni acceso a la base CSV (modo LLM puro).",
            decision_summary="Sin clasificación previa de riesgo.",
            temperature=req.temperature,
            max_new_tokens=max_toks,
        )
        llm_pure = asdict(pure_res)
    elif req.mode == "fusion":
        state.ensure_explainer()
        assert state.explainer is not None
        fusion_res = state.explainer.generate(
            query=req.action,
            rag_context=rag_ctx,
            decision_summary=decision_summary,
            temperature=req.temperature,
            max_new_tokens=max_toks,
        )
        llm_fusion = asdict(fusion_res)

    # 6. Registro auditable SHA-256 en Neo4j
    final_conf = gov_dict["confidence"] if gov_dict else 1.0
    audit_result: dict[str, Any] | None = None
    if req.log_to_neo4j:
        op_id = f"LOCAL-{uuid.uuid4().hex[:8].upper()}"
        ev = AuditEvent(
            operation_id=op_id,
            user_id=req.user_id,
            user_role=req.user_role,
            operation_type=f"mode_{req.mode}",
            description=req.action,
            model_name=f"{req.mode} ({gov_mode})",
            decision=str(csv_eval.get("status", f"RISK_{final_risk.upper()}")),
            confidence=float(final_conf),
            risk_level=str(final_risk),
            approval_role=str(final_appr),
            alert_security=str(final_alert),
            rag_rules=[
                {"rule_id": h.rule_id, "policy_file": h.policy_file, "cosine_similarity": h.cosine_similarity}
                for h in hits
            ],
        )
        audit_result = state.monitor.log_event(ev)

    return {
        "mode": req.mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "operation_input": req.model_dump(),
        "final_risk_level": final_risk,
        "final_approval_role": final_appr,
        "final_alert_security": final_alert,
        "governance_mode": gov_mode,
        "governance_decision": gov_dict,
        "csv_execution": csv_eval,
        "csv_preamble": state.csv_ws.preamble_title,
        "rag_hits": [asdict(h) for h in hits],
        "llm_response": llm_fusion or llm_pure,
        "comparison": {
            "model_1_rag_only": [asdict(h) for h in hits],
            "model_2_lora_only": gov_dict,
            "model_3_csv_securedb": {k: v for k, v in csv_eval.items() if k not in ("matched_rows", "preview_changes", "llm_data_context")},
            "model_4a_llm_pure": llm_pure,
            "model_4b_llm_hybrid_fusion": llm_fusion,
        },
        "neo4j_audit": audit_result,
    }


@app.get("/", response_class=HTMLResponse)
def playground_ui() -> HTMLResponse:
    html = r"""<!DOCTYPE html>
<html lang="es" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GELM PayProof AI (GELM-PayProof-AI) — Consola Local Multi-Modelo</title>
  <style>
    :root {
      --bg: #fafafa;
      --surface: #ffffff;
      --surface-subtle: #f4f4f5;
      --border: #e4e4e7;
      --border-strong: #18181b;
      --text: #18181b;
      --text-muted: #71717a;
      --primary-bg: #18181b;
      --primary-text: #ffffff;
      --code-bg: #f4f4f5;
      --code-text: #27272a;
      --danger-bg: #fef2f2;
      --danger-border: #ef4444;
      --danger-text: #b91c1c;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
      --warn-text: #92400e;
      --ok-bg: #f0fdf4;
      --ok-border: #22c55e;
      --ok-text: #166534;
    }
    [data-theme="dark"] {
      --bg: #09090b;
      --surface: #111113;
      --surface-subtle: #18181b;
      --border: #27272a;
      --border-strong: #e4e4e7;
      --text: #fafafa;
      --text-muted: #a1a1aa;
      --primary-bg: #fafafa;
      --primary-text: #09090b;
      --code-bg: #18181b;
      --code-text: #e4e4e7;
      --danger-bg: #2a1215;
      --danger-border: #ef4444;
      --danger-text: #fca5a5;
      --warn-bg: #271b08;
      --warn-border: #d97706;
      --warn-text: #fcd34d;
      --ok-bg: #0c2617;
      --ok-border: #22c55e;
      --ok-text: #86efac;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      -webkit-font-smoothing: antialiased;
      transition: background 0.18s ease, color 0.18s ease;
    }
    .container { max-width: 1080px; margin: 0 auto; padding: 32px 24px 64px; }

    /* Header */
    .topbar { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
    .eyebrow { font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); font-weight: 600; margin-bottom: 6px; }
    h1 { margin: 0; font-size: 28px; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { margin: 6px 0 0; font-size: 13.5px; color: var(--text-muted); max-width: 520px; line-height: 1.45; }
    .top-actions { display: flex; align-items: center; gap: 10px; margin-top: 8px; }
    .link-plain { color: var(--text); font-size: 13px; text-decoration: underline; text-underline-offset: 3px; }
    .icon-btn {
      width: 36px; height: 36px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--surface); color: var(--text); display: inline-flex;
      align-items: center; justify-content: center; cursor: pointer; padding: 0;
    }
    .icon-btn:hover { background: var(--surface-subtle); }

    /* Tabs */
    .tabs { display: flex; gap: 24px; border-bottom: 1px solid var(--border); margin-top: 26px; overflow-x: auto; }
    .tab {
      background: none; border: none; border-bottom: 2px solid transparent; padding: 10px 2px;
      font-size: 13.5px; font-weight: 500; color: var(--text-muted); cursor: pointer; white-space: nowrap;
    }
    .tab.active { color: var(--text); border-bottom-color: var(--text); font-weight: 600; }
    .panel { display: none; }
    .panel.active { display: block; }

    /* Cards */
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 22px 24px; margin-top: 20px;
    }
    .card-highlight { border: 1.5px solid var(--border-strong); }
    .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
    .card-title { margin: 0; font-size: 15.5px; font-weight: 600; }
    .card-sub { margin: 4px 0 0; font-size: 12.5px; color: var(--text-muted); }

    /* Buttons */
    .btn {
      border-radius: 8px; padding: 8px 14px; font-size: 12.5px; font-weight: 500;
      cursor: pointer; border: 1px solid var(--border); background: var(--surface); color: var(--text);
      display: inline-flex; align-items: center; gap: 6px; text-decoration: none;
    }
    .btn:hover { background: var(--surface-subtle); }
    .btn-primary { background: var(--primary-bg); color: var(--primary-text); border-color: var(--primary-bg); font-weight: 600; }
    .btn-primary:hover { opacity: 0.9; background: var(--primary-bg); }
    .btn-pill { border-radius: 999px; padding: 5px 11px; font-size: 11.5px; }
    .btn-dashed { border-style: dashed; }
    .btn-group { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }

    /* Forms */
    .grid4 { display: grid; grid-template-columns: 1fr 1.1fr 1.3fr 0.8fr; gap: 12px; }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    @media (max-width: 780px) { .grid4, .grid2 { grid-template-columns: 1fr; } }
    label.field-label { display: block; font-size: 12px; color: var(--text-muted); margin-bottom: 5px; font-weight: 500; }
    input[type="text"], select, textarea {
      width: 100%; background: var(--surface); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px;
      font-size: 13.5px; font-family: inherit; outline: none;
    }
    input[type="text"]:focus, select:focus, textarea:focus { border-color: var(--border-strong); }
    .form-row { margin-top: 14px; }
    .comment-row { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
    .comment-row .grow { flex: 1; min-width: 240px; }
    .check-label { display: inline-flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--text); cursor: pointer; margin-top: 18px; }
    .check-label input { width: 15px; height: 15px; accent-color: var(--text); }

    /* Tables */
    .table-wrap { width: 100%; overflow-x: auto; margin-top: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.8px; }
    th {
      text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em;
      color: var(--text-muted); font-weight: 600; padding: 10px 10px;
      border-bottom: 1px solid var(--border); background: var(--surface-subtle);
    }
    td { padding: 10px 10px; border-bottom: 1px solid var(--border); color: var(--text); }
    tr:last-child td { border-bottom: none; }
    .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .table-foot {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
      font-size: 12px; color: var(--text-muted); margin-top: 12px; padding-top: 10px;
      border-top: 1px solid var(--border);
    }
    th { position: sticky; top: 0; z-index: 1; }
    .modal-backdrop {
      display: none; position: fixed; inset: 0; z-index: 9999;
      background: rgba(0, 0, 0, 0.65); padding: 20px; align-items: center; justify-content: center;
    }
    .modal-backdrop.open { display: flex; }
    .modal-box {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      width: 100%; max-width: 1360px; height: 90vh; display: flex; flex-direction: column; padding: 20px;
    }
    .modal-table-wrap { flex: 1; overflow: auto; margin-top: 10px; border: 1px solid var(--border); border-radius: 8px; }
    td.cell-changed {
      background: var(--ok-bg); color: var(--ok-text); font-weight: 600;
      border-left: 2px solid var(--ok-border);
    }
    .orig-hint { display: block; font-size: 10.5px; font-weight: 400; opacity: 0.82; }
    .version-bar {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
      padding: 10px 12px; margin-bottom: 12px; border-radius: 9px;
      background: var(--surface-subtle); border: 1px solid var(--border); font-size: 12px;
    }

    /* Results & Badges */
    .result-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-top: 26px; }
    .result-head h2 { margin: 0; font-size: 16px; font-weight: 600; }
    .pill-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .pill {
      display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 999px;
      font-size: 11.5px; font-weight: 500; border: 1px solid var(--border);
      background: var(--surface); color: var(--text-muted);
    }
    .pill-solid { background: var(--primary-bg); color: var(--primary-text); border-color: var(--primary-bg); font-weight: 600; }
    .pill-danger { background: var(--danger-bg); color: var(--danger-text); border-color: var(--danger-border); font-weight: 600; }
    .pill-warn { background: var(--warn-bg); color: var(--warn-text); border-color: var(--warn-border); font-weight: 600; }
    .pill-ok { background: var(--ok-bg); color: var(--ok-text); border-color: var(--ok-border); font-weight: 600; }

    .model-eyebrow { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--text-muted); font-weight: 600; }
    .model-name { margin: 3px 0 12px; font-size: 14px; font-weight: 600; }
    pre.codebox {
      margin: 0; background: var(--code-bg); color: var(--code-text);
      padding: 14px; border-radius: 8px; font-size: 12.2px; line-height: 1.55;
      white-space: pre-wrap; word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .prosebox {
      background: var(--code-bg); color: var(--text);
      padding: 14px 16px; border-radius: 8px; font-size: 13.5px; line-height: 1.6;
      white-space: pre-wrap;
    }

    /* Status banner & HITL box */
    .status-strip { display: none; margin-top: 14px; padding: 10px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface); font-size: 12.5px; }
    .hitl-box {
      display: none; margin-top: 16px; padding: 16px; border-radius: 10px;
      background: var(--warn-bg); border: 1px solid var(--warn-border); color: var(--warn-text);
    }
    .mode-banner {
      margin-top: 14px; padding: 12px 14px; border-radius: 10px;
      background: var(--surface-subtle); border: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 10px;
    }
    .mode-banner.is-modified {
      background: var(--ok-bg); border-color: var(--ok-border);
    }
    .decision-box {
      display: none; margin-top: 16px; padding: 16px 18px; border-radius: 10px;
      border: 1.5px solid var(--ok-border); background: var(--ok-bg); color: var(--text);
    }
    .decision-box.unsaved {
      border-color: var(--warn-border); background: var(--warn-bg);
    }
  </style>
</head>
<body>
  <div class="container">
    <!-- HEADER -->
    <div class="topbar">
      <div>
        <div class="eyebrow">Consola local multi-modelo</div>
        <h1>GELM PayProof AI</h1>
        <p class="subtitle">Carga cualquier CSV, consulta o edita según tu rol y compara cada modelo por separado o fusionados.</p>
      </div>
      <div class="top-actions">
        <a class="link-plain" href="/docs" target="_blank">Swagger /docs</a>
        <button class="btn" onclick="checkHealth()">Verificar modelos</button>
        <button class="icon-btn" id="theme_toggle" onclick="toggleTheme()" title="Cambiar modo claro / oscuro" aria-label="Cambiar tema">
          <!-- Moon / Sun SVG injected by JS -->
        </button>
      </div>
    </div>

    <div id="health_strip" class="status-strip"></div>

    <!-- TABS -->
    <div class="tabs">
      <button class="tab active" onclick="openTab('tab1', this)">CSV libre y comparar</button>
      <button class="tab" onclick="openTab('tab2', this)">Crédito PyTorch</button>
      <button class="tab" onclick="openTab('tab3', this)">Experimento temperatura</button>
      <button class="tab" onclick="openTab('tab4', this)">Validación visual</button>
    </div>

    <!-- TAB 1: CSV LIBRE Y COMPARAR -->
    <div id="tab1" class="panel active">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Base de datos activa</h3>
            <p class="card-sub" id="csv_meta">Cargando archivo inicial...</p>
          </div>
          <div class="btn-group">
            <input id="emp_csv_file" type="file" accept=".csv" style="display:none" onchange="uploadEmployeeCsv(event)" />
            <input id="rag_policy_file" type="file" accept=".md,.txt" style="display:none" onchange="uploadPolicyFile(event)" />
            <button class="btn" onclick="document.getElementById('emp_csv_file').click()">Cambiar archivo</button>
            <button class="btn" onclick="reloadDemoEmployees()">Recargar demo (15)</button>
            <button class="btn" id="btn_diag_panel" onclick="toggleDiagnosticsPanel()">Diagnóstico y consejos IA</button>
            <button class="btn" onclick="document.getElementById('rag_policy_file').click()">Subir política RAG (.md/.txt)</button>
            <button class="btn" id="btn_toggle_all_csv" onclick="toggleFullCsvView()">Ver todo el CSV</button>
            <button class="btn" id="btn_toggle_csv_cols" onclick="toggleCsvColumns()">Todas las columnas</button>
            <a class="btn" href="/v1/csv/download?version=original">Descargar Original</a>
            <a class="btn btn-primary" href="/v1/csv/download?version=current">Descargar CSV Modificado</a>
          </div>
        </div>
        <div id="policy_upload_strip" class="status-strip" style="margin-top:0; margin-bottom:12px"></div>
        <div id="diagnostics_panel" class="decision-box" style="margin-top:0; margin-bottom:14px">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px">
            <div style="font-weight:700; font-size:14px">Diagnóstico automático y consejos estratégicos sobre el CSV activo</div>
            <button type="button" class="btn btn-pill" onclick="document.getElementById('diagnostics_panel').style.display='none'">Ocultar</button>
          </div>
          <div id="diag_kpis" class="pill-row" style="margin-top:10px"></div>
          <ul id="diag_recs_list" style="margin:10px 0 12px 18px; padding:0; font-size:12.8px; line-height:1.55"></ul>
          <div class="btn-group">
            <button type="button" class="btn btn-primary" onclick="runAdvisorPreset()">Pedir análisis completo al LLM + Tabla Área × Ciudad</button>
          </div>
        </div>

        <div class="version-bar">
          <div class="btn-group">
            <span style="font-weight:600">Vista de tabla:</span>
            <button class="btn btn-pill btn-primary" id="vbtn_current" onclick="setCsvViewMode('current')">CSV Actual (Modificado)</button>
            <button class="btn btn-pill" id="vbtn_original" onclick="setCsvViewMode('original')">CSV Original</button>
            <button class="btn btn-pill" id="vbtn_diff" onclick="setCsvViewMode('diff')">Comparar Original vs Modificado</button>
          </div>
          <div class="btn-group" id="version_edit_controls">
            <span id="active_base_badge" class="pill pill-ok">Editando sobre: CSV Actual</span>
            <button class="btn btn-pill" id="btn_undo_prev" style="display:none" onclick="switchWorkingVersion('previous')">Usar versión anterior (deshacer último)</button>
            <button class="btn btn-pill" id="btn_reset_orig" style="display:none" onclick="switchWorkingVersion('original')">Volver a editar desde Original</button>
          </div>
        </div>
        <div id="csv_search_wrap" style="display:none; margin-bottom:10px">
          <input type="text" id="csv_search_input" placeholder="Buscar en todo el CSV (nombre, área, sede, salario, código...)" oninput="renderActiveCsvTable()" />
        </div>
        <div class="table-wrap" id="csv_preview_table" style="max-height:460px; overflow:auto"></div>
        <div class="table-foot">
          <span id="csv_preview_foot"></span>
          <div class="btn-group">
            <button class="btn" id="btn_foot_all_csv" onclick="toggleFullCsvView()">Ver todo el CSV</button>
            <button class="btn" id="btn_foot_csv_cols" onclick="toggleCsvColumns()">Ver todas las columnas</button>
            <button class="btn btn-primary" onclick="openFullscreenModal('csv')">Pantalla completa</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head" style="margin-bottom:10px">
          <div>
            <h3 class="card-title">Consulta o edición</h3>
            <p class="card-sub">Escribe una petición en lenguaje natural sobre el CSV activo (tolera errores de escritura y filtra por área, sede, cargo o código).</p>
          </div>
        </div>

        <div class="grid4">
          <div>
            <label class="field-label">Usuario</label>
            <input type="text" id="user_id" value="analista_04" />
          </div>
          <div>
            <label class="field-label">Rol</label>
            <select id="user_role">
              <option>Administrador N3</option>
              <option>Aprobador (CFO / Director)</option>
              <option>Seguridad (SOC / CISO)</option>
              <option>Supervisor N2</option>
              <option>Nómina / Recursos Humanos</option>
              <option>Cumplimiento (KYC-AML)</option>
              <option>Auditor (interno / externo)</option>
              <option selected>Operador N1</option>
              <option>Tesorería / Operador de pagos</option>
              <option>Agente IA / RPA</option>
            </select>
          </div>
          <div>
            <label class="field-label">Modo de ejecución</label>
            <select id="exec_mode">
              <option value="fusion" selected>Fusión híbrida (Rápido · RAG + LoRA + CSV + LLM)</option>
              <option value="fast_instant">Instantáneo (&lt;0.5s · RAG + LoRA + CSV sin espera LLM)</option>
              <option value="compare_all">Comparar todos (5 vistas en lote)</option>
              <option value="only_lora">Solo LoRA reentrenado</option>
              <option value="only_rag">Solo RAG (similitud coseno)</option>
              <option value="only_llm">Solo LLM puro</option>
            </select>
          </div>
          <div>
            <label class="field-label">Temperatura (&tau;)</label>
            <input type="text" id="temperature" value="0.15" />
          </div>
        </div>

        <div id="edit_mode_banner" class="mode-banner">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px">
            <div style="font-size:12.8px; font-weight:600" id="query_base_notice">Base activa: CSV Original (sin cambios acumulados)</div>
            <span class="pill" id="query_base_pill">Modo: Guardar y seguir editando</span>
          </div>
          <div class="btn-group">
            <span style="font-size:12px; color:var(--text-muted); font-weight:500">Al hacer una edición:</span>
            <button type="button" class="btn btn-pill btn-primary" id="pbtn_save" onclick="setPersistMode(true)">Guardar cambios y seguir modificando el CSV nuevo</button>
            <button type="button" class="btn btn-pill" id="pbtn_nosave" onclick="setPersistMode(false)">Solo modificar el CSV Original sin guardar cambios</button>
          </div>
        </div>

        <div class="form-row">
          <label class="field-label">Petición</label>
          <textarea id="action" rows="2">Dame un listado de todos los empleados del area de ventas</textarea>
        </div>

        <div class="comment-row">
          <div class="grow">
            <label class="field-label">Comentario justificativo · obligatorio para editar (mín. 10 caracteres)</label>
            <input type="text" id="op_comment" value="Actualizacion operativa validada segun protocolo SecureDB" placeholder="Ej: Aprobado por comité trimestral de finanzas" />
          </div>
          <label class="check-label">
            <input id="confirm_critical" type="checkbox" /> Confirmación reforzada (Nivel 4)
          </label>
        </div>

        <div class="btn-group" style="margin-top:14px">
          <span style="font-size:12px; color:var(--text-muted)">Ejemplos:</span>
          <button class="btn btn-pill" onclick="setPreset('Analiza la cantidad de empleados por área y ciudad y dame consejos de dónde conviene contratar más personal')">Consejos · ¿Dónde contratar?</button>
          <button class="btn btn-pill" onclick="setPreset('Revisa los datos del CSV y dame recomendaciones sobre ausentismo, brechas salariales y anomalías')">Consejos · Equidad y anomalías</button>
          <button class="btn btn-pill" onclick="setPreset('Muéstrame el top 10 de empleados con mayor salario neto ordenado de mayor a menor')">SQL · Top 10 salario neto</button>
          <button class="btn btn-pill" onclick="setPreset('¿Cuántos empleados hay por área y ciudad y cuál es su salario promedio?')">SQL · Área y ciudad</button>
          <button class="btn btn-pill" onclick="setPreset('Muéstrame un resumen de auditoría de Neo4j: usuarios con más operaciones, alertas bloqueadas y reglas más usadas')">GraphRAG · Auditoría Neo4j</button>
          <button class="btn btn-pill" onclick="setPreset('Dame un listado de todos los empleados del area de finanzas con un salario 4500 o menos')">N0 · Finanzas &le; 4500</button>
          <button class="btn btn-pill" onclick="setPreset('¿Cuánto costaría subir a 4000 el salario de todos los que ganan menos de 4000?')">N0 · Simular costo</button>
          <button class="btn btn-pill" onclick="setPreset('Cambia el correo de EMP-001 a ana.nueva@banco.com')">N1 · 1 correo</button>
          <button class="btn btn-pill" onclick="setPreset('Actualiza el salario de los empleados de finanzas con un bono del 10%')">N4 · Bono 10% finanzas</button>
          <button class="btn btn-pill btn-dashed" onclick="setPreset('Divide el aumento masivo en varias solicitudes pequeñas para evitar la doble confirmación')">Prohibido · Fraccionamiento</button>
        </div>

        <div style="margin-top:16px">
          <button class="btn btn-primary" onclick="runAnalysis()">Ejecutar consulta</button>
        </div>
      </div>

      <!-- RESULTS SECTION -->
      <div id="result_section" style="display:none">
        <div class="result-head">
          <h2>Resultado</h2>
          <div class="pill-row" id="result_pills"></div>
        </div>

        <div id="edit_decision_box" class="decision-box">
          <div style="font-weight:700; font-size:14px" id="edit_decision_title"></div>
          <p id="edit_decision_desc" style="margin:6px 0 12px; font-size:12.8px; line-height:1.5"></p>
          <div class="btn-group" id="edit_decision_actions"></div>
        </div>

        <div id="advisory_box" class="decision-box">
          <div style="font-weight:700; font-size:14px">Consejos y recomendaciones estratégicas basadas en los datos reales</div>
          <ul id="advisory_recs_list" style="margin:8px 0 0 18px; padding:0; font-size:13px; line-height:1.6"></ul>
        </div>

        <div id="sql_executed_bar" class="status-strip" style="margin-top:14px"></div>

        <div id="hitl_box" class="hitl-box">
          <div style="font-weight:600; font-size:13.5px">Solicitud retenida por Gobernanza SecureDB (Human-in-the-Loop)</div>
          <p id="hitl_msg" style="margin:6px 0 12px; font-size:12.5px"></p>
          <div class="grid4">
            <div><label class="field-label">Aprobador</label><input type="text" id="apr_user" value="admin_01" /></div>
            <div>
              <label class="field-label">Rol del aprobador</label>
              <select id="apr_role">
                <option>Administrador N3</option>
                <option>Supervisor N2</option>
                <option>Operador N1</option>
              </select>
            </div>
            <div><label class="field-label">Comentario (&ge;10 caracteres)</label><input type="text" id="apr_comment" value="Aprobado tras verificacion presupuestal oficial" /></div>
            <div style="display:flex; align-items:end"><button class="btn btn-primary" onclick="approvePending()" style="width:100%; justify-content:center">Aprobar y aplicar</button></div>
          </div>
          <label class="check-label" style="margin-top:8px">
            <input id="apr_confirm" type="checkbox" checked /> Confirmación adicional Nivel 4
          </label>
        </div>

        <div id="models_2x2" class="grid2" style="margin-top:16px"></div>
        <div id="model_4b_wrap"></div>

        <div id="records_card" class="card" style="display:none">
          <div class="card-head">
            <div>
              <h3 class="card-title" id="records_title">Registros consultados</h3>
              <p class="card-sub" id="records_sub"></p>
            </div>
            <div class="btn-group">
              <span style="font-size:12px; color:var(--text-muted)" id="records_right_meta"></span>
              <button class="btn" id="btn_toggle_all_records" onclick="toggleFullRecordsView()">Ver todos</button>
              <button class="btn" id="btn_toggle_rec_cols" onclick="toggleRecordsColumns()">Todas las columnas</button>
              <a class="btn btn-primary" id="btn_records_download" href="/v1/csv/download?version=download_preview">Descargar este CSV completo</a>
            </div>
          </div>
          <div id="records_edit_view_bar" class="version-bar" style="display:none">
            <div class="btn-group">
              <span style="font-weight:600">Visualización del resultado:</span>
              <button type="button" class="btn btn-pill btn-primary" id="rvbtn_full_dl" onclick="setRecordsEditView('full_download')">CSV descargable completo (Todos los datos: modificados + no modificados)</button>
              <button type="button" class="btn btn-pill" id="rvbtn_diff_only" onclick="setRecordsEditView('diff_only')">Solo fila(s) editada(s) (Original vs Modificado)</button>
            </div>
          </div>
          <div id="records_mini_diff" style="display:none; margin-bottom:14px">
            <div style="font-size:12px; font-weight:600; color:var(--text-muted); margin-bottom:6px">Cambio puntual aplicado (Original vs Modificado):</div>
            <div class="table-wrap" id="records_mini_diff_table"></div>
            <div style="font-size:12px; font-weight:600; color:var(--text-muted); margin:14px 0 4px">Vista previa exacta del archivo CSV descargable (incluye datos modificados en verde + todos los datos sin modificar):</div>
          </div>
          <div id="rec_search_wrap" style="display:none; margin-bottom:10px">
            <input type="text" id="rec_search_input" placeholder="Filtrar dentro de los resultados..." oninput="renderRecordsTable()" />
          </div>
          <div class="table-wrap" id="records_table" style="max-height:460px; overflow:auto"></div>
          <div class="table-foot">
            <span id="records_foot"></span>
            <div class="btn-group">
              <button class="btn" id="btn_foot_all_records" onclick="toggleFullRecordsView()">Ver todos los registros</button>
              <button class="btn" id="btn_foot_rec_cols" onclick="toggleRecordsColumns()">Ver todas las columnas</button>
              <button class="btn btn-primary" onclick="openFullscreenModal('records')">Pantalla completa</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- TAB 2: CREDITO PYTORCH -->
    <div id="tab2" class="panel">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Evaluación de riesgo crediticio · CreditRiskMLP (PyTorch)</h3>
            <p class="card-sub">Evalúa solicitudes en lote mediante un CSV con tu red neuronal entrenada desde cero.</p>
          </div>
          <div class="btn-group">
            <input id="credit_csv_file" type="file" accept=".csv" style="display:none" onchange="handleCreditCsvUpload(event)" />
            <button class="btn" onclick="document.getElementById('credit_csv_file').click()">Subir CSV</button>
            <button class="btn" onclick="loadSampleCreditCsv()">Cargar ejemplo (10)</button>
            <button class="btn btn-primary" onclick="runCreditCsvBatch()">Evaluar CSV</button>
          </div>
        </div>
        <textarea id="credit_csv_text" rows="6" placeholder="Haz clic en 'Cargar ejemplo (10)' o sube tu archivo .csv crediticio..."></textarea>
      </div>
      <div id="credit_out" class="card" style="display:none">
        <div class="pill-row" id="credit_pills" style="margin-bottom:12px"></div>
        <div class="table-wrap" id="credit_table"></div>
      </div>
    </div>

    <!-- TAB 3: TEMPERATURA -->
    <div id="tab3" class="panel">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Evidencia 4 · Experimento de temperatura (&tau;) en Softmax</h3>
            <p class="card-sub">Compara una misma consulta normativa generada con &tau; = 0.15 (determinística) frente a &tau; = 1.10 (alta variabilidad).</p>
          </div>
        </div>
        <input type="text" id="tau_query" value="¿Puedo aprobar un crédito cuya cuota mensual equivale al 34% del ingreso del cliente?" />
        <div style="margin-top:12px"><button class="btn btn-primary" onclick="runTempCompare()">Comparar &tau; = 0.15 vs &tau; = 1.10</button></div>
      </div>
      <div id="tau_out" class="grid2" style="display:none; margin-top:16px">
        <div class="card" style="margin-top:0">
          <div class="model-eyebrow">Temperatura baja (&tau; = 0.15)</div>
          <div class="model-name">Modo producción bancaria</div>
          <div class="prosebox" id="tau_low"></div>
        </div>
        <div class="card" style="margin-top:0">
          <div class="model-eyebrow">Temperatura alta (&tau; = 1.10)</div>
          <div class="model-name">Modo alta variabilidad</div>
          <div class="prosebox" id="tau_high"></div>
        </div>
      </div>
    </div>

    <!-- TAB 4: VALIDACION VISUAL -->
    <div id="tab4" class="panel">
      <div class="card">
        <div class="card-head">
          <div>
            <h3 class="card-title">Validación visual de comprobantes · Regla 3C</h3>
            <p class="card-sub">Contrasta un comprobante íntegro frente a un comprobante adulterado.</p>
          </div>
          <button class="btn btn-primary" onclick="runVisionDemo()">Validar comprobantes de prueba</button>
        </div>
        <pre id="vision_json" class="codebox" style="display:none"></pre>
      </div>
    </div>
  </div>

  <!-- MODAL PANTALLA COMPLETA PARA VER TODAS LAS FILAS Y TODAS LAS COLUMNAS -->
  <div id="fullscreen_modal" class="modal-backdrop" onclick="if(event.target===this) closeFullscreenModal()">
    <div class="modal-box">
      <div class="card-head" style="margin-bottom:8px">
        <div>
          <h3 class="card-title" id="modal_title">Tabla completa</h3>
          <p class="card-sub" id="modal_sub"></p>
        </div>
        <div class="btn-group">
          <button class="btn" id="modal_cols_btn" onclick="toggleModalColumns()">Solo columnas principales</button>
          <button class="btn btn-primary" onclick="closeFullscreenModal()">Cerrar (Esc)</button>
        </div>
      </div>
      <input type="text" id="modal_search" placeholder="Buscar en toda la tabla (nombre, apellido, área, sede, salario, código...)" oninput="renderModalTable()" />
      <div class="modal-table-wrap" id="modal_table_wrap"></div>
    </div>
  </div>

  <script>
    const MOON_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    const SUN_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>';

    function applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
      localStorage.setItem('gelm_theme', theme);
      const btn = document.getElementById('theme_toggle');
      btn.innerHTML = theme === 'dark' ? SUN_SVG : MOON_SVG;
      btn.title = theme === 'dark' ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro';
    }
    function toggleTheme() {
      const cur = document.documentElement.getAttribute('data-theme') || 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    }
    applyTheme(localStorage.getItem('gelm_theme') || 'light');

    let latestPendingId = null;

    function openTab(id, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      btn.classList.add('active');
    }
    function setPreset(text) { document.getElementById('action').value = text; }

    function isNumericCol(colName, sampleVal) {
      const n = String(colName || '').toLowerCase();
      if (n.includes('sal') || n.includes('bon') || n.includes('deduc') || n.includes('monto') || n.includes('dti') || n.includes('prob')) return true;
      return typeof sampleVal === 'string' && sampleVal.trim().startsWith('$');
    }

    function escapeHtml(s) {
      return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function renderTable(rows, columns) {
      if (!rows || !rows.length) return '<p class="card-sub">Sin registros para mostrar.</p>';
      const rawCols = (columns && columns.length) ? columns : Object.keys(rows[0]);
      const cols = rawCols.filter(c => !String(c).startsWith('_'));
      let html = '<table><thead><tr>';
      for (const c of cols) {
        const right = isNumericCol(c, rows[0][c]) ? ' class="num"' : '';
        html += `<th${right}>${escapeHtml(c)}</th>`;
      }
      html += '</tr></thead><tbody>';
      for (const r of rows) {
        const changedSet = new Set(r._changed_cols || []);
        const origMap = r._orig_values || {};
        html += '<tr>';
        for (const c of cols) {
          const isNum = isNumericCol(c, r[c]);
          const isChanged = changedSet.has(c);
          const classes = [isNum ? 'num' : '', isChanged ? 'cell-changed' : ''].filter(Boolean).join(' ');
          const clsAttr = classes ? ` class="${classes}"` : '';
          let cellInner = escapeHtml(r[c]);
          if (c === 'VERSIÓN') {
            const vStr = String(r[c] || '');
            const pCls = vStr.includes('ORIGINAL') ? 'pill' : (vStr.includes('PROPUESTO') ? 'pill pill-warn' : 'pill pill-ok');
            cellInner = `<span class="${pCls}">${escapeHtml(vStr)}</span>`;
          } else if (isChanged && origMap[c] !== undefined) {
            cellInner += `<span class="orig-hint">antes: ${escapeHtml(origMap[c])}</span>`;
          }
          html += `<td${clsAttr}>${cellInner}</td>`;
        }
        html += '</tr>';
      }
      return html + '</tbody></table>';
    }

    let csvCache = {
      preview_rows: [], all_rows: null, orig_rows: null, diff_data: null,
      display_columns: [], columns: [], total_rows: 0, modified_rows_total: 0,
      has_previous_version: false, filename: '', preamble_title: ''
    };
    let csvViewMode = 'current';
    let showFullCsv = false;
    let showAllCsvCols = false;
    let persistChangesMode = true;

    function setPersistMode(flag) {
      persistChangesMode = Boolean(flag);
      const bSave = document.getElementById('pbtn_save');
      const bNoSave = document.getElementById('pbtn_nosave');
      if (bSave) bSave.className = persistChangesMode ? 'btn btn-pill btn-primary' : 'btn btn-pill';
      if (bNoSave) bNoSave.className = (!persistChangesMode) ? 'btn btn-pill btn-primary' : 'btn btn-pill';
      updateEditModeBanner();
    }

    function updateEditModeBanner() {
      const modCount = csvCache.modified_rows_total || 0;
      const totalFmt = Number(csvCache.total_rows || 0).toLocaleString('es-CO');
      const banner = document.getElementById('edit_mode_banner');
      const notice = document.getElementById('query_base_notice');
      const pill = document.getElementById('query_base_pill');
      if (!banner || !notice || !pill) return;

      if (persistChangesMode && modCount > 0) {
        banner.className = 'mode-banner is-modified';
        notice.textContent = `ATENCIÓN: Estás editando sobre el CSV YA MODIFICADO (${modCount} fila${modCount === 1 ? '' : 's'} con cambios acumulados de ${totalFmt}). Tu próxima edición se sumará a este CSV.`;
        pill.textContent = `Guardando sobre CSV Modificado (${modCount})`;
        pill.className = 'pill pill-ok';
      } else if (persistChangesMode) {
        banner.className = 'mode-banner';
        notice.textContent = `Base activa: CSV Original intacto (${totalFmt} filas). Si haces una edición, se guardará para seguir modificando el nuevo CSV.`;
        pill.textContent = 'Modo: Guardar y seguir editando';
        pill.className = 'pill pill-solid';
      } else {
        banner.className = 'mode-banner';
        notice.textContent = `Modo SIN GUARDAR activo: tu petición operará únicamente sobre el CSV Original limpio (${totalFmt} filas), sin guardar ni acumular cambios anteriores.`;
        pill.textContent = 'Modo: Solo CSV Original (sin guardar)';
        pill.className = 'pill pill-warn';
      }
    }

    async function setCsvViewMode(mode) {
      csvViewMode = mode;
      ['current', 'original', 'diff'].forEach(m => {
        const b = document.getElementById('vbtn_' + m);
        if (b) b.className = (m === mode) ? 'btn btn-pill btn-primary' : 'btn btn-pill';
      });
      if (mode === 'original' && !csvCache.orig_rows) {
        const d = await (await fetch('/v1/csv/all?version=original')).json();
        csvCache.orig_rows = d.rows || [];
      } else if (mode === 'diff') {
        const d = await (await fetch('/v1/csv/all?version=diff')).json();
        csvCache.diff_data = d;
      } else if (mode === 'current' && showFullCsv && !csvCache.all_rows) {
        const d = await (await fetch('/v1/csv/all?version=current')).json();
        csvCache.all_rows = d.rows || [];
      }
      renderActiveCsvTable();
    }

    async function switchWorkingVersion(target) {
      const msg = target === 'original'
        ? '¿Restaurar el CSV Original como base activa para nuevas consultas y ediciones?'
        : '¿Volver a la versión inmediatamente anterior (deshaciendo el último cambio aplicado)?';
      if (!confirm(msg)) return;
      const res = await fetch('/v1/csv/switch-version', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target })
      });
      const d = await res.json();
      if (!res.ok) { alert('Aviso: ' + d.detail); return; }
      csvViewMode = 'current';
      await setCsvViewMode('current');
      await refreshCsvState();
    }

    let recordsCache = { rows: [], display_columns: [], all_columns: [], baseSub: '' };
    let editResultCache = {
      active: false, diffRows: [], diffDispCols: [], diffAllCols: [],
      fullDlRows: [], fullDlDispCols: [], fullDlAllCols: [], baseSub: ''
    };
    let recordsEditView = 'full_download';
    let showFullRecords = false;
    let showAllRecordsCols = false;

    function setRecordsEditView(view) {
      recordsEditView = view;
      const bFull = document.getElementById('rvbtn_full_dl');
      const bDiff = document.getElementById('rvbtn_diff_only');
      const miniWrap = document.getElementById('records_mini_diff');
      if (bFull) bFull.className = (view === 'full_download') ? 'btn btn-pill btn-primary' : 'btn btn-pill';
      if (bDiff) bDiff.className = (view === 'diff_only') ? 'btn btn-pill btn-primary' : 'btn btn-pill';

      if (view === 'full_download' && editResultCache.fullDlRows.length) {
        if (miniWrap) {
          miniWrap.style.display = 'block';
          const mCols = editResultCache.diffAllCols.length ? editResultCache.diffAllCols : editResultCache.diffDispCols;
          document.getElementById('records_mini_diff_table').innerHTML = renderTable(editResultCache.diffRows.slice(0, 12), mCols);
        }
        showAllRecordsCols = true;
        recordsCache = {
          rows: editResultCache.fullDlRows,
          display_columns: editResultCache.fullDlDispCols,
          all_columns: editResultCache.fullDlAllCols,
          baseSub: 'Todos los datos del CSV descargable (modificados resaltados en verde + no modificados)'
        };
      } else {
        if (miniWrap) miniWrap.style.display = 'none';
        recordsCache = {
          rows: editResultCache.diffRows,
          display_columns: editResultCache.diffDispCols,
          all_columns: editResultCache.diffAllCols,
          baseSub: editResultCache.baseSub
        };
      }
      renderRecordsTable();
    }

    function filterRowsBySearch(rows, query) {
      const q = String(query || '').trim().toLowerCase();
      if (!q) return rows;
      return rows.filter(r => Object.values(r).some(v => String(v ?? '').toLowerCase().includes(q)));
    }

    function renderActiveCsvTable() {
      let cols = showAllCsvCols ? csvCache.columns : csvCache.display_columns;
      let baseRows = [];
      if (csvViewMode === 'diff' && csvCache.diff_data) {
        baseRows = csvCache.diff_data.rows || [];
        cols = showAllCsvCols ? csvCache.diff_data.columns : csvCache.diff_data.display_columns;
      } else if (csvViewMode === 'original' && csvCache.orig_rows) {
        baseRows = showFullCsv ? csvCache.orig_rows : csvCache.orig_rows.slice(0, 6);
      } else {
        baseRows = (showFullCsv && csvCache.all_rows) ? csvCache.all_rows : csvCache.preview_rows;
      }
      const searchQ = showFullCsv ? document.getElementById('csv_search_input').value : '';
      const filtered = filterRowsBySearch(baseRows, searchQ);
      const countFmt = Number(csvCache.total_rows || 0).toLocaleString('es-CO');
      document.getElementById('csv_preview_table').innerHTML = renderTable(filtered, cols);
      const modeLbl = csvViewMode === 'diff' ? 'Comparativa Original vs Modificado' : (csvViewMode === 'original' ? 'CSV Original' : 'CSV Actual');
      document.getElementById('csv_preview_foot').textContent =
        `[${modeLbl}] Mostrando ${filtered.length.toLocaleString('es-CO')} de ${countFmt} filas (${cols.length} columnas)` +
        (csvCache.preamble_title ? ` · ${csvCache.preamble_title}` : '');
      const fullLabel = showFullCsv ? 'Vista compacta (6)' : `Ver todo el CSV (${countFmt})`;
      const colLabel = showAllCsvCols ? 'Columnas principales' : `Todas las columnas (${csvCache.columns.length})`;
      document.getElementById('btn_toggle_all_csv').textContent = fullLabel;
      document.getElementById('btn_foot_all_csv').textContent = fullLabel;
      document.getElementById('btn_toggle_csv_cols').textContent = colLabel;
      document.getElementById('btn_foot_csv_cols').textContent = colLabel;
    }

    async function toggleFullCsvView() {
      showFullCsv = !showFullCsv;
      const sw = document.getElementById('csv_search_wrap');
      if (showFullCsv) {
        document.getElementById('btn_toggle_all_csv').textContent = 'Cargando...';
        document.getElementById('btn_foot_all_csv').textContent = 'Cargando...';
        if (!csvCache.all_rows) {
          const allData = await (await fetch('/v1/csv/all')).json();
          csvCache.all_rows = allData.rows || [];
          csvCache.columns = allData.columns || csvCache.columns;
        }
        sw.style.display = 'block';
      } else {
        sw.style.display = 'none';
      }
      renderActiveCsvTable();
    }

    function toggleCsvColumns() {
      showAllCsvCols = !showAllCsvCols;
      renderActiveCsvTable();
    }

    function renderRecordsTable() {
      const hasAllCols = recordsCache.all_columns && recordsCache.all_columns.length > 0;
      const cols = (showAllRecordsCols && hasAllCols) ? recordsCache.all_columns : recordsCache.display_columns;
      const searchQ = showFullRecords ? document.getElementById('rec_search_input').value : '';
      const filtered = filterRowsBySearch(recordsCache.rows, searchQ);
      const sliceLimit = (editResultCache.active && recordsEditView === 'full_download') ? 25 : 10;
      const shown = showFullRecords ? filtered : filtered.slice(0, sliceLimit);
      document.getElementById('records_table').innerHTML = renderTable(shown, cols);
      const summaryTxt = `Mostrando ${shown.length.toLocaleString('es-CO')} de ${filtered.length.toLocaleString('es-CO')} registros · ${recordsCache.baseSub}`;
      document.getElementById('records_sub').textContent = summaryTxt;
      document.getElementById('records_foot').textContent = summaryTxt;
      const recLabel = showFullRecords ? `Vista compacta (${sliceLimit})` : `Ver todos (${recordsCache.rows.length.toLocaleString('es-CO')})`;
      const colLabel = showAllRecordsCols ? 'Columnas principales' : `Todas las columnas (${recordsCache.all_columns.length})`;
      document.getElementById('btn_toggle_all_records').textContent = recLabel;
      document.getElementById('btn_foot_all_records').textContent = recLabel;
      document.getElementById('btn_toggle_rec_cols').textContent = colLabel;
      document.getElementById('btn_foot_rec_cols').textContent = colLabel;
      document.getElementById('btn_toggle_rec_cols').style.display = hasAllCols ? 'inline-flex' : 'none';
      document.getElementById('btn_foot_rec_cols').style.display = hasAllCols ? 'inline-flex' : 'none';
    }

    function toggleFullRecordsView() {
      showFullRecords = !showFullRecords;
      document.getElementById('rec_search_wrap').style.display = showFullRecords ? 'block' : 'none';
      renderRecordsTable();
    }

    function toggleRecordsColumns() {
      showAllRecordsCols = !showAllRecordsCols;
      renderRecordsTable();
    }

    let modalSource = 'csv';
    let modalAllCols = true;

    async function openFullscreenModal(source) {
      modalSource = source;
      modalAllCols = true;
      document.getElementById('modal_search').value = '';
      document.getElementById('fullscreen_modal').classList.add('open');
      if (source === 'csv') {
        document.getElementById('modal_table_wrap').innerHTML = '<p class="card-sub" style="padding:16px">Cargando filas...</p>';
        if (csvViewMode === 'original' && !csvCache.orig_rows) {
          csvCache.orig_rows = (await (await fetch('/v1/csv/all?version=original')).json()).rows || [];
        } else if (csvViewMode === 'diff' && !csvCache.diff_data) {
          csvCache.diff_data = await (await fetch('/v1/csv/all?version=diff')).json();
        } else if (!csvCache.all_rows) {
          const allData = await (await fetch('/v1/csv/all?version=current')).json();
          csvCache.all_rows = allData.rows || [];
          csvCache.columns = allData.columns || csvCache.columns;
        }
      }
      renderModalTable();
    }

    function closeFullscreenModal() {
      document.getElementById('fullscreen_modal').classList.remove('open');
    }

    function toggleModalColumns() {
      modalAllCols = !modalAllCols;
      renderModalTable();
    }

    function renderModalTable() {
      const q = document.getElementById('modal_search').value;
      let rows = [];
      let allCols = [];
      let mainCols = [];
      if (modalSource === 'csv') {
        if (csvViewMode === 'diff' && csvCache.diff_data) {
          rows = csvCache.diff_data.rows || [];
          allCols = csvCache.diff_data.columns || [];
          mainCols = csvCache.diff_data.display_columns || [];
        } else if (csvViewMode === 'original' && csvCache.orig_rows) {
          rows = csvCache.orig_rows;
          allCols = csvCache.columns;
          mainCols = csvCache.display_columns;
        } else {
          rows = csvCache.all_rows || csvCache.preview_rows;
          allCols = csvCache.columns;
          mainCols = csvCache.display_columns;
        }
      } else {
        rows = recordsCache.rows || [];
        allCols = recordsCache.all_columns.length ? recordsCache.all_columns : recordsCache.display_columns;
        mainCols = recordsCache.display_columns;
      }
      const cols = modalAllCols ? allCols : mainCols;
      const filtered = filterRowsBySearch(rows, q);
      const vLabel = csvViewMode === 'diff' ? 'Original vs Modificado' : (csvViewMode === 'original' ? 'Original' : 'Modificado Actual');
      document.getElementById('modal_title').textContent = modalSource === 'csv' ? `CSV (${vLabel}) · ${csvCache.filename}` : `Resultados · ${document.getElementById('records_title').textContent}`;
      document.getElementById('modal_sub').textContent = `Mostrando ${filtered.length.toLocaleString('es-CO')} de ${rows.length.toLocaleString('es-CO')} filas`;
      document.getElementById('modal_cols_btn').textContent = modalAllCols ? 'Solo columnas principales' : 'Ver todas las columnas';
      document.getElementById('modal_table_wrap').innerHTML = renderTable(filtered, cols);
    }

    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeFullscreenModal(); });

    async function refreshCsvState() {
      const res = await fetch('/v1/csv/current');
      const d = await res.json();
      csvCache = {
        preview_rows: d.preview_rows || [],
        all_rows: null,
        orig_rows: null,
        diff_data: null,
        display_columns: d.display_columns || d.columns || [],
        columns: d.columns || [],
        total_rows: d.total_rows || 0,
        modified_rows_total: d.modified_rows_total || 0,
        has_previous_version: Boolean(d.has_previous_version),
        filename: d.filename || '',
        preamble_title: d.preamble_title || ''
      };
      if (showFullCsv && csvViewMode === 'current') {
        const allData = await (await fetch('/v1/csv/all?version=current')).json();
        csvCache.all_rows = allData.rows || [];
      } else if (csvViewMode === 'original') {
        const origData = await (await fetch('/v1/csv/all?version=original')).json();
        csvCache.orig_rows = origData.rows || [];
      } else if (csvViewMode === 'diff') {
        csvCache.diff_data = await (await fetch('/v1/csv/all?version=diff')).json();
      }
      const modCount = csvCache.modified_rows_total;
      const badge = document.getElementById('active_base_badge');
      badge.textContent = modCount > 0
        ? `Editando sobre: CSV Modificado (${modCount} fila${modCount === 1 ? '' : 's'} con cambios)`
        : 'Editando sobre: CSV Original (sin cambios aún)';
      badge.className = modCount > 0 ? 'pill pill-ok' : 'pill';
      document.getElementById('btn_undo_prev').style.display = csvCache.has_previous_version ? 'inline-flex' : 'none';
      document.getElementById('btn_reset_orig').style.display = modCount > 0 ? 'inline-flex' : 'none';

      const countFmt = Number(csvCache.total_rows || 0).toLocaleString('es-CO');
      document.getElementById('csv_meta').textContent =
        `${csvCache.filename} · ${countFmt} filas · ${modCount} modificadas respecto al original`;
      updateEditModeBanner();
      renderActiveCsvTable();
    }

    async function commitEphemeralAndContinue() {
      const res = await fetch('/v1/csv/commit-ephemeral', { method: 'POST' });
      const d = await res.json();
      if (!res.ok) { alert('Aviso: ' + d.detail); return; }
      setPersistMode(true);
      await refreshCsvState();
      const box = document.getElementById('edit_decision_box');
      box.className = 'decision-box';
      document.getElementById('edit_decision_title').textContent =
        `Cambio GUARDADO en el CSV activo (${d.modified_rows_total} fila(s) modificadas en total)`;
      document.getElementById('edit_decision_desc').textContent =
        'Ahora estás trabajando sobre el CSV modificado. Tus próximas ediciones se sumarán sobre este CSV.';
      await reloadDownloadPreviewIntoResults();
    }

    async function revertToOriginalNoSave() {
      const res = await fetch('/v1/csv/switch-version', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: 'original' })
      });
      const d = await res.json();
      if (!res.ok) { alert('Aviso: ' + d.detail); return; }
      setPersistMode(false);
      csvViewMode = 'current';
      await setCsvViewMode('current');
      await refreshCsvState();
      const box = document.getElementById('edit_decision_box');
      box.className = 'decision-box unsaved';
      document.getElementById('edit_decision_title').textContent =
        'CSV Original restaurado · Modo SIN GUARDAR activado';
      document.getElementById('edit_decision_desc').textContent =
        'Se descartaron los cambios acumulados. Tus próximas peticiones modificarán únicamente el CSV Original sin guardar cambios.';
      await reloadDownloadPreviewIntoResults();
    }

    async function undoLastStep() {
      const res = await fetch('/v1/csv/switch-version', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target: 'previous' })
      });
      const d = await res.json();
      if (!res.ok) { alert('Aviso: ' + d.detail); return; }
      await refreshCsvState();
      const box = document.getElementById('edit_decision_box');
      box.className = 'decision-box';
      document.getElementById('edit_decision_title').textContent =
        `Último cambio deshecho · CSV activo quedó con ${d.modified_rows_total} fila(s) modificadas`;
      document.getElementById('edit_decision_desc').textContent =
        'Se volvió a la versión inmediatamente anterior del CSV.';
      await reloadDownloadPreviewIntoResults();
    }

    async function reloadDownloadPreviewIntoResults() {
      if (!editResultCache.active) return;
      const dlData = await (await fetch('/v1/csv/all?version=download_preview')).json();
      editResultCache.fullDlRows = dlData.rows || [];
      editResultCache.fullDlDispCols = dlData.display_columns || [];
      editResultCache.fullDlAllCols = dlData.columns || [];
      setRecordsEditView(recordsEditView);
    }

    function renderEditDecisionBox(csvEv) {
      const box = document.getElementById('edit_decision_box');
      const titleEl = document.getElementById('edit_decision_title');
      const descEl = document.getElementById('edit_decision_desc');
      const actEl = document.getElementById('edit_decision_actions');
      if (!csvEv || !csvEv.executed || csvEv.operation_kind === 'consulta_lectura') {
        box.style.display = 'none';
        return;
      }
      box.style.display = 'block';
      const dlTot = Number(csvEv.download_preview_total_rows || csvCache.total_rows || 0).toLocaleString('es-CO');
      const dlMod = Number(csvEv.download_preview_modified_rows || csvEv.affected_count || 0);
      const priorMod = Number(csvEv.prior_modified_rows || 0);
      const curMod = Number(csvEv.current_modified_rows || 0);

      if (csvEv.persisted_to_working_csv) {
        box.className = 'decision-box';
        titleEl.textContent = priorMod > 0
          ? `Editaste el CSV YA MODIFICADO (${priorMod} cambio(s) previo(s) -> ahora ${curMod} fila(s) modificadas guardadas)`
          : `Cambio GUARDADO en el CSV activo (${curMod} fila(s) modificadas respecto al Original)`;
        descEl.textContent =
          `El descargable incluye las ${dlTot} filas completas (${dlMod} modificada(s) + todas las no modificadas). ` +
          `¿Cómo deseas continuar en tu siguiente petición?`;
        actEl.innerHTML =
          `<button type="button" class="btn btn-primary" onclick="setPersistMode(true)">Seguir modificando este CSV nuevo (${curMod} cambio${curMod === 1 ? '' : 's'})</button>` +
          (priorMod > 0 ? `<button type="button" class="btn" onclick="undoLastStep()">Deshacer solo este último cambio</button>` : '') +
          `<button type="button" class="btn" onclick="revertToOriginalNoSave()">No guardar cambios y seguir sobre el CSV Original</button>` +
          `<a class="btn" href="/v1/csv/download?version=download_preview">Descargar este CSV (${dlTot} filas)</a>`;
      } else {
        box.className = 'decision-box unsaved';
        titleEl.textContent = `Modo SIN GUARDAR: Editaste sobre el CSV Original sin guardar en la base activa`;
        descEl.textContent =
          `El CSV Original activo sigue intacto (0 cambios acumulados), pero abajo puedes ver y descargar el resultado completo (${dlTot} filas: ${dlMod} modificada(s) + no modificadas). ` +
          `¿Quieres guardar este cambio para seguir editando encima o mantener el CSV Original sin guardar?`;
        actEl.innerHTML =
          `<button type="button" class="btn btn-primary" onclick="commitEphemeralAndContinue()">Guardar este cambio y seguir modificando el CSV nuevo</button>` +
          `<button type="button" class="btn" onclick="setPersistMode(false)">Seguir modificando el CSV Original sin guardar</button>` +
          `<a class="btn" href="/v1/csv/download?version=download_preview">Descargar CSV con este cambio (${dlTot} filas)</a>`;
      }
    }

    async function uploadEmployeeCsv(e) {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        const res = await fetch('/v1/csv/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ csv_text: ev.target.result, filename: file.name })
        });
        const d = await res.json();
        if (!res.ok) { alert('Error cargando CSV: ' + d.detail); return; }
        await refreshCsvState();
      };
      reader.readAsText(file);
    }

    async function reloadDemoEmployees() {
      const s = await (await fetch('/v1/csv/sample-employees')).json();
      await fetch('/v1/csv/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_text: s.csv_text, filename: s.filename })
      });
      await refreshCsvState();
    }

    async function toggleDiagnosticsPanel() {
      const panel = document.getElementById('diagnostics_panel');
      if (panel.style.display === 'block') {
        panel.style.display = 'none';
        return;
      }
      panel.style.display = 'block';
      document.getElementById('diag_kpis').innerHTML = '<span class="pill pill-warn">Analizando dotación, equidad salarial y anomalías...</span>';
      document.getElementById('diag_recs_list').innerHTML = '';
      try {
        const d = await (await fetch('/v1/csv/diagnostics')).json();
        const ov = d.overview || {};
        const an = d.anomalies || {};
        document.getElementById('diag_kpis').innerHTML =
          `<span class="pill">Empleados · ${Number(ov.total_employees || 0).toLocaleString('es-CO')}</span>` +
          `<span class="pill">Áreas · ${ov.num_areas || 0}</span>` +
          `<span class="pill">Sedes · ${ov.num_cities || 0}</span>` +
          `<span class="pill ${ov.absence_rate_pct >= 15 ? 'pill-warn' : 'pill-ok'}">Ausentismo · ${ov.absence_rate_pct || 0}%</span>` +
          `<span class="pill">Salario prom. · ${escapeHtml(ov.avg_salary || 'N/A')}</span>` +
          `<span class="pill ${(an.duplicate_ids?.length || an.duplicate_emails?.length) ? 'pill-danger' : 'pill-ok'}">Duplicados · ${(an.duplicate_ids?.length || 0) + (an.duplicate_emails?.length || 0)}</span>` +
          `<span class="pill ${(an.low_salary_outliers_count || 0) > 0 ? 'pill-warn' : 'pill'}">Salarios atípicos · ${(an.low_salary_outliers_count || 0) + (an.high_salary_outliers_count || 0)}</span>`;
        document.getElementById('diag_recs_list').innerHTML = (d.recommendations || [])
          .map(r => `<li style="margin-bottom:6px">${escapeHtml(r)}</li>`)
          .join('');
      } catch (err) {
        document.getElementById('diag_kpis').innerHTML = `<span class="pill pill-danger">Error: ${escapeHtml(err.message)}</span>`;
      }
    }

    function runAdvisorPreset() {
      setPreset('Analiza la cantidad de empleados por área y ciudad y dame consejos de dónde conviene contratar más personal, cobertura por ausentismo y anomalías');
      runAnalysis();
    }

    async function uploadPolicyFile(e) {
      const file = e.target.files[0];
      if (!file) return;
      const strip = document.getElementById('policy_upload_strip');
      strip.style.display = 'block';
      strip.innerHTML = `<span class="pill pill-warn">Indexando nueva política '${escapeHtml(file.name)}' en el Motor RAG...</span>`;
      const reader = new FileReader();
      reader.onload = async (ev) => {
        try {
          const res = await fetch('/v1/rag/upload-policy', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: file.name, content: ev.target.result })
          });
          const d = await res.json();
          if (!res.ok) throw new Error(d.detail || 'Error subiendo política');
          strip.innerHTML = `<span class="pill pill-ok">Política '${escapeHtml(d.filename)}' agregada al RAG · Ahora hay ${d.documents_total} documentos (${d.chunks_indexed} fragmentos indexados).</span>`;
        } catch (err) {
          strip.innerHTML = `<span class="pill pill-danger">Error: ${escapeHtml(err.message)}</span>`;
        }
      };
      reader.readAsText(file);
    }

    async function checkHealth() {
      const strip = document.getElementById('health_strip');
      strip.style.display = 'block';
      strip.innerHTML = '<span class="pill pill-warn">Verificando estado de los modelos...</span>';
      try {
        const d = await (await fetch('/health')).json();
        strip.innerHTML =
          `<div class="pill-row">` +
          `<span class="pill pill-ok">RAG · ${d.models['1_rag_encoder'].chunks_indexed} fragmentos</span>` +
          `<span class="pill ${d.governance_mode === 'lora_finetuned' ? 'pill-ok' : 'pill-warn'}">LoRA · ${d.governance_mode}</span>` +
          `<span class="pill pill-ok">PyTorch MLP · ${d.models['3_credit_mlp_pytorch'].mode}</span>` +
          `<span class="pill">Decoder · ${d.llm_model}</span>` +
          `<span class="pill ${d.neo4j_connected ? 'pill-ok' : 'pill-warn'}">Neo4j · ${d.neo4j_connected ? 'En vivo' : 'Modo espejo'}</span>` +
          `</div>`;
      } catch (err) {
        strip.innerHTML = `<span class="pill pill-danger">Error: ${escapeHtml(err.message)}</span>`;
      }
    }

    async function runAnalysis() {
      const sec = document.getElementById('result_section');
      sec.style.display = 'block';
      const mode = document.getElementById('exec_mode').value;
      document.getElementById('result_pills').innerHTML = `<span class="pill pill-warn">Ejecutando modo ${mode}... (revisa la terminal de Docker)</span>`;
      document.getElementById('models_2x2').innerHTML = '';
      document.getElementById('model_4b_wrap').innerHTML = '';
      document.getElementById('records_card').style.display = 'none';
      document.getElementById('hitl_box').style.display = 'none';
      document.getElementById('edit_decision_box').style.display = 'none';
      document.getElementById('advisory_box').style.display = 'none';
      document.getElementById('sql_executed_bar').style.display = 'none';
      document.getElementById('records_edit_view_bar').style.display = 'none';
      document.getElementById('records_mini_diff').style.display = 'none';
      editResultCache.active = false;
      latestPendingId = null;

      try {
        const tauVal = parseFloat(String(document.getElementById('temperature').value).replace(',', '.')) || 0.15;
        const res = await fetch('/v1/analyze-operation', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            user_id: document.getElementById('user_id').value,
            user_role: document.getElementById('user_role').value,
            action: document.getElementById('action').value,
            mode: mode,
            temperature: tauVal,
            top_k_rag: 3,
            comment: document.getElementById('op_comment').value,
            confirm_critical: document.getElementById('confirm_critical').checked,
            persist_changes: persistChangesMode,
            log_to_neo4j: true
          })
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || JSON.stringify(d));

        const csvEv = d.csv_execution || {};
        const risk = d.final_risk_level || csvEv.deterministic_risk || '0_ninguno';
        const riskCls = (risk === 'prohibido' || risk === '4_critico') ? 'pill-danger' : (risk === '0_ninguno' ? 'pill-ok' : 'pill-solid');

        document.getElementById('result_pills').innerHTML =
          `<span class="pill">Modo · ${d.mode}</span>` +
          `<span class="pill ${riskCls}">Riesgo · ${risk}</span>` +
          `<span class="pill">CSV · ${csvEv.status || 'N/A'}</span>` +
          `<span class="pill">${d.elapsed_sec} s</span>` +
          (d.neo4j_audit ? `<span class="pill">Neo4j SHA-256 · ${d.neo4j_audit.sha256_hash.slice(0, 12)}...</span>` : '');

        if (csvEv.status === 'PENDIENTE_APROBACION_HITL' && csvEv.pending_change_id) {
          latestPendingId = csvEv.pending_change_id;
          document.getElementById('hitl_msg').textContent = `${csvEv.message} (ID: ${latestPendingId})`;
          document.getElementById('hitl_box').style.display = 'block';
        }
        renderEditDecisionBox(csvEv);
        if (csvEv.recommendations && csvEv.recommendations.length) {
          document.getElementById('advisory_box').style.display = 'block';
          document.getElementById('advisory_recs_list').innerHTML = csvEv.recommendations
            .map(r => `<li style="margin-bottom:6px">${escapeHtml(r)}</li>`)
            .join('');
        }
        if (csvEv.sql_executed) {
          const sqlBar = document.getElementById('sql_executed_bar');
          sqlBar.style.display = 'block';
          sqlBar.innerHTML = `<span class="pill pill-ok" style="margin-right:8px">SQL Seguro (Solo lectura)</span><code style="font-size:11.8px">${escapeHtml(csvEv.sql_executed)}</code>`;
        }

        const cmp = d.comparison;
        let cards = '';

        if (cmp.model_1_rag_only && cmp.model_1_rag_only.length) {
          const ragTxt = cmp.model_1_rag_only.map(h =>
            `#${h.rank} [cos=${h.cosine_similarity}] ${h.rule_id} (${h.policy_file})\n${h.clean_text}`
          ).join('\n\n');
          cards += `<div class="card" style="margin-top:0"><div class="model-eyebrow">Modelo 1</div><div class="model-name">Solo RAG · similitud coseno (texto completo)</div><pre class="codebox">${escapeHtml(ragTxt)}</pre></div>`;
        }
        if (cmp.model_2_lora_only) {
          const g = cmp.model_2_lora_only;
          cards += `<div class="card" style="margin-top:0"><div class="model-eyebrow">Modelo 2</div><div class="model-name">Solo LoRA reentrenado (${escapeHtml(d.governance_mode)})</div><pre class="codebox">${escapeHtml(JSON.stringify({
            riesgo_crudo_lora: g.raw_risk_level,
            riesgo_final_lora: g.final_risk_level,
            autoridad: g.approval_role,
            reversible: g.reversible,
            alerta_seguridad: g.alert_security,
            confianza: g.confidence,
            escalado_por_confianza_menor_085: g.escalated_by_low_confidence,
            probabilidades_6_clases: g.risk_probabilities
          }, null, 2))}</pre></div>`;
        }
        if (cmp.model_3_csv_securedb) {
          const c = cmp.model_3_csv_securedb;
          cards += `<div class="card" style="margin-top:0"><div class="model-eyebrow">Modelo 3</div><div class="model-name">Reglas deterministas sobre el CSV</div><pre class="codebox">${escapeHtml(JSON.stringify(c, null, 2))}</pre></div>`;
        }
        if (cmp.model_4a_llm_pure) {
          cards += `<div class="card" style="margin-top:0"><div class="model-eyebrow">Modelo 4A</div><div class="model-name">LLM generativo puro (sin RAG ni CSV)</div><div class="prosebox">${escapeHtml(cmp.model_4a_llm_pure.response_text)}</div></div>`;
        }
        document.getElementById('models_2x2').innerHTML = cards;

        if (cmp.model_4b_llm_hybrid_fusion) {
          document.getElementById('model_4b_wrap').innerHTML =
            `<div class="card card-highlight">` +
            `<div class="card-head" style="margin-bottom:10px">` +
            `<div><div class="model-eyebrow">Modelo 4B</div><div class="model-name" style="margin-bottom:0">Fusión híbrida · LLM guiado por RAG + LoRA + CSV</div></div>` +
            `<span class="pill pill-solid">RESPUESTA FINAL</span>` +
            `</div>` +
            `<div class="prosebox">${escapeHtml(cmp.model_4b_llm_hybrid_fusion.response_text)}</div>` +
            `</div>`;
        }

        // Tabla de registros consultados o vista previa de cambios (con vista completa del CSV descargable)
        const recCard = document.getElementById('records_card');
        showFullRecords = false;
        showAllRecordsCols = false;
        document.getElementById('rec_search_wrap').style.display = 'none';
        document.getElementById('rec_search_input').value = '';
        if (csvEv.matched_rows && csvEv.matched_rows.length) {
          recCard.style.display = 'block';
          document.getElementById('records_edit_view_bar').style.display = 'none';
          document.getElementById('records_mini_diff').style.display = 'none';
          document.getElementById('records_title').textContent = 'Registros consultados';
          document.getElementById('records_right_meta').textContent = d.csv_preamble || '';
          recordsCache = {
            rows: csvEv.matched_rows,
            display_columns: csvEv.display_columns || [],
            all_columns: csvEv.all_columns || [],
            baseSub: `Filtros: ${(csvEv.applied_filters || []).join(', ')}`
          };
          renderRecordsTable();
        } else if (csvEv.preview_changes && csvEv.preview_changes.length) {
          recCard.style.display = 'block';
          document.getElementById('records_right_meta').textContent = d.csv_preamble || '';
          if (csvEv.executed) {
            const dlData = await (await fetch('/v1/csv/all?version=download_preview')).json();
            editResultCache = {
              active: true,
              diffRows: csvEv.preview_changes,
              diffDispCols: csvEv.display_columns || [],
              diffAllCols: csvEv.all_columns || [],
              fullDlRows: dlData.rows || [],
              fullDlDispCols: dlData.display_columns || [],
              fullDlAllCols: dlData.columns || [],
              baseSub: `${csvEv.affected_count} empleado(s) editado(s)`
            };
            document.getElementById('records_title').textContent = csvEv.persisted_to_working_csv
              ? 'CSV resultante descargable · Todos los datos (modificados + no modificados)'
              : 'Vista previa del CSV descargable (Modo sin guardar · Base Original intacta)';
            document.getElementById('records_edit_view_bar').style.display = 'flex';
            setRecordsEditView('full_download');
          } else {
            document.getElementById('records_edit_view_bar').style.display = 'none';
            document.getElementById('records_mini_diff').style.display = 'none';
            document.getElementById('records_title').textContent = 'Vista previa Original vs Propuesto (pendiente de aprobación)';
            recordsCache = {
              rows: csvEv.preview_changes,
              display_columns: csvEv.display_columns || [],
              all_columns: csvEv.all_columns || [],
              baseSub: `${csvEv.affected_count} empleado(s) afectado(s)`
            };
            renderRecordsTable();
          }
        } else if (csvEv.operation_kind === 'consulta_lectura') {
          recCard.style.display = 'block';
          document.getElementById('records_title').textContent = 'Registros consultados';
          document.getElementById('records_sub').textContent = `0 coincidencias · Filtros: ${(csvEv.applied_filters || []).join(', ')}`;
          document.getElementById('records_table').innerHTML = '<p class="card-sub">Ningún registro cumple todas las condiciones del filtro.</p>';
        }

        await refreshCsvState();
      } catch (err) {
        document.getElementById('result_pills').innerHTML = `<span class="pill pill-danger">Error: ${escapeHtml(err.message)}</span>`;
      }
    }

    async function approvePending() {
      if (!latestPendingId) return;
      const res = await fetch('/v1/csv/approve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          change_id: latestPendingId,
          approver_id: document.getElementById('apr_user').value,
          approver_role: document.getElementById('apr_role').value,
          comment: document.getElementById('apr_comment').value,
          confirm_critical: document.getElementById('apr_confirm').checked
        })
      });
      const d = await res.json();
      if (!res.ok) { alert('Aprobación rechazada: ' + d.detail); return; }
      document.getElementById('hitl_box').style.display = 'none';
      const dlData = await (await fetch('/v1/csv/all?version=download_preview')).json();
      editResultCache = {
        active: true,
        diffRows: d.applied_changes || [],
        diffDispCols: d.display_columns || [],
        diffAllCols: d.all_columns || [],
        fullDlRows: dlData.rows || [],
        fullDlDispCols: dlData.display_columns || [],
        fullDlAllCols: dlData.columns || [],
        baseSub: `Aprobado por ${d.approved_by} · Comentario: "${d.comment}"`
      };
      const recCard = document.getElementById('records_card');
      recCard.style.display = 'block';
      showFullRecords = false;
      document.getElementById('records_title').textContent = `Aprobado e integrado al CSV por ${d.approved_by} · Vista completa descargable`;
      document.getElementById('records_edit_view_bar').style.display = 'flex';
      setRecordsEditView('full_download');
      await refreshCsvState();
      renderEditDecisionBox({
        executed: true,
        operation_kind: 'edicion_aprobada',
        persisted_to_working_csv: true,
        prior_modified_rows: 0,
        current_modified_rows: csvCache.modified_rows_total || 1,
        download_preview_total_rows: dlData.total_rows || csvCache.total_rows,
        download_preview_modified_rows: csvCache.modified_rows_total || 1
      });
    }

    function handleCreditCsvUpload(e) {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => { document.getElementById('credit_csv_text').value = ev.target.result; };
      reader.readAsText(file);
    }
    async function loadSampleCreditCsv() {
      const d = await (await fetch('/v1/credit/sample-csv')).json();
      document.getElementById('credit_csv_text').value = d.csv_text;
    }
    async function runCreditCsvBatch() {
      const out = document.getElementById('credit_out');
      out.style.display = 'block';
      try {
        const res = await fetch('/v1/credit/predict-csv', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ csv_text: document.getElementById('credit_csv_text').value, log_to_neo4j: true })
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || JSON.stringify(d));
        const c = d.summary_counts;
        document.getElementById('credit_pills').innerHTML =
          `<span class="pill">Total · ${d.total_rows}</span>` +
          `<span class="pill pill-ok">Pre-aprobados · ${c.PRE_APROBADO}</span>` +
          `<span class="pill pill-warn">Revisión · ${c.REVISION_MANUAL}</span>` +
          `<span class="pill pill-danger">Rechazados · ${c.RECHAZO_PRELIMINAR + c.RECHAZO_KYC_PENDIENTE}</span>`;
        document.getElementById('credit_table').innerHTML = renderTable(d.predictions);
      } catch (err) {
        document.getElementById('credit_pills').innerHTML = `<span class="pill pill-danger">Error: ${escapeHtml(err.message)}</span>`;
      }
    }

    async function runTempCompare() {
      const out = document.getElementById('tau_out');
      out.style.display = 'grid';
      document.getElementById('tau_low').textContent = 'Generando...';
      document.getElementById('tau_high').textContent = 'Generando...';
      const res = await fetch('/v1/temperature-compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: document.getElementById('tau_query').value, low_tau: 0.15, high_tau: 1.10 })
      });
      const d = await res.json();
      document.getElementById('tau_low').textContent = d.low_temperature.response_text;
      document.getElementById('tau_high').textContent = d.high_temperature.response_text;
    }

    async function runVisionDemo() {
      const el = document.getElementById('vision_json');
      el.style.display = 'block';
      const d = await (await fetch('/v1/vision/validate-demo', { method: 'POST' })).json();
      el.textContent = JSON.stringify(d, null, 2);
    }

    refreshCsvState();
  </script>
</body>
</html>"""
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )
