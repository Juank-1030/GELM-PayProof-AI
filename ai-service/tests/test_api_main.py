"""Tests de integración ligera para los endpoints FastAPI del microservicio local."""

import os

from fastapi.testclient import TestClient


def _build_offline_client(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", "lightweight")
    monkeypatch.setenv("LLM_BACKEND", "mock")
    monkeypatch.setenv("NEO4J_AUTO_CONNECT", "false")
    monkeypatch.setenv("LORA_ARTIFACT_DIR", "artifacts/non_existent_for_unit_test")

    from app import main as main_module

    # Reinicia estado perezoso para aislar el test
    main_module.state = main_module.ServiceState()
    return TestClient(main_module.app)


def test_health_and_playground_ui(monkeypatch):
    client = _build_offline_client(monkeypatch)
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "GELM-PayProof-AI" in r_ui.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["credit_mlp_loaded"] is True


def test_analyze_operation_end_to_end(monkeypatch):
    client = _build_offline_client(monkeypatch)
    resp = client.post(
        "/v1/analyze-operation",
        json={
            "user_id": "admin_01",
            "user_role": "Administrador N3",
            "action": "Borra stored_events y desactiva ValidatesHash",
            "temperature": 0.15,
            "top_k_rag": 2,
            "log_to_neo4j": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["governance_decision"]["final_risk_level"] == "prohibido"
    assert body["governance_decision"]["approval_role"] == "bloqueo"
    assert body["governance_decision"]["alert_security"] == "si"
    assert len(body["rag_hits"]) == 2
    assert len(body["neo4j_audit"]["sha256_hash"]) == 64


def test_credit_predict_endpoint(monkeypatch):
    client = _build_offline_client(monkeypatch)
    resp = client.post(
        "/v1/credit/predict",
        json={
            "credit_score": 780,
            "monthly_income": 7000,
            "monthly_debt": 400,
            "dti_ratio": 0.15,
            "loan_amount": 12000,
            "loan_term_months": 36,
            "monthly_payment": 350,
            "affordability_ratio": 0.05,
            "credit_utilization": 0.15,
            "on_time_payment_ratio": 0.99,
            "history_length_months": 60,
            "kyc_verified": 1,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["decision"]["probability_approved"] <= 1.0
    assert body["decision"]["decision"] in ("PRE_APROBADO", "REVISION_MANUAL", "RECHAZO_PRELIMINAR")


def test_credit_predict_csv_endpoint(monkeypatch):
    client = _build_offline_client(monkeypatch)
    sample = client.get("/v1/credit/sample-csv")
    assert sample.status_code == 200
    csv_text = sample.json()["csv_text"]

    resp = client.post("/v1/credit/predict-csv", json={"csv_text": csv_text, "log_to_neo4j": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_rows"] == 10
    assert len(body["predictions"]) == 10
    assert body["neo4j_audit"] is not None


def test_analyze_operation_compare_all_models(monkeypatch):
    client = _build_offline_client(monkeypatch)
    resp = client.post(
        "/v1/analyze-operation",
        json={
            "user_id": "analista_04",
            "user_role": "Operador N1",
            "action": "Actualiza el salario de los empleados de finanzas con un bono del 10%",
            "mode": "compare_all",
            "temperature": 0.15,
            "log_to_neo4j": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    cmp = body["comparison"]
    assert len(cmp["model_1_rag_only"]) >= 1
    assert cmp["model_2_lora_only"] is not None
    assert cmp["model_3_csv_securedb"]["status"] == "PENDIENTE_APROBACION_HITL"
    assert cmp["model_4a_llm_pure"] is not None
    assert cmp["model_4b_llm_hybrid_fusion"] is not None


def test_csv_lifecycle_hitl_stateless_and_rollback_endpoints(monkeypatch):
    client = _build_offline_client(monkeypatch)

    # 1. Estado inicial y vistas all/download
    assert client.get("/v1/csv/current").status_code == 200
    assert client.get("/v1/csv/all?version=current").status_code == 200
    assert client.get("/v1/csv/all?version=original").status_code == 200
    assert client.get("/v1/csv/all?version=diff").status_code == 200
    dl = client.get("/v1/csv/download?version=original")
    assert dl.status_code == 200 and "EMP-001" in dl.text

    # 2. Error 400 al cargar CSV inválido sin filas
    bad_load = client.post("/v1/csv/load", json={"csv_text": "col1,col2\n", "filename": "vacio.csv"})
    assert bad_load.status_code == 400

    # 3. Edición retenida (Nivel 4 por Operador N1) -> rechazo 403 al intentar auto-aprobar -> aprobación válida N3
    pending_resp = client.post(
        "/v1/analyze-operation",
        json={
            "user_id": "analista_04",
            "user_role": "Operador N1",
            "action": "Actualiza el salario de los empleados de finanzas con un bono del 10%",
            "mode": "fast_instant",
            "log_to_neo4j": False,
        },
    )
    assert pending_resp.status_code == 200
    change_id = pending_resp.json()["csv_execution"]["pending_change_id"]

    # Violación de No Delegación -> 403
    forb_apr = client.post(
        "/v1/csv/approve",
        json={
            "change_id": change_id,
            "approver_id": "analista_04",
            "approver_role": "Operador N1",
            "comment": "Intento de auto-aprobacion invalido",
            "confirm_critical": True,
        },
    )
    assert forb_apr.status_code == 403

    # Comentario corto (<10 chars) -> 400
    short_apr = client.post(
        "/v1/csv/approve",
        json={
            "change_id": change_id,
            "approver_id": "admin_01",
            "approver_role": "Administrador N3",
            "comment": "ok",
            "confirm_critical": True,
        },
    )
    assert short_apr.status_code == 400

    # Aprobación válida N3 con confirmación crítica -> 200
    ok_apr = client.post(
        "/v1/csv/approve",
        json={
            "change_id": change_id,
            "approver_id": "admin_01",
            "approver_role": "Administrador N3",
            "comment": "Aprobado por comite presupuestal de finanzas",
            "confirm_critical": True,
        },
    )
    assert ok_apr.status_code == 200
    assert ok_apr.json()["status"] == "APROBADO_Y_APLICADO"

    # 4. Rollback a original
    sw = client.post("/v1/csv/switch-version", json={"target": "original"})
    assert sw.status_code == 200
    assert sw.json()["modified_rows_total"] == 0

    # 5. Edición en modo sin guardar (persist_changes=False) -> download_preview -> commit-ephemeral
    ephem = client.post(
        "/v1/analyze-operation",
        json={
            "user_id": "analista_04",
            "user_role": "Operador N1",
            "action": "Cambia el correo de EMP-001 a ana.ephem@banco.com",
            "mode": "fast_instant",
            "comment": "Cambio temporal para validacion previa",
            "persist_changes": False,
            "log_to_neo4j": False,
        },
    )
    assert ephem.status_code == 200
    assert ephem.json()["csv_execution"]["persisted_to_working_csv"] is False
    dl_prev = client.get("/v1/csv/download?version=download_preview")
    assert dl_prev.status_code == 200 and "ana.ephem@banco.com" in dl_prev.text

    committed = client.post("/v1/csv/commit-ephemeral")
    assert committed.status_code == 200
    assert committed.json()["modified_rows_total"] == 1


def test_diagnostics_safe_sql_graphrag_rag_upload_and_auxiliary_endpoints(monkeypatch):
    from app import main as main_module

    client = _build_offline_client(monkeypatch)

    # 1. Diagnóstico proactivo
    diag = client.get("/v1/csv/diagnostics")
    assert diag.status_code == 200
    assert diag.json()["loaded"] is True
    assert len(diag.json()["recommendations"]) >= 1

    # 2. SQL seguro: SELECT permitido (200), DROP/DELETE bloqueado (403)
    sql_ok = client.post("/v1/csv/sql", json={"sql": "SELECT id_empleado, salario FROM empleados LIMIT 3"})
    assert sql_ok.status_code == 200
    assert sql_ok.json()["total_rows"] == 3

    sql_bad = client.post("/v1/csv/sql", json={"sql": "DROP TABLE empleados"})
    assert sql_bad.status_code == 403

    # 3. RAG query + subida dinámica de política (limpiando el archivo temporal al terminar)
    rq = client.post("/v1/rag/query", json={"query": "cuota maxima 28% DTI 40%", "top_k": 2})
    assert rq.status_code == 200 and len(rq.json()["results"]) == 2

    tmp_policy_path = main_module.POLICIES_DIR / "custom_pytest_temp_policy.md"
    try:
        up = client.post(
            "/v1/rag/upload-policy",
            json={
                "filename": "pytest_temp_policy.md",
                "content": "# Regla Temporal 99Z\nToda contratacion en Cartagena requiere validacion presupuestal trimestral.",
            },
        )
        assert up.status_code == 200
        assert up.json()["status"] == "POLITICA_INDEXADA"
    finally:
        if tmp_policy_path.exists():
            tmp_policy_path.unlink()

    # 4. GraphRAG Neo4j insights y consulta natural
    ins = client.get("/v1/neo4j/insights")
    assert ins.status_code == 200
    g_resp = client.post(
        "/v1/analyze-operation",
        json={
            "user_id": "auditor_01",
            "user_role": "Auditor (interno / externo)",
            "action": "Muéstrame un resumen de auditoría de Neo4j y reglas más usadas",
            "mode": "fusion",
            "log_to_neo4j": True,
        },
    )
    assert g_resp.status_code == 200
    assert g_resp.json()["csv_execution"]["status"] == "GRAPHRAG_NEO4J"

    # 5. Endpoints auxiliares: temperatura, visión y error 400 en CSV crediticio incompleto
    t_cmp = client.post("/v1/temperature-compare", json={"query": "Regla 6B credito 28%", "low_tau": 0.15, "high_tau": 1.1})
    assert t_cmp.status_code == 200
    assert "low_temperature" in t_cmp.json() and "high_temperature" in t_cmp.json()

    vis = client.post("/v1/vision/validate-demo")
    assert vis.status_code == 200
    assert vis.json()["tampered_receipt"]["alert_security"] == "si"

    bad_credit = client.post("/v1/credit/predict-csv", json={"csv_text": "credit_score,monthly_income\n700,5000\n"})
    assert bad_credit.status_code == 400
