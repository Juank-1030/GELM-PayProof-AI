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
    assert 0.0 < body["decision"]["probability_approved"] < 1.0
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
