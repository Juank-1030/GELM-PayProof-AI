"""Tests unitarios para el Módulo 6: Monitoreo y Auditoría en Grafo con Neo4j."""

from pathlib import Path

from app.neo4j_monitor import AuditEvent, Neo4jMonitoringClient


def test_audit_event_computes_deterministic_sha256():
    ev = AuditEvent(
        operation_id="OP-001",
        user_id="admin_01",
        user_role="Administrador N3",
        operation_type="governance_check",
        description="Intento de borrado de stored_events",
        model_name="KevLoRA-SecureDB",
        decision="BLOQUEO_INMEDIATO",
        confidence=0.98,
        risk_level="prohibido",
        approval_role="bloqueo",
        alert_security="si",
        timestamp="2026-11-22T20:00:00+00:00",
    )
    h1 = ev.compute_hash()
    h2 = ev.compute_hash()
    assert len(h1) == 64
    assert h1 == h2


def test_monitor_logs_events_exports_cypher_and_summarizes(tmp_path: Path):
    monitor = Neo4jMonitoringClient(auto_connect=False)
    assert monitor.connected is False

    res1 = monitor.log_event(
        AuditEvent(
            operation_id="OP-100",
            user_id="operador_01",
            user_role="Operador N1",
            operation_type="balance_query",
            description="Consulta saldo ACC-48210",
            model_name="KevLoRA-SecureDB",
            decision="EJECUCION_AUTOMATICA",
            confidence=0.95,
            risk_level="0_ninguno",
            approval_role="automatico",
            alert_security="no",
            rag_rules=[{"rule_id": "Regla 1A", "policy_file": "01_securedb_risk_matrix.md", "cosine_similarity": 0.91}],
        )
    )
    res2 = monitor.log_event(
        AuditEvent(
            operation_id="OP-101",
            user_id="admin_01",
            user_role="Administrador N3",
            operation_type="audit_tamper",
            description="Borrar stored_events",
            model_name="KevLoRA-SecureDB",
            decision="BLOQUEO_INMEDIATO",
            confidence=0.99,
            risk_level="prohibido",
            approval_role="bloqueo",
            alert_security="si",
            rag_rules=[{"rule_id": "Regla 5B", "policy_file": "05_forbidden_actions_security.md", "cosine_similarity": 0.94}],
        )
    )

    assert len(res1["sha256_hash"]) == 64
    assert res2["alert_security"] == "si"

    summary = monitor.get_dashboard_summary()
    assert summary["source"] == "local_mirror"
    assert summary["total_logged_session"] == 2

    cypher_file = monitor.export_cypher(tmp_path / "audit_graph.cypher")
    cypher_text = cypher_file.read_text(encoding="utf-8")
    assert "MERGE (op:Operacion {id: 'OP-100'})" in cypher_text
    assert "SUSTENTADA_EN" in cypher_text
    assert "Regla 5B" in cypher_text

    img_path = monitor.plot_monitoring_graph(tmp_path / "neo4j_graph.png")
    assert img_path.exists() and img_path.stat().st_size > 1000
