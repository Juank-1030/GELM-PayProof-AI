"""Tests unitarios para el Motor de Consejos Estratégicos, SQL Seguro y GraphRAG Neo4j."""

import pytest

from app.csv_advisor import compute_csv_diagnostics, run_safe_sql_query
from app.csv_workspace import DynamicCSVWorkspace
from app.neo4j_monitor import AuditEvent, Neo4jMonitoringClient

SAMPLE_MULTI_CITY_CSV = "\n".join(
    [
        "Generado automáticamente",
        "APELLIDOS;PUESTO;CORREO;SEDE;F_INGRESO;ÁREA;BONIFICACIÓN;SAL_BASE;CÓDIGO;SITUACIÓN;DEDUCCIONES;NOMBRES",
        "Zapata;Líder;jorge.zapata@empresa.com;Medellín;2021-01-10;Ventas;$ 500.000;$ 6.000.000;1001;Activo;$ 500.000;Jorge",
        "Suarez;Analista;nubia.suarez@empresa.com;Medellín;2022-03-15;Ventas;$ 200.000;$ 4.500.000;1002;Activo;$ 400.000;Nubia",
        "Gomez;Analista;luis.gomez@empresa.com;Medellín;2023-05-20;Ventas;$ 0;$ 4.200.000;1003;Vacaciones;$ 350.000;Luis",
        "Diaz;Coordinador;ana.diaz@empresa.com;Medellín;2020-07-01;Ventas;$ 300.000;$ 5.500.000;1004;Activo;$ 450.000;Ana",
        "Rios;Ejecutivo;pedro.rios@empresa.com;Bogotá;2024-02-11;Ventas;$ 100.000;$ 4.800.000;1005;Licencia;$ 380.000;Pedro",
        "Nieto;Ingeniero;eliana.nieto@empresa.com;Medellín;2019-11-05;Tecnología;$ 1.000.000;$ 8.500.000;1006;Activo;$ 750.000;Eliana",
        "Castro;Dev;ulises.castro@empresa.com;Medellín;2023-08-19;Tecnología;$ 400.000;$ 7.200.000;1007;Activo;$ 600.000;Ulises",
        "Cano;Dev;sergio.cano@empresa.com;Bogotá;2022-09-01;Tecnología;$ 0;$ 7.000.000;1008;Activo;$ 550.000;Sergio",
        "Duplicado;Dev;sergio.cano@empresa.com;Bogotá;2022-09-01;Tecnología;$ 0;$ 7.000.000;1008;Activo;$ 550.000;Sergio2",
    ]
)


def test_diagnostics_detects_hiring_needs_absence_and_duplicates():
    ws = DynamicCSVWorkspace()
    ws.load_csv(SAMPLE_MULTI_CITY_CSV, filename="nomina_multi.csv")

    diag = compute_csv_diagnostics(ws)
    assert diag["loaded"] is True
    assert diag["overview"]["total_employees"] == 9
    assert diag["overview"]["num_areas"] == 2
    assert diag["overview"]["num_cities"] == 2
    assert "1008" in diag["anomalies"]["duplicate_ids"]
    assert "sergio.cano@empresa.com" in diag["anomalies"]["duplicate_emails"]
    assert len(diag["recommendations"]) >= 3

    # Ventas en Bogotá solo tiene 1 persona (vs 4 en Medellín) -> prioridad contratar
    ventas_bog = [r for r in diag["area_city_matrix"] if r["ÁREA"] == "Ventas" and r["SEDE"] == "Bogotá"][0]
    assert ventas_bog["empleados"] == 1
    assert "Baja dotación" in ventas_bog["estado_dotacion"]


def test_advisory_and_safe_sql_queries_in_workspace():
    ws = DynamicCSVWorkspace()
    ws.load_csv(SAMPLE_MULTI_CITY_CSV, filename="nomina_multi.csv")

    # 1. Petición en lenguaje natural pidiendo consejos de contratación
    adv = ws.evaluate_and_execute(
        "Analiza la cantidad de empleados por área y ciudad y dame consejos de dónde conviene contratar más personal",
        user_id="cfo_01",
        user_role="Aprobador (CFO / Director)",
    )
    assert adv["status"] == "RECOMENDACION_ESTRATEGICA"
    assert adv["deterministic_risk"] == "0_ninguno"
    assert len(adv["recommendations"]) >= 2
    assert "DIAGNÓSTICO Y CONSEJOS" in adv["llm_data_context"]

    # 2. Agrupación combinada Área × Ciudad por SQL seguro
    grp = ws.evaluate_and_execute(
        "¿Cuántos empleados hay por área y ciudad y cuál es su salario promedio?",
        user_id="analista_04",
        user_role="Operador N1",
    )
    assert grp["status"] == "EJECUTADO_SQL_SEGURO"
    assert "GROUP BY" in grp["sql_executed"]
    assert grp["affected_count"] == 4

    # 3. Top 3 por salario neto ordenado de mayor a menor
    top3 = ws.evaluate_and_execute(
        "Muéstrame el top 3 de empleados con mayor salario neto ordenado de mayor a menor",
        user_id="analista_04",
        user_role="Operador N1",
    )
    assert top3["status"] == "EJECUTADO_SQL_SEGURO"
    assert top3["affected_count"] == 3
    assert top3["matched_rows"][0]["APELLIDOS"] == "Nieto"  # 8.5M + 1M - 0.75M = 8.75M

    # 4. Bloqueo estricto de SQL destructivo
    with pytest.raises(PermissionError):
        run_safe_sql_query(ws, "DROP TABLE empleados")
    with pytest.raises(PermissionError):
        run_safe_sql_query(ws, "DELETE FROM empleados WHERE 1=1")


def test_neo4j_graphrag_audit_insights_mirror():
    monitor = Neo4jMonitoringClient(auto_connect=False)
    monitor.log_event(
        AuditEvent(
            operation_id="OP-001",
            user_id="analista_04",
            user_role="Operador N1",
            operation_type="mode_fusion",
            description="Intento prohibido de prueba",
            model_name="fusion (lora_finetuned)",
            decision="BLOQUEADO_PROHIBIDO",
            confidence=0.99,
            risk_level="prohibido",
            approval_role="bloqueo",
            alert_security="si",
            rag_rules=[{"rule_id": "Regla 5A", "policy_file": "05_security_and_forbidden_actions.md", "cosine_similarity": 0.91}],
        )
    )
    insights = monitor.query_audit_insights()
    assert insights["source"] == "local_mirror"
    assert insights["top_users"][0]["usuario"] == "analista_04"
    assert insights["top_users"][0]["alertas_bloqueos"] == 1
    assert insights["top_rules"][0]["regla"] == "Regla 5A"
    assert "CONSULTA GRAPHRAG EN NEO4J" in insights["llm_context"]


def test_advisor_scoped_filter_year_sql_and_multistatement_sql_blocked():
    ws = DynamicCSVWorkspace()
    ws.load_csv(SAMPLE_MULTI_CITY_CSV, filename="nomina_multi.csv")

    # Diagnóstico enfocado en un área y ciudad específicas
    scoped = compute_csv_diagnostics(ws, area_filter="Ventas", city_filter="Bogotá")
    assert len(scoped["area_city_matrix"]) == 1
    assert scoped["area_city_matrix"][0]["ÁREA"] == "Ventas"
    assert scoped["area_city_matrix"][0]["SEDE"] == "Bogotá"

    # Filtro SQL por año de ingreso (después de 2022)
    yr_res = ws.evaluate_and_execute(
        "Muéstrame los empleados que ingresaron después de 2022 ordenados por salario neto",
        user_id="analista_04",
        user_role="Operador N1",
    )
    assert yr_res["status"] == "EJECUTADO_SQL_SEGURO"
    assert yr_res["affected_count"] >= 3
    assert all(r["F_INGRESO"] >= "2022-01-01" for r in yr_res["matched_rows"])

    # Inyección SQL multi-sentencia bloqueada
    with pytest.raises(PermissionError):
        run_safe_sql_query(ws, "SELECT * FROM empleados; DROP TABLE empleados")
    with pytest.raises(PermissionError):
        run_safe_sql_query(ws, "UPDATE empleados SET SEDE = 'Cali'")
