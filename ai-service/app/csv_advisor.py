"""
Módulo de Analítica Avanzada, Recomendaciones Estratégicas y SQL Seguro en Memoria
sobre cualquier CSV cargado en DynamicCSVWorkspace.

Capacidades:
1. Diagnóstico proactivo del CSV: dotación por Área × Sede (ciudad), tasas de ausencia
   (Vacaciones/Licencia), equidad salarial, outliers (z-score) y detección de duplicados.
2. Consejos y recomendaciones accionables de contratación, cobertura operativa y presupuesto
   mensual estimado basadas 100% en los datos reales del CSV activo.
3. Motor SQLite en memoria de solo lectura (`SELECT`) para consultas analíticas compuestas:
   - Top N / Bottom N por salario base o salario neto (`SAL_BASE + BONIFICACIÓN - DEDUCCIONES`).
   - Agrupaciones multidimensionales (`ÁREA × SEDE` / ciudad).
   - Filtros por año de ingreso (`después de 2020`, `antes de 2022`).
"""

from __future__ import annotations

import difflib
import re
import sqlite3
import statistics
from collections import Counter
from typing import TYPE_CHECKING, Any

from app.csv_workspace import _norm, format_money, normalize_spanish_numbers, parse_money

if TYPE_CHECKING:
    from app.csv_workspace import DynamicCSVWorkspace

FORBIDDEN_SQL_TOKENS = (
    "drop", "delete", "update", "insert", "alter", "create",
    "attach", "detach", "pragma", "replace", "vacuum", "truncate", "exec",
)

ADVISORY_KEYWORDS = (
    "recomienda", "recomendacion", "recomendaciones", "consejo", "consejos",
    "sugerencia", "sugerencias", "sugieres", "contratar", "contrata", "contratacion",
    "falta personal", "dotacion", "diagnostico", "anomalia", "anomalias",
    "duplicado", "duplicados", "que mejoras", "que opinas", "donde falta",
    "deberiamos contratar", "necesitamos contratar", "analiza los datos",
    "evalua los datos", "oportunidades de mejora", "riesgo de rotacion",
)


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _find_date_column(columns: list[str]) -> str | None:
    for col in columns:
        n = _norm(col)
        if any(k in n for k in ("f_ingreso", "fecha_ingreso", "ingreso", "fecha", "hire_date", "start_date")):
            return col
    return None


def _extract_filter_value(ws: DynamicCSVWorkspace, action: str, sem_key: str) -> str | None:
    col = ws.column_map.get(sem_key)
    if not col:
        return None
    norm_act = _norm(action)
    unique_map = {_norm(r.get(col, "")): r.get(col, "") for r in ws.rows if r.get(col, "").strip()}
    for norm_v, orig_v in unique_map.items():
        if len(norm_v) >= 3 and re.search(rf"\b{re.escape(norm_v)}\b", norm_act):
            return orig_v
    words = [w for w in re.findall(r"[a-z0-9]+", norm_act) if len(w) >= 4]
    single_keys = [k for k in unique_map if " " not in k and len(k) >= 4]
    for w in words:
        close = difflib.get_close_matches(w, single_keys, n=1, cutoff=0.80)
        if close:
            return unique_map[close[0]]
    return None


def compute_csv_diagnostics(
    ws: DynamicCSVWorkspace,
    area_filter: str | None = None,
    city_filter: str | None = None,
) -> dict[str, Any]:
    """
    Calcula diagnóstico completo y recomendaciones accionables (contratación, cobertura,
    equidad salarial y calidad de datos) sobre el CSV activo.
    """
    rows = ws.rows
    if not rows:
        return {"loaded": False, "recommendations": [], "area_city_matrix": [], "anomalies": {}}

    dept_col = ws.column_map.get("department")
    city_col = ws.column_map.get("location")
    sal_col = ws.column_map.get("salary")
    bonus_col = ws.column_map.get("bonus")
    ded_col = ws.column_map.get("deductions")
    status_col = ws.column_map.get("status")
    id_col = ws.column_map.get("id")
    email_col = ws.column_map.get("email")

    sample_sal_raw = next((r.get(sal_col, "") for r in rows if sal_col and r.get(sal_col, "")), "")

    # 1. Métricas globales
    all_salaries: list[float] = []
    absent_tokens = ("vacacion", "licencia", "incapacidad", "inactivo", "permiso", "suspend")
    active_total = 0
    absent_total = 0
    areas_set: set[str] = set()
    cities_set: set[str] = set()

    for r in rows:
        if dept_col and r.get(dept_col, "").strip():
            areas_set.add(r[dept_col].strip())
        if city_col and r.get(city_col, "").strip():
            cities_set.add(r[city_col].strip())
        if sal_col:
            v = parse_money(r.get(sal_col))
            if v is not None and v > 0:
                all_salaries.append(v)
        st = _norm(r.get(status_col, "activo")) if status_col else "activo"
        if any(tok in st for tok in absent_tokens):
            absent_total += 1
        else:
            active_total += 1

    global_avg_sal = (sum(all_salaries) / len(all_salaries)) if all_salaries else 0.0
    total_payroll = sum(all_salaries)
    absence_rate = round((absent_total / len(rows)) * 100.0, 1) if rows else 0.0

    # 2. Matriz Área × Ciudad (o solo Área / solo Ciudad según columnas del CSV)
    cell_buckets: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        a_val = (r.get(dept_col, "General").strip() or "General") if dept_col else "General"
        c_val = (r.get(city_col, "Única sede").strip() or "Única sede") if city_col else "Única sede"
        cell_buckets.setdefault((a_val, c_val), []).append(r)

    # Incluir combinaciones faltantes (0 empleados) cuando el CSV tiene múltiples áreas y ciudades
    if dept_col and city_col and len(areas_set) <= 20 and len(cities_set) <= 20:
        for a_val in sorted(areas_set):
            for c_val in sorted(cities_set):
                cell_buckets.setdefault((a_val, c_val), [])

    non_zero_counts = [len(v) for v in cell_buckets.values() if len(v) > 0]
    med_count = statistics.median(non_zero_counts) if non_zero_counts else 1.0
    mean_count = (sum(non_zero_counts) / len(non_zero_counts)) if non_zero_counts else 1.0
    low_thresh = max(1.0, min(med_count * 0.72, mean_count * 0.75))
    high_thresh = max(med_count * 1.45, mean_count * 1.40)

    # Promedio salarial por área (para estimar costo de contratar cuando una celda tiene 0 empleados)
    area_avg_sal: dict[str, float] = {}
    for a_val in areas_set or {"General"}:
        vals = [
            v
            for (aa, _), bucket in cell_buckets.items()
            if aa == a_val
            for r in bucket
            if sal_col and (v := parse_money(r.get(sal_col))) is not None and v > 0
        ]
        area_avg_sal[a_val] = (sum(vals) / len(vals)) if vals else global_avg_sal

    matrix_rows: list[dict[str, Any]] = []
    understaffed_items: list[dict[str, Any]] = []
    high_absence_items: list[dict[str, Any]] = []
    over_concentrated_items: list[dict[str, Any]] = []

    for (a_val, c_val), bucket in sorted(cell_buckets.items()):
        if area_filter and _norm(a_val) != _norm(area_filter):
            continue
        if city_filter and _norm(c_val) != _norm(city_filter):
            continue

        cnt = len(bucket)
        abs_cnt = sum(
            1
            for r in bucket
            if status_col and any(tok in _norm(r.get(status_col, "")) for tok in absent_tokens)
        )
        act_cnt = cnt - abs_cnt
        abs_pct = round((abs_cnt / cnt) * 100.0, 1) if cnt > 0 else 0.0

        sals = [v for r in bucket if sal_col and (v := parse_money(r.get(sal_col))) is not None and v > 0]
        avg_s = (sum(sals) / len(sals)) if sals else area_avg_sal.get(a_val, global_avg_sal)
        est_hire_cost = format_money(avg_s, sample_sal_raw) if avg_s > 0 else "N/A"

        if cnt == 0:
            estado = "Sin presencia (0)"
            rec = f"Evaluar contratar al menos 1 perfil en {a_val} ({c_val}); costo mensual estimado: {est_hire_cost}"
            priority = 0
        elif cnt < low_thresh:
            deficit = max(1, int(round(med_count - cnt)))
            estado = "Baja dotación"
            rec = (
                f"Prioridad contratar +{deficit} persona(s) en {a_val} - {c_val} "
                f"(tiene {cnt} vs mediana {med_count:.0f}); costo/persona ~{est_hire_cost}"
            )
            priority = 1
        elif cnt >= 3 and abs_pct >= 18.0:
            estado = "Ausentismo alto"
            rec = f"Planificar cobertura temporal en {a_val} - {c_val} ({abs_cnt}/{cnt} = {abs_pct}% en licencia/vacaciones)"
            priority = 2
        elif cnt > high_thresh and len(cell_buckets) > 2:
            estado = "Alta concentración"
            rec = f"Equipo concentrado ({cnt} personas); evaluar redistribución o apoyo remoto hacia sedes con menor dotación"
            priority = 4
        else:
            estado = "Equilibrado"
            rec = f"Dotación estable ({cnt} personas, {act_cnt} activos); mantener seguimiento habitual"
            priority = 3

        entry = {
            "ÁREA": a_val,
            "SEDE": c_val,
            "empleados": cnt,
            "activos": act_cnt,
            "ausentes": abs_cnt,
            "%_ausencia": f"{abs_pct:.1f}%",
            "salario_promedio": format_money(avg_s, sample_sal_raw) if avg_s > 0 else "N/A",
            "estado_dotacion": estado,
            "recomendacion_sugerida": rec,
            "_priority": priority,
            "_cnt": cnt,
            "_abs_pct": abs_pct,
        }
        matrix_rows.append(entry)
        if priority in (0, 1):
            understaffed_items.append(entry)
        elif priority == 2:
            high_absence_items.append(entry)
        elif priority == 4:
            over_concentrated_items.append(entry)

    # Ordenar priorizando déficits y cobertura
    matrix_rows.sort(key=lambda r: (r["_priority"], r["_cnt"]))

    # 3. Detección de anomalías (duplicados, salarios atípicos z-score por área, salarios vacíos)
    dup_ids: list[str] = []
    if id_col:
        c_id = Counter(r.get(id_col, "").strip() for r in rows if r.get(id_col, "").strip())
        dup_ids = [k for k, v in c_id.items() if v > 1][:10]

    dup_emails: list[str] = []
    if email_col:
        c_em = Counter(_norm(r.get(email_col, "")) for r in rows if r.get(email_col, "").strip())
        dup_emails = [k for k, v in c_em.items() if v > 1][:10]

    missing_sal_count = 0
    low_outliers: list[dict[str, Any]] = []
    high_outliers: list[dict[str, Any]] = []

    if sal_col:
        by_area_vals: dict[str, list[tuple[int, float]]] = {}
        for idx, r in enumerate(rows):
            v = parse_money(r.get(sal_col))
            if v is None or v <= 0:
                missing_sal_count += 1
                continue
            a_key = (r.get(dept_col, "General").strip() or "General") if dept_col else "General"
            by_area_vals.setdefault(a_key, []).append((idx, v))

        for a_key, pairs in by_area_vals.items():
            if len(pairs) < 4:
                continue
            vals_only = [p[1] for p in pairs]
            mean_v = statistics.mean(vals_only)
            sd_v = statistics.stdev(vals_only)
            if sd_v <= 1e-6:
                continue
            for idx, v in pairs:
                z = (v - mean_v) / sd_v
                if z <= -2.0:
                    low_outliers.append(
                        {
                            "empleado": ws._person_display(rows[idx]),
                            "area": a_key,
                            "salario": rows[idx].get(sal_col, ""),
                            "promedio_area": format_money(mean_v, sample_sal_raw),
                            "z_score": round(z, 2),
                        }
                    )
                elif z >= 2.3:
                    high_outliers.append(
                        {
                            "empleado": ws._person_display(rows[idx]),
                            "area": a_key,
                            "salario": rows[idx].get(sal_col, ""),
                            "promedio_area": format_money(mean_v, sample_sal_raw),
                            "z_score": round(z, 2),
                        }
                    )

    # 4. Construir recomendaciones ejecutivas priorizadas (basadas 100% en cifras reales)
    recommendations: list[str] = []
    scope_lbl = ""
    if area_filter and city_filter:
        scope_lbl = f" (enfoque: {area_filter} en {city_filter})"
    elif area_filter:
        scope_lbl = f" (enfoque: área {area_filter})"
    elif city_filter:
        scope_lbl = f" (enfoque: sede {city_filter})"

    if understaffed_items:
        top_u = understaffed_items[:3]
        details = "; ".join(
            f"{u['ÁREA']} en {u['SEDE']} ({u['empleados']} emp., costo estimado/contratación {u['salario_promedio']})"
            for u in top_u
        )
        recommendations.append(
            f"Contratación prioritaria{scope_lbl}: se detectaron {len(understaffed_items)} combinación(es) de área/ciudad "
            f"por debajo de la mediana operativa ({med_count:.0f} empleados). Focos principales: {details}."
        )
    else:
        recommendations.append(
            f"Dotación equilibrada{scope_lbl}: no se detectan déficits críticos frente a la mediana de {med_count:.0f} empleados por célula área/ciudad."
        )

    if high_absence_items:
        top_a = high_absence_items[:3]
        details_a = "; ".join(f"{a['ÁREA']} - {a['SEDE']} ({a['%_ausencia']} ausentes)" for a in top_a)
        recommendations.append(
            f"Cobertura por ausentismo: {len(high_absence_items)} equipo(s) superan el 18% entre vacaciones/licencias ({details_a}). "
            f"Se recomienda planificar reemplazos temporales o redistribución."
        )

    if over_concentrated_items and understaffed_items:
        top_c = over_concentrated_items[0]
        recommendations.append(
            f"Balanceo geográfico: {top_c['ÁREA']} en {top_c['SEDE']} concentra {top_c['empleados']} personas; "
            f"antes de abrir nuevas plazas, evalúa reasignar carga o traslados voluntarios hacia sedes con déficit."
        )

    if low_outliers or high_outliers:
        recommendations.append(
            f"Equidad y auditoría salarial: se detectaron {len(low_outliers)} empleado(s) muy por debajo del promedio de su área "
            f"(riesgo de rotación) y {len(high_outliers)} salario(s) atípicamente altos (revisión recomendada por RRHH/Auditoría)."
        )

    if dup_ids or dup_emails or missing_sal_count > 0:
        recommendations.append(
            f"Calidad de datos del CSV: {len(dup_ids)} ID(s) duplicado(s), {len(dup_emails)} correo(s) repetido(s) y "
            f"{missing_sal_count} registro(s) sin salario válido. Conviene depurarlos antes de ejecutar pagos en lote."
        )
    else:
        recommendations.append(
            "Integridad del CSV: sin duplicados de ID/correo ni salarios vacíos detectados en la base activa."
        )

    clean_matrix = [{k: v for k, v in r.items() if not k.startswith("_")} for r in matrix_rows]

    # Resumen textual factual para el LLM Generativo (Modelo 4B)
    top_table_lines = "\n".join(
        f"- {r['ÁREA']} | {r['SEDE']}: {r['empleados']} empleados ({r['activos']} activos, {r['ausentes']} ausentes), "
        f"sal. prom={r['salario_promedio']}, estado={r['estado_dotacion']} -> {r['recomendacion_sugerida']}"
        for r in clean_matrix[:8]
    )
    llm_context = (
        f"DIAGNÓSTICO Y CONSEJOS SOBRE '{ws.filename}'{scope_lbl}:\n"
        f"- Total empleados: {len(rows)} | Áreas: {len(areas_set)} | Sedes/Ciudades: {len(cities_set)} | "
        f"Activos: {active_total} | Ausentes (vacaciones/licencia): {absent_total} ({absence_rate}%).\n"
        f"- Masa salarial total: {format_money(total_payroll, sample_sal_raw)} | Salario promedio global: {format_money(global_avg_sal, sample_sal_raw)}.\n"
        f"- Mediana de dotación por célula (Área × Ciudad): {med_count:.0f} empleados.\n"
        f"- Anomalías: IDs duplicados={len(dup_ids)}, correos duplicados={len(dup_emails)}, "
        f"salarios muy bajos (retención)={len(low_outliers)}, salarios atípicos altos={len(high_outliers)}.\n"
        f"- Células clave (Área × Ciudad):\n{top_table_lines}\n"
        f"- Recomendaciones calculadas:\n- " + "\n- ".join(recommendations)
    )

    return {
        "loaded": True,
        "filename": ws.filename,
        "scope": {"area": area_filter, "city": city_filter},
        "overview": {
            "total_employees": len(rows),
            "num_areas": len(areas_set),
            "num_cities": len(cities_set),
            "active_count": active_total,
            "absent_count": absent_total,
            "absence_rate_pct": absence_rate,
            "avg_salary": format_money(global_avg_sal, sample_sal_raw) if global_avg_sal else "N/A",
            "total_payroll": format_money(total_payroll, sample_sal_raw) if total_payroll else "N/A",
            "median_per_cell": round(float(med_count), 1),
            "has_bonus_col": bonus_col is not None,
            "has_deductions_col": ded_col is not None,
        },
        "recommendations": recommendations,
        "anomalies": {
            "duplicate_ids": dup_ids,
            "duplicate_emails": dup_emails,
            "missing_salary_count": missing_sal_count,
            "low_salary_outliers_count": len(low_outliers),
            "high_salary_outliers_count": len(high_outliers),
            "low_salary_outliers_sample": low_outliers[:5],
            "high_salary_outliers_sample": high_outliers[:5],
        },
        "area_city_matrix": clean_matrix,
        "llm_advisory_context": llm_context,
    }


def run_safe_sql_query(ws: DynamicCSVWorkspace, sql: str, max_rows: int = 500) -> dict[str, Any]:
    """
    Ejecuta una consulta SQL estrictamente de SOLO LECTURA (`SELECT`) sobre una réplica
    SQLite en memoria del CSV activo (`tabla: empleados`), añadiendo columnas numéricas
    calculadas (`_salario_num`, `_bono_num`, `_deducciones_num`, `_salario_neto`).
    """
    cleaned = sql.strip().rstrip(";").strip()
    norm_sql = _norm(cleaned)
    if not (norm_sql.startswith("select ") or norm_sql.startswith("with ")):
        raise PermissionError("SQL bloqueado por SecureDB: solo se permiten consultas de lectura SELECT.")
    if ";" in cleaned:
        raise PermissionError("SQL bloqueado por SecureDB: no se permiten sentencias múltiples.")
    tokens = set(re.findall(r"[a-z_]+", norm_sql))
    blocked = [kw for kw in FORBIDDEN_SQL_TOKENS if kw in tokens]
    if blocked:
        raise PermissionError(f"SQL bloqueado por SecureDB: palabras prohibidas detectadas ({', '.join(blocked)}).")

    sal_col = ws.column_map.get("salary")
    bonus_col = ws.column_map.get("bonus")
    ded_col = ws.column_map.get("deductions")

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        col_defs = [f"{_quote_ident(c)} TEXT" for c in ws.columns]
        col_defs.extend(
            [
                '"_salario_num" REAL',
                '"_bono_num" REAL',
                '"_deducciones_num" REAL',
                '"_salario_neto" REAL',
            ]
        )
        conn.execute(f"CREATE TABLE empleados ({', '.join(col_defs)})")

        all_insert_cols = [*ws.columns, "_salario_num", "_bono_num", "_deducciones_num", "_salario_neto"]
        placeholders = ", ".join("?" for _ in all_insert_cols)
        insert_sql = f"INSERT INTO empleados ({', '.join(_quote_ident(c) for c in all_insert_cols)}) VALUES ({placeholders})"

        payload = []
        for r in ws.rows:
            s_v = parse_money(r.get(sal_col)) if sal_col else None
            b_v = parse_money(r.get(bonus_col)) if bonus_col else 0.0
            d_v = parse_money(r.get(ded_col)) if ded_col else 0.0
            s_num = float(s_v) if s_v is not None else 0.0
            b_num = float(b_v) if b_v is not None else 0.0
            d_num = float(d_v) if d_v is not None else 0.0
            net_num = s_num + b_num - d_num
            payload.append([r.get(c, "") for c in ws.columns] + [s_num, b_num, d_num, net_num])

        conn.executemany(insert_sql, payload)
        cur = conn.execute(cleaned)
        fetched = cur.fetchmany(max_rows)
        out_cols = [desc[0] for desc in (cur.description or [])]
        out_rows = [{k: row[k] for k in out_cols} for row in fetched]
        return {
            "sql": cleaned,
            "columns": out_cols,
            "rows": out_rows,
            "total_rows": len(out_rows),
        }
    finally:
        conn.close()


def run_advanced_analytics_query(ws: DynamicCSVWorkspace, action: str) -> dict[str, Any] | None:
    """
    Detecta e interpreta peticiones de:
      1. Consejos / recomendaciones de contratación, cobertura y anomalías sobre el CSV.
      2. Agrupaciones combinadas Área × Ciudad con SQL seguro en memoria.
      3. Top N / Bottom N por salario base o salario neto (y filtros por año de ingreso) con SQL seguro.
    Retorna `None` si la petición debe seguir el flujo normal de `DynamicCSVWorkspace`.
    """
    norm_act = _norm(action)

    # Evitar interceptar ediciones reales explícitas (ej. "sube el salario...")
    has_write_intent = bool(
        re.search(
            r"\b(?:cambia\w*|modifica\w*|actualiza\w*|elimina\w*|borra\w*|iguala\w*|aumenta\w*|sube|subir|traslada\w*)\b",
            norm_act,
        )
    )

    # 1. MODO CONSEJERO / RECOMENDACIONES ESTRATÉGICAS SOBRE LOS DATOS
    is_advisory = any(kw in norm_act for kw in ADVISORY_KEYWORDS)
    if is_advisory and not has_write_intent:
        area_f = _extract_filter_value(ws, action, "department")
        city_f = _extract_filter_value(ws, action, "location")
        diag = compute_csv_diagnostics(ws, area_filter=area_f, city_filter=city_f)
        matrix = diag["area_city_matrix"]
        cols = list(matrix[0].keys()) if matrix else ["ÁREA", "SEDE", "empleados", "recomendacion_sugerida"]
        filters_lbl = ["análisis consejero (Área × Ciudad + equidad + anomalías)"]
        if area_f:
            filters_lbl.append(f"área={area_f}")
        if city_f:
            filters_lbl.append(f"ciudad={city_f}")

        return {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "advisory_mode": True,
            "affected_count": len(matrix),
            "applied_filters": filters_lbl,
            "display_columns": cols,
            "all_columns": cols,
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "RECOMENDACION_ESTRATEGICA",
            "message": (
                f"Diagnóstico y recomendaciones generadas sobre '{ws.filename}' (Nivel 0): "
                f"{len(diag['recommendations'])} consejo(s) clave sobre {len(matrix)} célula(s) Área × Ciudad."
            ),
            "recommendations": diag["recommendations"],
            "diagnostics_overview": diag["overview"],
            "anomalies_summary": diag["anomalies"],
            "llm_data_context": diag["llm_advisory_context"],
            "matched_rows": matrix,
        }

    if has_write_intent:
        return None

    dept_col = ws.column_map.get("department")
    city_col = ws.column_map.get("location")
    sal_col = ws.column_map.get("salary")
    sample_sal_raw = next((r.get(sal_col, "") for r in ws.rows if sal_col and r.get(sal_col, "")), "")

    # 2. AGRUPACIÓN MULTIDIMENSIONAL ÁREA × CIUDAD (SQL seguro en memoria)
    wants_area_and_city = (
        dept_col
        and city_col
        and any(k in norm_act for k in ("area y ciudad", "area y sede", "ciudad y area", "sede y area", "departamento y ciudad", "departamento y sede", "sector y ciudad"))
    )
    if wants_area_and_city:
        q_dept = _quote_ident(dept_col)
        q_city = _quote_ident(city_col)
        sql = (
            f"SELECT {q_dept} AS AREA, {q_city} AS SEDE, COUNT(*) AS empleados, "
            f"ROUND(AVG(_salario_num), 0) AS salario_promedio_num, "
            f"ROUND(MIN(_salario_num), 0) AS salario_min_num, "
            f"ROUND(MAX(_salario_num), 0) AS salario_max_num, "
            f"ROUND(SUM(_salario_num), 0) AS masa_salarial_num "
            f"FROM empleados GROUP BY {q_dept}, {q_city} ORDER BY empleados DESC, masa_salarial_num DESC"
        )
        res_sql = run_safe_sql_query(ws, sql, max_rows=300)
        formatted_rows = [
            {
                dept_col: r["AREA"],
                city_col: r["SEDE"],
                "empleados": r["empleados"],
                "salario_min": format_money(float(r["salario_min_num"] or 0), sample_sal_raw),
                "salario_promedio": format_money(float(r["salario_promedio_num"] or 0), sample_sal_raw),
                "salario_max": format_money(float(r["salario_max_num"] or 0), sample_sal_raw),
                "masa_salarial": format_money(float(r["masa_salarial_num"] or 0), sample_sal_raw),
            }
            for r in res_sql["rows"]
        ]
        cols = list(formatted_rows[0].keys()) if formatted_rows else [dept_col, city_col, "empleados"]
        top_lines = "\n- ".join(
            f"{r[dept_col]} en {r[city_col]}: {r['empleados']} empleados (prom={r['salario_promedio']})"
            for r in formatted_rows[:8]
        )
        return {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "affected_count": len(formatted_rows),
            "applied_filters": [f"SQL seguro GROUP BY {dept_col}, {city_col}"],
            "sql_executed": res_sql["sql"],
            "display_columns": cols,
            "all_columns": cols,
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "EJECUTADO_SQL_SEGURO",
            "message": f"Consulta SQL segura ejecutada (Nivel 0): {len(formatted_rows)} combinaciones de {dept_col} × {city_col}.",
            "llm_data_context": (
                f"Distribución por {dept_col} y {city_col} en '{ws.filename}' ({len(ws.rows)} empleados totales, "
                f"{len(formatted_rows)} grupos).\nTop grupos:\n- {top_lines}"
            ),
            "matched_rows": formatted_rows,
        }

    # 3. TOP N / BOTTOM N / SALARIO NETO / ORDENADO / AÑO DE INGRESO (SQL seguro en memoria)
    top_m = re.search(r"\b(?:top|primeros|ultimos|mejores|peores|los)\s+(\d{1,3})\b", norm_act)
    wants_ranking = bool(top_m) or any(
        k in norm_act
        for k in ("salario neto", "mayor a menor", "menor a mayor", "mas altos", "mas bajos", "mejor pagados", "peor pagados")
    )
    year_m = re.search(r"(?:despues\s+de|desde|a\s+partir\s+de|antes\s+de)\s+(20\d{2}|19\d{2})", norm_act)
    date_col = _find_date_column(ws.columns)

    if (wants_ranking or (year_m and date_col)) and sal_col:
        limit_n = int(top_m.group(1)) if top_m else (15 if wants_ranking else 200)
        limit_n = max(1, min(limit_n, 500))
        use_net = "neto" in norm_act
        order_col = "_salario_neto" if use_net else "_salario_num"
        asc = any(k in norm_act for k in ("menor a mayor", "mas bajos", "peor pagados", "peores", "ultimos", "menores"))
        direction = "ASC" if asc else "DESC"

        where_clauses: list[str] = []
        applied_f: list[str] = [f"SQL seguro ({'salario neto' if use_net else sal_col} {direction}, límite {limit_n})"]

        area_f = _extract_filter_value(ws, action, "department")
        city_f = _extract_filter_value(ws, action, "location")
        if area_f and dept_col:
            safe_v = area_f.replace("'", "''")
            where_clauses.append(f"{_quote_ident(dept_col)} = '{safe_v}'")
            applied_f.append(f"{dept_col}={area_f}")
        if city_f and city_col:
            safe_v = city_f.replace("'", "''")
            where_clauses.append(f"{_quote_ident(city_col)} = '{safe_v}'")
            applied_f.append(f"{city_col}={city_f}")
        if year_m and date_col:
            yr = year_m.group(1)
            op_yr = "<" if "antes de" in year_m.group(0) else ">="
            where_clauses.append(f"SUBSTR({_quote_ident(date_col)}, 1, 4) {op_yr} '{yr}'")
            applied_f.append(f"{date_col} {op_yr} {yr}")

        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        sel_cols = ", ".join(_quote_ident(c) for c in ws.columns)
        sql = f"SELECT {sel_cols}, _salario_neto FROM empleados{where_sql} ORDER BY {order_col} {direction} LIMIT {limit_n}"
        res_sql = run_safe_sql_query(ws, sql, max_rows=limit_n)

        out_rows = []
        for r in res_sql["rows"]:
            row_copy = {c: r[c] for c in ws.columns}
            row_copy["SALARIO_NETO"] = format_money(float(r["_salario_neto"] or 0), sample_sal_raw)
            out_rows.append(row_copy)

        disp_cols = list(ws.get_display_columns())
        if "SALARIO_NETO" not in disp_cols:
            disp_cols.append("SALARIO_NETO")
        all_cols = [*ws.columns, "SALARIO_NETO"]

        sample_lines = "\n- ".join(
            f"{ws._person_display(r)} | {r.get(dept_col, '') if dept_col else ''} | "
            f"{r.get(city_col, '') if city_col else ''} | base={r.get(sal_col, '')} | neto={r['SALARIO_NETO']}"
            for r in out_rows[:6]
        )
        return {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "affected_count": len(out_rows),
            "applied_filters": applied_f,
            "sql_executed": res_sql["sql"],
            "display_columns": disp_cols,
            "all_columns": all_cols,
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "EJECUTADO_SQL_SEGURO",
            "message": f"Ranking/Consulta SQL segura ejecutada (Nivel 0): {len(out_rows)} registros [{', '.join(applied_f)}].",
            "llm_data_context": (
                f"Resultado SQL seguro sobre '{ws.filename}' ({len(out_rows)} registros devueltos; filtros: {', '.join(applied_f)}).\n"
                f"Primeros registros:\n- {sample_lines}"
            ),
            "matched_rows": out_rows,
        }

    return None
