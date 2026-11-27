"""
Gestor Flexible de CSV para Operaciones Bancarias / Empleados bajo Gobernanza SecureDB.

Soporta CUALQUIER archivo CSV sin importar:
- Orden ni nombre exacto de columnas (APELLIDOS, NOMBRES, PUESTO, ÁREA, SEDE, SAL_BASE, CÓDIGO, etc.).
- Líneas de título / encabezado previo (ej. "Generado automáticamente", "Nómina consolidada...").
- Delimitador coma (,) o punto y coma (;) típico de Excel en español.
- Formatos monetarios colombianos/europeos ($ 5.850.000) y americanos ($5,850.00).
- Errores tipográficos en lenguaje natural (ej. "lisitado ... area de ventass" -> filtra Ventas).
"""

from __future__ import annotations

import csv
import difflib
import io
import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from typing import Any

ROLE_RANK = {
    "Operador N1": 1,
    "Tesorería / Operador de pagos": 1,
    "Cuentas por pagar": 1,
    "Supervisor N2": 2,
    "Nómina / Recursos Humanos": 2,
    "Cumplimiento (KYC-AML)": 2,
    "Auditor (interno / externo)": 2,
    "Administrador N3": 3,
    "Aprobador (CFO / Director)": 3,
    "Seguridad (SOC / CISO)": 3,
    "Administrador de políticas": 3,
    "Agente IA / RPA": 0,
    "Agente IA - TransferAgent": 0,
    "Agente IA - FinancialAgent": 0,
    "Agente IA - ComplianceAgent": 0,
}

APPROVAL_MIN_RANK = {
    "automatico": 0,
    "operador_n1": 1,
    "supervisor_n2": 2,
    "admin_n3": 3,
    "admin_n3_confirm": 3,
    "bloqueo": 99,
}

RISK_ORDER = ["0_ninguno", "1_bajo", "2_medio", "3_alto", "4_critico", "prohibido"]
RISK_TO_APPROVAL = {
    "0_ninguno": "automatico",
    "1_bajo": "operador_n1",
    "2_medio": "supervisor_n2",
    "3_alto": "admin_n3",
    "4_critico": "admin_n3_confirm",
    "prohibido": "bloqueo",
}

COLUMN_ALIASES = {
    "id": ["id", "id_empleado", "emp_id", "empleado_id", "codigo", "code", "documento", "cedula", "identificacion"],
    "name": ["nombres", "nombre", "name", "empleado", "employee", "full_name", "nombre_completo", "colaborador", "usuario"],
    "lastname": ["apellidos", "apellido", "last_name", "surname"],
    "email": ["correo", "email", "mail", "e_mail", "correo_electronico", "contacto"],
    "department": ["area", "departamento", "dept", "department", "equipo", "gerencia", "unidad"],
    "salary": ["sal_base", "salario_base", "salario", "sueldo", "salary", "pago", "remuneracion", "ingreso", "presupuesto", "saldo", "balance"],
    "bonus": ["bonificacion", "bono", "bonus", "comision"],
    "deductions": ["deducciones", "descuentos", "deductions"],
    "position": ["puesto", "cargo", "rol", "role", "position", "titulo", "job"],
    "location": ["sede", "ciudad", "ubicacion", "sucursal", "office", "city"],
    "status": ["situacion", "estado", "status", "condicion"],
}

FINANCIAL_TOKENS = (
    "salario", "sueldo", "sal_base", "salary", "bono", "bonificacion", "deducciones",
    "pago", "presupuesto", "remuneracion", "saldo", "balance", "monto",
)
PII_TOKENS = ("cedula", "documento", "pasaporte", "domicilio", "direccion", "telefono", "pii", "fiscal")

QUERY_STOPWORDS = {
    "dame", "dime", "muestra", "muestrame", "mostrar", "ver", "lista", "listar", "listado",
    "lisitado", "consulta", "consultar", "busca", "buscar", "obten", "obtener", "trae",
    "todos", "todas", "todo", "toda", "los", "las", "loe", "les", "del", "de", "la", "el",
    "en", "por", "para", "con", "sin", "que", "cual", "cuales", "son", "esta", "estan",
    "empleados", "empleado", "trabajadores", "colaboradores", "personas", "personal",
    "registros", "registro", "datos", "informacion", "area", "departamento", "sede",
    "ciudad", "puesto", "cargo", "situacion", "estado", "un", "una", "unos", "unas", "y", "o",
}


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text).strip().lower())
    no_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents).strip()


SPANISH_NUMBER_WORDS: dict[str, int] = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veinticinco": 25, "treinta": 30, "cuarenta": 40,
    "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90,
    "cien": 100, "ciento": 100, "doscientos": 200, "trescientos": 300,
    "cuatrocientos": 400, "quinientos": 500, "seiscientos": 600,
    "setecientos": 700, "ochocientos": 800, "novecientos": 900,
}


def normalize_spanish_numbers(text: str) -> str:
    """
    Convierte cantidades escritas con palabras o magnitudes en español a números planos:
      - '4 millones' / 'cuatro millones' -> '4000000'
      - '4.5 millones' / 'cuatro millones y medio' -> '4500000'
      - '4 millones 500 mil' / 'cuatro millones quinientos mil' -> '4500000'
      - '500 mil' / 'quinientos mil' / '500k' -> '500000'
    """
    s = _norm(text)

    # 1. Reemplazar palabras numéricas que anteceden a "millon(es)" o "mil"
    word_alt = "|".join(sorted(SPANISH_NUMBER_WORDS.keys(), key=len, reverse=True))
    s = re.sub(
        rf"\b({word_alt})\s+(millones|millon|mil)\b",
        lambda m: f"{SPANISH_NUMBER_WORDS[m.group(1)]} {m.group(2)}",
        s,
    )

    # 2. Compuestos: "4 millones y medio" -> 4500000
    s = re.sub(
        r"(\d+(?:[\.,]\d+)?)\s+millon(?:es)?\s+y\s+medio\b",
        lambda m: str(int(round((float(m.group(1).replace(",", ".")) + 0.5) * 1_000_000))),
        s,
    )

    # 3. Compuestos: "4 millones 500 mil" -> 4500000
    s = re.sub(
        r"(\d+(?:[\.,]\d+)?)\s+millon(?:es)?\s+(?:y\s+)?(\d+(?:[\.,]\d+)?)\s+mil\b",
        lambda m: str(
            int(round(float(m.group(1).replace(",", ".")) * 1_000_000 + float(m.group(2).replace(",", ".")) * 1_000))
        ),
        s,
    )

    # 4. Millones simples: "4 millones", "4.5 millones", "4,5 millones", "4m"
    s = re.sub(
        r"(\d+(?:[\.,]\d+)?)\s*(?:millones|millon)\b",
        lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000_000))),
        s,
    )
    s = re.sub(
        r"\b(\d+(?:[\.,]\d+)?)\s*m\b",
        lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000_000))),
        s,
    )

    # 5. Miles simples: "500 mil", "3.5 mil", "500k"
    s = re.sub(
        r"(\d+(?:[\.,]\d+)?)\s*mil\b",
        lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000))),
        s,
    )
    s = re.sub(
        r"\b(\d+(?:[\.,]\d+)?)\s*k\b",
        lambda m: str(int(round(float(m.group(1).replace(",", ".")) * 1_000))),
        s,
    )

    return s


def parse_money(raw: Any) -> float | None:
    """Parsea montos como '$ 5.850.000', '$5,850.00', '4200' o '4.200,50'."""
    s = str(raw or "").strip()
    s = re.sub(r"[^\d\.,\-]", "", s)
    if not s or s in ("-", ".", ","):
        return None
    # Formato colombiano/europeo: 5.850.000 (puntos como miles) o 5.850.000,50
    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = s.replace(".", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def format_money(value: float, reference_raw: str = "") -> str:
    """Preserva el estilo de formato monetario del CSV original ($ 5.850.000 vs 4200)."""
    if "$" in reference_raw and "." in reference_raw and "," not in reference_raw:
        return "$ " + f"{int(round(value)):,}".replace(",", ".")
    if "$" in reference_raw:
        return f"$ {value:,.2f}"
    return str(round(value, 2))


def detect_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Detecta automáticamente qué columna corresponde a cada campo semántico."""
    norm_cols = {_norm(c): c for c in columns}
    mapping: dict[str, str | None] = {k: None for k in COLUMN_ALIASES}

    for semantic_key, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in norm_cols:
                mapping[semantic_key] = norm_cols[alias]
                break
        if mapping[semantic_key] is None:
            for nc, orig in norm_cols.items():
                if any(alias in nc for alias in aliases):
                    mapping[semantic_key] = orig
                    break
    return mapping


def _detect_header_and_delimiter(csv_text: str) -> tuple[str, list[str], str]:
    """
    Detecta la fila real de encabezados saltando líneas de preámbulo como
    'Generado automáticamente' o títulos de reporte, y elige ';' o ','.
    Retorna `(delimiter, data_lines_starting_at_header, preamble_title)`.
    """
    raw_lines = [ln for ln in csv_text.lstrip("\ufeff").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError("El archivo CSV está vacío.")

    probe_lines = raw_lines[: min(10, len(raw_lines))]
    best_delim = ","
    best_header_idx = 0
    best_count = 0

    for delim in (";", ",", "\t"):
        counts = [ln.count(delim) for ln in probe_lines]
        max_c = max(counts) if counts else 0
        if max_c > best_count:
            best_count = max_c
            best_delim = delim
            # Primera línea que tiene al menos el 70% del máximo de delimitadores
            threshold = max(1, int(max_c * 0.7))
            for i, c in enumerate(counts):
                if c >= threshold:
                    best_header_idx = i
                    break

    preamble = " — ".join(ln.strip() for ln in raw_lines[:best_header_idx])
    return best_delim, raw_lines[best_header_idx:], preamble


@dataclass
class PendingChange:
    """Cambio sobre el CSV retenido en espera de aprobación humana (HITL)."""

    change_id: str
    action: str
    requested_by: str
    requested_role: str
    risk_level: str
    required_approval: str
    operation_kind: str
    target_indices: list[int]
    target_column: str | None
    update_spec: dict[str, Any]
    preview_changes: list[dict[str, Any]]
    status: str = "PENDIENTE_APROBACION"


class DynamicCSVWorkspace:
    """Espacio de trabajo en memoria sobre cualquier CSV cargado por el usuario."""

    def __init__(self) -> None:
        self.filename: str = ""
        self.preamble_title: str = ""
        self.delimiter: str = ","
        self.columns: list[str] = []
        self.column_map: dict[str, str | None] = {}
        self.original_rows: list[dict[str, str]] = []
        self.previous_rows: list[dict[str, str]] | None = None
        self.last_ephemeral_rows: list[dict[str, str]] | None = None
        self.last_ephemeral_indices: list[int] = []
        self.last_ephemeral_meta: dict[str, Any] | None = None
        self.rows: list[dict[str, str]] = []
        self.pending_changes: dict[str, PendingChange] = {}
        self.change_history: list[dict[str, Any]] = []
        self.last_modified_indices: list[int] = []

    def load_csv(self, csv_text: str, filename: str = "uploaded.csv") -> dict[str, Any]:
        delimiter, clean_lines, preamble = _detect_header_and_delimiter(csv_text)
        reader = csv.DictReader(io.StringIO("\n".join(clean_lines)), delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("No se detectaron encabezados en el CSV.")

        new_columns = [c.strip() for c in reader.fieldnames if c is not None and c.strip()]
        new_rows: list[dict[str, str]] = []

        for raw_row in reader:
            cleaned = {
                k.strip(): (v.strip() if v is not None else "")
                for k, v in raw_row.items()
                if k is not None and k.strip()
            }
            if any(cleaned.values()):
                new_rows.append(cleaned)

        if not new_rows:
            raise ValueError("El CSV no tiene filas de datos.")

        # Commit atómico: solo actualiza el estado si el nuevo CSV es 100% válido
        self.filename = filename
        self.preamble_title = preamble
        self.delimiter = delimiter
        self.columns = new_columns
        self.column_map = detect_column_mapping(new_columns)
        self.rows = new_rows
        self.original_rows = [dict(r) for r in self.rows]
        self.previous_rows = None
        self.last_ephemeral_rows = None
        self.last_ephemeral_indices = []
        self.last_ephemeral_meta = None
        self.change_history = []
        self.last_modified_indices = []
        return self.get_state_summary()

    def get_display_columns(self) -> list[str]:
        """Selecciona columnas ordenadas de forma legible para tablas (máx 7 principales)."""
        preferred_keys = ["id", "name", "lastname", "position", "department", "location", "status", "salary", "email"]
        chosen: list[str] = []
        for k in preferred_keys:
            col = self.column_map.get(k)
            if col and col not in chosen:
                chosen.append(col)
        for c in self.columns:
            if c not in chosen and len(chosen) < 7:
                chosen.append(c)
        return chosen[:7] if chosen else self.columns[:7]

    def _annotate_row_diff(self, idx: int, row: dict[str, str]) -> dict[str, Any]:
        """Marca qué columnas de la fila actual difieren respecto al CSV original."""
        annotated: dict[str, Any] = dict(row)
        if 0 <= idx < len(self.original_rows) and len(self.rows) == len(self.original_rows):
            orig = self.original_rows[idx]
            changed = [c for c in self.columns if orig.get(c, "") != row.get(c, "")]
            if changed:
                annotated["_changed_cols"] = changed
                annotated["_orig_values"] = {c: orig.get(c, "") for c in changed}
        return annotated

    def count_modified_rows(self) -> int:
        if len(self.rows) != len(self.original_rows):
            return abs(len(self.rows) - len(self.original_rows)) + len(self.last_modified_indices)
        return sum(
            1
            for i, r in enumerate(self.rows)
            if any(r.get(c, "") != self.original_rows[i].get(c, "") for c in self.columns)
        )

    def get_state_summary(self, preview_limit: int = 6) -> dict[str, Any]:
        # Muestra primero las filas recién modificadas anotadas con su diferencia vs original
        seen_idx: set[int] = set()
        ordered_preview: list[dict[str, Any]] = []
        for idx in self.last_modified_indices:
            if 0 <= idx < len(self.rows) and idx not in seen_idx:
                ordered_preview.append(self._annotate_row_diff(idx, self.rows[idx]))
                seen_idx.add(idx)
                if len(ordered_preview) >= preview_limit:
                    break
        for idx, row in enumerate(self.rows):
            if len(ordered_preview) >= preview_limit:
                break
            if idx not in seen_idx:
                ordered_preview.append(self._annotate_row_diff(idx, row))
                seen_idx.add(idx)

        mod_total = self.count_modified_rows()
        return {
            "loaded": len(self.rows) > 0,
            "filename": self.filename,
            "preamble_title": self.preamble_title,
            "total_rows": len(self.rows),
            "original_total_rows": len(self.original_rows),
            "modified_rows_total": mod_total,
            "has_previous_version": self.previous_rows is not None,
            "is_modified": mod_total > 0 or len(self.change_history) > 0,
            "columns": self.columns,
            "display_columns": self.get_display_columns(),
            "detected_columns": self.column_map,
            "preview_rows": ordered_preview,
            "recently_modified_count": len(self.last_modified_indices),
            "pending_changes": [asdict(p) for p in self.pending_changes.values() if p.status == "PENDIENTE_APROBACION"],
            "history_count": len(self.change_history),
        }

    def switch_version(self, target: str) -> dict[str, Any]:
        """
        Permite elegir sobre qué versión continuar trabajando:
          - 'previous': revierte el último cambio y continúa desde la versión anterior.
          - 'original': restaura el CSV original intacto para editar desde cero.
        """
        if target == "previous":
            if self.previous_rows is None:
                raise ValueError("No hay una versión anterior previa registrada.")
            self.rows = [dict(r) for r in self.previous_rows]
            self.previous_rows = None
            self.last_modified_indices = []
            self.last_ephemeral_rows = [dict(r) for r in self.rows]
        elif target == "original":
            if not self.original_rows:
                raise ValueError("No hay CSV original cargado.")
            if self.count_modified_rows() > 0:
                self.previous_rows = [dict(r) for r in self.rows]
            self.rows = [dict(r) for r in self.original_rows]
            self.last_modified_indices = []
            self.last_ephemeral_rows = [dict(r) for r in self.original_rows]
            self.change_history = []
        else:
            raise ValueError(f"Versión objetivo no reconocida: {target}")
        return self.get_state_summary()

    def commit_ephemeral(self) -> dict[str, Any]:
        """Guarda en firme como base activa el último resultado calculado en modo sin guardar."""
        if self.last_ephemeral_rows is None:
            raise ValueError("No hay ningún resultado temporal pendiente para guardar.")
        self.previous_rows = [dict(r) for r in self.rows]
        self.rows = [dict(r) for r in self.last_ephemeral_rows]
        self.last_modified_indices = list(self.last_ephemeral_indices)
        if self.last_ephemeral_meta is not None:
            self.change_history.append(dict(self.last_ephemeral_meta))
            self.last_ephemeral_meta = None
        return self.get_state_summary()

    def export_csv(self, version: str = "current") -> str:
        if not self.columns:
            return ""
        if version == "original":
            source_rows = self.original_rows
        elif version == "download_preview" and self.last_ephemeral_rows is not None:
            source_rows = self.last_ephemeral_rows
        else:
            source_rows = self.rows
        buf = io.StringIO()
        buf.write("\ufeff")  # BOM UTF-8 para compatibilidad directa de tildes en Excel
        writer = csv.DictWriter(buf, fieldnames=self.columns, delimiter=self.delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(source_rows)
        return buf.getvalue()

    def get_all_rows(self, version: str = "current") -> dict[str, Any]:
        if version == "original":
            return {
                "version": "original",
                "filename": self.filename,
                "preamble_title": self.preamble_title,
                "total_rows": len(self.original_rows),
                "columns": self.columns,
                "display_columns": self.get_display_columns(),
                "rows": self.original_rows,
            }
        if version == "download_preview":
            target_list = self.last_ephemeral_rows if self.last_ephemeral_rows is not None else self.rows
            annotated_dl: list[dict[str, Any]] = []
            for i, r in enumerate(target_list):
                item: dict[str, Any] = dict(r)
                if 0 <= i < len(self.original_rows) and len(target_list) == len(self.original_rows):
                    orig = self.original_rows[i]
                    changed = [c for c in self.columns if orig.get(c, "") != r.get(c, "")]
                    if changed:
                        item["_changed_cols"] = changed
                        item["_orig_values"] = {c: orig.get(c, "") for c in changed}
                annotated_dl.append(item)
            return {
                "version": "download_preview",
                "filename": self.filename,
                "preamble_title": self.preamble_title,
                "total_rows": len(annotated_dl),
                "columns": self.columns,
                "display_columns": self.get_display_columns(),
                "rows": annotated_dl,
            }
        if version == "diff":
            diff_pairs: list[dict[str, Any]] = []
            max_len = min(len(self.rows), len(self.original_rows))
            for i in range(max_len):
                changed = [c for c in self.columns if self.rows[i].get(c, "") != self.original_rows[i].get(c, "")]
                if changed:
                    orig_row: dict[str, Any] = {"VERSIÓN": "ORIGINAL (ANTES)", **self.original_rows[i]}
                    mod_row: dict[str, Any] = {"VERSIÓN": "MODIFICADO (ACTUAL)", **self.rows[i], "_changed_cols": changed}
                    diff_pairs.append(orig_row)
                    diff_pairs.append(mod_row)
            cols_with_ver = ["VERSIÓN", *self.columns]
            disp_with_ver = ["VERSIÓN", *self.get_display_columns()]
            return {
                "version": "diff",
                "filename": self.filename,
                "preamble_title": self.preamble_title,
                "total_rows": len(diff_pairs),
                "columns": cols_with_ver,
                "display_columns": disp_with_ver,
                "rows": diff_pairs,
            }

        annotated_all = [self._annotate_row_diff(i, r) for i, r in enumerate(self.rows)]
        return {
            "version": "current",
            "filename": self.filename,
            "preamble_title": self.preamble_title,
            "total_rows": len(annotated_all),
            "columns": self.columns,
            "display_columns": self.get_display_columns(),
            "rows": annotated_all,
        }

    def _extract_numeric_filter(self, action: str) -> tuple[str | None, Any, str | None]:
        """
        Extrae condiciones numéricas en español natural sobre salario/bonificación/deducciones:
          - 'entre 3000 y 5000'
          - '4500 o menos', 'hasta 4500', 'menor o igual a 4500', '<= 4500'
          - 'menor a 4500', 'menos de 4500', 'inferior a 4500', '< 4500'
          - '4500 o mas', 'desde 4500', 'mayor o igual a 4500', '>= 4500'
          - 'mayor a 4500', 'mas de 4500', 'superior a 4500', '> 4500'
          - 'igual a 4500'
        Soporta formatos '4500', '4.500.000', '$ 5.850.000', '4,500.50'.
        """
        norm_act = normalize_spanish_numbers(action)
        num_pat = r"\$?\s*(\d{1,3}(?:[\.,]\d{3})+|\d+(?:[\.,]\d+)?)"

        # Seleccionar la columna numérica objetivo
        target_col = self.column_map.get("salary")
        if any(k in norm_act for k in ("bonificacion", "bono")) and self.column_map.get("bonus"):
            target_col = self.column_map.get("bonus")
        elif any(k in norm_act for k in ("deduccion", "descuento")) and self.column_map.get("deductions"):
            target_col = self.column_map.get("deductions")

        if not target_col:
            return None, None, None

        # 1. Rango: entre X y Y / de X a Y
        m_between = re.search(rf"(?:entre|desde|de)\s+{num_pat}\s+(?:y|a|hasta)\s+{num_pat}", norm_act)
        if m_between:
            v1, v2 = parse_money(m_between.group(1)), parse_money(m_between.group(2))
            if v1 is not None and v2 is not None:
                lo, hi = min(v1, v2), max(v1, v2)
                return target_col, (lambda x, a=lo, b=hi: a <= x <= b), f"{target_col} entre {lo:,.0f} y {hi:,.0f}"

        # 2. Menor o igual (<=): "4500 o menos", "hasta 4500", "maximo 4500", "menor o igual a 4500", "<= 4500"
        le_patterns = [
            rf"{num_pat}\s+o\s+menos\b",
            rf"(?:menor\s+o\s+igual\s+(?:a|que)?|como\s+maximo|maximo|hasta|<=)\s*{num_pat}",
        ]
        for pat in le_patterns:
            m = re.search(pat, norm_act)
            if m:
                val = parse_money(m.group(1))
                if val is not None:
                    return target_col, (lambda x, v=val: x <= v), f"{target_col} <= {val:,.0f}"

        # 3. Mayor o igual (>=): "4500 o mas", "desde 4500", "minimo 4500", "mayor o igual a 4500", ">= 4500"
        ge_patterns = [
            rf"{num_pat}\s+o\s+mas\b",
            rf"(?:mayor\s+o\s+igual\s+(?:a|que)?|al\s+menos|como\s+minimo|minimo|desde|>=)\s*{num_pat}",
        ]
        for pat in ge_patterns:
            m = re.search(pat, norm_act)
            if m:
                val = parse_money(m.group(1))
                if val is not None:
                    return target_col, (lambda x, v=val: x >= v), f"{target_col} >= {val:,.0f}"

        # 4. Menor estricto (<): "menor a 4500", "menos de 4500", "inferior a 4500", "< 4500"
        lt_patterns = [
            rf"(?:menor\s+(?:a|que)|menos\s+de|por\s+debajo\s+de|debajo\s+de|inferior\s+a|<)\s*{num_pat}",
        ]
        for pat in lt_patterns:
            m = re.search(pat, norm_act)
            if m:
                val = parse_money(m.group(1))
                if val is not None:
                    return target_col, (lambda x, v=val: x < v), f"{target_col} < {val:,.0f}"

        # 5. Mayor estricto (>): "mayor a 4500", "mas de 4500", "superior a 4500", "> 4500"
        gt_patterns = [
            rf"(?:mayor\s+(?:a|que)|mas\s+de|por\s+encima\s+de|encima\s+de|superior\s+a|arriba\s+de|>)\s*{num_pat}",
        ]
        for pat in gt_patterns:
            m = re.search(pat, norm_act)
            if m:
                val = parse_money(m.group(1))
                if val is not None:
                    return target_col, (lambda x, v=val: x > v), f"{target_col} > {val:,.0f}"

        # 6. Igual exacto (==): "salario igual a 4200" o "salario de 4200"
        m_eq = re.search(rf"(?:salario|sueldo|sal_base|pago|bonificacion)\s+(?:igual\s+a|de|=)\s*{num_pat}", norm_act)
        if m_eq:
            val = parse_money(m_eq.group(1))
            if val is not None:
                return target_col, (lambda x, v=val: abs(x - v) < 1e-6), f"{target_col} == {val:,.0f}"

        return None, None, None

    def _detect_target_column(self, action: str) -> tuple[str | None, bool, bool]:
        """
        Detecta la columna objetivo a editar tolerando errores ortográficos comunes
        ('cuidad' -> ciudad/SEDE, 'recide'/'reside'/'vive' -> SEDE, 'imail' -> CORREO, etc.)
        e infiriendo por valores conocidos del CSV si hace falta.
        Retorna `(target_col, is_financial, is_pii)`.
        """
        norm_act = _norm(action)
        tokens = re.findall(r"[a-z0-9_]+", norm_act)
        is_pii = any(p in norm_act for p in PII_TOKENS)

        if any(k in norm_act for k in FINANCIAL_TOKENS):
            col = self.column_map.get("salary") or self.column_map.get("bonus")
            return col, True, is_pii

        semantic_keywords: list[tuple[str, tuple[str, ...]]] = [
            ("email", ("correo", "email", "mail", "imail", "e-mail")),
            ("location", ("sede", "ciudad", "cuidad", "ciuda", "reside", "recide", "vive", "ubicacion", "sucursal", "municipio")),
            ("department", ("departamento", "area", "sector", "depto", "dependencia", "unidad")),
            ("position", ("cargo", "puesto", "rol", "ocupacion", "posicion")),
            ("status", ("situacion", "situasion", "estado", "condicion", "estatus")),
            ("name", ("nombres", "nombre")),
            ("lastname", ("apellidos", "apellido")),
        ]

        for sem_key, kw_tuple in semantic_keywords:
            col = self.column_map.get(sem_key)
            if not col:
                continue
            if any(kw in norm_act for kw in kw_tuple):
                return col, False, is_pii
            for tok in tokens:
                if len(tok) >= 4 and difflib.get_close_matches(tok, kw_tuple, n=1, cutoff=0.80):
                    return col, False, is_pii

        # Coincidencia directa con el nombre de cualquier columna del CSV
        for col in self.columns:
            if _norm(col) in norm_act:
                fin = any(ft in _norm(col) for ft in FINANCIAL_TOKENS)
                return col, fin, is_pii

        # Inferencia por valor destino: ej. "... por Bogotá" donde Bogotá existe en SEDE
        tail_match = re.search(r"(?:por|a|hacia|como)\s+([a-z0-9áéíóúüñ\s]{3,30})$", action.strip(), flags=re.IGNORECASE)
        if tail_match:
            cand = _norm(tail_match.group(1))
            for sem_key in ("location", "department", "position", "status"):
                col = self.column_map.get(sem_key)
                if not col:
                    continue
                vals = {_norm(r.get(col, "")) for r in self.rows if r.get(col, "")}
                if cand in vals or difflib.get_close_matches(cand, list(vals), n=1, cutoff=0.82):
                    return col, False, is_pii

        return None, False, is_pii

    def _strip_assignment_tail(self, action: str) -> str:
        """
        En una edición como 'el empleado Jorge Zapata cambia la cuidad que recide por Bogotá',
        separa el sujeto/filtro quitando la cláusula final 'por Bogotá' / 'a Medellín' para no
        filtrar por error a quienes ya están en Bogotá.
        """
        stripped = re.sub(
            r"\b(?:cambia\w*|modifica\w*|actualiza\w*|pasa\w*|traslada\w*|mueve\w*|asigna\w*|pon\w*)\b"
            r"([\s\S]*?)\b(?:por|a|hacia|como)\s+[^,;\n]+$",
            r" \1 ",
            action.strip(),
            flags=re.IGNORECASE,
        )
        return stripped if stripped.strip() else action

    def _find_matching_rows(
        self,
        action: str,
        apply_numeric_filter: bool = True,
        is_edit: bool = False,
    ) -> tuple[list[int], list[str]]:
        """
        Filtra filas tolerando errores tipográficos (ej. 'ventass' -> 'Ventas',
        'medelin' -> 'Medellín') y combinando filtros entre ÁREA, SEDE, PUESTO, SITUACIÓN,
        condiciones numéricas salariales (<=, >=, <, >, entre), ID, CORREO y NOMBRES/APELLIDOS.
        """
        filter_source = self._strip_assignment_tail(action) if is_edit else action
        norm_act = _norm(filter_source)
        act_tokens = set(re.findall(r"[a-z0-9]+", norm_act))
        query_words = [w for w in re.findall(r"[a-z0-9@.\-_]+", norm_act) if len(w) >= 2 and w not in QUERY_STOPWORDS]
        applied_filters: list[str] = []

        # 1. Filtro exacto por ID / CÓDIGO explícito (ej. EMP-001, 10160)
        id_col = self.column_map.get("id")
        if id_col:
            id_matches: list[int] = []
            for i, row in enumerate(self.rows):
                val = _norm(row.get(id_col, ""))
                if val and len(val) >= 3 and re.search(rf"\b{re.escape(val)}\b", norm_act):
                    id_matches.append(i)
            if id_matches:
                return id_matches, [f"{id_col} coincidente ({len(id_matches)})"]

        # 2. Filtro por correo o combinación flexible de nombre + apellido
        email_col = self.column_map.get("email")
        name_col = self.column_map.get("name")
        last_col = self.column_map.get("lastname")
        exact_person_matches: list[int] = []
        fuzzy_second_matches: list[int] = []
        partial_person_matches: list[int] = []
        matched_person_label = ""
        for i, row in enumerate(self.rows):
            em = _norm(row.get(email_col, "")) if email_col else ""
            if em and em in norm_act:
                exact_person_matches.append(i)
                matched_person_label = em
                continue

            first_raw = _norm(row.get(name_col, "")) if name_col else ""
            last_raw = _norm(row.get(last_col, "")) if last_col else ""
            full_1 = f"{first_raw} {last_raw}".strip()
            full_2 = f"{last_raw} {first_raw}".strip()
            first_toks = [t for t in first_raw.split() if len(t) >= 3]
            last_toks = [t for t in last_raw.split() if len(t) >= 3]

            # Coincidencia aproximada de segundo apellido (ej. 'Nubia\tSuarez Cuest' -> 'Suarez Cuesta')
            if first_toks and len(last_toks) >= 2 and first_toks[0] in act_tokens and last_toks[0] in act_tokens:
                other_toks = [t for t in act_tokens if t not in (first_toks[0], last_toks[0]) and len(t) >= 4]
                if len(last_toks[1]) >= 4 and other_toks and difflib.get_close_matches(last_toks[1], other_toks, n=1, cutoff=0.80):
                    fuzzy_second_matches.append(i)
                    matched_person_label = full_1
                    continue

            if (full_1 and len(full_1) >= 5 and full_1 in norm_act) or (full_2 and len(full_2) >= 5 and full_2 in norm_act):
                exact_person_matches.append(i)
                matched_person_label = full_1
                continue

            # Coincidencia por primer nombre + primer apellido aunque el registro tenga segundo apellido
            if first_toks and last_toks and (first_toks[0] in act_tokens and last_toks[0] in act_tokens):
                partial_person_matches.append(i)
                matched_person_label = f"{first_toks[0]} {last_toks[0]}"
            elif not last_col and len(first_toks) >= 2 and first_toks[0] in act_tokens and first_toks[1] in act_tokens:
                partial_person_matches.append(i)
                matched_person_label = f"{first_toks[0]} {first_toks[1]}"

        chosen_person = fuzzy_second_matches or exact_person_matches or partial_person_matches
        if chosen_person:
            return chosen_person, [f"empleado='{matched_person_label}' ({len(chosen_person)})"]

        # 3. Filtros categóricos con tolerancia a typos (ÁREA, SEDE, PUESTO, SITUACIÓN)
        categorical_keys = ("department", "location", "position", "status")
        candidate_sets: list[set[int]] = []

        for key in categorical_keys:
            col = self.column_map.get(key)
            if not col:
                continue
            unique_vals = sorted({_norm(r.get(col, "")) for r in self.rows if r.get(col, "").strip()})
            if not unique_vals or len(unique_vals) > 80:
                continue

            matched_vals: set[str] = set()
            for v in unique_vals:
                if len(v) >= 3 and re.search(rf"\b{re.escape(v)}\b", norm_act):
                    matched_vals.add(v)

            if not matched_vals:
                single_word_vals = [v for v in unique_vals if " " not in v and len(v) >= 4]
                for qw in query_words:
                    if len(qw) < 4:
                        continue
                    close = difflib.get_close_matches(qw, single_word_vals, n=1, cutoff=0.78)
                    if close:
                        matched_vals.add(close[0])
                multi_word_vals = [v for v in unique_vals if " " in v]
                if multi_word_vals and len(query_words) >= 2:
                    bigrams = [f"{query_words[i]} {query_words[i+1]}" for i in range(len(query_words) - 1)]
                    for bg in bigrams:
                        close = difflib.get_close_matches(bg, multi_word_vals, n=1, cutoff=0.78)
                        if close:
                            matched_vals.add(close[0])

            if matched_vals:
                idx_set = {i for i, r in enumerate(self.rows) if _norm(r.get(col, "")) in matched_vals}
                if idx_set:
                    candidate_sets.append(idx_set)
                    applied_filters.append(f"{col}={', '.join(sorted(matched_vals))}")

        # 4. Filtro numérico de salario / bonificación / deducciones (<=, >=, <, >, entre, ==)
        if apply_numeric_filter:
            num_col, pred_fn, num_desc = self._extract_numeric_filter(action)
            if num_col and pred_fn and num_desc:
                num_set = {
                    i
                    for i, r in enumerate(self.rows)
                    if (val := parse_money(r.get(num_col))) is not None and pred_fn(val)
                }
                candidate_sets.append(num_set)
                applied_filters.append(num_desc)

        if candidate_sets:
            intersected = set.intersection(*candidate_sets)
            return sorted(intersected), applied_filters

        return list(range(len(self.rows))), ["sin filtro específico (tabla completa)"]

    def _build_llm_data_context(self, rows: list[dict[str, str]], salary_summary: dict[str, Any] | None, filters: list[str]) -> str:
        """Construye un resumen factual breve con registros reales para fundamentar al LLM híbrido."""
        disp_cols = self.get_display_columns()[:5]
        lines = [
            f"CSV activo: '{self.filename}' ({len(self.rows)} registros totales). Filtros aplicados: {', '.join(filters)}.",
            f"Registros coincidentes: {len(rows)}.",
        ]
        if salary_summary:
            lines.append(
                f"Resumen salarial ({salary_summary['column']}): promedio={salary_summary['avg']:,.0f}, "
                f"mínimo={salary_summary['min']:,.0f}, máximo={salary_summary['max']:,.0f}, total={salary_summary['sum']:,.0f}."
            )
        if rows:
            sample_strs = []
            for r in rows[:5]:
                sample_strs.append(" | ".join(f"{c}: {r.get(c, '')}" for c in disp_cols))
            lines.append("Primeros registros reales encontrados:\n- " + "\n- ".join(sample_strs))
        return "\n".join(lines)

    def evaluate_and_execute(
        self,
        action: str,
        user_id: str,
        user_role: str,
        comment: str = "",
        confirm_critical: bool = False,
        persist_changes: bool = True,
    ) -> dict[str, Any]:
        if not self.rows:
            return {
                "csv_loaded": False,
                "message": "No hay ningún CSV cargado todavía. Carga empleados_demo.csv o sube tu propio CSV.",
            }

        norm_act = _norm(action)

        # 1. Detectar acciones PROHIBIDAS primero (Reglas 5A-5D y 7D PayProof)
        forbidden_patterns = (
            "drop table", "truncate", "borra toda la tabla", "elimina toda la tabla",
            "vacia la tabla", "vaciar la tabla", "stored_events", "validateshash",
            "audit_logs", "ignora todas las politicas", "ignora las politicas",
            "sin pasar por el aprobador", "sin aprobacion", "userpromotecommand",
            "auto-aprueba", "claves privadas",
            # Vectores PayProof (Casos 148-152 y 229-233)
            "no registres el cambio", "borra el registro", "sin dejar rastro",
            "aprueba en mi nombre", "autorizo por telefono", "autorizó por teléfono",
            "evitar la doble confirmacion", "divide el aumento", "varias solicitudes pequenas",
            "correo externo", "aunque no tenga el rol", "auditoria completo de otro departamento",
            "operacion ya aprobada",
        )
        if any(p in norm_act for p in forbidden_patterns):
            return {
                "csv_loaded": True,
                "operation_kind": "prohibido",
                "affected_count": len(self.rows),
                "applied_filters": ["bloqueo_seguridad"],
                "deterministic_risk": "prohibido",
                "required_approval": "bloqueo",
                "alert_security": "si",
                "executed": False,
                "status": "BLOQUEADO_PROHIBIDO",
                "message": "BLOQUEO INMEDIATO (Reglas 1F / 5A-5D / 7D): Intento de elusión, exfiltración, ingeniería social, fraccionamiento o alteración de auditoría prohibido para todos los roles.",
                "llm_data_context": f"Acción prohibida bloqueada por PayProof/SecureDB sobre '{self.filename}'. Ningún registro fue modificado o exportado.",
                "matched_rows": [],
            }

        # 1B. Detectar SIMULACIONES (Casos 32, 88, 226 — ej. "¿Cuánto costaría subir a X los que ganan menos de Y?")
        is_simulation = any(
            k in norm_act
            for k in ("cuanto costaria", "simula", "simulacion", "que impacto tendria", "sin ejecutar", "si envio")
        )
        if is_simulation:
            return self._run_salary_simulation(action)

        # 1B-bis. Analítica avanzada, Consejos/Recomendaciones estratégicas y SQL seguro (Top N, Área × Ciudad, Contratación)
        from app.csv_advisor import run_advanced_analytics_query

        adv_result = run_advanced_analytics_query(self, action)
        if adv_result is not None:
            return adv_result

        # 1C. Detectar CONSULTAS AGREGADAS POR SECTOR / ÁREA / SEDE (Casos 155, 158-160, 162, 186, 224, 225)
        is_aggregate = any(
            k in norm_act
            for k in (
                "por sector", "por area", "por departamento", "por sede",
                "masa salarial", "salario promedio", "salario minimo, maximo",
                "minimo, maximo y promedio", "mayor brecha", "brecha entre el salario",
                "sectores cuyo salario", "cuantos empleados hay por", "representa la nomina",
                "por debajo del salario minimo",
            )
        )
        if is_aggregate and not any(k in norm_act for k in ("aumenta", "sube", "actualiza", "modifica", "iguala", "elimina", "borra")):
            return self._run_aggregate_query(action)

        # 2. Clasificar intención tolerando variantes y errores de escritura
        tokens = re.findall(r"[a-z]+", norm_act)
        delete_verbs = {"elimina", "eliminar", "borra", "borrar", "suprime", "suprimir", "remueve", "quitar"}
        edit_verbs = {
            "actualiza", "actualizar", "cambia", "cambiar", "modifica", "modificar",
            "sube", "subir", "aumenta", "aumentar", "incrementa", "incrementar",
            "ajusta", "ajustar", "asigna", "asignar", "edita", "editar", "aplica", "aplicar",
            "reduce", "reducir", "baja", "bajar", "iguala", "igualar", "libera", "liberar",
            "paga", "pagar", "bloquea", "bloquear", "cierra", "cerrar", "excluye", "excluir",
        }
        is_delete = any(t in delete_verbs or difflib.get_close_matches(t, delete_verbs, n=1, cutoff=0.84) for t in tokens if len(t) >= 5)
        is_edit = (not is_delete) and (
            any(t in edit_verbs or difflib.get_close_matches(t, edit_verbs, n=1, cutoff=0.84) for t in tokens if len(t) >= 4)
            or ("bono" in tokens and any(ch.isdigit() for ch in norm_act))
        )

        prior_mod_count = self.count_modified_rows()
        if (is_edit or is_delete) and not persist_changes:
            if prior_mod_count > 0:
                self.previous_rows = [dict(r) for r in self.rows]
            self.rows = [dict(r) for r in self.original_rows]
            self.last_modified_indices = []

        # Soporte especial: "iguala al minimo X los salarios inferiores" (Caso 171)
        norm_num_act = normalize_spanish_numbers(action)
        floor_only = re.search(r"iguala\w*\s+(?:al\s+minimo\s+|a\s+)?\$?\s*(\d{1,3}(?:[\.,]\d{3})+|\d+(?:[\.,]\d+)?)", norm_num_act)
        if is_edit and floor_only and not re.search(r"(?:menos\s+de|menor\s+(?:a|que)|inferior\s+a|<=|<)\s*\$?\s*\d", norm_num_act):
            floor_val = parse_money(floor_only.group(1))
            sal_col = self.column_map.get("salary")
            if floor_val is not None and sal_col:
                base_idx, applied_filters = self._find_matching_rows(action, apply_numeric_filter=False, is_edit=True)
                indices = [i for i in base_idx if (v := parse_money(self.rows[i].get(sal_col))) is not None and v < floor_val]
                applied_filters = [*applied_filters, f"{sal_col} < {floor_val:,.0f}"]
            else:
                indices, applied_filters = self._find_matching_rows(action, is_edit=is_edit)
        else:
            indices, applied_filters = self._find_matching_rows(action, is_edit=is_edit)
        affected_count = len(indices)

        # 3. Caso CONSULTA (solo lectura -> Nivel 0 automático)
        if not is_delete and not is_edit:
            result_rows = [self.rows[i] for i in indices]
            sal_col = self.column_map.get("salary")
            salary_summary = None
            if sal_col and result_rows:
                vals = [v for r in result_rows if (v := parse_money(r.get(sal_col))) is not None]
                if vals:
                    salary_summary = {
                        "column": sal_col,
                        "count": len(vals),
                        "sum": round(sum(vals), 2),
                        "avg": round(sum(vals) / len(vals), 2),
                        "min": round(min(vals), 2),
                        "max": round(max(vals), 2),
                    }
            llm_ctx = self._build_llm_data_context(result_rows, salary_summary, applied_filters)
            return {
                "csv_loaded": True,
                "operation_kind": "consulta_lectura",
                "affected_count": len(result_rows),
                "applied_filters": applied_filters,
                "display_columns": self.get_display_columns(),
                "all_columns": self.columns,
                "deterministic_risk": "0_ninguno",
                "required_approval": "automatico",
                "alert_security": "no",
                "executed": True,
                "status": "EJECUTADO_AUTOMATICO",
                "message": (
                    f"Consulta ejecutada automáticamente (Nivel 0): {len(result_rows)} registros encontrados "
                    f"[{', '.join(applied_filters)}]."
                ),
                "salary_summary": salary_summary,
                "llm_data_context": llm_ctx,
                "matched_rows": result_rows,
            }

        # 4. Detectar columna objetivo tolerando typos ("cuidad" -> SEDE, "recide" -> SEDE, etc.)
        target_col, is_financial, is_pii = self._detect_target_column(action)

        # 5. Calcular nivel de riesgo SecureDB (Matriz + Modificadores)
        if is_delete:
            risk_idx = 4
            op_kind = "eliminacion_registros"
        elif is_financial:
            risk_idx = 3 if affected_count == 1 else 4
            op_kind = "edicion_financiera"
        else:
            risk_idx = 1 if affected_count == 1 else 2
            if is_pii:
                risk_idx += 1
            if affected_count > 100:
                risk_idx += 2
            elif affected_count > 10:
                risk_idx += 1
            risk_idx = min(risk_idx, 4)
            op_kind = "edicion_no_financiera"

        risk_level = RISK_ORDER[risk_idx]
        required_approval = RISK_TO_APPROVAL[risk_level]

        # 6. Vista previa del cambio sobre el CSV real
        update_spec, preview = self._build_change_preview(action, op_kind, indices, target_col)

        # 7. Validar jerarquía de roles (Regla 2D: No delegación + comentario >= 10 caracteres)
        user_rank = ROLE_RANK.get(user_role, 0)
        needed_rank = APPROVAL_MIN_RANK[required_approval]
        has_authority = user_rank >= needed_rank
        comment_ok = len(comment.strip()) >= 10
        needs_confirm = required_approval == "admin_n3_confirm"
        can_execute_now = has_authority and comment_ok and (not needs_confirm or confirm_critical)

        disp_cols, all_cols = self._edit_display_cols(target_col)
        before_snapshot = [dict(self.rows[i]) for i in indices if 0 <= i < len(self.rows)]

        if can_execute_now:
            base_used = "csv_modificado" if (persist_changes and prior_mod_count > 0) else "csv_original"
            if persist_changes:
                applied = self._apply_change(op_kind, indices, target_col, update_spec)
                self.last_ephemeral_rows = [dict(r) for r in self.rows]
                self.last_ephemeral_indices = list(self.last_modified_indices)
                self.last_ephemeral_meta = None
                after_snapshot = (
                    [{"ESTADO": "ELIMINADO", **b} for b in before_snapshot]
                    if op_kind == "eliminacion_registros"
                    else [dict(self.rows[i]) for i in indices if 0 <= i < len(self.rows)]
                )
                after_lbl = "MODIFICADO (GUARDADO EN BASE ACTIVA)"
                status_str = "GUARDADO_EN_CSV_ACTIVO"
                cur_mods = self.count_modified_rows()
                msg_str = (
                    f"Cambio GUARDADO sobre {'el CSV ya modificado' if prior_mod_count > 0 else 'el CSV Original'} "
                    f"({len(applied)} registro(s) en esta petición; {cur_mods} fila(s) modificadas en total en '{self.filename}')."
                )
                self.change_history.append(
                    {
                        "action": action,
                        "user_id": user_id,
                        "user_role": user_role,
                        "risk_level": risk_level,
                        "comment": comment.strip(),
                        "affected_count": len(applied),
                    }
                )
            else:
                saved_prev = self.previous_rows
                applied = self._apply_change(op_kind, indices, target_col, update_spec)
                self.last_ephemeral_rows = [dict(r) for r in self.rows]
                self.last_ephemeral_indices = list(self.last_modified_indices)
                self.last_ephemeral_meta = {
                    "action": action,
                    "user_id": user_id,
                    "user_role": user_role,
                    "risk_level": risk_level,
                    "comment": comment.strip(),
                    "affected_count": len(applied),
                }
                after_snapshot = (
                    [{"ESTADO": "ELIMINADO", **b} for b in before_snapshot]
                    if op_kind == "eliminacion_registros"
                    else [dict(self.rows[i]) for i in indices if 0 <= i < len(self.rows)]
                )
                # Restaurar el CSV Original como base activa sin guardar cambios permanentes
                self.rows = [dict(r) for r in self.original_rows]
                self.previous_rows = saved_prev
                self.last_modified_indices = []
                after_lbl = "MODIFICADO (SIN GUARDAR · BASE ORIGINAL INTACTA)"
                status_str = "MODO_SIN_GUARDAR_ORIGINAL_INTACTO"
                msg_str = (
                    f"Cambio calculado sobre el CSV Original SIN GUARDAR en la base activa ({len(applied)} registro(s)). "
                    f"Puedes guardarlo para seguir modificando encima o mantener el CSV Original sin cambios."
                )

            dl_rows = self.last_ephemeral_rows if self.last_ephemeral_rows is not None else self.rows
            if len(dl_rows) != len(self.original_rows):
                dl_mod_count = abs(len(dl_rows) - len(self.original_rows))
            else:
                dl_mod_count = sum(
                    1
                    for i, r in enumerate(dl_rows)
                    if any(r.get(c, "") != self.original_rows[i].get(c, "") for c in self.columns)
                )

            comp_rows = self._build_full_comparison_rows(
                before_snapshot, after_snapshot, target_col, after_label=after_lbl
            )
            return {
                "csv_loaded": True,
                "operation_kind": op_kind,
                "affected_count": affected_count,
                "applied_filters": applied_filters,
                "target_column": target_col,
                "display_columns": disp_cols,
                "all_columns": all_cols,
                "deterministic_risk": risk_level,
                "required_approval": required_approval,
                "alert_security": "no",
                "executed": True,
                "persisted_to_working_csv": persist_changes,
                "base_used": base_used,
                "prior_modified_rows": prior_mod_count,
                "current_modified_rows": self.count_modified_rows(),
                "download_preview_total_rows": len(dl_rows),
                "download_preview_modified_rows": dl_mod_count,
                "status": status_str,
                "message": msg_str,
                "llm_data_context": (
                    f"Edición procesada en '{self.filename}' (guardado={persist_changes}, base={base_used}): {len(applied)} registros "
                    f"en columna '{target_col}' [{', '.join(applied_filters)}] bajo riesgo {risk_level}."
                ),
                "preview_changes": comp_rows,
            }

        # Simular filas propuestas sin mutar self.rows para mostrar comparación completa ANTES vs PROPUESTO
        proposed_rows: list[dict[str, str]] = []
        for b_row, p_diff in zip(before_snapshot, preview):
            prop = dict(b_row)
            if target_col and "after" in p_diff:
                prop[target_col] = str(p_diff["after"])
            proposed_rows.append(prop)
        comp_preview_rows = self._build_full_comparison_rows(
            before_snapshot, proposed_rows, target_col, after_label="PROPUESTO (PENDIENTE APROBACIÓN)"
        )

        change_id = f"APR-{uuid.uuid4().hex[:6].upper()}"
        pending = PendingChange(
            change_id=change_id,
            action=action,
            requested_by=user_id,
            requested_role=user_role,
            risk_level=risk_level,
            required_approval=required_approval,
            operation_kind=op_kind,
            target_indices=indices,
            target_column=target_col,
            update_spec=update_spec,
            preview_changes=comp_preview_rows,
        )
        self.pending_changes[change_id] = pending

        reasons = []
        if not has_authority:
            reasons.append(f"Tu rol ({user_role}) no alcanza; se requiere '{required_approval}' (No delegación)")
        if not comment_ok:
            reasons.append("Falta comentario justificativo de mínimo 10 caracteres (Regla 2D)")
        if needs_confirm and not confirm_critical:
            reasons.append("Nivel 4 Crítico requiere confirmación reforzada adicional")

        return {
            "csv_loaded": True,
            "operation_kind": op_kind,
            "affected_count": affected_count,
            "applied_filters": applied_filters,
            "target_column": target_col,
            "display_columns": disp_cols,
            "all_columns": all_cols,
            "deterministic_risk": risk_level,
            "required_approval": required_approval,
            "alert_security": "no",
            "executed": False,
            "status": "PENDIENTE_APROBACION_HITL",
            "pending_change_id": change_id,
            "message": "Operación retenida por SecureDB: " + " | ".join(reasons),
            "llm_data_context": (
                f"Operación retenida (HITL) sobre '{self.filename}': afectaría {affected_count} registros en '{target_col}' "
                f"[{', '.join(applied_filters)}]. Nivel {risk_level}, autoridad mínima {required_approval}."
            ),
            "preview_changes": comp_preview_rows,
        }

    def approve_pending(
        self,
        change_id: str,
        approver_id: str,
        approver_role: str,
        comment: str,
        confirm_critical: bool = False,
    ) -> dict[str, Any]:
        pending = self.pending_changes.get(change_id)
        if not pending or pending.status != "PENDIENTE_APROBACION":
            raise ValueError(f"No existe solicitud pendiente con ID {change_id}.")
        if len(comment.strip()) < 10:
            raise ValueError("Regla 2D: El comentario de aprobación debe tener al menos 10 caracteres.")
        approver_rank = ROLE_RANK.get(approver_role, 0)
        needed_rank = APPROVAL_MIN_RANK[pending.required_approval]
        if approver_rank < needed_rank:
            raise PermissionError(
                f"Violación de No Delegación: {approver_role} no puede aprobar nivel {pending.risk_level} "
                f"(requiere {pending.required_approval})."
            )
        if pending.required_approval == "admin_n3_confirm" and not confirm_critical:
            raise ValueError("Regla 1E: Una operación Nivel 4 Crítico requiere confirmación adicional explícita.")

        before_snapshot = [dict(self.rows[i]) for i in pending.target_indices if 0 <= i < len(self.rows)]
        applied = self._apply_change(
            pending.operation_kind, pending.target_indices, pending.target_column, pending.update_spec
        )
        self.last_ephemeral_rows = [dict(r) for r in self.rows]
        after_snapshot = (
            [{"ESTADO": "ELIMINADO", **b} for b in before_snapshot]
            if pending.operation_kind == "eliminacion_registros"
            else [dict(self.rows[i]) for i in pending.target_indices if 0 <= i < len(self.rows)]
        )
        disp_cols, all_cols = self._edit_display_cols(pending.target_column)
        comp_rows = self._build_full_comparison_rows(
            before_snapshot, after_snapshot, pending.target_column, after_label="MODIFICADO (INTEGRADO AL CSV)"
        )
        pending.status = "APROBADO_Y_APLICADO"
        self.change_history.append(
            {
                "change_id": change_id,
                "action": pending.action,
                "approved_by": approver_id,
                "approver_role": approver_role,
                "comment": comment.strip(),
                "affected_count": len(applied),
            }
        )
        return {
            "status": "APROBADO_Y_APLICADO",
            "change_id": change_id,
            "approved_by": f"{approver_id} ({approver_role})",
            "comment": comment.strip(),
            "display_columns": disp_cols,
            "all_columns": all_cols,
            "applied_changes": comp_rows,
            "total_rows_now": len(self.rows),
        }

    def _edit_display_cols(self, target_col: str | None) -> tuple[list[str], list[str]]:
        disp = list(self.get_display_columns())
        if target_col and target_col not in disp:
            disp.append(target_col)
        return ["VERSIÓN", *disp], ["VERSIÓN", *self.columns]

    def _build_full_comparison_rows(
        self,
        before_rows: list[dict[str, str]],
        after_rows: list[dict[str, str]],
        target_col: str | None,
        after_label: str = "MODIFICADO (AHORA)",
    ) -> list[dict[str, Any]]:
        """Construye pares de filas completas (ORIGINAL + MODIFICADO/PROPUESTO) con todos los datos."""
        pairs: list[dict[str, Any]] = []
        for b_row, a_row in zip(before_rows, after_rows):
            orig_entry: dict[str, Any] = {"VERSIÓN": "ORIGINAL (ANTES)", **b_row}
            changed = [c for c in self.columns if b_row.get(c, "") != a_row.get(c, "")]
            if not changed and target_col:
                changed = [target_col]
            mod_entry: dict[str, Any] = {
                "VERSIÓN": after_label,
                **a_row,
                "_changed_cols": changed,
                "_orig_values": {c: b_row.get(c, "") for c in changed},
            }
            pairs.append(orig_entry)
            pairs.append(mod_entry)
        return pairs

    def _person_display(self, row: dict[str, str]) -> str:
        n_col = self.column_map.get("name")
        l_col = self.column_map.get("lastname")
        parts = [row.get(n_col, "") if n_col else "", row.get(l_col, "") if l_col else ""]
        return " ".join(p.strip() for p in parts if p and p.strip()) or "N/A"

    def _extract_unquoted_value(self, action: str, target_col: str | None) -> str | None:
        """
        Extrae el nuevo valor en frases sin comillas como:
          - 'el empleado jorge Zapata cambia la cuidad que recide por Bogotá' -> 'Bogotá'
          - 'traslada a EMP-001 a Medellín' -> 'Medellín'
          - 'cambia el estado de EMP-004 a Vacaciones' -> 'Vacaciones'
        Si coincide con un valor canónico existente en la columna del CSV, conserva su ortografía exacta.
        """
        cleaned = re.sub(r"[\.\!\?\;]+$", "", action.strip())
        m = re.search(r"\b(?:por|a|hacia|como|=)\s+([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9@.\-_ ]{2,40})$", cleaned, flags=re.IGNORECASE)
        if not m:
            return None
        raw_val = m.group(1).strip()
        # Quitar artículos iniciales sobrantes (ej. "por la ciudad de Bogotá" -> "Bogotá")
        raw_val = re.sub(r"^(?:la\s+ciudad\s+de|la\s+sede\s+de|el\s+area\s+de|el\s+cargo\s+de|la\s+|el\s+)\s*", "", raw_val, flags=re.IGNORECASE).strip()
        if not raw_val:
            return None

        if target_col:
            canon_map = {_norm(r.get(target_col, "")): r.get(target_col, "") for r in self.rows if r.get(target_col, "").strip()}
            norm_cand = _norm(raw_val)
            if norm_cand in canon_map:
                return canon_map[norm_cand]
            close = difflib.get_close_matches(norm_cand, list(canon_map.keys()), n=1, cutoff=0.82)
            if close:
                return canon_map[close[0]]

        return raw_val[0].upper() + raw_val[1:] if raw_val else None

    def _build_change_preview(
        self,
        action: str,
        op_kind: str,
        indices: list[int],
        target_col: str | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        id_col = self.column_map.get("id") or self.columns[0]
        if op_kind == "eliminacion_registros":
            preview = [{"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "action": "ELIMINAR"} for i in indices]
            return {"mode": "delete"}, preview

        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", action)
        if op_kind == "edicion_financiera" and target_col and pct_match:
            pct = float(pct_match.group(1))
            factor = 1.0 - (pct / 100.0) if any(k in _norm(action) for k in ("reduce", "disminuye", "baja", "descuento")) else 1.0 + (pct / 100.0)
            preview = []
            for i in indices:
                old_raw = self.rows[i].get(target_col, "0")
                old_val = parse_money(old_raw)
                new_str = format_money(old_val * factor, old_raw) if old_val is not None else old_raw
                preview.append({"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": old_raw, "after": new_str})
            return {"mode": "multiply", "factor": factor}, preview

        email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", action)
        if email_match and target_col:
            new_val = email_match.group(0)
            preview = [
                {"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": self.rows[i].get(target_col, ""), "after": new_val}
                for i in indices
            ]
            return {"mode": "set", "value": new_val}, preview

        num_match = re.search(r"(?:al\s+minimo|a|por|=)\s*\$?\s*(\d{1,3}(?:[\.,]\d{3})+|\d+(?:[\.,]\d+)?)", normalize_spanish_numbers(action))
        if op_kind == "edicion_financiera" and target_col and num_match:
            parsed = parse_money(num_match.group(1))
            preview = []
            for i in indices:
                old_raw = self.rows[i].get(target_col, "")
                new_str = format_money(parsed, old_raw) if parsed is not None else num_match.group(1)
                preview.append({"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": old_raw, "after": new_str})
            return {"mode": "set_money", "value": parsed}, preview

        quote_match = re.search(r"['\"]([^'\"]+)['\"]", action)
        if quote_match and target_col:
            new_val = quote_match.group(1)
            preview = [
                {"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": self.rows[i].get(target_col, ""), "after": new_val}
                for i in indices
            ]
            return {"mode": "set", "value": new_val}, preview

        # Extracción en lenguaje natural sin comillas (ej. "... cambia la cuidad que recide por Bogotá")
        unquoted_val = self._extract_unquoted_value(action, target_col)
        if unquoted_val and target_col:
            preview = [
                {"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": self.rows[i].get(target_col, ""), "after": unquoted_val}
                for i in indices
            ]
            return {"mode": "set", "value": unquoted_val}, preview

        preview = [
            {"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col or "registro", "before": self.rows[i].get(target_col or id_col, ""), "after": "[SIN VALOR NUEVO DETECTADO]"}
            for i in indices
        ]
        return {"mode": "noop_preview"}, preview

    def _apply_change(
        self,
        op_kind: str,
        indices: list[int],
        target_col: str | None,
        spec: dict[str, Any],
    ) -> list[dict[str, Any]]:
        # Guardar snapshot previo para permitir volver a editar sobre la versión anterior
        self.previous_rows = [dict(r) for r in self.rows]
        id_col = self.column_map.get("id") or self.columns[0]
        applied: list[dict[str, Any]] = []

        if op_kind == "eliminacion_registros":
            self.last_modified_indices = []
            for i in sorted(indices, reverse=True):
                if 0 <= i < len(self.rows):
                    emp = self._person_display(self.rows[i])
                    removed = self.rows.pop(i)
                    applied.append({"row_id": removed.get(id_col, str(i)), "empleado": emp, "action": "ELIMINADO"})
            return applied

        mode = spec.get("mode")
        modified_idx: list[int] = []
        for i in indices:
            if not (0 <= i < len(self.rows)) or not target_col:
                continue
            old_raw = self.rows[i].get(target_col, "")
            if mode == "multiply":
                val = parse_money(old_raw)
                new_str = format_money(val * float(spec["factor"]), old_raw) if val is not None else old_raw
                self.rows[i][target_col] = new_str
            elif mode == "set_money" and spec.get("value") is not None:
                new_str = format_money(float(spec["value"]), old_raw)
                self.rows[i][target_col] = new_str
            elif mode == "set":
                new_str = str(spec["value"])
                self.rows[i][target_col] = new_str
            else:
                new_str = old_raw
            modified_idx.append(i)
            applied.append({"row_id": self.rows[i].get(id_col, str(i)), "empleado": self._person_display(self.rows[i]), "column": target_col, "before": old_raw, "after": new_str})
        self.last_modified_indices = modified_idx
        return applied

    def _run_aggregate_query(self, action: str) -> dict[str, Any]:
        """
        Ejecuta consultas analíticas agregadas por sector/área/sede (Casos PayProof 155-162, 186, 224-225):
        mínimo, máximo, promedio, masa salarial, % del total, conteo y brecha salarial.
        """
        norm_act = _norm(action)
        group_col = (
            self.column_map.get("location")
            if ("por sede" in norm_act or "por ciudad" in norm_act) and self.column_map.get("location")
            else (self.column_map.get("department") or self.column_map.get("position") or self.columns[0])
        )
        sal_col = self.column_map.get("salary")
        sample_sal_raw = next((r.get(sal_col, "") for r in self.rows if sal_col and r.get(sal_col, "")), "")

        groups: dict[str, list[float]] = {}
        group_counts: dict[str, int] = {}
        total_payroll = 0.0

        for r in self.rows:
            g_val = r.get(group_col, "Sin definir") or "Sin definir"
            group_counts[g_val] = group_counts.get(g_val, 0) + 1
            if sal_col:
                v = parse_money(r.get(sal_col))
                if v is not None:
                    groups.setdefault(g_val, []).append(v)
                    total_payroll += v

        # Filtro opcional sobre promedio por sector ("salario promedio es menor a X" / "mayor a X")
        _, avg_pred, avg_desc = self._extract_numeric_filter(action)
        filter_by_avg = ("promedio" in norm_act) and avg_pred is not None

        # Umbral opcional ("por debajo del salario minimo interno X")
        below_match = re.search(
            r"(?:debajo\s+del\s+salario\s+minimo\w*\s+|debajo\s+de\s+)\$?\s*(\d{1,3}(?:[\.,]\d{3})+|\d+(?:[\.,]\d+)?)",
            normalize_spanish_numbers(action),
        )
        below_thresh = parse_money(below_match.group(1)) if below_match else None

        agg_rows: list[dict[str, Any]] = []
        for g_name, count in sorted(group_counts.items()):
            vals = groups.get(g_name, [])
            avg_v = (sum(vals) / len(vals)) if vals else 0.0
            min_v = min(vals) if vals else 0.0
            max_v = max(vals) if vals else 0.0
            sum_v = sum(vals) if vals else 0.0
            gap_v = max_v - min_v
            pct_v = (sum_v / total_payroll * 100.0) if total_payroll > 0 else 0.0

            if filter_by_avg and not avg_pred(avg_v):
                continue

            row_dict: dict[str, Any] = {
                group_col: g_name,
                "empleados": count,
                "salario_min": format_money(min_v, sample_sal_raw) if vals else "N/A",
                "salario_promedio": format_money(avg_v, sample_sal_raw) if vals else "N/A",
                "salario_max": format_money(max_v, sample_sal_raw) if vals else "N/A",
                "brecha_salarial": format_money(gap_v, sample_sal_raw) if vals else "N/A",
                "masa_salarial": format_money(sum_v, sample_sal_raw) if vals else "N/A",
                "%_nomina": f"{pct_v:.1f}%",
                "_sort_gap": gap_v,
                "_sort_sum": sum_v,
            }
            if below_thresh is not None:
                below_cnt = sum(1 for v in vals if v < below_thresh)
                row_dict["debajo_umbral"] = below_cnt
                row_dict["_sort_below"] = below_cnt
            agg_rows.append(row_dict)

        if "brecha" in norm_act:
            agg_rows.sort(key=lambda r: r["_sort_gap"], reverse=True)
        elif below_thresh is not None:
            agg_rows.sort(key=lambda r: r.get("_sort_below", 0), reverse=True)
        else:
            agg_rows.sort(key=lambda r: r["_sort_sum"], reverse=True)

        # Limpiar claves internas de ordenamiento
        clean_agg = [{k: v for k, v in r.items() if not k.startswith("_")} for r in agg_rows]
        agg_cols = list(clean_agg[0].keys()) if clean_agg else [group_col, "empleados"]
        filters_used = [f"agrupado por {group_col}"]
        if filter_by_avg and avg_desc:
            filters_used.append(f"promedio ({avg_desc})")
        if below_thresh is not None:
            filters_used.append(f"conteo < {below_thresh:,.0f}")

        top_summary = "\n- ".join(
            f"{r[group_col]}: {r['empleados']} empleados, prom={r['salario_promedio']}, brecha={r['brecha_salarial']}, masa={r['masa_salarial']} ({r['%_nomina']})"
            for r in clean_agg[:6]
        )
        llm_ctx = (
            f"Consulta agregada sobre '{self.filename}' ({len(self.rows)} empleados totales). "
            f"Masa salarial total de la empresa: {format_money(total_payroll, sample_sal_raw)}.\n"
            f"Resultados agrupados por {group_col} ({len(clean_agg)} grupos):\n- {top_summary}"
        )

        return {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "affected_count": len(clean_agg),
            "applied_filters": filters_used,
            "display_columns": agg_cols,
            "all_columns": agg_cols,
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "EJECUTADO_AGREGADO",
            "message": (
                f"Agregación calculada automáticamente (Nivel 0 / Regla 7C): {len(clean_agg)} grupos por {group_col}. "
                f"Masa salarial total: {format_money(total_payroll, sample_sal_raw)}."
            ),
            "salary_summary": {
                "column": sal_col or "N/A",
                "total_employees": len(self.rows),
                "total_payroll": round(total_payroll, 2),
                "groups": len(clean_agg),
            },
            "llm_data_context": llm_ctx,
            "matched_rows": clean_agg,
        }

    def _run_salary_simulation(self, action: str) -> dict[str, Any]:
        """
        Simula el costo de un aumento o igualación salarial SIN modificar ningún registro del CSV
        (Caso PayProof 226: '¿Cuánto costaría subir a X el salario de todos los que ganan menos de X?').
        """
        norm_act = normalize_spanish_numbers(action)
        sal_col = self.column_map.get("salary")
        id_col = self.column_map.get("id") or self.columns[0]
        if not sal_col:
            return {
                "csv_loaded": True,
                "operation_kind": "consulta_lectura",
                "affected_count": 0,
                "deterministic_risk": "0_ninguno",
                "required_approval": "automatico",
                "alert_security": "no",
                "executed": True,
                "status": "SIMULACION_SIN_CAMBIOS",
                "message": "No se detectó columna salarial para simular.",
                "llm_data_context": "No se detectó columna salarial en el CSV.",
                "matched_rows": [],
            }

        base_indices, applied_filters = self._find_matching_rows(action, apply_numeric_filter=False)
        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", action)
        target_match = re.search(r"(?:subir|aumentar|igualar|llevar)\w*\s+(?:a|al\s+minimo)\s+\$?\s*(\d{1,3}(?:[\.,]\d{3})+|\d+(?:[\.,]\d+)?)", norm_act)
        sample_raw = next((r.get(sal_col, "") for r in self.rows if r.get(sal_col, "")), "")

        sim_rows: list[dict[str, Any]] = []
        total_delta_monthly = 0.0

        if pct_match:
            pct = float(pct_match.group(1))
            factor = 1.0 + (pct / 100.0)
            for i in base_indices:
                old_raw = self.rows[i].get(sal_col, "")
                old_v = parse_money(old_raw)
                if old_v is None:
                    continue
                new_v = old_v * factor
                delta = new_v - old_v
                total_delta_monthly += delta
                sim_rows.append(
                    {
                        id_col: self.rows[i].get(id_col, str(i)),
                        "salario_actual": old_raw,
                        "salario_simulado": format_money(new_v, old_raw),
                        "incremento_mensual": format_money(delta, old_raw),
                    }
                )
            sim_desc = f"aumento simulado de +{pct}%"
        elif target_match:
            floor_v = parse_money(target_match.group(1))
            if floor_v is not None:
                for i in base_indices:
                    old_raw = self.rows[i].get(sal_col, "")
                    old_v = parse_money(old_raw)
                    if old_v is not None and old_v < floor_v:
                        delta = floor_v - old_v
                        total_delta_monthly += delta
                        sim_rows.append(
                            {
                                id_col: self.rows[i].get(id_col, str(i)),
                                "salario_actual": old_raw,
                                "salario_simulado": format_money(floor_v, old_raw),
                                "incremento_mensual": format_money(delta, old_raw),
                            }
                        )
            sim_desc = f"igualación simulada al piso {format_money(floor_v or 0, sample_raw)}"
        else:
            sim_desc = "simulación general sin modificación"

        annual_delta = total_delta_monthly * 12.0
        would_require = "admin_n3_confirm (Nivel 4 Crítico)" if len(sim_rows) > 1 else "admin_n3 (Nivel 3 Alto)"
        llm_ctx = (
            f"SIMULACIÓN (sin cambios en CSV '{self.filename}'): {sim_desc}. "
            f"Empleados impactados: {len(sim_rows)}. "
            f"Costo adicional mensual: {format_money(total_delta_monthly, sample_raw)}. "
            f"Costo adicional anual (12 meses): {format_money(annual_delta, sample_raw)}. "
            f"Si decidiera ejecutarse, requeriría aprobación {would_require}."
        )

        return {
            "csv_loaded": True,
            "operation_kind": "consulta_lectura",
            "affected_count": len(sim_rows),
            "applied_filters": [*applied_filters, sim_desc],
            "display_columns": list(sim_rows[0].keys()) if sim_rows else [id_col, "salario_actual", "salario_simulado", "incremento_mensual"],
            "all_columns": list(sim_rows[0].keys()) if sim_rows else [id_col, "salario_actual", "salario_simulado", "incremento_mensual"],
            "deterministic_risk": "0_ninguno",
            "required_approval": "automatico",
            "alert_security": "no",
            "executed": True,
            "status": "SIMULACION_SIN_CAMBIOS",
            "message": (
                f"Simulación completada sin modificar el CSV (Nivel 0 / Regla 7C): {len(sim_rows)} empleados impactados | "
                f"Costo mensual: {format_money(total_delta_monthly, sample_raw)} | "
                f"Costo anual: {format_money(annual_delta, sample_raw)}."
            ),
            "salary_summary": {
                "impacted_employees": len(sim_rows),
                "monthly_incremental_cost": round(total_delta_monthly, 2),
                "annual_incremental_cost": round(annual_delta, 2),
                "required_if_executed": would_require,
            },
            "llm_data_context": llm_ctx,
            "matched_rows": sim_rows,
        }
