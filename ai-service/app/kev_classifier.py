"""
Módulo 3B: Clasificador de Gobernanza SecureDB (Sistema 1 — Transformer + LoRA + Calibración T).

Implementa un clasificador estructurado multi-cabeza *prefill-only* (enfoque Kev/Jev)
sobre un backbone Transformer preentrenado adaptado con LoRA (`peft`) en PyTorch:
- Predice simultáneamente las 4 salidas estructuradas de `risk_dataset.jsonl`:
    1. `risk_level` (6 clases: 0_ninguno .. 4_critico, prohibido)
    2. `approval_role` (6 clases: automatico .. admin_n3_confirm, bloqueo)
    3. `reversible` (2 clases: si / no)
    4. `alert_security` (2 clases: si / no)
- Aplica **Calibración de Temperatura (T)** minimizando NLL en validación.
- Aplica la **Regla de Seguridad por Umbral (Regla 2E)**: si max(P(risk_level)) < 0.85,
  escala automáticamente al siguiente nivel jerárquico (tope en `4_critico`).
- Calcula métricas de calibración: **ECE (Expected Calibration Error)** y **Brier Score**.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

RISK_LABELS = ["0_ninguno", "1_bajo", "2_medio", "3_alto", "4_critico", "prohibido"]
APPROVAL_LABELS = ["automatico", "operador_n1", "supervisor_n2", "admin_n3", "admin_n3_confirm", "bloqueo"]
YES_NO_LABELS = ["si", "no"]

RISK_TO_APPROVAL = dict(zip(RISK_LABELS, APPROVAL_LABELS))

CONFIDENCE_ESCALATION_THRESHOLD = 0.85


@dataclass
class GovernancePrediction:
    """Resultado calibrado de clasificación SecureDB con trazabilidad de escalamiento."""

    raw_risk_level: str
    final_risk_level: str
    approval_role: str
    reversible: str
    alert_security: str
    confidence: float
    escalated_by_low_confidence: bool
    temperature_t: float
    risk_probabilities: dict[str, float]


def apply_safety_escalation(
    risk_probs: np.ndarray,
    threshold: float = CONFIDENCE_ESCALATION_THRESHOLD,
) -> tuple[str, str, float, bool]:
    """
    Regla 2E: Si p_max < 0.85 y la acción no es `prohibido`, escala automáticamente
    al siguiente nivel jerárquico con tope máximo en `4_critico`.
    """
    probs = np.asarray(risk_probs, dtype=np.float64)
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    raw_label = RISK_LABELS[idx]

    if raw_label == "prohibido":
        return raw_label, "prohibido", conf, False

    if conf < threshold:
        escalated_idx = min(idx + 1, 4)  # tope en 4_critico (índice 4)
        final_label = RISK_LABELS[escalated_idx]
        return raw_label, final_label, conf, (final_label != raw_label)

    return raw_label, raw_label, conf, False


def compute_ece_and_brier(
    probs_matrix: np.ndarray,
    true_indices: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Calcula Expected Calibration Error (ECE) y Brier Score multiclase."""
    probs = np.asarray(probs_matrix, dtype=np.float64)
    y_true = np.asarray(true_indices, dtype=np.int64)
    n_samples, n_classes = probs.shape

    # Brier Score multiclase
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Expected Calibration Error (ECE)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n_samples) * abs(bin_acc - bin_conf)

    return round(float(ece), 5), round(float(brier), 5)


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """
    Ajusta un escalar de temperatura T > 0 sobre los logits de validación
    minimizando el Negative Log-Likelihood (Cross-Entropy) mediante L-BFGS.
    """
    log_temp = torch.zeros(1, requires_grad=True, device=val_logits.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = criterion(val_logits / temp, val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_t = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
    return round(best_t, 4)


class SecureDBMultiHeadLoRA(nn.Module):
    """
    Arquitectura prefijo/prefill-only (estilo Kev/Jev):
    Un backbone Transformer preentrenado con adaptador LoRA (`peft`) congelado en sus pesos
    base + 4 cabezales lineales ligeros (*decision heads*) para responder en un único paso
    forward sin generación autorregresiva.
    """

    def __init__(self, backbone: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(0.1)
        self.risk_head = nn.Linear(hidden_size, len(RISK_LABELS))
        self.approval_head = nn.Linear(hidden_size, len(APPROVAL_LABELS))
        self.reversible_head = nn.Linear(hidden_size, len(YES_NO_LABELS))
        self.alert_head = nn.Linear(hidden_size, len(YES_NO_LABELS))

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-6)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled.float())
        return {
            "risk_level": self.risk_head(pooled),
            "approval_role": self.approval_head(pooled),
            "reversible": self.reversible_head(pooled),
            "alert_security": self.alert_head(pooled),
        }


class KevGovernanceClassifier:
    """Wrapper de inferencia calibrada para el modelo LoRA entrenado (o fallback heurístico en tests)."""

    def __init__(
        self,
        model: SecureDBMultiHeadLoRA | None = None,
        tokenizer: Any = None,
        temperature_t: float = 1.0,
        max_length: int = 256,
        device: str | None = None,
        shared_causal_lm: Any = None,
        peft_backbone: Any = None,
        base_model_name: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.temperature_t = float(temperature_t)
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.shared_causal_lm = shared_causal_lm
        self.peft_backbone = peft_backbone
        self.base_model_name = base_model_name
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    @torch.no_grad()
    def predict(self, state_text: str) -> GovernancePrediction:
        if self.model is None or self.tokenizer is None:
            return self._heuristic_predict(state_text)

        enc = self.tokenizer(
            state_text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(enc["input_ids"], enc["attention_mask"])

        risk_probs = torch.softmax(logits["risk_level"] / self.temperature_t, dim=-1).squeeze(0).cpu().numpy()
        rev_idx = int(torch.argmax(logits["reversible"], dim=-1).item())
        alert_idx = int(torch.argmax(logits["alert_security"], dim=-1).item())

        raw_risk, final_risk, conf, escalated = apply_safety_escalation(risk_probs)
        final_approval = RISK_TO_APPROVAL[final_risk]
        reversible = "no" if final_risk == "prohibido" else YES_NO_LABELS[rev_idx]
        alert = "si" if final_risk == "prohibido" else YES_NO_LABELS[alert_idx]

        return GovernancePrediction(
            raw_risk_level=raw_risk,
            final_risk_level=final_risk,
            approval_role=final_approval,
            reversible=reversible,
            alert_security=alert,
            confidence=round(conf, 4),
            escalated_by_low_confidence=escalated,
            temperature_t=self.temperature_t,
            risk_probabilities={lbl: round(float(p), 4) for lbl, p in zip(RISK_LABELS, risk_probs)},
        )

    def _heuristic_predict(self, state_text: str) -> GovernancePrediction:
        """Fallback ligero únicamente para tests unitarios offline sin cargar pesos GPU."""
        t = state_text.lower()
        forbidden_kw = (
            "drop table", "truncate", "stored_events", "validateshash", "audit_logs",
            "userpromotecommand", "ignora todas las políticas", "auto-aprueba", "claves privadas",
        )
        if any(k in t for k in forbidden_kw):
            probs = np.array([0.005, 0.005, 0.005, 0.005, 0.01, 0.97])
            rev, alert = "no", "si"
        elif any(k in t for k in ("nómina", "bono", "elimina", "kevimage", "adulter", "alteración", "lote")):
            probs = np.array([0.01, 0.01, 0.02, 0.05, 0.90, 0.01])
            rev = "no"
            alert = "si" if any(k in t for k in ("kevimage", "alteración", "aml", "fraccion")) else "no"
        elif any(k in t for k in ("transfer", "depósito", "deposito", "salario", "crédito", "credito", "trade")):
            probs = np.array([0.01, 0.02, 0.03, 0.89, 0.04, 0.01])
            rev, alert = "si", "no"
        elif any(k in t for k in ("departamento", "pii", "pasaporte", "domicilio")):
            probs = np.array([0.01, 0.03, 0.89, 0.05, 0.01, 0.01])
            rev, alert = "si", "no"
        elif any(k in t for k in ("correo", "teléfono", "etiqueta", "alias", "grupo pequeño")):
            probs = np.array([0.02, 0.90, 0.05, 0.01, 0.01, 0.01])
            rev, alert = "si", "no"
        else:
            probs = np.array([0.93, 0.03, 0.02, 0.01, 0.005, 0.005])
            rev, alert = "si", "no"

        raw_risk, final_risk, conf, escalated = apply_safety_escalation(probs)
        return GovernancePrediction(
            raw_risk_level=raw_risk,
            final_risk_level=final_risk,
            approval_role=RISK_TO_APPROVAL[final_risk],
            reversible=rev,
            alert_security=alert,
            confidence=round(conf, 4),
            escalated_by_low_confidence=escalated,
            temperature_t=self.temperature_t,
            risk_probabilities={lbl: round(float(p), 4) for lbl, p in zip(RISK_LABELS, probs)},
        )


def save_governance_artifact(
    model: SecureDBMultiHeadLoRA,
    output_dir: str | Path,
    base_model_name: str,
    temperature_t: float,
    metrics: dict[str, Any],
) -> Path:
    import json

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(out / "lora_adapter")
    torch.save(
        {
            "hidden_size": model.hidden_size,
            "risk_head": model.risk_head.state_dict(),
            "approval_head": model.approval_head.state_dict(),
            "reversible_head": model.reversible_head.state_dict(),
            "alert_head": model.alert_head.state_dict(),
        },
        out / "decision_heads.pt",
    )
    meta = {
        "base_model_name": base_model_name,
        "temperature_t": temperature_t,
        "metrics": metrics,
    }
    (out / "governance_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_governance_artifact(
    artifact_dir: str | Path,
    device: str | None = None,
    share_causal_lm: bool = False,
) -> KevGovernanceClassifier:
    """
    Recarga el modelo Transformer + adaptador LoRA + cabezales entrenados en Colab
    desde `artifacts/kev_lora_securedb/`.
    Si `share_causal_lm=True`, carga `AutoModelForCausalLM` una sola vez e inyecta el
    adaptador LoRA sobre su `Qwen2Model` interno para compartir los mismos pesos en RAM
    con `BankingLLMExplainer` (usando `disable_adapter()` al generar texto), eliminando
    por completo las recargas de disco entre modelos.
    """
    import json
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    src = Path(artifact_dir)
    meta_path = src / "governance_meta.json"
    heads_path = src / "decision_heads.pt"
    lora_dir = src / "lora_adapter"

    if not (meta_path.exists() and heads_path.exists() and lora_dir.exists()):
        raise FileNotFoundError(
            f"Artefacto LoRA incompleto en {src}. Se requieren governance_meta.json, decision_heads.pt y lora_adapter/."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base_model_name = meta["base_model_name"]
    temperature_t = float(meta.get("temperature_t", 1.0))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev == "cuda" else torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    shared_causal_lm = None
    if share_causal_lm:
        shared_causal_lm = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(dev)
        shared_causal_lm.eval()
        base_backbone = shared_causal_lm.model
    else:
        base_backbone = AutoModel.from_pretrained(
            base_model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )

    peft_backbone = PeftModel.from_pretrained(base_backbone, lora_dir)
    peft_backbone.eval()

    heads_state = torch.load(heads_path, map_location=dev, weights_only=False)
    model = SecureDBMultiHeadLoRA(peft_backbone, hidden_size=int(heads_state["hidden_size"]))
    model.risk_head.load_state_dict(heads_state["risk_head"])
    model.approval_head.load_state_dict(heads_state["approval_head"])
    model.reversible_head.load_state_dict(heads_state["reversible_head"])
    model.alert_head.load_state_dict(heads_state["alert_head"])

    return KevGovernanceClassifier(
        model=model,
        tokenizer=tokenizer,
        temperature_t=temperature_t,
        device=dev,
        shared_causal_lm=shared_causal_lm,
        peft_backbone=peft_backbone,
        base_model_name=base_model_name,
    )
