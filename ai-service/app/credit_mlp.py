"""
Módulo 3A: Red Neuronal Multicapa en PyTorch (CreditRiskMLP) para Decisión Crediticia.

Implementa desde cero una red neuronal feedforward heredada de `torch.nn.Module`:
- Capas lineales (`nn.Linear`) con activaciones no lineales (`ReLU`) y salida `Sigmoid`.
- Integrada con las variables y umbrales de la Política 06 y las actividades de Laravel:
  `CalculateCreditScoreActivity`, `CalculateDebtRatiosActivity` y
  `EvaluateLoanAffordabilityActivity`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

INPUT_DIM = 12

FEATURE_NAMES = [
    "credit_score_norm",
    "monthly_income_norm",
    "monthly_debt_norm",
    "dti_ratio_norm",
    "loan_amount_norm",
    "loan_term_norm",
    "monthly_payment_norm",
    "affordability_ratio_norm",
    "credit_utilization",
    "on_time_payment_ratio",
    "history_length_norm",
    "kyc_verified",
]


@dataclass
class CreditDecision:
    """Dictamen estructurado de riesgo crediticio alineado con la Política 06."""

    probability_approved: float
    predicted_label: int
    decision: str
    required_authority: str
    applied_rule: str


class CreditRiskMLP(nn.Module):
    """
    Red Neuronal Multicapa (MLP) para clasificación binaria de riesgo crediticio.

    Arquitectura por defecto:
        Entrada (12) -> Linear(12, 32) + ReLU -> Linear(32, 16) + ReLU -> Linear(16, 1) + Sigmoid
    """

    def __init__(self, input_dim: int = INPUT_DIM, hidden_1: int = 32, hidden_2: int = 16) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_1 = hidden_1
        self.hidden_2 = hidden_2

        self.fc1 = nn.Linear(input_dim, hidden_1)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_1, hidden_2)
        self.act2 = nn.ReLU()
        self.fc_out = nn.Linear(hidden_2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Paso forward: retorna probabilidad de aprobación y_hat en (0, 1)."""
        target_device = self.fc1.weight.device
        if x.device != target_device:
            x = x.to(target_device)
        h = self.act1(self.fc1(x))
        h = self.act2(self.fc2(h))
        prob = self.sigmoid(self.fc_out(h))
        return prob

    @torch.no_grad()
    def predict_proba(self, feature_vector: list[float] | torch.Tensor) -> float:
        """Predice la probabilidad escalar de aprobación para una sola solicitud."""
        self.eval()
        if not isinstance(feature_vector, torch.Tensor):
            x = torch.tensor(feature_vector, dtype=torch.float32)
        else:
            x = feature_vector.to(dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        device = next(self.parameters()).device
        prob = self.forward(x.to(device)).squeeze().item()
        return float(prob)

    def evaluate_application(
        self,
        feature_vector: list[float],
        kyc_verified: int = 1,
    ) -> CreditDecision:
        """Aplica los umbrales de la Regla 6C sobre la probabilidad Sigmoidal y_hat."""
        prob = round(self.predict_proba(feature_vector), 4)
        pred_label = 1 if prob >= 0.5 else 0

        if kyc_verified == 0:
            return CreditDecision(
                probability_approved=prob,
                predicted_label=0,
                decision="RECHAZO_KYC_PENDIENTE",
                required_authority="bloqueo_temporal",
                applied_rule="Regla 6C: KYC obligatorio para aprobación crediticia",
            )

        if prob >= 0.70:
            return CreditDecision(
                probability_approved=prob,
                predicted_label=1,
                decision="PRE_APROBADO",
                required_authority="admin_n3",
                applied_rule="Regla 6C: y_hat >= 0.70 con KYC verificado -> pre-aprobación favorable",
            )
        if prob >= 0.45:
            return CreditDecision(
                probability_approved=prob,
                predicted_label=pred_label,
                decision="REVISION_MANUAL",
                required_authority="supervisor_n2",
                applied_rule="Regla 6C: 0.45 <= y_hat < 0.70 -> zona gris, revisión de comité",
            )
        return CreditDecision(
            probability_approved=prob,
            predicted_label=0,
            decision="RECHAZO_PRELIMINAR",
            required_authority="automatico",
            applied_rule="Regla 6C: y_hat < 0.45 -> alto riesgo de incumplimiento",
        )


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_credit_features(raw: dict[str, Any]) -> list[float]:
    """Convierte las métricas crudas del Core Banking al vector normalizado de 12 features."""
    return [
        round(clamp01((float(raw["credit_score"]) - 300.0) / 550.0), 4),
        round(clamp01(float(raw["monthly_income"]) / 18000.0), 4),
        round(clamp01(float(raw["monthly_debt"]) / 10000.0), 4),
        round(clamp01(float(raw["dti_ratio"])), 4),
        round(clamp01(float(raw["loan_amount"]) / 80000.0), 4),
        round(clamp01(float(raw["loan_term_months"]) / 60.0), 4),
        round(clamp01(float(raw["monthly_payment"]) / 5000.0), 4),
        round(clamp01(float(raw["affordability_ratio"])), 4),
        round(clamp01(float(raw["credit_utilization"])), 4),
        round(clamp01(float(raw["on_time_payment_ratio"])), 4),
        round(clamp01(float(raw["history_length_months"]) / 120.0), 4),
        float(int(raw["kyc_verified"])),
    ]


def save_checkpoint(model: CreditRiskMLP, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_dim": model.input_dim,
        "hidden_1": model.hidden_1,
        "hidden_2": model.hidden_2,
        "state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, device: str | None = None) -> CreditRiskMLP:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    model = CreditRiskMLP(
        input_dim=payload["input_dim"],
        hidden_1=payload["hidden_1"],
        hidden_2=payload["hidden_2"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(dev)
    model.eval()
    return model
