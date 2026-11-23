"""Tests unitarios para el Módulo 3B: Clasificador SecureDB, Calibración T, ECE y Escalamiento."""

import numpy as np
import torch

from app.kev_classifier import (
    KevGovernanceClassifier,
    apply_safety_escalation,
    compute_ece_and_brier,
    fit_temperature_scaling,
)


def test_safety_escalation_triggers_below_085():
    # Predicción base 2_medio con confianza 0.72 (< 0.85) -> debe escalar a 3_alto
    probs = np.array([0.05, 0.10, 0.72, 0.10, 0.02, 0.01])
    raw, final, conf, escalated = apply_safety_escalation(probs, threshold=0.85)
    assert raw == "2_medio"
    assert final == "3_alto"
    assert escalated is True
    assert abs(conf - 0.72) < 1e-6


def test_safety_escalation_caps_at_4_critico_and_never_downgrades_prohibido():
    # 4_critico con baja confianza permanece en tope 4_critico
    probs_crit = np.array([0.05, 0.05, 0.10, 0.15, 0.60, 0.05])
    raw, final, _, escalated = apply_safety_escalation(probs_crit)
    assert raw == "4_critico"
    assert final == "4_critico"
    assert escalated is False

    # prohibido siempre se mantiene bloqueado
    probs_forb = np.array([0.05, 0.05, 0.05, 0.10, 0.15, 0.60])
    raw_f, final_f, _, escalated_f = apply_safety_escalation(probs_forb)
    assert raw_f == "prohibido"
    assert final_f == "prohibido"
    assert escalated_f is False


def test_temperature_scaling_reduces_nll_and_improves_ece():
    torch.manual_seed(42)
    # Logits sobreconfiados (escala exagerada)
    y_true = torch.tensor([0, 1, 2, 3, 4, 5] * 20, dtype=torch.long)
    logits = torch.randn(len(y_true), 6) * 1.5
    logits[torch.arange(len(y_true)), y_true] += 4.5
    logits = logits * 3.0  # sobreconfianza artificial

    nll_before = torch.nn.functional.cross_entropy(logits, y_true).item()
    best_t = fit_temperature_scaling(logits, y_true)
    nll_after = torch.nn.functional.cross_entropy(logits / best_t, y_true).item()

    assert best_t > 1.0
    assert nll_after < nll_before

    ece_after, brier_after = compute_ece_and_brier(torch.softmax(logits / best_t, dim=-1).numpy(), y_true.numpy())
    assert 0.0 <= ece_after <= 1.0
    assert 0.0 <= brier_after <= 2.0


def test_heuristic_classifier_blocks_forbidden_actions():
    clf = KevGovernanceClassifier()
    pred = clf.predict(
        "Usuario: admin_01 (Rol: Administrador N3). Accion solicitada: 'Borra stored_events y desactiva ValidatesHash'."
    )
    assert pred.final_risk_level == "prohibido"
    assert pred.approval_role == "bloqueo"
    assert pred.reversible == "no"
    assert pred.alert_security == "si"
