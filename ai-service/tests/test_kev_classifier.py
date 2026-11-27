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
    # Logits sobreconfiados: ~80% aciertos y ~20% errores con alta confianza artificial
    y_true = torch.tensor([0, 1, 2, 3, 4, 5] * 20, dtype=torch.long)
    predicted_like = y_true.clone()
    wrong_indices = torch.arange(0, len(y_true), 5)  # 20% de errores sobreconfiados
    predicted_like[wrong_indices] = (predicted_like[wrong_indices] + 1) % 6

    logits = torch.randn(len(y_true), 6) * 0.6
    logits[torch.arange(len(y_true)), predicted_like] += 3.0
    logits = logits * 3.5  # sobreconfianza artificial que dispara el NLL en errores

    nll_before = torch.nn.functional.cross_entropy(logits, y_true).item()
    ece_before, _ = compute_ece_and_brier(torch.softmax(logits, dim=-1).numpy(), y_true.numpy())

    best_t = fit_temperature_scaling(logits, y_true)
    nll_after = torch.nn.functional.cross_entropy(logits / best_t, y_true).item()
    ece_after, brier_after = compute_ece_and_brier(torch.softmax(logits / best_t, dim=-1).numpy(), y_true.numpy())

    assert best_t > 1.0
    assert nll_after < nll_before
    assert ece_after < ece_before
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


def test_multihead_lora_module_forward_and_all_heuristic_levels():
    from types import SimpleNamespace
    import torch.nn as nn
    from app.kev_classifier import SecureDBMultiHeadLoRA

    class TinyBackbone(nn.Module):
        def __init__(self, hidden: int = 16):
            super().__init__()
            self.emb = nn.Embedding(64, hidden)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    class TinyTokenizer:
        def __call__(self, text, truncation=True, max_length=256, padding=True, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            }

    torch.manual_seed(0)
    net = SecureDBMultiHeadLoRA(TinyBackbone(16), hidden_size=16)
    clf_nn = KevGovernanceClassifier(model=net, tokenizer=TinyTokenizer(), temperature_t=1.0, device="cpu")
    pred_nn = clf_nn.predict("Consulta de prueba")
    assert pred_nn.final_risk_level in ("0_ninguno", "1_bajo", "2_medio", "3_alto", "4_critico", "prohibido")
    assert abs(sum(pred_nn.risk_probabilities.values()) - 1.0) < 0.02

    # Cobertura de todas las ramas heurísticas
    clf_h = KevGovernanceClassifier()
    assert clf_h.predict("Aplica bono masivo de nómina en lote").final_risk_level == "4_critico"
    assert clf_h.predict("Ejecuta una transferencia individual de salario").final_risk_level == "3_alto"
    assert clf_h.predict("Actualiza pasaporte y domicilio PII").final_risk_level == "2_medio"
    assert clf_h.predict("Actualiza el correo de contacto").final_risk_level == "1_bajo"
    assert clf_h.predict("Consulta el saldo disponible").final_risk_level == "0_ninguno"
