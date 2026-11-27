"""Tests unitarios para el Módulo 3A: Red Neuronal CreditRiskMLP (PyTorch nn.Module + BCE)."""

from pathlib import Path

import torch
import torch.nn.functional as F

from app.credit_mlp import CreditRiskMLP, INPUT_DIM, normalize_credit_features
from training.train_credit_mlp import load_credit_split, train_single_run

CREDIT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "credit"


def test_credit_mlp_forward_shape_and_sigmoid_range():
    torch.manual_seed(0)
    model = CreditRiskMLP(input_dim=INPUT_DIM, hidden_1=32, hidden_2=16)
    x = torch.rand(8, INPUT_DIM)
    y_hat = model(x)

    assert y_hat.shape == (8, 1)
    assert torch.all(y_hat > 0.0) and torch.all(y_hat < 1.0)


def test_credit_mlp_gradient_descent_reduces_bce_loss():
    x_train, y_train = load_credit_split(CREDIT_DATA_DIR / "credit_train.jsonl")
    x_val, y_val = load_credit_split(CREDIT_DATA_DIR / "credit_val.jsonl")

    model, history = train_single_run(
        x_train,
        y_train,
        x_val,
        y_val,
        learning_rate=0.05,
        epochs=25,
        optimizer_name="sgd",
        seed=42,
    )

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["val_loss"][-1] < history["val_loss"][0]
    assert history["val_acc"][-1] >= 0.85

    # Verifica que una solicitud sin KYC siempre sea rechazada por Regla 6C
    vec = normalize_credit_features(
        {
            "credit_score": 780,
            "monthly_income": 8000,
            "monthly_debt": 400,
            "dti_ratio": 0.12,
            "loan_amount": 10000,
            "loan_term_months": 24,
            "monthly_payment": 430,
            "affordability_ratio": 0.05,
            "credit_utilization": 0.15,
            "on_time_payment_ratio": 0.99,
            "history_length_months": 60,
            "kyc_verified": 0,
        }
    )
    decision = model.evaluate_application(vec, kyc_verified=0)
    assert decision.decision == "RECHAZO_KYC_PENDIENTE"
    assert decision.predicted_label == 0


def test_single_backward_step_updates_weights():
    torch.manual_seed(7)
    model = CreditRiskMLP()
    x = torch.rand(4, INPUT_DIM)
    y = torch.tensor([[1.0], [0.0], [1.0], [0.0]])

    w_before = model.fc1.weight.detach().clone()
    loss = F.binary_cross_entropy(model(x), y)
    loss.backward()

    with torch.no_grad():
        for p in model.parameters():
            assert p.grad is not None
            p -= 0.05 * p.grad

    assert not torch.allclose(w_before, model.fc1.weight)


def test_credit_mlp_checkpoint_roundtrip(tmp_path):
    from app.credit_mlp import load_checkpoint, save_checkpoint

    torch.manual_seed(11)
    model = CreditRiskMLP()
    ckpt = tmp_path / "credit_test_ckpt.pt"
    save_checkpoint(model, ckpt)
    reloaded = load_checkpoint(ckpt)

    x = torch.rand(5, INPUT_DIM)
    reloaded_device = next(reloaded.parameters()).device
    with torch.no_grad():
        y_orig = model(x).cpu()
        y_reloaded = reloaded(x.to(reloaded_device)).cpu()
        assert torch.allclose(y_orig, y_reloaded, atol=1e-6)
