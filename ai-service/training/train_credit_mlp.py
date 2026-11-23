#!/usr/bin/env python3
"""
Script de entrenamiento desde cero de la Red Neuronal CreditRiskMLP en PyTorch (Evidencia 2).

Demuestra explícitamente los fundamentos del curso:
- Arquitectura `nn.Module` con capas `nn.Linear` y salida Sigmoidal.
- Función de pérdida Entropía Cruzada Binaria (`F.binary_cross_entropy`).
- Diferenciación automática (`loss.backward()`) y actualización de pesos por descenso de gradiente.
- Experimento de sensibilidad variando la tasa de aprendizaje alpha in {0.001, 0.01, 0.1}.
- Generación de gráfica de curvas de aprendizaje + reporte de métricas sobre `credit_test.jsonl`.

Uso:
    python training/train_credit_mlp.py --data-dir data/credit --artifacts-dir artifacts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

# Permite ejecutar el script tanto desde la raíz de ai-service/ como desde training/
SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.credit_mlp import CreditRiskMLP, save_checkpoint


def load_credit_split(jsonl_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    features: list[list[float]] = []
    labels: list[float] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            features.append(row["normalized_vector"])
            labels.append(float(row["approved"]))
    x_tensor = torch.tensor(features, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
    return x_tensor, y_tensor


def train_single_run(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    learning_rate: float = 0.01,
    epochs: int = 80,
    batch_size: int = 32,
    hidden_1: int = 32,
    hidden_2: int = 16,
    optimizer_name: str = "sgd",
    seed: int = 42,
) -> tuple[CreditRiskMLP, dict[str, list[float]]]:
    """Entrena CreditRiskMLP registrando pérdida BCE en entrenamiento y validación por época."""
    torch.manual_seed(seed)
    model = CreditRiskMLP(input_dim=x_train.shape[1], hidden_1=hidden_1, hidden_2=hidden_2)

    if optimizer_name.lower() == "adam":
        optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    for _epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            y_pred = model(x_batch)
            loss = F.binary_cross_entropy(y_pred, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * x_batch.size(0)
            total_samples += x_batch.size(0)

        train_loss = running_loss / max(1, total_samples)

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_loss = float(F.binary_cross_entropy(val_pred, y_val).item())
            val_acc = float(((val_pred >= 0.5).float() == y_val).float().mean().item())

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 4))

    return model, history


@torch.no_grad()
def evaluate_model(model: CreditRiskMLP, x_test: torch.Tensor, y_test: torch.Tensor) -> dict[str, Any]:
    model.eval()
    probs = model(x_test).squeeze(1).cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    y_true = y_test.squeeze(1).cpu().numpy().astype(int)
    test_bce = float(F.binary_cross_entropy(model(x_test), y_test).item())

    return {
        "test_bce_loss": round(test_bce, 5),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def plot_learning_rate_sensitivity(
    histories: dict[float, dict[str, list[float]]],
    output_path: Path,
) -> Path:
    """Genera la gráfica comparativa de Evidencia 2 (BCE loss vs. épocas para distintos alpha)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for lr, hist in histories.items():
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        axes[0].plot(epochs, hist["train_loss"], linewidth=2, label=f"α = {lr} (train)")
        axes[0].plot(epochs, hist["val_loss"], linestyle="--", alpha=0.8, label=f"α = {lr} (val)")
        axes[1].plot(epochs, hist["val_acc"], linewidth=2, label=f"α = {lr}")

    axes[0].set_title("Evidencia 2: Convergencia BCE Loss según Tasa de Aprendizaje (α)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Exactitud en Validación según Tasa de Aprendizaje (α)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy (Validación)")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_experiment(
    data_dir: Path,
    artifacts_dir: Path,
    learning_rates: list[float] | None = None,
    epochs: int = 80,
    hidden_1: int = 32,
    hidden_2: int = 16,
    optimizer_name: str = "sgd",
    seed: int = 42,
) -> dict[str, Any]:
    lrs = learning_rates or [0.001, 0.01, 0.1]
    x_train, y_train = load_credit_split(data_dir / "credit_train.jsonl")
    x_val, y_val = load_credit_split(data_dir / "credit_val.jsonl")
    x_test, y_test = load_credit_split(data_dir / "credit_test.jsonl")

    histories: dict[float, dict[str, list[float]]] = {}
    best_model: CreditRiskMLP | None = None
    best_lr: float = lrs[0]
    best_val_loss = float("inf")
    lr_summary: dict[str, Any] = {}

    for lr in lrs:
        model, hist = train_single_run(
            x_train,
            y_train,
            x_val,
            y_val,
            learning_rate=lr,
            epochs=epochs,
            hidden_1=hidden_1,
            hidden_2=hidden_2,
            optimizer_name=optimizer_name,
            seed=seed,
        )
        histories[lr] = hist
        final_val_loss = hist["val_loss"][-1]
        lr_summary[str(lr)] = {
            "initial_train_loss": hist["train_loss"][0],
            "final_train_loss": hist["train_loss"][-1],
            "final_val_loss": final_val_loss,
            "final_val_acc": hist["val_acc"][-1],
        }
        if final_val_loss < best_val_loss:
            best_val_loss = final_val_loss
            best_lr = lr
            best_model = model

    assert best_model is not None
    test_metrics = evaluate_model(best_model, x_test, y_test)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_checkpoint(
        best_model,
        artifacts_dir / "credit_mlp.pt",
        metadata={"best_learning_rate": best_lr, "epochs": epochs, "test_metrics": test_metrics},
    )
    plot_path = plot_learning_rate_sensitivity(histories, artifacts_dir / "evidencia2_curva_aprendizaje_bce.png")

    report = {
        "best_learning_rate": best_lr,
        "epochs": epochs,
        "architecture": f"{x_train.shape[1]}->{hidden_1}->{hidden_2}->1 (ReLU + Sigmoid)",
        "optimizer": optimizer_name,
        "loss_function": "F.binary_cross_entropy",
        "lr_sensitivity": lr_summary,
        "test_metrics": test_metrics,
        "checkpoint_path": str(ckpt_path),
        "plot_path": str(plot_path),
    }

    report_path = artifacts_dir / "credit_mlp_metrics.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena CreditRiskMLP en PyTorch con experimento de alpha.")
    parser.add_argument("--data-dir", type=Path, default=SERVICE_ROOT / "data" / "credit")
    parser.add_argument("--artifacts-dir", type=Path, default=SERVICE_ROOT / "artifacts")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_experiment(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        optimizer_name=args.optimizer,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
