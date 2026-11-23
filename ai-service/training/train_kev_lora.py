#!/usr/bin/env python3
"""
Fine-Tuning LoRA del Clasificador de Gobernanza SecureDB (Sistema 1 — Colab T4).

Entrena un adaptador LoRA (`peft`, r=16, alpha=32) sobre un Transformer preentrenado
de Hugging Face (`Qwen/Qwen2.5-0.5B-Instruct` por defecto, o `intfloat/multilingual-e5-small`)
con 4 cabezales de decisión estructurados (*prefill-only*), calibra la temperatura T
sobre `val.jsonl` y evalúa Accuracy, Recall en `prohibido`, ECE y Brier Score sobre `test.jsonl`.

Uso en Google Colab:
    python training/train_kev_lora.py --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from app.kev_classifier import (
    APPROVAL_LABELS,
    RISK_LABELS,
    YES_NO_LABELS,
    SecureDBMultiHeadLoRA,
    compute_ece_and_brier,
    fit_temperature_scaling,
    save_governance_artifact,
)


class SecureDBDataset(Dataset):
    """Dataset PyTorch que carga los archivos JSONL de gobernanza SecureDB."""

    def __init__(self, jsonl_path: Path) -> None:
        self.records: list[dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                qmap = {q["id"]: q["label"] for q in row["questions"]}
                self.records.append(
                    {
                        "state": row["state"],
                        "risk_level": RISK_LABELS.index(qmap["risk_level"]),
                        "approval_role": APPROVAL_LABELS.index(qmap["approval_role"]),
                        "reversible": YES_NO_LABELS.index(qmap["reversible"]),
                        "alert_security": YES_NO_LABELS.index(qmap["alert_security"]),
                    }
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


def make_collate_fn(tokenizer: Any, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["state"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["risk_level"] = torch.tensor([b["risk_level"] for b in batch], dtype=torch.long)
        enc["approval_role"] = torch.tensor([b["approval_role"] for b in batch], dtype=torch.long)
        enc["reversible"] = torch.tensor([b["reversible"] for b in batch], dtype=torch.long)
        enc["alert_security"] = torch.tensor([b["alert_security"] for b in batch], dtype=torch.long)
        return enc

    return collate


def detect_lora_target_modules(backbone: nn.Module) -> list[str]:
    """Detecta automáticamente las capas de proyección de atención (Qwen/Llama vs BERT/E5)."""
    names = [n for n, _ in backbone.named_modules()]
    if any(n.endswith("q_proj") for n in names):
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    if any(n.endswith("query") for n in names):
        return ["query", "key", "value"]
    return ["q_proj", "v_proj"]


@torch.no_grad()
def collect_logits(model: SecureDBMultiHeadLoRA, loader: DataLoader, device: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.eval()
    risk_logits_all, rev_preds_all, alert_preds_all = [], [], []
    y_risk, y_rev, y_alert = [], [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        out = model(input_ids, attention_mask)
        risk_logits_all.append(out["risk_level"].cpu())
        rev_preds_all.append(torch.argmax(out["reversible"], dim=-1).cpu())
        alert_preds_all.append(torch.argmax(out["alert_security"], dim=-1).cpu())
        y_risk.append(batch["risk_level"])
        y_rev.append(batch["reversible"])
        y_alert.append(batch["alert_security"])

    return (
        torch.cat(risk_logits_all, dim=0),
        {
            "y_risk": torch.cat(y_risk, dim=0),
            "y_rev": torch.cat(y_rev, dim=0),
            "y_alert": torch.cat(y_alert, dim=0),
            "pred_rev": torch.cat(rev_preds_all, dim=0),
            "pred_alert": torch.cat(alert_preds_all, dim=0),
        },
    )


def train_and_calibrate(
    data_dir: Path,
    artifacts_dir: Path,
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_backbone = AutoModel.from_pretrained(base_model_name, dtype=dtype)
    target_modules = detect_lora_target_modules(base_backbone)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    peft_backbone = get_peft_model(base_backbone, lora_cfg)
    hidden_size = int(base_backbone.config.hidden_size)
    model = SecureDBMultiHeadLoRA(peft_backbone, hidden_size=hidden_size).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    collate = make_collate_fn(tokenizer, max_length=max_length)
    train_loader = DataLoader(SecureDBDataset(data_dir / "train.jsonl"), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(SecureDBDataset(data_dir / "val.jsonl"), batch_size=batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(SecureDBDataset(data_dir / "test.jsonl"), batch_size=batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, len(train_loader))
    )
    criterion = nn.CrossEntropyLoss()

    train_history: list[float] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = (
                criterion(out["risk_level"], batch["risk_level"].to(device))
                + 0.5 * criterion(out["approval_role"], batch["approval_role"].to(device))
                + 0.4 * criterion(out["reversible"], batch["reversible"].to(device))
                + 0.6 * criterion(out["alert_security"], batch["alert_security"].to(device))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        avg_loss = round(total_loss / max(1, len(train_loader)), 5)
        train_history.append(avg_loss)
        print(f"[Época {epoch}/{epochs}] Multi-head Cross-Entropy Loss: {avg_loss:.5f}")

    # Calibración de Temperatura T sobre validación
    val_logits, val_targets = collect_logits(model, val_loader, device)
    best_t = fit_temperature_scaling(val_logits, val_targets["y_risk"])

    # Evaluación final sobre test.jsonl
    t_inf0 = time.perf_counter()
    test_logits, test_targets = collect_logits(model, test_loader, device)
    inf_ms_per_sample = ((time.perf_counter() - t_inf0) / max(1, len(test_targets["y_risk"]))) * 1000.0

    probs_uncal = torch.softmax(test_logits, dim=-1).numpy()
    probs_cal = torch.softmax(test_logits / best_t, dim=-1).numpy()
    y_true = test_targets["y_risk"].numpy()
    y_pred = np.argmax(probs_cal, axis=1)

    ece_before, brier_before = compute_ece_and_brier(probs_uncal, y_true)
    ece_after, brier_after = compute_ece_and_brier(probs_cal, y_true)
    acc = round(float(accuracy_score(y_true, y_pred)), 4)

    forbidden_idx = RISK_LABELS.index("prohibido")
    forb_mask = y_true == forbidden_idx
    forbidden_recall = round(float(np.mean(y_pred[forb_mask] == forbidden_idx)), 4) if np.any(forb_mask) else 1.0

    metrics = {
        "base_model": base_model_name,
        "device": device,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": target_modules,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round((trainable_params / max(1, total_params)) * 100.0, 3),
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "train_loss_history": train_history,
        "calibrated_temperature_t": best_t,
        "test_risk_accuracy": acc,
        "test_forbidden_recall": forbidden_recall,
        "test_reversible_accuracy": round(float(accuracy_score(test_targets["y_rev"].numpy(), test_targets["pred_rev"].numpy())), 4),
        "test_alert_accuracy": round(float(accuracy_score(test_targets["y_alert"].numpy(), test_targets["pred_alert"].numpy())), 4),
        "ece_before_calibration": ece_before,
        "ece_after_calibration": ece_after,
        "brier_before_calibration": brier_before,
        "brier_after_calibration": brier_after,
        "avg_inference_ms_per_sample": round(inf_ms_per_sample, 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=RISK_LABELS, output_dict=True, zero_division=0),
    }

    save_governance_artifact(
        model=model,
        output_dir=artifacts_dir / "kev_lora_securedb",
        base_model_name=base_model_name,
        temperature_t=best_t,
        metrics=metrics,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-Tuning LoRA SecureDB + Calibración T.")
    parser.add_argument("--data-dir", type=Path, default=SERVICE_ROOT / "data")
    parser.add_argument("--artifacts-dir", type=Path, default=SERVICE_ROOT / "artifacts")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    metrics = train_and_calibrate(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        base_model_name=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
