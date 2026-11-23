#!/usr/bin/env python3
"""
Generador reproducible del dataset JSONL de Riesgo Crediticio para la red neuronal
multicapa en PyTorch (CreditRiskMLP - nn.Module + Binary Cross-Entropy).

Alineado directamente con las fórmulas del Core Bancario Laravel:
- CalculateCreditScoreActivity.php (puntaje 300-850, historial, utilización, mix)
- CalculateDebtRatiosActivity.php (dti_ratio, monthly_income, monthly_debt)
- EvaluateLoanAffordabilityActivity.php (PMT, tasas APR 3%-10%, regla del 28%)

Uso:
    python training/generate_credit_dataset.py --output-dir data/credit --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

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


def get_apr(credit_score: int) -> float:
    """Replica EvaluateLoanAffordabilityActivity::getInterestRate."""
    if credit_score >= 750:
        return 0.03
    if credit_score >= 700:
        return 0.04
    if credit_score >= 650:
        return 0.05
    if credit_score >= 600:
        return 0.07
    return 0.10


def calculate_monthly_payment(loan_amount: float, term_months: int, credit_score: int) -> float:
    """Replica EvaluateLoanAffordabilityActivity::calculateMonthlyPayment (fórmula PMT)."""
    if term_months <= 0 or loan_amount < 0.01:
        return 0.0
    monthly_rate = get_apr(credit_score) / 12.0
    return (loan_amount * monthly_rate) / (1.0 - math.pow(1.0 + monthly_rate, -term_months))


def compute_credit_score(
    on_time_ratio: float,
    utilization: float,
    history_months: int,
    mix_types: int,
    recent_accounts_3m: int,
) -> int:
    """
    Calcula puntaje crediticio (300-850) con las ponderaciones exactas de
    CalculateCreditScoreActivity (35% pagos, 30% uso, 15% historial, 10% mix, 10% nuevos)
    escalado al rango real de 550 puntos sobre la base de 300.
    """
    payment_score = on_time_ratio * 100.0

    if utilization < 0.1:
        util_score = 100.0
    elif utilization < 0.3:
        util_score = 90.0
    elif utilization < 0.5:
        util_score = 70.0
    elif utilization < 0.7:
        util_score = 50.0
    elif utilization < 0.9:
        util_score = 30.0
    else:
        util_score = 10.0

    history_score = min(100.0, (history_months / 6.0) * 10.0)
    mix_score = min(100.0, mix_types * 25.0)
    new_credit_map = {0: 100.0, 1: 90.0, 2: 70.0, 3: 50.0}
    new_credit_score = new_credit_map.get(recent_accounts_3m, 30.0)

    weighted_0_100 = (
        0.35 * payment_score
        + 0.30 * util_score
        + 0.15 * history_score
        + 0.10 * mix_score
        + 0.10 * new_credit_score
    )
    score = 300.0 + 5.5 * weighted_0_100
    return max(300, min(850, int(round(score))))


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def build_application(rng: random.Random, app_index: int, target_approved: int) -> dict[str, Any]:
    """Genera una solicitud crediticia realista consistente con target_approved (0 o 1)."""
    while True:
        if target_approved == 1:
            on_time_ratio = round(rng.uniform(0.82, 1.0), 3)
            utilization = round(rng.uniform(0.03, 0.52), 3)
            history_months = rng.randint(12, 120)
            mix_types = rng.randint(2, 4)
            recent_accounts_3m = rng.choices([0, 1, 2], weights=[0.55, 0.35, 0.10])[0]
            monthly_income = round(rng.uniform(1800, 16000), 2)
            existing_debt_ratio = rng.uniform(0.02, 0.22)
            loan_term_months = rng.choice([12, 24, 36, 48, 60])
            loan_amount = round(rng.uniform(1000, min(55000, monthly_income * loan_term_months * 0.24)), 2)
            kyc_verified = 1
        else:
            profile = rng.choice(["low_score", "high_dti", "unaffordable", "no_kyc", "borderline_risk"])
            if profile == "low_score":
                on_time_ratio = round(rng.uniform(0.25, 0.72), 3)
                utilization = round(rng.uniform(0.55, 0.98), 3)
                history_months = rng.randint(2, 36)
                mix_types = rng.randint(1, 2)
                recent_accounts_3m = rng.randint(2, 5)
                monthly_income = round(rng.uniform(800, 6500), 2)
                existing_debt_ratio = rng.uniform(0.15, 0.45)
                loan_term_months = rng.choice([6, 12, 24, 36])
                loan_amount = round(rng.uniform(1500, 28000), 2)
                kyc_verified = rng.choices([1, 0], weights=[0.85, 0.15])[0]
            elif profile == "high_dti":
                on_time_ratio = round(rng.uniform(0.65, 0.92), 3)
                utilization = round(rng.uniform(0.45, 0.92), 3)
                history_months = rng.randint(6, 72)
                mix_types = rng.randint(1, 3)
                recent_accounts_3m = rng.randint(1, 4)
                monthly_income = round(rng.uniform(900, 7000), 2)
                existing_debt_ratio = rng.uniform(0.32, 0.62)
                loan_term_months = rng.choice([12, 24, 36])
                loan_amount = round(rng.uniform(3000, 35000), 2)
                kyc_verified = 1
            elif profile == "unaffordable":
                on_time_ratio = round(rng.uniform(0.75, 0.96), 3)
                utilization = round(rng.uniform(0.20, 0.65), 3)
                history_months = rng.randint(12, 84)
                mix_types = rng.randint(1, 4)
                recent_accounts_3m = rng.randint(0, 3)
                monthly_income = round(rng.uniform(900, 4500), 2)
                existing_debt_ratio = rng.uniform(0.10, 0.30)
                loan_term_months = rng.choice([6, 12, 18])
                loan_amount = round(rng.uniform(monthly_income * 4.5, monthly_income * 14.0), 2)
                kyc_verified = 1
            elif profile == "no_kyc":
                on_time_ratio = round(rng.uniform(0.70, 0.98), 3)
                utilization = round(rng.uniform(0.10, 0.50), 3)
                history_months = rng.randint(12, 96)
                mix_types = rng.randint(2, 4)
                recent_accounts_3m = rng.randint(0, 2)
                monthly_income = round(rng.uniform(1500, 12000), 2)
                existing_debt_ratio = rng.uniform(0.05, 0.25)
                loan_term_months = rng.choice([12, 24, 36])
                loan_amount = round(rng.uniform(1500, 25000), 2)
                kyc_verified = 0
            else:
                on_time_ratio = round(rng.uniform(0.55, 0.80), 3)
                utilization = round(rng.uniform(0.50, 0.88), 3)
                history_months = rng.randint(4, 42)
                mix_types = rng.randint(1, 3)
                recent_accounts_3m = rng.randint(2, 4)
                monthly_income = round(rng.uniform(1000, 5500), 2)
                existing_debt_ratio = rng.uniform(0.25, 0.45)
                loan_term_months = rng.choice([12, 24])
                loan_amount = round(rng.uniform(4000, 22000), 2)
                kyc_verified = 1

        credit_score = compute_credit_score(
            on_time_ratio, utilization, history_months, mix_types, recent_accounts_3m
        )
        monthly_debt = round(monthly_income * existing_debt_ratio, 2)
        apr = get_apr(credit_score)
        monthly_payment = round(calculate_monthly_payment(loan_amount, loan_term_months, credit_score), 2)
        affordability_ratio = round(monthly_payment / monthly_income, 4)
        total_dti = round((monthly_debt + monthly_payment) / monthly_income, 4)

        # Función latente alineada con Política 06 (con leve ruido realista)
        logit = (
            4.2 * ((credit_score - 630) / 150.0)
            - 5.0 * max(0.0, affordability_ratio - 0.28)
            - 4.5 * max(0.0, total_dti - 0.40)
            - 1.8 * max(0.0, utilization - 0.50)
            + 1.4 * (on_time_ratio - 0.78)
            + 0.4 * min(1.0, history_months / 48.0)
            - 0.35 * max(0, recent_accounts_3m - 1)
            + rng.gauss(0.0, 0.25)
        )
        if kyc_verified == 0:
            logit = -6.0

        prob = 1.0 / (1.0 + math.exp(-logit))
        is_approved = 1 if (kyc_verified == 1 and prob >= 0.52 and total_dti <= 0.48 and affordability_ratio <= 0.32 and credit_score >= 590) else 0

        if is_approved == target_approved:
            reasons = []
            if kyc_verified == 0:
                reasons.append("Regla 6C: KYC no verificado")
            if credit_score < 600:
                reasons.append("Regla 6A: puntaje crediticio inferior a 600")
            if affordability_ratio > 0.28:
                reasons.append("Regla 6B: cuota supera el 28% del ingreso mensual")
            if total_dti > 0.40:
                reasons.append("Regla 6B: DTI total excede el límite del 40%")
            if not reasons:
                reasons.append("Regla 6A/6B/6C: perfil solvente dentro de umbrales normativos")

            normalized_vector = [
                round(clamp01((credit_score - 300.0) / 550.0), 4),
                round(clamp01(monthly_income / 18000.0), 4),
                round(clamp01(monthly_debt / 10000.0), 4),
                round(clamp01(total_dti), 4),
                round(clamp01(loan_amount / 80000.0), 4),
                round(clamp01(loan_term_months / 60.0), 4),
                round(clamp01(monthly_payment / 5000.0), 4),
                round(clamp01(affordability_ratio), 4),
                round(clamp01(utilization), 4),
                round(clamp01(on_time_ratio), 4),
                round(clamp01(history_months / 120.0), 4),
                float(kyc_verified),
            ]

            return {
                "application_id": f"CRED-{app_index:05d}",
                "features": {
                    "credit_score": credit_score,
                    "monthly_income": monthly_income,
                    "monthly_debt": monthly_debt,
                    "dti_ratio": total_dti,
                    "loan_amount": loan_amount,
                    "loan_term_months": loan_term_months,
                    "apr": apr,
                    "monthly_payment": monthly_payment,
                    "affordability_ratio": affordability_ratio,
                    "credit_utilization": utilization,
                    "on_time_payment_ratio": on_time_ratio,
                    "history_length_months": history_months,
                    "credit_mix_types": mix_types,
                    "recent_accounts_3m": recent_accounts_3m,
                    "kyc_verified": kyc_verified,
                },
                "normalized_vector": normalized_vector,
                "approved": target_approved,
                "policy_rationale": "; ".join(reasons),
            }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generador del dataset JSONL de riesgo crediticio (PyTorch MLP).")
    parser.add_argument("--output-dir", type=Path, default=Path("data/credit"))
    parser.add_argument("--per-class", type=int, default=500, help="Ejemplos por clase binaria (default: 500 => 1000 total).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    approved_recs = [build_application(rng, i + 1, 1) for i in range(args.per_class)]
    rejected_recs = [build_application(rng, args.per_class + i + 1, 0) for i in range(args.per_class)]

    rng.shuffle(approved_recs)
    rng.shuffle(rejected_recs)

    n_val = round(args.per_class * 0.10)
    n_test = round(args.per_class * 0.10)
    n_train = args.per_class - n_val - n_test

    train_recs = approved_recs[:n_train] + rejected_recs[:n_train]
    val_recs = approved_recs[n_train : n_train + n_val] + rejected_recs[n_train : n_train + n_val]
    test_recs = approved_recs[n_train + n_val :] + rejected_recs[n_train + n_val :]

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    rng.shuffle(test_recs)

    all_recs = train_recs + val_recs + test_recs
    label_dist = Counter(r["approved"] for r in all_recs)

    avg_score_approved = round(
        sum(r["features"]["credit_score"] for r in all_recs if r["approved"] == 1) / label_dist[1], 1
    )
    avg_score_rejected = round(
        sum(r["features"]["credit_score"] for r in all_recs if r["approved"] == 0) / label_dist[0], 1
    )
    avg_dti_approved = round(
        sum(r["features"]["dti_ratio"] for r in all_recs if r["approved"] == 1) / label_dist[1], 3
    )
    avg_dti_rejected = round(
        sum(r["features"]["dti_ratio"] for r in all_recs if r["approved"] == 0) / label_dist[0], 3
    )

    stats = {
        "total_examples": len(all_recs),
        "input_dim": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "seed": args.seed,
        "splits": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
        "label_distribution": {"approved_1": label_dist[1], "rejected_0": label_dist[0]},
        "sanity_averages": {
            "avg_credit_score_approved": avg_score_approved,
            "avg_credit_score_rejected": avg_score_rejected,
            "avg_dti_approved": avg_dti_approved,
            "avg_dti_rejected": avg_dti_rejected,
        },
    }

    write_jsonl(args.output_dir / "credit_risk_dataset.jsonl", all_recs)
    write_jsonl(args.output_dir / "credit_train.jsonl", train_recs)
    write_jsonl(args.output_dir / "credit_val.jsonl", val_recs)
    write_jsonl(args.output_dir / "credit_test.jsonl", test_recs)

    with (args.output_dir / "credit_dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
