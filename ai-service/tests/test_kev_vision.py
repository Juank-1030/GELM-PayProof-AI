"""Tests unitarios para el Módulo 5: Atención (Q, K, V) y Validación Multimodal de Comprobantes."""

from pathlib import Path

import numpy as np
import pytest

from app.kev_vision import (
    MultimodalReceiptValidator,
    cross_check_receipt_rules,
    generate_sample_receipts,
    scaled_dot_product_attention,
)


def test_scaled_dot_product_attention_shapes_and_weights_sum():
    Q = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 1.0]])
    K = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    V = np.array([[10.0, 0.0], [0.0, 20.0], [5.0, 5.0]])

    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 2)
    assert weights.shape == (2, 3)
    assert np.allclose(weights.sum(axis=-1), np.ones(2), atol=1e-6)
    # La primera query coincide exactamente con K[0] -> debe darle mayor peso
    assert weights[0, 0] > weights[0, 1]


def test_cross_check_receipt_rules_detects_tampering_and_amount_mismatch():
    ok = cross_check_receipt_rules(
        image_path="valid.png",
        expected_amount=1500.0,
        expected_account="ACC-48210",
        extracted_amount=1500.0,
        extracted_account="ACC-48210",
        tampering_suspected=False,
        raw_output="{}",
    )
    assert ok.is_consistent is True
    assert ok.alert_security == "no"
    assert ok.recommended_risk_level == "3_alto"

    bad = cross_check_receipt_rules(
        image_path="fake.png",
        expected_amount=1450.0,
        expected_account="ACC-77312",
        extracted_amount=14500.0,
        extracted_account="ACC-77312",
        tampering_suspected=True,
        raw_output="{}",
    )
    assert bad.is_consistent is False
    assert bad.alert_security == "si"
    assert bad.recommended_risk_level == "4_critico"


def test_generate_sample_receipts_and_heuristic_validation(tmp_path: Path):
    paths = generate_sample_receipts(tmp_path)
    assert paths["valid"].exists()
    assert paths["tampered"].exists()

    validator = MultimodalReceiptValidator(backend="heuristic")
    res_ok = validator.validate_receipt(paths["valid"], expected_amount=1500.0, expected_account="ACC-48210")
    res_bad = validator.validate_receipt(paths["tampered"], expected_amount=1450.0, expected_account="ACC-77312")

    assert res_ok.is_consistent is True
    assert res_bad.is_consistent is False
    assert res_bad.alert_security == "si"
