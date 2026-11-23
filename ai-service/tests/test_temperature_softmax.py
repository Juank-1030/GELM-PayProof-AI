"""Tests unitarios para el Módulo 4: Softmax con Temperatura (τ) y Explicador Decoder."""

import numpy as np
import pytest

from app.llm_explainer import BankingLLMExplainer, scaled_softmax, shannon_entropy


def test_scaled_softmax_sums_to_one_and_controls_entropy():
    logits = np.array([3.2, 2.4, 1.5, 0.5, -0.3])

    p_low = scaled_softmax(logits, temperature=0.15)
    p_mid = scaled_softmax(logits, temperature=1.0)
    p_high = scaled_softmax(logits, temperature=2.0)

    assert np.sum(p_low) == pytest.approx(1.0, abs=1e-6)
    assert np.sum(p_mid) == pytest.approx(1.0, abs=1e-6)
    assert np.sum(p_high) == pytest.approx(1.0, abs=1e-6)

    # Temperatura baja concentra probabilidad en el logit máximo -> menor entropía
    assert p_low.max() > p_mid.max() > p_high.max()
    assert shannon_entropy(p_low) < shannon_entropy(p_mid) < shannon_entropy(p_high)


def test_scaled_softmax_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        scaled_softmax([1.0, 2.0], temperature=0.0)
    with pytest.raises(ValueError):
        scaled_softmax([1.0, 2.0], temperature=-0.5)


def test_explainer_compare_temperatures_mock_backend():
    explainer = BankingLLMExplainer(backend="mock")
    comp = explainer.compare_temperatures(
        query="¿Cuál es el límite máximo de cuota sobre ingreso para aprobar un crédito?",
        rag_context="[Regla 6B | cos=0.892] la cuota mensual no debe exceder el 28% del ingreso.",
        decision_summary="PRE_APROBADO (y_hat=0.84)",
        low_tau=0.15,
        high_tau=1.10,
    )
    assert comp["low_temperature"].temperature == 0.15
    assert comp["high_temperature"].temperature == 1.10
    assert comp["low_temperature"].response_text != comp["high_temperature"].response_text
