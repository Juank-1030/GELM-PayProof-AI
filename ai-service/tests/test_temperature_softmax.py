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


def test_explainer_generate_batch_and_advisory_prompt():
    explainer = BankingLLMExplainer(backend="mock")
    batch = explainer.generate_batch(
        [
            ("Consulta 4A", "Sin RAG", "Sin riesgo"),
            ("Consejos RRHH", "[Regla 7C]", "DIAGNÓSTICO Y CONSEJOS: contratar en Ventas Bogotá"),
        ],
        temperature=0.15,
    )
    assert len(batch) == 2
    assert "Consulta 4A" in batch[0].response_text
    assert "DIAGNÓSTICO Y CONSEJOS" in batch[1].response_text

    adv_prompt = explainer.build_user_prompt("¿Dónde contratar?", "[Regla 7C]", "DIAGNÓSTICO Y CONSEJOS: ...")
    assert "asesor estratégico" in adv_prompt.lower()
    neo_prompt = explainer.build_user_prompt("Auditoría Neo4j", "[Regla 5B]", "CONSULTA GRAPHRAG EN NEO4J: ...")
    assert "grafo neo4j" in neo_prompt.lower()


def test_temperature_plot_and_validation_errors(tmp_path):
    from app.llm_explainer import plot_temperature_softmax_comparison

    out_png = plot_temperature_softmax_comparison(
        logits=[4.0, 3.0, 2.0, 1.0],
        token_labels=["28%", "40%", "30%", "50%"],
        output_path=tmp_path / "softmax_tau.png",
    )
    assert out_png.exists() and out_png.stat().st_size > 1000

    explainer = BankingLLMExplainer(backend="mock")
    with pytest.raises(ValueError):
        explainer.generate("q", "r", "d", temperature=0.0)
    with pytest.raises(ValueError):
        BankingLLMExplainer(backend="unsupported")  # type: ignore[arg-type]
