"""Tests unitarios para el Módulo 1: Preprocesamiento de Corpus, Tokenización y Ley de Zipf."""

from pathlib import Path

from app.corpus_pipeline import (
    BankingCorpusPipeline,
    clean_policy_text,
    compute_zipf_table,
    segment_into_windows,
    tokenize_spanish,
)

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def test_clean_policy_text_removes_markdown_and_lowercases():
    raw = "## Regla 1A — Nivel **0** (https://example.com)\n- `AccountBalanceTool`: $p < 0.85$!!!"
    cleaned = clean_policy_text(raw)
    assert "##" not in cleaned
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert cleaned == cleaned.lower()
    assert "regla 1a" in cleaned
    assert "accountbalancetool" in cleaned


def test_segment_into_windows_respects_k_and_overlap():
    tokens = [f"tok{i}" for i in range(25)]
    windows = segment_into_windows(tokens, window_size_k=10, overlap=2)
    assert len(windows) == 3
    assert all(len(w) <= 10 for w in windows)
    assert windows[0][-2:] == windows[1][:2]


def test_corpus_pipeline_reduces_noise_and_computes_zipf():
    pipeline = BankingCorpusPipeline(POLICIES_DIR, window_size_k=90, overlap=15)
    chunks, stats = pipeline.run()

    assert stats.num_documents >= 6
    assert stats.num_chunks >= 18
    assert stats.clean_char_count < stats.raw_char_count
    assert stats.noise_reduction_pct > 0.0
    assert stats.clean_vocab_size > 100
    assert len(stats.zipf_sample) == 30
    # Ley de Zipf: las frecuencias deben venir ordenadas de forma no creciente
    freqs = [row["frequency"] for row in stats.zipf_sample]
    assert freqs == sorted(freqs, reverse=True)
    assert all(c.token_count <= 90 for c in chunks)


def test_zipf_table_monotonic_ranks():
    tokens = tokenize_spanish("banco banco banco riesgo riesgo credito")
    rows = compute_zipf_table(tokens, top_n=3)
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert rows[0]["token"] == "banco"
    assert rows[0]["frequency"] == 3


def test_corpus_pipeline_save_report_and_zipf_plot(tmp_path):
    pipeline = BankingCorpusPipeline(POLICIES_DIR, window_size_k=90, overlap=15)
    pipeline.run()
    rep = pipeline.save_report(tmp_path / "corpus_stats.json")
    img = pipeline.plot_zipf_curve(tmp_path / "zipf.png")
    assert rep.exists() and rep.stat().st_size > 100
    assert img.exists() and img.stat().st_size > 1000
