"""Tests unitarios para el Módulo 2: Motor RAG, Tensores (N, K, L) y Similitud del Coseno."""

from pathlib import Path

import numpy as np
import pytest

from app.rag_engine import BankingRAGEngine, cosine_similarity_explicit

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


def test_cosine_similarity_explicit_exact_math():
    u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    V = np.array(
        [
            [2.0, 0.0, 0.0],   # mismo sentido -> cos = 1.0
            [0.0, 5.0, 0.0],   # ortogonal     -> cos = 0.0
            [-3.0, 0.0, 0.0],  # opuesto       -> cos = -1.0
        ],
        dtype=np.float32,
    )
    sims = cosine_similarity_explicit(u, V)
    assert sims == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)


def test_rag_engine_builds_index_and_retrieves_relevant_policy():
    rag = BankingRAGEngine(policies_dir=POLICIES_DIR, backend="lightweight")
    info = rag.build_index()

    assert info["num_chunks"] >= 18
    assert len(info["tensor_shape_nkl"]) == 3
    n_docs, _k_len, dim_l = info["tensor_shape_nkl"]
    assert info["index_matrix_shape_nl"] == (n_docs, dim_l)

    # Consulta sobre regla crediticia del 28% / DTI
    credit_hits = rag.retrieve("cuál es el porcentaje máximo de cuota sobre ingreso y límite DTI para crédito", top_k=3)
    assert len(credit_hits) == 3
    assert all(-1.0 <= h.cosine_similarity <= 1.0 for h in credit_hits)
    assert credit_hits[0].cosine_similarity >= credit_hits[1].cosine_similarity
    assert any("06_credit_risk_policy" in h.policy_file for h in credit_hits)

    # Consulta sobre acciones prohibidas (DROP TABLE / auditoría)
    sec_hits = rag.retrieve("qué pasa si un agente intenta borrar stored_events o ejecutar DROP TABLE", top_k=3)
    assert any("05_forbidden_actions_security" in h.policy_file for h in sec_hits)
