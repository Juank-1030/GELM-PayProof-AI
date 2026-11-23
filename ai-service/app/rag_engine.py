"""
Módulo 2: Motor de Recuperación Semántica (RAG) con Embeddings y Similitud del Coseno.

Implementa:
- Representación vectorial mediante Transformer Encoder (Transformers v5, PyTorch exclusivo:
  `intfloat/multilingual-e5-small`), exponiendo explícitamente las dimensiones del tensor
  token-a-token `(N, K, L)` y el vector denso por fragmento `(N, L)`.
- Cálculo explícito de la Similitud del Coseno:
      similitud(u, v) = (u · v) / (||u|| * ||v||)
- Backend ligero determinista (`lightweight`) para pruebas unitarias rápidas sin conexión.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.corpus_pipeline import BankingCorpusPipeline, PolicyChunk, tokenize_spanish


@dataclass
class RetrievalResult:
    """Resultado individual de recuperación RAG con trazabilidad normativa."""

    rank: int
    chunk_id: str
    policy_file: str
    rule_id: str
    rule_title: str
    cosine_similarity: float
    clean_text: str


def cosine_similarity_explicit(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Calcula explícitamente la similitud del coseno entre un vector consulta u (L,)
    y una matriz de N documentos V (N, L):

        similitud(u, v_i) = (u · v_i) / (||u|| * ||v_i||)
    """
    u = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    V = np.asarray(doc_matrix, dtype=np.float32)
    if V.ndim != 2 or V.shape[1] != u.shape[0]:
        raise ValueError(f"Dimensiones incompatibles: query {u.shape} vs docs {V.shape}")

    dot_products = V @ u  # (N,)
    u_norm = float(np.linalg.norm(u))
    v_norms = np.linalg.norm(V, axis=1)  # (N,)
    denom = np.maximum(u_norm * v_norms, 1e-12)
    sims = dot_products / denom
    return np.clip(sims, -1.0, 1.0)


class TransformerEncoderBackend:
    """
    Backend basado en Transformer Encoder con Hugging Face Transformers v5 (PyTorch puro).
    Expone explícitamente la forma del tensor `(N, K, L)`:
      - N: número de fragmentos
      - K: longitud máxima de secuencia (ventana de tokens)
      - L: dimensión del embedding oculto (384 para multilingual-e5-small)
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        max_length_k: int = 128,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length_k = max_length_k
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.last_tensor_shape_nkl: tuple[int, int, int] | None = None

    def _mean_pool(self, last_hidden_state: Any, attention_mask: Any) -> Any:
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = self.torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = self.torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prefix = "query: " if is_query else "passage: "
        prefixed = [f"{prefix}{t}" for t in texts]

        batch = self.tokenizer(
            prefixed,
            padding=True,
            truncation=True,
            max_length=self.max_length_k,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}

        with self.torch.no_grad():
            outputs = self.model(**batch)
            hidden_nkl = outputs.last_hidden_state  # Tensor (N, K, L)
            if not is_query:
                self.last_tensor_shape_nkl = tuple(int(d) for d in hidden_nkl.shape)
            pooled = self._mean_pool(hidden_nkl, batch["attention_mask"])  # (N, L)
            normalized = self.torch.nn.functional.normalize(pooled, p=2, dim=1)

        return normalized.detach().cpu().numpy().astype(np.float32)


class LightweightTFIDFBackend:
    """
    Backend vectorial TF-IDF determinista en NumPy puro para pruebas unitarias rápidas
    y ejecución offline sin descargar pesos externos.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.last_tensor_shape_nkl: tuple[int, int, int] | None = None

    def fit_encode(self, texts: list[str]) -> np.ndarray:
        tokenized = [tokenize_spanish(t, remove_stopwords=True) for t in texts]
        vocab_list = sorted({tok for doc in tokenized for tok in doc})
        self.vocab = {tok: idx for idx, tok in enumerate(vocab_list)}

        n_docs = len(texts)
        dim_l = max(1, len(self.vocab))
        max_k = max((len(doc) for doc in tokenized), default=1)
        self.last_tensor_shape_nkl = (n_docs, max_k, dim_l)

        df = np.zeros(dim_l, dtype=np.float32)
        for doc in tokenized:
            for tok in set(doc):
                df[self.vocab[tok]] += 1.0
        self.idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        return self._transform(tokenized)

    def _transform(self, tokenized_docs: list[list[str]]) -> np.ndarray:
        assert self.idf is not None
        mat = np.zeros((len(tokenized_docs), len(self.vocab)), dtype=np.float32)
        for row_idx, doc in enumerate(tokenized_docs):
            counts = Counter(doc)
            total = max(1, len(doc))
            for tok, cnt in counts.items():
                col = self.vocab.get(tok)
                if col is not None:
                    mat[row_idx, col] = (cnt / total) * self.idf[col]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return mat / norms

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not self.vocab and not is_query:
            return self.fit_encode(texts)
        tokenized = [tokenize_spanish(t, remove_stopwords=True) for t in texts]
        return self._transform(tokenized)


class BankingRAGEngine:
    """Motor RAG normativo del Core Bancario basado en embeddings y similitud del coseno."""

    def __init__(
        self,
        policies_dir: str | Path,
        backend: Literal["transformer", "lightweight"] = "transformer",
        model_name: str = "intfloat/multilingual-e5-small",
        window_size_k: int = 90,
        overlap: int = 15,
    ) -> None:
        self.policies_dir = Path(policies_dir)
        self.backend_name = backend
        self.pipeline = BankingCorpusPipeline(
            policies_dir=self.policies_dir,
            window_size_k=window_size_k,
            overlap=overlap,
        )
        self.chunks: list[PolicyChunk] = []
        self.embeddings: np.ndarray | None = None

        if backend == "transformer":
            self.encoder: Any = TransformerEncoderBackend(
                model_name=model_name,
                max_length_k=max(128, window_size_k + 32),
            )
        elif backend == "lightweight":
            self.encoder = LightweightTFIDFBackend()
        else:
            raise ValueError(f"Backend no soportado: {backend}")

    def build_index(self) -> dict[str, Any]:
        """Ejecuta el pipeline de corpus y vectoriza todos los fragmentos normativos."""
        chunks, stats = self.pipeline.run()
        self.chunks = chunks
        texts = [f"{c.rule_title}. {c.clean_text}" for c in chunks]
        self.embeddings = self.encoder.encode(texts, is_query=False)
        return {
            "backend": self.backend_name,
            "num_chunks": len(self.chunks),
            "tensor_shape_nkl": self.encoder.last_tensor_shape_nkl,
            "index_matrix_shape_nl": tuple(int(d) for d in self.embeddings.shape),
            "corpus_noise_reduction_pct": stats.noise_reduction_pct,
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        """Recupera los top-k fragmentos más cercanos por similitud del coseno."""
        if self.embeddings is None or not self.chunks:
            self.build_index()
        assert self.embeddings is not None

        q_vec = self.encoder.encode([query], is_query=True)[0]
        sims = cosine_similarity_explicit(q_vec, self.embeddings)
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(sims)[::-1][:k]

        results: list[RetrievalResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievalResult(
                    rank=rank,
                    chunk_id=chunk.chunk_id,
                    policy_file=chunk.policy_file,
                    rule_id=chunk.rule_id,
                    rule_title=chunk.rule_title,
                    cosine_similarity=round(float(sims[int(idx)]), 4),
                    clean_text=chunk.clean_text,
                )
            )
        return results

    def format_rag_context(self, results: list[RetrievalResult]) -> str:
        """Formatea los fragmentos recuperados como contexto normativo para el modelo."""
        parts = [
            f"[{r.rule_id} | cos={r.cosine_similarity:.3f}] {r.clean_text}"
            for r in results
        ]
        return " || ".join(parts)
