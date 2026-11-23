"""
Módulo 4: Módulo Generativo (Transformer Decoder) con Control Explícito de Temperatura (τ) y Softmax.

Cumple los estándares de Hugging Face Transformers v5 (PyTorch exclusivo, sin tareas
deprecadas en `pipeline()`, uso directo de `AutoModelForCausalLM` y `AutoTokenizer`
con `apply_chat_template`).

Expone explícitamente la ecuación de Softmax con Temperatura del curso:
    P(x_i) = exp(x_i / τ) / sum_k exp(x_k / τ)
para demostrar el contraste entre temperatura baja (τ = 0.15, determinística para banca)
y temperatura alta (τ = 1.1, creativa/variable) — Evidencia 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


def scaled_softmax(logits: np.ndarray | list[float], temperature: float = 1.0) -> np.ndarray:
    """
    Calcula la distribución de probabilidad Softmax ajustada por temperatura τ:
        P(x_i) = exp(x_i / τ) / sum_k exp(x_k / τ)
    Con estabilización numérica restando max(x / τ).
    """
    if temperature <= 0.0:
        raise ValueError("La temperatura τ debe ser estrictamente mayor que 0.")
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z)
    exp_z = np.exp(z)
    probs = exp_z / np.sum(exp_z)
    return probs


def shannon_entropy(probs: np.ndarray) -> float:
    """Calcula la entropía de Shannon H(P) en bits para cuantificar incertidumbre."""
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def plot_temperature_softmax_comparison(
    logits: list[float],
    token_labels: list[str],
    output_path: str | Path,
    taus: tuple[float, float, float] = (0.15, 0.7, 1.2),
) -> Path:
    """Genera la gráfica de Evidencia 4 comparando distribuciones Softmax según τ."""
    import matplotlib.pyplot as plt

    x = np.arange(len(token_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, tau in enumerate(taus):
        probs = scaled_softmax(logits, temperature=tau)
        ent = shannon_entropy(probs)
        ax.bar(
            x + (i - 1) * width,
            probs,
            width=width,
            label=f"τ = {tau} (H = {ent:.2f} bits, max P = {probs.max():.2f})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(token_labels, rotation=15)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Probabilidad P(token)")
    ax.set_title("Evidencia 4: Efecto de la Temperatura (τ) en la Distribución Softmax")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


@dataclass
class ExplanationResult:
    """Respuesta generada por el Decoder con metadatos de temperatura."""

    temperature: float
    model_name: str
    response_text: str


class BankingLLMExplainer:
    """
    Generador de explicaciones normativas y resúmenes de aprobación (Sistema 2).
    Soporta:
      - `backend="transformers"`: Decoder causal real en Transformers v5 (p.ej. Qwen2.5-1.5B-Instruct).
      - `backend="mock"`: Modo determinista rápido para tests unitarios offline.
    """

    SYSTEM_PROMPT = (
        "Eres el asistente normativo oficial del Core Bancario GELM-PayProof-AI. "
        "Responde en español de forma concisa, precisa y estrictamente sustentada en el "
        "contexto RAG proporcionado y el dictamen de riesgo. No inventes reglas ni montos."
    )

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        backend: Literal["transformers", "mock"] = "transformers",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.tokenizer: Any = None
        self.model: Any = None

        if backend == "transformers":
            self._load_model()
        elif backend != "mock":
            raise ValueError(f"Backend no soportado: {backend}")

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()

    def build_user_prompt(self, query: str, rag_context: str, decision_summary: str) -> str:
        return (
            f"Consulta / Operación bancaria:\n{query}\n\n"
            f"Dictamen del motor de riesgo:\n{decision_summary}\n\n"
            f"Fragmentos normativos recuperados (RAG):\n{rag_context}\n\n"
            "Redacta una explicación breve (máximo 5 líneas) citando las reglas aplicables, "
            "la autoridad mínima requerida y si existe alerta de seguridad."
        )

    def generate(
        self,
        query: str,
        rag_context: str,
        decision_summary: str,
        temperature: float = 0.15,
        max_new_tokens: int = 180,
    ) -> ExplanationResult:
        if temperature <= 0.0:
            raise ValueError("temperature debe ser mayor que 0.")

        if self.backend == "mock":
            tone = (
                "[Determinístico τ baja] Dictamen estricto conforme a normativa:"
                if temperature <= 0.3
                else "[Variable τ alta] Interpretación abierta y exploratoria del escenario:"
            )
            text = (
                f"{tone} Para '{query}', el motor determinó ({decision_summary}). "
                f"Sustento RAG: {rag_context[:220]}."
            )
            return ExplanationResult(
                temperature=temperature,
                model_name="mock-decoder",
                response_text=text,
            )

        import torch

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.build_user_prompt(query, rag_context, decision_summary)},
        ]

        # Estándar Transformers v5: apply_chat_template retorna BatchEncoding con return_tensors="pt"
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        input_len = encoded["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=float(temperature),
                top_p=0.9 if temperature > 0.3 else 0.85,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = output_ids[0][input_len:]
        response_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return ExplanationResult(
            temperature=temperature,
            model_name=self.model_name,
            response_text=response_text,
        )

    def compare_temperatures(
        self,
        query: str,
        rag_context: str,
        decision_summary: str,
        low_tau: float = 0.15,
        high_tau: float = 1.10,
    ) -> dict[str, ExplanationResult]:
        """Ejecuta la Evidencia 4: compara una misma consulta con τ baja vs. τ alta."""
        return {
            "low_temperature": self.generate(query, rag_context, decision_summary, temperature=low_tau),
            "high_temperature": self.generate(query, rag_context, decision_summary, temperature=high_tau),
        }
