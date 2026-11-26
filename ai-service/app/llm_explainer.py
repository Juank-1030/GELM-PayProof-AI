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
      - `backend="transformers"`: Decoder causal real en Transformers v5 (p.ej. Qwen2.5-1.5B-Instruct / 0.5B).
      - Uso de `shared_model` + `adapter_controller.disable_adapter()` para compartir en RAM
        el mismo backbone con el clasificador LoRA sin recargas de disco.
      - `generate_batch(...)` para generar múltiples respuestas (4A + 4B) en un único pase en lote.
      - `backend="mock"`: Modo determinista rápido para tests unitarios offline.
    """

    SYSTEM_PROMPT = (
        "Eres el asistente normativo oficial del Core Bancario GELM-PayProof-AI. "
        "Responde en español en un único párrafo ejecutivo claro y completo (3 a 4 oraciones, "
        "máximo 110 palabras, cerrando siempre con punto final), estrictamente sustentado en "
        "el contexto RAG y el dictamen de riesgo. No inventes reglas ni montos."
    )

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        backend: Literal["transformers", "mock"] = "transformers",
        device: str | None = None,
        shared_model: Any = None,
        shared_tokenizer: Any = None,
        adapter_controller: Any = None,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.tokenizer: Any = shared_tokenizer
        self.model: Any = shared_model
        self.adapter_controller: Any = adapter_controller

        if backend == "transformers":
            if self.model is None or self.tokenizer is None:
                self._load_model()
            else:
                import os
                import torch

                if (self.device or "cpu") == "cpu":
                    torch.set_num_threads(max(2, os.cpu_count() or 4))
                self.device = self.device or str(next(self.model.parameters()).device)
        elif backend != "mock":
            raise ValueError(f"Backend no soportado: {backend}")

    def _load_model(self) -> None:
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(max(2, os.cpu_count() or 4))
        dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    def build_user_prompt(self, query: str, rag_context: str, decision_summary: str) -> str:
        if "DIAGNÓSTICO Y CONSEJOS" in decision_summary:
            return (
                f"Solicitud de asesoría del usuario:\n{query}\n\n"
                f"Datos reales y hallazgos calculados sobre el CSV:\n{decision_summary}\n\n"
                f"Políticas normativas aplicables (RAG):\n{rag_context}\n\n"
                "Actúa como asesor estratégico de RRHH y finanzas. Redacta un párrafo ejecutivo completo "
                "(3 a 5 oraciones, cerrando con punto final) con consejos concretos basados estrictamente "
                "en los datos anteriores: indica en qué área y ciudad conviene contratar o reforzar personal, "
                "el costo mensual estimado por persona, si hay ausentismo o anomalías que atender y el nivel de riesgo (Nivel 0)."
            )
        if "CONSULTA GRAPHRAG EN NEO4J" in decision_summary:
            return (
                f"Pregunta de auditoría sobre el grafo Neo4j:\n{query}\n\n"
                f"Resultados reales consultados en Neo4j:\n{decision_summary}\n\n"
                f"Contexto normativo (RAG):\n{rag_context}\n\n"
                "Redacta un resumen ejecutivo completo (3 a 4 oraciones, cerrando con punto final) "
                "explicando los hallazgos de auditoría del grafo Neo4j (usuarios con más operaciones o alertas "
                "y reglas normativas más activadas) con una breve recomendación de control."
            )
        return (
            f"Consulta / Operación bancaria:\n{query}\n\n"
            f"Dictamen del motor de riesgo:\n{decision_summary}\n\n"
            f"Fragmentos normativos recuperados (RAG):\n{rag_context}\n\n"
            "Redacta un dictamen ejecutivo completo en un solo párrafo conciso (3 a 4 oraciones, "
            "cerrando con punto final sin cortar frases): menciona la regla aplicable, el nivel de riesgo, "
            "la autoridad mínima requerida, los registros reales afectados y si hay alerta de seguridad."
        )

    def _decode_with_optional_adapter_disabled(self, generate_kwargs: dict[str, Any]) -> Any:
        import contextlib
        import torch

        ctx = (
            self.adapter_controller.disable_adapter()
            if self.adapter_controller is not None and hasattr(self.adapter_controller, "disable_adapter")
            else contextlib.nullcontext()
        )
        with torch.no_grad(), ctx:
            return self.model.generate(**generate_kwargs)

    def generate(
        self,
        query: str,
        rag_context: str,
        decision_summary: str,
        temperature: float = 0.15,
        max_new_tokens: int = 190,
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

        output_ids = self._decode_with_optional_adapter_disabled(
            {
                **encoded,
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": 0.9 if temperature > 0.3 else 0.85,
                "use_cache": True,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
        )

        generated_tokens = output_ids[0][input_len:]
        response_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return ExplanationResult(
            temperature=temperature,
            model_name=self.model_name,
            response_text=response_text,
        )

    def generate_batch(
        self,
        items: list[tuple[str, str, str]],
        temperature: float = 0.15,
        max_new_tokens: int = 190,
    ) -> list[ExplanationResult]:
        """
        Genera múltiples respuestas en un solo batch forward (ej. Modelo 4A + Modelo 4B),
        reduciendo casi a la mitad el tiempo de inferencia en CPU al leer los pesos una sola vez por paso.
        """
        if not items:
            return []
        if self.backend == "mock" or len(items) == 1:
            return [self.generate(q, r, d, temperature=temperature, max_new_tokens=max_new_tokens) for q, r, d in items]

        rendered_prompts: list[str] = []
        for q, r, d in items:
            msgs = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": self.build_user_prompt(q, r, d)},
            ]
            rendered_prompts.append(
                self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )

        prev_side = getattr(self.tokenizer, "padding_side", "right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        try:
            self.tokenizer.padding_side = "left"
            batch_enc = self.tokenizer(rendered_prompts, return_tensors="pt", padding=True)
        finally:
            self.tokenizer.padding_side = prev_side

        batch_enc = {k: v.to(self.device) for k, v in batch_enc.items()}
        padded_input_len = batch_enc["input_ids"].shape[-1]

        output_ids = self._decode_with_optional_adapter_disabled(
            {
                **batch_enc,
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": 0.9 if temperature > 0.3 else 0.85,
                "use_cache": True,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
        )

        results: list[ExplanationResult] = []
        for i in range(len(items)):
            gen_toks = output_ids[i][padded_input_len:]
            txt = self.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            results.append(ExplanationResult(temperature=temperature, model_name=self.model_name, response_text=txt))
        return results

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
