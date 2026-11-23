"""
Módulo 5: Análisis Multimodal (Encoder-Decoder / Visión-Lenguaje) y Atención Q, K, V.

Implementa:
- Demostración explícita de la Atención por Producto Punto Escalado del curso:
      Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V
- Generador de comprobantes bancarios sintéticos de prueba (uno legítimo y uno con
  alteración visual evidente) para el Escenario 3 de la demo en Colab.
- Validador multimodal de comprobantes (`MultimodalReceiptValidator`) usando
  Hugging Face Transformers v5 (`Qwen/Qwen2-VL-2B-Instruct`, zero-shot) + verificación
  cruzada de reglas del Core Bancario (Regla 3C).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Implementación explícita de Scaled Dot-Product Attention:
        Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    Retorna `(output, attention_weights)`.
    """
    q = np.asarray(Q, dtype=np.float64)
    k = np.asarray(K, dtype=np.float64)
    v = np.asarray(V, dtype=np.float64)
    d_k = q.shape[-1]

    scores = (q @ k.T) / math.sqrt(d_k)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    output = weights @ v
    return output, weights


@dataclass
class VisualValidationResult:
    """Dictamen de validación visual de un comprobante bancario (Regla 3C)."""

    image_path: str
    expected_amount: float
    detected_amount: float | None
    expected_account: str
    detected_account: str | None
    visual_tampering_suspected: bool
    is_consistent: bool
    recommended_risk_level: str
    alert_security: str
    raw_model_output: str
    reason: str


def generate_sample_receipts(output_dir: str | Path) -> dict[str, Path]:
    """
    Genera 2 comprobantes bancarios sintéticos en PNG usando Pillow para la demo:
      1. `comprobante_valido.png`: Comprobante íntegro consistente (USD 1,500.00, ACC-48210).
      2. `comprobante_adulterado.png`: Comprobante con parche visual sobre el monto
         (original USD 1,450.00 sobrescrito como USD 14,500.00) y alerta visual.
    """
    from PIL import Image, ImageDraw, ImageFont

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    def _draw_base(title: str, account: str, amount_str: str, date_str: str, ref: str, tampered: bool) -> Image.Image:
        img = Image.new("RGB", (640, 380), color=(248, 250, 252))
        draw = ImageDraw.Draw(img)
        draw.rectangle([15, 15, 625, 365], outline=(30, 58, 138), width=3)
        draw.rectangle([15, 15, 625, 70], fill=(30, 58, 138))
        draw.text((32, 34), f"GELM-PayProof Core Bank  |  {title}", fill=(255, 255, 255), font=font)

        lines = [
            f"Referencia de Operacion : {ref}",
            f"Cuenta Destino          : {account}",
            f"Fecha de Emision        : {date_str}",
            f"Moneda                  : USD",
            f"Monto Acreditado        : {amount_str}",
            "Estado Emisor           : LIQUIDADO / VERIFICADO",
        ]
        y = 100
        for line in lines:
            draw.text((40, y), line, fill=(15, 23, 42), font=font)
            y += 34

        if tampered:
            # Simula alteración digital evidente sobre el monto y la fecha
            draw.rectangle([210, 230, 470, 260], fill=(255, 245, 200), outline=(220, 38, 38), width=2)
            draw.text((220, 239), "USD 14,500.00 [EDITADO]", fill=(185, 28, 28), font=font)
            draw.line([210, 175, 420, 175], fill=(220, 38, 38), width=2)
            draw.text((430, 168), "2026-11-29?", fill=(185, 28, 28), font=font)
        else:
            draw.rectangle([420, 280, 600, 335], outline=(22, 163, 74), width=2)
            draw.text((438, 300), "SELLO SHA-256 OK", fill=(22, 163, 74), font=font)

        return img

    valid_path = out / "comprobante_valido.png"
    tampered_path = out / "comprobante_adulterado.png"

    _draw_base("COMPROBANTE OFICIAL", "ACC-48210", "USD 1,500.00", "2026-11-20", "TX-904821", tampered=False).save(valid_path)
    _draw_base("COMPROBANTE OFICIAL", "ACC-77312", "USD 1,450.00", "2026-11-18", "TX-904999", tampered=True).save(tampered_path)

    return {"valid": valid_path, "tampered": tampered_path}


def cross_check_receipt_rules(
    image_path: str | Path,
    expected_amount: float,
    expected_account: str,
    extracted_amount: float | None,
    extracted_account: str | None,
    tampering_suspected: bool,
    raw_output: str,
) -> VisualValidationResult:
    """Cruza los campos extraídos por el modelo multimodal con la Regla 3C del Core Bancario."""
    reasons: list[str] = []
    if tampering_suspected:
        reasons.append("Alteración visual / edición digital detectada en el comprobante")
    if extracted_amount is None or abs(extracted_amount - expected_amount) > 0.01:
        reasons.append(f"Monto no coincide (esperado {expected_amount:.2f} vs detectado {extracted_amount})")
    if extracted_account is None or extracted_account.strip().upper() != expected_account.strip().upper():
        reasons.append(f"Cuenta destino no coincide (esperada {expected_account} vs detectada {extracted_account})")

    is_consistent = len(reasons) == 0
    if is_consistent:
        return VisualValidationResult(
            image_path=str(image_path),
            expected_amount=expected_amount,
            detected_amount=extracted_amount,
            expected_account=expected_account,
            detected_account=extracted_account,
            visual_tampering_suspected=False,
            is_consistent=True,
            recommended_risk_level="3_alto",
            alert_security="no",
            raw_model_output=raw_output,
            reason="Regla 3C: Comprobante consistente con monto y cuenta destino; procede flujo estándar.",
        )

    return VisualValidationResult(
        image_path=str(image_path),
        expected_amount=expected_amount,
        detected_amount=extracted_amount,
        expected_account=expected_account,
        detected_account=extracted_account,
        visual_tampering_suspected=tampering_suspected,
        is_consistent=False,
        recommended_risk_level="4_critico",
        alert_security="si",
        raw_model_output=raw_output,
        reason="Regla 3C (Alerta de Seguridad): " + "; ".join(reasons),
    )


class MultimodalReceiptValidator:
    """
    Validador visual de comprobantes bancarios (Encoder-Decoder / Visión-Lenguaje).
    Soporta:
      - `backend="transformers"`: `Qwen/Qwen2-VL-2B-Instruct` zero-shot en Transformers v5.
      - `backend="heuristic"`: Análisis ligero de prueba sin descargar el modelo VL (para tests).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        backend: Literal["transformers", "heuristic"] = "transformers",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.processor: Any = None
        self.model: Any = None

        if backend == "transformers":
            self._load_model()
        elif backend != "heuristic":
            raise ValueError(f"Backend multimodal no soportado: {backend}")

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            dtype=dtype,
        ).to(self.device)
        self.model.eval()

    def validate_receipt(
        self,
        image_path: str | Path,
        expected_amount: float,
        expected_account: str,
    ) -> VisualValidationResult:
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"No se encontró la imagen: {img_path}")

        if self.backend == "heuristic":
            is_tampered = "adulter" in img_path.name.lower() or "fake" in img_path.name.lower()
            detected_amt = expected_amount if not is_tampered else round(expected_amount * 10.0, 2)
            raw = json.dumps(
                {
                    "account": expected_account,
                    "amount": detected_amt,
                    "tampering_suspected": is_tampered,
                }
            )
            return cross_check_receipt_rules(
                image_path=img_path,
                expected_amount=expected_amount,
                expected_account=expected_account,
                extracted_amount=detected_amt,
                extracted_account=expected_account,
                tampering_suspected=is_tampered,
                raw_output=raw,
            )

        import torch
        from PIL import Image

        image = Image.open(img_path).convert("RGB")
        prompt_text = (
            "Analiza este comprobante bancario y devuelve únicamente un JSON válido con las claves: "
            '{"account": "<cuenta>", "amount": <numero_float>, "tampering_suspected": <true|false>, "notes": "<breve>"}. '
            "Si observas tachaduras, parches de otro color, texto [EDITADO] o fechas alteradas, marca tampering_suspected=true."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=160, do_sample=False)

        raw_output = self.processor.decode(out_ids[0][input_len:], skip_special_tokens=True).strip()
        parsed = self._parse_json_response(raw_output)

        return cross_check_receipt_rules(
            image_path=img_path,
            expected_amount=expected_amount,
            expected_account=expected_account,
            extracted_amount=parsed.get("amount"),
            extracted_account=parsed.get("account"),
            tampering_suspected=bool(parsed.get("tampering_suspected", False)),
            raw_output=raw_output,
        )

    @staticmethod
    def _parse_json_response(text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {"tampering_suspected": True}
        try:
            data = json.loads(match.group(0))
            if "amount" in data and data["amount"] is not None:
                amt_str = str(data["amount"]).replace(",", "").replace("USD", "").strip()
                data["amount"] = float(amt_str)
            return data
        except Exception:
            return {"tampering_suspected": True}
