"""
Módulo 1: Ingesta, Preprocesamiento de Corpus, Tokenización y Ley de Zipf.

Implementa el pipeline explícito de preparación del corpus normativo bancario
(`data/policies/*.md`) alineado con los fundamentos del curso:
- Consolidación y limpieza con Regex (encabezados Markdown, símbolos, espacios).
- Normalización a minúsculas y limpieza controlada de puntuación.
- Tokenización en español (NLTK con respaldo Unicode) y análisis de vocabulario |V|.
- Verificación empírica de la Ley de Zipf (frecuencia f vs. rango r).
- Segmentación controlada en ventanas de contexto de tamaño K preservando reglas.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Expresiones regulares para limpieza explícita del corpus normativo
RE_MARKDOWN_HEADERS = re.compile(r"^#{1,6}\s*", flags=re.MULTILINE)
RE_MARKDOWN_DECOR = re.compile(r"[*_`~>|]+")
RE_LATEX_BLOCKS = re.compile(r"\$\$?([^$]+)\$\$?")
RE_URLS = re.compile(r"https?://\S+")
RE_NON_ALNUM_ES = re.compile(r"[^a-z0-9áéíóúüñ\s\.\,\-\/\%]")
RE_MULTI_SPACE = re.compile(r"\s+")
RE_RULE_HEADER = re.compile(r"^##\s+(Regla\s+[0-9A-Z]+[^\n]*)", flags=re.MULTILINE)
RE_RAW_TOKENS = re.compile(r"\S+")
RE_CLEAN_WORDS = re.compile(r"[a-z0-9áéíóúüñ]+", flags=re.IGNORECASE)

SPANISH_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "con", "por", "para", "sobre", "entre", "sin", "se", "su", "sus",
    "que", "o", "y", "e", "u", "es", "son", "ser", "fue", "si", "no", "como",
    "más", "mas", "pero", "este", "esta", "estos", "estas", "ese", "esa", "lo",
    "le", "les", "nos", "cuando", "donde", "cual", "cuales", "toda", "todo",
    "todos", "todas", "cada", "puede", "pueden", "debe", "deben",
}


@dataclass
class PolicyChunk:
    """Fragmento normativo limpio listo para indexación vectorial en RAG."""

    chunk_id: str
    policy_file: str
    rule_id: str
    rule_title: str
    raw_text: str
    clean_text: str
    token_count: int


@dataclass
class CorpusStats:
    """Métricas comparativas ANTES vs. DESPUÉS del preprocesamiento + Ley de Zipf."""

    num_documents: int
    num_chunks: int
    window_size_k: int
    raw_char_count: int
    clean_char_count: int
    noise_reduction_pct: float
    raw_token_count: int
    clean_token_count: int
    raw_vocab_size: int
    clean_vocab_size: int
    content_vocab_size: int
    top_tokens: list[dict[str, Any]]
    zipf_sample: list[dict[str, Any]]


def tokenize_spanish(text: str, remove_stopwords: bool = False) -> list[str]:
    """
    Tokeniza texto en español. Usa NLTK si el recurso `punkt`/`punkt_tab` está
    disponible y recurre de forma determinista a regex Unicode para evitar fallos offline.
    """
    tokens: list[str]
    try:
        import nltk  # type: ignore

        raw_toks = nltk.word_tokenize(text, language="spanish")
        tokens = [t.lower() for t in raw_toks if RE_CLEAN_WORDS.fullmatch(t)]
    except Exception:
        tokens = [m.group(0).lower() for m in RE_CLEAN_WORDS.finditer(text)]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in SPANISH_STOPWORDS and len(t) > 1]
    return tokens


def clean_policy_text(text: str) -> str:
    """
    Pipeline explícito de limpieza textual:
    1. Elimina encabezados Markdown repetitivos y URLs.
    2. Conserva contenido matemático quitando delimitadores $.
    3. Normaliza a minúsculas.
    4. Elimina signos y caracteres especiales innecesarios.
    5. Colapsa espacios múltiples.
    """
    cleaned = RE_URLS.sub(" ", text)
    cleaned = RE_MARKDOWN_HEADERS.sub("", cleaned)
    cleaned = RE_LATEX_BLOCKS.sub(r" \1 ", cleaned)
    cleaned = RE_MARKDOWN_DECOR.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = RE_NON_ALNUM_ES.sub(" ", cleaned)
    cleaned = RE_MULTI_SPACE.sub(" ", cleaned).strip()
    return cleaned


def split_document_into_rules(doc_text: str, policy_file: str) -> list[tuple[str, str, str]]:
    """Divide un archivo de política en secciones por encabezado `## Regla XX`."""
    matches = list(RE_RULE_HEADER.finditer(doc_text))
    if not matches:
        return [("GENERAL", policy_file, doc_text.strip())]

    sections: list[tuple[str, str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(doc_text)
        section_text = doc_text[start:end].strip()
        title = match.group(1).strip()
        rule_id_match = re.search(r"Regla\s+[0-9A-Z]+", title)
        rule_id = rule_id_match.group(0) if rule_id_match else f"SEC_{idx + 1}"
        sections.append((rule_id, title, section_text))
    return sections


def segment_into_windows(tokens: list[str], window_size_k: int = 80, overlap: int = 16) -> list[list[str]]:
    """Segmenta una secuencia de tokens en ventanas controladas de tamaño K con solapamiento."""
    if window_size_k <= 0:
        raise ValueError("window_size_k debe ser mayor que 0")
    if overlap < 0 or overlap >= window_size_k:
        raise ValueError("overlap debe estar en [0, window_size_k - 1]")

    if len(tokens) <= window_size_k:
        return [tokens] if tokens else []

    step = window_size_k - overlap
    windows: list[list[str]] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + window_size_k]
        if window:
            windows.append(window)
        if start + window_size_k >= len(tokens):
            break
    return windows


def compute_zipf_table(tokens: list[str], top_n: int = 30) -> list[dict[str, Any]]:
    """
    Calcula la tabla empírica de la Ley de Zipf:
    frecuencia f(r) ≈ C / r  =>  r * f(r) ≈ constante.
    """
    counts = Counter(tokens)
    total = max(1, len(tokens))
    most_common = counts.most_common(top_n)
    max_freq = most_common[0][1] if most_common else 1

    rows: list[dict[str, Any]] = []
    for rank, (token, freq) in enumerate(most_common, start=1):
        theoretical_zipf = max_freq / rank
        rows.append(
            {
                "rank": rank,
                "token": token,
                "frequency": freq,
                "probability": round(freq / total, 5),
                "zipf_product_r_x_f": rank * freq,
                "zipf_theoretical_f": round(theoretical_zipf, 2),
                "log_rank": round(math.log10(rank), 4),
                "log_freq": round(math.log10(freq), 4),
            }
        )
    return rows


class BankingCorpusPipeline:
    """Pipeline completo de ingesta, limpieza, análisis Zipf y chunking del corpus bancario."""

    def __init__(self, policies_dir: str | Path, window_size_k: int = 90, overlap: int = 15) -> None:
        self.policies_dir = Path(policies_dir)
        self.window_size_k = window_size_k
        self.overlap = overlap
        self.raw_documents: dict[str, str] = {}
        self.chunks: list[PolicyChunk] = []
        self.stats: CorpusStats | None = None

    def run(self) -> tuple[list[PolicyChunk], CorpusStats]:
        policy_files = sorted(self.policies_dir.glob("*.md"))
        if not policy_files:
            raise FileNotFoundError(f"No se encontraron archivos .md en {self.policies_dir}")

        raw_all_parts: list[str] = []
        clean_all_parts: list[str] = []
        chunks: list[PolicyChunk] = []

        for path in policy_files:
            raw_text = path.read_text(encoding="utf-8")
            self.raw_documents[path.name] = raw_text
            raw_all_parts.append(raw_text)

            sections = split_document_into_rules(raw_text, path.name)
            for rule_id, rule_title, section_raw in sections:
                section_clean = clean_policy_text(section_raw)
                clean_all_parts.append(section_clean)
                words = section_clean.split()
                windows = segment_into_windows(words, self.window_size_k, self.overlap)
                for w_idx, win_tokens in enumerate(windows):
                    chunk_text = " ".join(win_tokens)
                    chunk_id = f"{path.stem}::{rule_id.replace(' ', '_')}::w{w_idx + 1}"
                    chunks.append(
                        PolicyChunk(
                            chunk_id=chunk_id,
                            policy_file=path.name,
                            rule_id=rule_id,
                            rule_title=rule_title,
                            raw_text=section_raw,
                            clean_text=chunk_text,
                            token_count=len(win_tokens),
                        )
                    )

        raw_joined = "\n".join(raw_all_parts)
        clean_joined = " ".join(clean_all_parts)

        raw_tokens = RE_RAW_TOKENS.findall(raw_joined)
        clean_tokens = tokenize_spanish(clean_joined, remove_stopwords=False)
        content_tokens = tokenize_spanish(clean_joined, remove_stopwords=True)

        raw_chars = len(raw_joined)
        clean_chars = len(clean_joined)
        noise_reduction = round(((raw_chars - clean_chars) / max(1, raw_chars)) * 100.0, 2)

        top_content = [
            {"token": tok, "count": cnt}
            for tok, cnt in Counter(content_tokens).most_common(20)
        ]
        zipf_sample = compute_zipf_table(clean_tokens, top_n=30)

        self.chunks = chunks
        self.stats = CorpusStats(
            num_documents=len(policy_files),
            num_chunks=len(chunks),
            window_size_k=self.window_size_k,
            raw_char_count=raw_chars,
            clean_char_count=clean_chars,
            noise_reduction_pct=noise_reduction,
            raw_token_count=len(raw_tokens),
            clean_token_count=len(clean_tokens),
            raw_vocab_size=len(set(raw_tokens)),
            clean_vocab_size=len(set(clean_tokens)),
            content_vocab_size=len(set(content_tokens)),
            top_tokens=top_content,
            zipf_sample=zipf_sample,
        )
        return self.chunks, self.stats

    def save_report(self, output_path: str | Path) -> Path:
        if self.stats is None:
            self.run()
        assert self.stats is not None
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self.stats), ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def plot_zipf_curve(self, output_image_path: str | Path) -> Path:
        """Genera la gráfica log-log de la Ley de Zipf para la Evidencia 1."""
        import matplotlib.pyplot as plt

        if self.stats is None:
            self.run()
        assert self.stats is not None

        ranks = [row["rank"] for row in self.stats.zipf_sample]
        freqs = [row["frequency"] for row in self.stats.zipf_sample]
        theo = [row["zipf_theoretical_f"] for row in self.stats.zipf_sample]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.loglog(ranks, freqs, marker="o", linewidth=2, label="Corpus Bancario Limpio (Empírico)")
        ax.loglog(ranks, theo, linestyle="--", linewidth=1.8, label="Ley de Zipf Teórica (f = C / r)")
        ax.set_title("Evidencia 1: Distribución de Frecuencias vs. Ley de Zipf (Corpus Normativo)")
        ax.set_xlabel("Rango del Token (log r)")
        ax.set_ylabel("Frecuencia (log f)")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)
        ax.legend()

        out = Path(output_image_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    pipeline = BankingCorpusPipeline(base / "data" / "policies", window_size_k=90, overlap=15)
    chunks, stats = pipeline.run()
    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))
