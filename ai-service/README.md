# GELM-PayProof-AI — Microservicio de IA Híbrida (`ai-service/`)

Módulo de Inteligencia Artificial Híbrida (**Preprocesamiento de Corpus + RAG Encoder/Coseno + Red Neuronal Crediticia en PyTorch `nn.Module` + Sistema 1 Kev LoRA + Decoder con Temperatura $\tau$ + Multimodal `KevImage`**) integrado con el Core Banking Prototype en Laravel (`app/Domain/AI/`).

## Estructura del Módulo

```text
ai-service/
├── app/                         # Microservicio FastAPI (5 módulos desacoplados)
│   ├── __init__.py
│   ├── main.py                  # Orquestador REST (/v1/corpus/*, /v1/rag/*, /v1/credit/*, /v1/systemone, /v1/analyze-operation)
│   ├── corpus_pipeline.py       # Limpieza Regex/NLTK, vocabulario, Ley de Zipf y chunking K
│   ├── rag_engine.py            # Encoder (multilingual-e5) + tensores (N,K,L) + similitud del coseno
│   ├── credit_mlp.py            # Red neuronal propia PyTorch (nn.Module, nn.Linear, Sigmoid, BCE)
│   ├── kev_classifier.py        # Sistema 1 Kev LoRA + Pointer Head + calibración T (SecureDB)
│   ├── kev_vision.py            # Módulo multimodal KevImage (Qwen3_5VisionModel zero-shot)
│   └── llm_explainer.py         # Decoder Transformers v5 con control explícito de temperatura τ
├── training/                    # Generación de datasets, entrenamiento y evidencias
│   ├── generate_dataset.py      # Dataset SecureDB (1,020 ejemplos JSONL)
│   ├── generate_credit_dataset.py # Dataset crediticio Core Banking (1,000 ejemplos JSONL)
│   ├── train_credit_mlp.py      # Entrenamiento PyTorch desde cero + sensibilidad α + curva BCE
│   ├── train_kev_lora.py        # Fine-tuning LoRA de Kev + calibración T (Colab/Kaggle T4)
│   └── evaluate_model.py        # Métricas, matriz de confusión, Zipf y experimento de temperatura τ
├── data/
│   ├── policies/                # 6 documentos normativos para RAG (SecureDB, KYC/AML, MCP y Crédito)
│   ├── credit/                  # Dataset crediticio JSONL (1,000 registros + splits train/val/test)
│   ├── risk_dataset.jsonl       # Dataset consolidado SecureDB (1,020 registros)
│   ├── train.jsonl / val.jsonl / test.jsonl
│   └── dataset_stats.json
└── requirements.txt             # Dependencias compatibles con PyTorch y Transformers v5
```

## Estado de Avance por Fases

- [x] **Fase 1 (Base Normativa + Datasets JSONL Duales):**
  - 6 políticas RAG en `data/policies/` (SecureDB, Modificadores, KYC/AML, Herramientas MCP, Acciones Prohibidas y Política Crediticia).
  - Dataset SecureDB (`risk_dataset.jsonl`: 1,020 ejemplos balanceados + splits 80/10/10).
  - Dataset Crediticio para PyTorch (`data/credit/credit_risk_dataset.jsonl`: 1,000 ejemplos balanceados + splits 80/10/10).
- [ ] **Fase 2 (Preprocesamiento de Corpus + Red Neuronal PyTorch + Kev LoRA):**
  - Pipeline de limpieza, vocabulario y Ley de Zipf (`corpus_pipeline.py`).
  - Entrenamiento `CreditRiskMLP(nn.Module)` con curva BCE y sensibilidad a $\alpha$.
  - Fine-tuning LoRA de Kev + calibración $T$ en Colab/Kaggle T4.
- [ ] **Fase 3 (Microservicio FastAPI Completo + Integración Laravel):**
  - `rag_engine.py`, `llm_explainer.py` (con control explícito de $\tau$), `kev_vision.py`, `main.py` y `KevRiskProvider.php`.
- [ ] **Fase 4 (4 Evidencias Medibles, Pruebas Integrales y Video):**
  - Reporte Corpus/Zipf, curva BCE ($\alpha$), tabla de similitud del coseno, experimento de temperatura ($\tau$) y demo de los 4 escenarios.

## Regenerar los Datasets

```bash
python training/generate_dataset.py --output-dir data --seed 42
python training/generate_credit_dataset.py --output-dir data/credit --seed 42
```
