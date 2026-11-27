# GELM-PayProof-AI — Hybrid Generative AI Platform for Banking, Payroll Governance & Risk

> **Language / Idioma:** 🇪🇸 **[Español (`README.md`)](README.md)** · 🇺🇸 **English** (`README.en.md`)

A production-style **Hybrid Generative AI** platform built on top of the open-source *FinAegis Core Banking Prototype* and implemented inside [`ai-service/`](ai-service/README.md). It enables teams to **query, audit, role-safely edit, and receive strategic HR/financial advice** in natural language over arbitrary payroll or banking CSV files, combining **Transformer Encoder RAG**, **custom PEFT LoRA Fine-Tuning**, a **from-scratch PyTorch Neural Network (`CreditRiskMLP`)**, a **temperature-controlled Generative Decoder ($\tau$)**, **Multimodal Visual Verification (`Qwen2-VL`)**, **safe read-only in-memory SQL**, and **SHA-256 Neo4j AuraDB GraphRAG auditing**.

---

## Table of Contents

1. [Practical Problem & Why Generative AI](#1-practical-problem--why-generative-ai)
2. [Project Scaffolding & Directory Structure](#2-project-scaffolding--directory-structure)
3. [Visual Evidence (Google Colab Training & Live Neo4j AuraDB)](#3-visual-evidence-google-colab-training--live-neo4j-auradb)
4. [Step-by-Step Local Execution with Docker](#4-step-by-step-local-execution-with-docker)
5. [Step-by-Step Training in Google Colab (T4 GPU)](#5-step-by-step-training-in-google-colab-t4-gpu)
6. [Running the Automated Test Suite (`pytest`)](#6-running-the-automated-test-suite-pytest)
7. [Quantitative Results & Honest Limitations](#7-quantitative-results--honest-limitations)
8. [Quick Technical Glossary](#8-quick-technical-glossary)
9. [Official References & Sources](#9-official-references--sources)

---

## 1. Practical Problem & Why Generative AI

In real-world banking and payroll operations, analysts constantly work with heterogeneous CSV exports (scrambled column orders, report preambles like `"Generado automáticamente"`, `;` or `,` delimiters, mixed currency formats like `$ 5.850.000` or `4500`) where they need to filter records, apply authorized edits, prevent social-engineering/exfiltration attacks, and obtain staffing/hiring recommendations.

- **Traditional CRUD software:** rigid schemas, cannot understand natural-language typos or spoken numbers (`"less than 4 million"`), does not cite compliance policies, and cannot synthesize executive recommendations.
- **Pure Generative LLM (Model 4A in our console):** hallucinates salaries and rules, truncates when rewriting large tables (2,800+ rows), and is vulnerable to prompt injection.
- **Hybrid Architecture — GELM-PayProof-AI (Model 4B):** fuses **RAG + Custom LoRA Governance Classifier + Safe Data/SQL/Advisory Tools + Temperature-controlled Decoder ($\tau$) + Neo4j SHA-256 GraphRAG**, delivering exact arithmetic on real CSV rows, **Human-in-the-Loop (HITL)** role governance, and cryptographic auditability.

---

## 2. Project Scaffolding & Directory Structure

```text
GELM-PayProof-AI/
├── README.md                                  # Main documentation in Spanish (index, evidences, glossary & references)
├── README.en.md                               # Full English documentation mirror
├── README_V2.md                               # Hybrid architecture technical proposal
├── ACTUALIZACION_DE_PROPUESTA.md              # Execution plan and course evidence mapping
├── LICENSE                                    # Apache-2.0 License
├── .gitignore                                 # Protects secrets (.env, Neo4j-*.txt) and heavy weights
└── ai-service/                                # Self-contained Hybrid Generative AI microservice
    ├── README.md                              # Deep technical guide, REST API, metrics, limitations & glossary
    ├── Dockerfile                             # Reproducible Python 3.11 + PyTorch + Transformers v5 image
    ├── docker-compose.yml                     # Local orchestration with live volumes & persistent HF cache
    ├── requirements.txt                       # Pinned Python dependencies
    ├── pytest.ini                             # Pytest configuration
    ├── .env.example                           # Environment variables template (no secrets)
    ├── .dockerignore                          # Docker build exclusions
    ├── .gitignore                             # Local ignore rules (artifacts/, .env)
    ├── app/                                   # FastAPI microservice (10 decoupled modules)
    │   ├── __init__.py
    │   ├── main.py                            # REST orchestrator, Light/Dark web UI & shared-backbone RAM cache
    │   ├── corpus_pipeline.py                 # Regex/NLTK cleaning, |V| vocabulary, K-windowing & Zipf's Law
    │   ├── rag_engine.py                      # multilingual-e5-small Encoder, (N,K,L) tensors & cosine similarity
    │   ├── credit_mlp.py                      # From-scratch PyTorch nn.Module (12->32->16->1, Sigmoid, Rule 6C)
    │   ├── kev_classifier.py                  # SecureDBMultiHeadLoRA + T calibration + p<0.85 escalation rule
    │   ├── llm_explainer.py                   # Qwen2.5 Decoder (Softmax tau), Advisor mode & generate_batch
    │   ├── kev_vision.py                      # Scaled Dot-Product Attention (Q,K,V) + Qwen2-VL receipt check
    │   ├── csv_workspace.py                   # Arbitrary CSV manager (preambles, ;/,, typos, HITL, Save vs Original)
    │   ├── csv_advisor.py                     # Strategic HR/hiring advisor (Area × City, anomalies) + safe SQLite SELECT
    │   └── neo4j_monitor.py                   # SHA-256 Neo4j AuraDB auditing + bidirectional GraphRAG + Cypher export
    ├── training/                              # Reproducible dataset generation & training scripts
    │   ├── generate_dataset.py                # Balanced SecureDB + PayProof dataset (1,320 samples, 6 classes x 220)
    │   ├── generate_credit_dataset.py         # Synthetic credit dataset (1,000 balanced applications)
    │   ├── train_credit_mlp.py                # From-scratch PyTorch training + alpha sensitivity + BCE plot
    │   └── train_kev_lora.py                  # T4 GPU LoRA fine-tuning (peft) + L-BFGS calibration + ECE/Brier
    ├── notebooks/
    │   └── GELM_PayProof_AI_Colab_Master.ipynb  # End-to-end Google Colab T4 GPU notebook (Steps 0 to 9)
    ├── data/
    │   ├── empleados_demo.csv                 # Initial employee CSV with scrambled columns
    │   ├── risk_dataset.jsonl                 # Consolidated SecureDB dataset (+ train/val/test.jsonl & stats)
    │   ├── credit/                            # Credit JSONL dataset (+ ejemplo_clientes.csv)
    │   └── policies/                          # 7 Markdown compliance policies (01..07 SecureDB, KYC/AML, MCP, PayProof)
    ├── docs/
    │   └── evidencias/                        # 7 verified Colab training & live Neo4j AuraDB screenshots
    ├── artifacts/                             # Trained Colab checkpoints (git-ignored due to binary size)
    │   ├── credit_mlp.pt                      # Trained PyTorch checkpoint
    │   └── kev_lora_securedb/                 # Trained LoRA adapter (adapter_model.safetensors + decision_heads.pt)
    └── tests/                                 # 10 automated pytest suites
        ├── test_corpus_pipeline.py
        ├── test_rag_cosine.py
        ├── test_credit_mlp.py
        ├── test_kev_classifier.py
        ├── test_temperature_softmax.py
        ├── test_kev_vision.py
        ├── test_neo4j_monitor.py
        ├── test_csv_workspace.py
        ├── test_csv_advisor.py
        └── test_api_main.py
```

### Quick Access Map

| Component | Path | Description |
|---|---|---|
| **Full Technical Documentation (Spanish)** | [`ai-service/README.md`](ai-service/README.md) | Deep architecture, REST endpoints, complete metrics, limitations, and 17-term glossary. |
| **Hybrid Proposal & Execution Plan** | [`README_V2.md`](README_V2.md) · [`ACTUALIZACION_DE_PROPUESTA.md`](ACTUALIZACION_DE_PROPUESTA.md) | Conceptual architecture design and course evidence alignment. |
| **Master Google Colab Notebook (T4 GPU)** | [`ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb`](ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb) | End-to-end reproducible training (Zipf, PyTorch MLP, RAG, 1,320-sample LoRA, $\tau$, `Qwen2-VL`, Neo4j, `artifacts.zip`). |
| **FastAPI Orchestrator & Web Console** | [`ai-service/app/main.py`](ai-service/app/main.py) · [`ai-service/docker-compose.yml`](ai-service/docker-compose.yml) | Light/Dark web UI at `http://localhost:8001/` with side-by-side 5-model comparison, arbitrary CSV upload, and live RAG policy upload. |
| **Dynamic CSV Engine, Strategic Advisor & Safe SQL** | [`ai-service/app/csv_workspace.py`](ai-service/app/csv_workspace.py) · [`ai-service/app/csv_advisor.py`](ai-service/app/csv_advisor.py) | Typo-tolerant natural-language filters, Save vs. Original controls, full downloadable preview, `Area × City` hiring matrix, and read-only SQLite `SELECT`. |
| **Automated Tests (`pytest` — 10 suites)** | [`ai-service/tests/`](ai-service/tests/) | Unit and integration tests across all AI modules, FastAPI, safe SQL, advisor, and Neo4j. |

---

## 3. Visual Evidence (Google Colab Training & Live Neo4j AuraDB)

| Evidence 1: Normative Corpus & Zipf's Law | Evidence 2: PyTorch Training (`CreditRiskMLP` · $\alpha$ Sensitivity) |
|---|---|
| ![Zipf Law in Colab](ai-service/docs/evidencias/colab_evidencia1_zipf.jpg) | ![PyTorch BCE Training](ai-service/docs/evidencias/colab_evidencia2_pytorch_bce.jpg) |

| Evidence 4: Softmax Temperature ($\tau$) on `Qwen2.5-1.5B` | Step 7: $(Q,K,V)$ Attention & Multimodal `Qwen2-VL` Receipt Check |
|---|---|
| ![Softmax Temperature](ai-service/docs/evidencias/colab_evidencia4_softmax_tau.png) | ![Multimodal Qwen2-VL](ai-service/docs/evidencias/colab_paso7_multimodal_qwen2vl.png) |

| Live Neo4j AuraDB (Full Graph: 48 nodes, 111 relationships) | Live Neo4j AuraDB (Latest 6 Complete Operations) |
|---|---|
| ![Neo4j AuraDB Full Graph](ai-service/docs/evidencias/neo4j_aura_grafo_completo.jpg) | ![Neo4j Latest 6 Operations](ai-service/docs/evidencias/neo4j_aura_ultimas_operaciones.jpg) |

**Labeled Integrated Monitoring Graph (LoRA + PyTorch MLP + Qwen2-VL + RAG Rules with cosine similarity):**

![Neo4j Monitoring Graph](ai-service/docs/evidencias/colab_paso8_grafo_monitoreo.jpg)

---

## 4. Step-by-Step Local Execution with Docker

1. **Clone the repository and enter `ai-service/`:**
   ```bash
   git clone https://github.com/Juank-1030/GELM-PayProof-AI.git
   cd GELM-PayProof-AI/ai-service
   ```
2. **Create your `.env` file from the template** *(add optional Neo4j AuraDB credentials; `.env` is ignored by Git)*:
   ```bash
   # Windows
   copy .env.example .env

   # Linux / macOS
   cp .env.example .env
   ```
3. **Build and launch the Docker service:**
   ```bash
   docker compose up --build -d
   ```
4. **Open the local interfaces:**
   - **Multi-Model Web Console (Light / Dark Mode):** `http://localhost:8001/`
   - **Swagger / OpenAPI Documentation:** `http://localhost:8001/docs`
   - **Live Health & Model Status:** `http://localhost:8001/health`

---

## 5. Step-by-Step Training in Google Colab (T4 GPU)

1. Open [Google Colab](https://colab.research.google.com/) → **`File -> Open notebook -> GitHub`** → `Juank-1030/GELM-PayProof-AI` → select [`ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb`](ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb).
2. Enable GPU acceleration: **`Runtime -> Change runtime type -> T4 GPU`**.
3. *(Optional)* Add `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD` under Colab **🔑 Secrets** to log events live into Neo4j AuraDB.
4. Click **`Runtime -> Run all`**. The notebook executes `pytest`, builds all visual evidences, trains `CreditRiskMLP` and the **LoRA** governance adapter over 1,320 balanced samples (~73 s on T4), verifies receipts with `Qwen2-VL`, logs audit trails to Neo4j, and automatically downloads **`artifacts.zip`**.
5. Extract `artifacts.zip` into `ai-service/artifacts/` and recreate Docker via `docker compose up -d --force-recreate`.

---

## 6. Running the Automated Test Suite (`pytest`) & Code Coverage (`84%`)

The project includes **45 automated tests** across **10 test suites** (`ai-service/tests/`) achieving **84% overall code coverage** (`credit_mlp 97%`, `corpus_pipeline 94%`, `csv_advisor 92%`, `csv_workspace 89%`, `main 85%`, `kev_classifier 78%`, `rag_engine 77%`, `neo4j_monitor 74%`, `kev_vision 72%`).

### How to run tests with line-by-line coverage

**Option A — Inside Docker (recommended, no host Python required):**
```bash
cd ai-service
docker compose up -d
docker compose exec ai-service pytest -v --cov=app --cov-report=term-missing
```
*(If reusing an older container image built before `pytest-cov` was added, run once: `docker compose exec ai-service pip install -q pytest-cov`).*

**Option B — Local Python 3.11+ or Google Colab:**
```bash
cd ai-service
pip install -q -r requirements.txt
pytest -v --cov=app --cov-report=term-missing
```

### Verified Test & Coverage Evidence (`45 passed · 84% coverage`)

| Test Execution (`45 passed`, part 1) | Final Result & Coverage Breakdown (`84% TOTAL`) |
|---|---|
| ![Pytest 45 Passed Part 1](ai-service/docs/evidencias/pytest_45_passed_parte1.jpg) | ![Pytest Coverage 84%](ai-service/docs/evidencias/pytest_45_passed_cobertura_84.jpg) |

---

## 7. Quantitative Results & Honest Limitations

- **Corpus & Zipf's Law:** 7 policy documents (`46` chunks with window $K=90$, `-13.13%` noise reduction, vocabulary compacted `1,451 -> 930` tokens).
- **From-Scratch PyTorch `CreditRiskMLP`:** optimal convergence at $\alpha = 0.1$ (`test BCE Loss = 0.00123`, `Accuracy = 1.00`, `ROC-AUC = 1.00` on 100 test applications).
- **LoRA Governance Classifier (`Qwen2.5-0.5B-Instruct` + PEFT):** `2,177,040` trainable parameters (`0.439%`), loss `4.27515 -> 0.00049` in `73.36 s` (T4 GPU), `100%` test accuracy across `132` stratified cases (`22` per class), `ECE = 0.0001`, GPU latency `10.28 ms/sample`.
- **Local CPU Latency Optimization:** shared `bfloat16` backbone (`PeftModel.disable_adapter()`) eliminating ~24 s disk reload thrashing + batched decoding (`generate_batch`), slashing response time from `~66.7 s` to `<10 s` (and `<0.5 s` in `fast_instant` mode).
- **Documented Real-System Limitations:**
  1. `1.00` test metrics occur on controlled synthetic splits; early real-world colloquial tests revealed out-of-distribution (OOD) false positives (e.g., mapping *"employees"* to `4_critico`), mitigated by expanding colloquial/typo training data and neuro-symbolic reconciliation, though real human-labeled production datasets remain necessary at scale.
  2. Running `Qwen2.5-0.5B-Instruct` locally on CPU keeps memory under ~1.5 GB RAM, yet **Model 4A (Pure LLM)** clearly exhibits hallucinations without RAG/CSV grounding; larger quantized models (`1.5B–7B`) yield richer prose.
  3. Autoregressive CPU decoding remains memory-bandwidth bound (~4–9 s vs. `<1 s` on T4 GPU).
  4. `Qwen2-VL-2B-Instruct` runs on Colab T4 GPU while the local CPU container uses the structural Rule 3C fallback; active CSV edits persist in session memory with instant UTF-8 BOM CSV export and permanent Neo4j auditing.

---

## 8. Quick Technical Glossary

- **RAG (Retrieval-Augmented Generation):** semantic policy retrieval via dense embeddings (`intfloat/multilingual-e5-small`) and explicit cosine similarity before generation.
- **LoRA / PEFT:** Low-Rank Adaptation freezing the base LLM while fine-tuning only `0.44%` of weights (`r=16, α=32`) plus 4 structured decision heads.
- **Temperature Scaling ($T$) & $p_{\max} < 0.85$ Rule:** post-training L-BFGS logit calibration minimizing NLL/ECE, paired with automatic risk escalation when top confidence falls below 85%.
- **Softmax Temperature ($\tau$):** $P(x_i)=e^{x_i/\tau}/\sum_k e^{x_k/\tau}$ controlling deterministic banking outputs ($\tau=0.15$) vs. exploratory variability ($\tau=1.10$).
- **HITL (Human-in-the-Loop):** holds unauthorized or Level-4 critical edits in a pending queue until an authorized approver signs off with a mandatory $\ge 10$-character justification.
- **GraphRAG (Neo4j + SHA-256):** bidirectional graph monitoring logging every operation with a 64-char SHA-256 hash and allowing the LLM to query live audit statistics.
- **Safe Read-Only SQL (`SELECT`):** in-memory SQLite sandbox enabling `Top N`, net salary (`base + bonus - deductions`), and `Area × City` analytics while rejecting destructive SQL (`403`).

---

## 9. Official References & Sources

### AI Models & Libraries (Hugging Face)
- **Qwen2.5-0.5B-Instruct (LoRA Backbone + Local Decoder):** [https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Qwen2.5-1.5B-Instruct (Colab $\tau$ Experiment Decoder):** [https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Multilingual-E5-Small (RAG Transformer Encoder):** [https://huggingface.co/intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- **Qwen2-VL-2B-Instruct (Vision-Language Multimodal Model):** [https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
- **Hugging Face Transformers & PEFT Documentation:** [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers) · [https://huggingface.co/docs/peft](https://huggingface.co/docs/peft)

### Frameworks, Databases & Infrastructure
- **PyTorch Official Documentation:** [https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)
- **Neo4j AuraDB & Python Driver:** [https://neo4j.com/cloud/platform/aura-graph-database/](https://neo4j.com/cloud/platform/aura-graph-database/) · [https://neo4j.com/docs/python-manual/current/](https://neo4j.com/docs/python-manual/current/)
- **FastAPI Framework:** [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- **Docker & Docker Compose:** [https://docs.docker.com/compose/](https://docs.docker.com/compose/)
- **Google Colaboratory (T4 GPU):** [https://colab.research.google.com/](https://colab.research.google.com/)
- **Python `sqlite3` Standard Library:** [https://docs.python.org/3/library/sqlite3.html](https://docs.python.org/3/library/sqlite3.html)
- **NLTK (Natural Language Toolkit):** [https://www.nltk.org/](https://www.nltk.org/)
- **Base Core Banking Prototype (FinAegis Laravel):** [https://github.com/FinAegis/core-banking-prototype-laravel](https://github.com/FinAegis/core-banking-prototype-laravel)

### Foundational Academic Papers
- Vaswani et al. (2017). *Attention Is All You Need* (Transformer & Scaled Dot-Product Attention): [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*: [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: [https://arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
- Guo et al. (2017). *On Calibration of Modern Neural Networks* (Temperature Scaling & ECE): [https://arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599)
- Wang et al. (2024). *Multilingual E5 Text Embeddings*: [https://arxiv.org/abs/2402.05672](https://arxiv.org/abs/2402.05672)
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*.
