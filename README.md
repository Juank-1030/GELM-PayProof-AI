# GELM-PayProof-AI — Plataforma de Gobernanza, Nómina y Riesgo con IA Generativa Híbrida

> **Idioma / Language:** 🇪🇸 **Español** (`README.md`) · 🇺🇸 **[English (`README.en.md`)](README.en.md)**

Sistema funcional de **Inteligencia Artificial Generativa Híbrida** construido sobre el prototipo bancario abierto *FinAegis Core Banking Prototype* e implementado en [`ai-service/`](ai-service/README.md). Permite **consultar, auditar, editar con control de roles y obtener consejos estratégicos** en lenguaje natural sobre cualquier archivo CSV de nómina o banca, integrando **RAG con Transformer Encoder**, **Fine-Tuning LoRA propio (`peft`)**, **Red Neuronal PyTorch desde cero (`CreditRiskMLP`)**, **LLM Generativo Decoder con control de temperatura ($\tau$)**, **Módulo Multimodal (`Qwen2-VL`)**, **SQL seguro en memoria** y **GraphRAG / Auditoría SHA-256 en Neo4j AuraDB**.

---

## Índice de Navegación

1. [Problema Práctico y Valor de la IA Generativa](#1-problema-práctico-y-valor-de-la-ia-generativa)
2. [Scaffolding y Estructura Completa del Proyecto](#2-scaffolding-y-estructura-completa-del-proyecto)
3. [Evidencias Visuales (Entrenamiento en Colab y Neo4j AuraDB)](#3-evidencias-visuales-entrenamiento-en-colab-y-neo4j-auradb)
4. [Inicio Rápido Local con Docker (Paso a Paso)](#4-inicio-rápido-local-con-docker-paso-a-paso)
5. [Entrenamiento Completo en Google Colab (GPU T4)](#5-entrenamiento-completo-en-google-colab-gpu-t4)
6. [Ejecución de Pruebas Automatizadas (`pytest`)](#6-ejecución-de-pruebas-automatizadas-pytest)
7. [Resumen de Resultados y Limitaciones](#7-resumen-de-resultados-y-limitaciones)
8. [Glosario Rápido](#8-glosario-rápido)
9. [Referencias Oficiales y Fuentes del Proyecto](#9-referencias-oficiales-y-fuentes-del-proyecto)

---

## 1. Problema Práctico y Valor de la IA Generativa

En operaciones financieras y de nómina, los equipos reciben archivos CSV heterogéneos (columnas desordenadas, preámbulos como `"Generado automáticamente"`, delimitadores `;` o `,`, formatos monetarios variados) sobre los que deben consultar, modificar datos sensibles y tomar decisiones de contratación o presupuesto.

- **Solución tradicional (CRUD rígido):** exige formatos fijos, no interpreta lenguaje natural con errores tipográficos ni cantidades escritas en palabras (`"menor a 4 millones"`), no fundamenta decisiones en políticas normativas y no genera consejos ejecutivos.
- **Solo un LLM generativo (Modelo 4A en nuestra consola):** alucina cifras y reglas, no puede reescribir un CSV de 2.800 filas sin truncarse y es vulnerable a *prompt injection*.
- **Nuestra solución híbrida — GELM-PayProof-AI (Modelo 4B):** combina **RAG + Clasificador LoRA propio + Herramientas seguras (CSV/SQLite/Consejero) + Decoder controlado por temperatura ($\tau$) + Neo4j SHA-256**, logrando precisión exacta en los datos, gobernanza por roles (**Human-in-the-Loop**) y trazabilidad auditable.

---

## 2. Scaffolding y Estructura Completa del Proyecto

```text
GELM-PayProof-AI/
├── README.md                                  # Documentación principal en español (índice, evidencias, glosario y referencias)
├── README.en.md                               # Versión completa en inglés
├── README_V2.md                               # Propuesta técnica de la arquitectura híbrida
├── ACTUALIZACION_DE_PROPUESTA.md              # Plan de ejecución y mapeo con evidencias del curso
├── LICENSE                                    # Licencia Apache-2.0
├── .gitignore                                 # Protección de secretos (.env, Neo4j-*.txt) y pesos pesados
└── ai-service/                                # Microservicio funcional de IA Generativa Híbrida (autocontenido)
    ├── README.md                              # Guía técnica detallada, endpoints REST, métricas, limitaciones y glosario
    ├── Dockerfile                             # Imagen reproducible Python 3.11 + PyTorch + Transformers v5
    ├── docker-compose.yml                     # Orquestación local con volúmenes en vivo y caché Hugging Face
    ├── requirements.txt                       # Dependencias fijadas
    ├── pytest.ini                             # Configuración de pruebas automatizadas
    ├── .env.example                           # Plantilla de variables de entorno (sin credenciales)
    ├── .dockerignore                          # Exclusiones de contexto Docker
    ├── .gitignore                             # Reglas locales de ignorado (artifacts/, .env)
    ├── app/                                   # Módulos del microservicio FastAPI (10 módulos desacoplados)
    │   ├── __init__.py
    │   ├── main.py                            # Orquestador REST, consola web Light/Dark y backbone compartido en RAM
    │   ├── corpus_pipeline.py                 # Limpieza Regex/NLTK, vocabulario |V|, ventana K y Ley de Zipf
    │   ├── rag_engine.py                      # Encoder multilingual-e5-small, tensores (N,K,L) y similitud del coseno
    │   ├── credit_mlp.py                      # Red neuronal PyTorch nn.Module (12->32->16->1, Sigmoid, Regla 6C)
    │   ├── kev_classifier.py                  # Clasificador SecureDBMultiHeadLoRA + calibración T + regla p<0.85
    │   ├── llm_explainer.py                   # Decoder Qwen2.5 (Softmax tau), modo Asesor y generate_batch
    │   ├── kev_vision.py                      # Atención Q,K,V + validación visual multimodal Qwen2-VL
    │   ├── csv_workspace.py                   # Gestor CSV libre (preámbulos, ;/,, typos, HITL, Guardar vs. Original)
    │   ├── csv_advisor.py                     # Consejos estratégicos (Área × Ciudad, contratación, anomalías) + SQLite SELECT
    │   └── neo4j_monitor.py                   # Auditoría SHA-256 en Neo4j AuraDB + GraphRAG bidireccional + export Cypher
    ├── training/                              # Generación de datasets y entrenamiento reproducible
    │   ├── generate_dataset.py                # Dataset balanceado SecureDB + PayProof (1.320 casos, 6 clases x 220)
    │   ├── generate_credit_dataset.py         # Dataset crediticio sintético (1.000 solicitudes balanceadas)
    │   ├── train_credit_mlp.py                # Entrenamiento desde cero en PyTorch + sensibilidad α + curva BCE
    │   └── train_kev_lora.py                  # Fine-tuning LoRA (peft) en GPU T4 + calibración L-BFGS + ECE/Brier
    ├── notebooks/
    │   └── GELM_PayProof_AI_Colab_Master.ipynb  # Notebook maestro ejecutable en Google Colab GPU T4 (Pasos 0 al 9)
    ├── data/
    │   ├── empleados_demo.csv                 # CSV inicial de empleados con columnas desordenadas
    │   ├── risk_dataset.jsonl                 # Dataset consolidado SecureDB (+ train/val/test.jsonl y dataset_stats.json)
    │   ├── credit/                            # Dataset crediticio JSONL (+ ejemplo_clientes.csv)
    │   └── policies/                          # 7 políticas normativas Markdown (01..07 SecureDB, KYC/AML, MCP, Crédito, PayProof)
    ├── docs/
    │   └── evidencias/                        # 7 capturas reales del entrenamiento en Colab y Neo4j AuraDB
    ├── artifacts/                             # Pesos entrenados descargados de Colab (ignorados en Git por tamaño)
    │   ├── credit_mlp.pt                      # Checkpoint PyTorch entrenado
    │   └── kev_lora_securedb/                 # Adaptador LoRA (adapter_model.safetensors + decision_heads.pt + métricas)
    └── tests/                                 # 10 suites automatizadas con pytest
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

### Mapa Rápido de Accesos

| Componente | Ruta | Descripción |
|---|---|---|
| **Documentación técnica completa y glosario extendido** | [`ai-service/README.md`](ai-service/README.md) | Arquitectura detallada, endpoints REST, tabla de métricas, limitaciones y glosario completo. |
| **Propuesta y actualización de arquitectura** | [`README_V2.md`](README_V2.md) · [`ACTUALIZACION_DE_PROPUESTA.md`](ACTUALIZACION_DE_PROPUESTA.md) | Diseño conceptual del sistema híbrido y alineación con evidencias del curso. |
| **Notebook Maestro de Google Colab (GPU T4)** | [`ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb`](ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb) | Entrenamiento reproducible end-to-end (Zipf, PyTorch MLP, RAG, LoRA 1.320 casos, $\tau$, `Qwen2-VL`, Neo4j y `artifacts.zip`). |
| **Consola Web y Orquestador FastAPI** | [`ai-service/app/main.py`](ai-service/app/main.py) · [`ai-service/docker-compose.yml`](ai-service/docker-compose.yml) | Consola Light/Dark en `http://localhost:8001/` con 5 vistas comparables, carga libre de CSV y subida de políticas RAG. |
| **Motor CSV, Consejos de Contratación y SQL Seguro** | [`ai-service/app/csv_workspace.py`](ai-service/app/csv_workspace.py) · [`ai-service/app/csv_advisor.py`](ai-service/app/csv_advisor.py) | Filtros tolerantes a typos, control Guardar vs. Original, vista previa del CSV descargable, matriz `Área × Ciudad` y SQLite `SELECT`. |
| **Pruebas Automatizadas (`pytest` — 10 suites)** | [`ai-service/tests/`](ai-service/tests/) | Validación integral de modelos, API FastAPI, SQL seguro, consejos y Neo4j. |

---

## 3. Evidencias Visuales (Entrenamiento en Colab y Neo4j AuraDB)

| Evidencia 1: Corpus Normativo y Ley de Zipf | Evidencia 2: Entrenamiento PyTorch (`CreditRiskMLP` · Sensibilidad $\alpha$) |
|---|---|
| ![Ley de Zipf en Colab](ai-service/docs/evidencias/colab_evidencia1_zipf.jpg) | ![Entrenamiento PyTorch BCE](ai-service/docs/evidencias/colab_evidencia2_pytorch_bce.jpg) |

| Evidencia 4: Temperatura ($\tau$) en Softmax (`Qwen2.5-1.5B`) | Paso 7: Atención $(Q,K,V)$ y Validación Multimodal (`Qwen2-VL`) |
|---|---|
| ![Softmax Temperatura](ai-service/docs/evidencias/colab_evidencia4_softmax_tau.png) | ![Multimodal Qwen2-VL](ai-service/docs/evidencias/colab_paso7_multimodal_qwen2vl.png) |

| Neo4j AuraDB En Vivo (Grafo completo: 48 nodos, 111 relaciones) | Neo4j AuraDB (Últimas 6 operaciones trazadas) |
|---|---|
| ![Neo4j AuraDB Completo](ai-service/docs/evidencias/neo4j_aura_grafo_completo.jpg) | ![Neo4j Últimas 6 Operaciones](ai-service/docs/evidencias/neo4j_aura_ultimas_operaciones.jpg) |

**Grafo etiquetado de los 4 escenarios integrados (LoRA + PyTorch MLP + Qwen2-VL + Reglas RAG con similitud coseno):**

![Grafo de Monitoreo Neo4j](ai-service/docs/evidencias/colab_paso8_grafo_monitoreo.jpg)

---

## 4. Inicio Rápido Local con Docker (Paso a Paso)

1. **Clona el repositorio y entra al microservicio:**
   ```bash
   git clone https://github.com/Juank-1030/GELM-PayProof-AI.git
   cd GELM-PayProof-AI/ai-service
   ```
2. **Crea tu archivo `.env` a partir de la plantilla** *(agrega tus credenciales opcionales de Neo4j AuraDB; `.env` nunca se sube a GitHub)*:
   ```bash
   # Windows (CMD / PowerShell)
   copy .env.example .env

   # Linux / macOS
   cp .env.example .env
   ```
3. **Levanta el contenedor con Docker:**
   ```bash
   docker compose up --build -d
   ```
4. **Abre la consola en tu navegador:**
   - **Consola Web Multi-Modelo (Modo Claro / Oscuro):** `http://localhost:8001/`
   - **Documentación Swagger / OpenAPI:** `http://localhost:8001/docs`
   - **Estado de modelos y Neo4j:** `http://localhost:8001/health`

---

## 5. Entrenamiento Completo en Google Colab (GPU T4)

1. Abre [Google Colab](https://colab.research.google.com/) → **`Archivo -> Abrir cuaderno -> GitHub`** → `Juank-1030/GELM-PayProof-AI` → selecciona [`ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb`](ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb).
2. Activa la aceleración GPU: **`Entorno de ejecución -> Cambiar tipo de entorno de ejecución -> GPU T4`**.
3. *(Opcional)* Agrega `NEO4J_URI`, `NEO4J_USERNAME` y `NEO4J_PASSWORD` en el panel izquierdo **🔑 Secretos** de Colab para escribir en vivo en tu grafo AuraDB.
4. Ejecuta **`Entorno de ejecución -> Ejecutar todas`**. El notebook corre `pytest`, genera las gráficas de las 4 evidencias, entrena `CreditRiskMLP` y el adaptador **LoRA** sobre los `1.320` casos en GPU (~73 s), valida comprobantes con `Qwen2-VL`, registra los escenarios en Neo4j y descarga automáticamente **`artifacts.zip`**.
5. Descomprime `artifacts.zip` en `ai-service/artifacts/` y reinicia Docker con `docker compose up -d --force-recreate`.

---

## 6. Ejecución de Pruebas Automatizadas (`pytest`) y Cobertura (`84%`)

El proyecto incluye **45 pruebas automatizadas** repartidas en **10 suites** (`ai-service/tests/`) alcanzando **84% de cobertura total de código** (`credit_mlp 97%`, `corpus_pipeline 94%`, `csv_advisor 92%`, `csv_workspace 89%`, `main 85%`, `kev_classifier 78%`, `rag_engine 77%`, `neo4j_monitor 74%`, `kev_vision 72%`).

### Cómo ejecutar las pruebas con reporte de cobertura

**Opción A — Dentro de Docker (recomendada, sin instalar Python en tu PC):**
```bash
cd ai-service
docker compose up -d
docker compose exec ai-service pytest -v --cov=app --cov-report=term-missing
```
*(Si usas un contenedor construido antes de agregar `pytest-cov`, ejecuta una sola vez `docker compose exec ai-service pip install -q pytest-cov`).*

**Opción B — En Python 3.11+ local o Google Colab:**
```bash
cd ai-service
pip install -q -r requirements.txt
pytest -v --cov=app --cov-report=term-missing
```

### Evidencia Real de Ejecución (`45 passed · 84% cobertura`)

| Ejecución de Tests (`45 passed`, parte 1) | Resultado Final y Tabla de Cobertura (`84% TOTAL`) |
|---|---|
| ![Pytest 45 Passed Parte 1](ai-service/docs/evidencias/pytest_45_passed_parte1.jpg) | ![Pytest Cobertura 84%](ai-service/docs/evidencias/pytest_45_passed_cobertura_84.jpg) |

---

## 7. Resumen de Resultados y Limitaciones

- **Corpus y Ley de Zipf:** 7 políticas normativas (`46` fragmentos, `-13.13%` de ruido, vocabulario compacto `1.451 -> 930` tokens).
- **Red Neuronal `CreditRiskMLP` (PyTorch desde cero):** convergencia óptima con $\alpha = 0.1$ (`BCE Loss test = 0.00123`, `Accuracy = 1.00`, `ROC-AUC = 1.00` sobre 100 solicitudes de prueba).
- **Clasificador LoRA (`Qwen2.5-0.5B-Instruct` + PEFT):** `2,177,040` parámetros entrenables (`0.439%`), pérdida `4.27515 -> 0.00049` en `73.36 s` (GPU T4), `100%` en `132` pruebas estratificadas (`22` por clase), `ECE = 0.0001` y `10.28 ms/muestra` en GPU.
- **Optimización de latencia en CPU:** backbone compartido en `bfloat16` (`PeftModel.disable_adapter()`) + generación en lote (`generate_batch`), reduciendo el tiempo de `~66.7 s` a `<10 s` (y `<0.5 s` en modo instantáneo).
- **Limitaciones principales documentadas** *(ver análisis detallado en [`ai-service/README.md#8`](ai-service/README.md#8-limitaciones-observadas-y-evidencia-del-sistema-real))*: techo de métricas sobre splits sintéticos frente a escenarios *out-of-distribution* (OOD), alucinaciones del Decoder `0.5B` cuando opera sin contexto (Modelo 4A), mayor latencia en CPU respecto a GPU T4 y ejecución de `Qwen2-VL` reservada a GPU Colab con respaldo estructural en local.

---

## 8. Glosario Rápido

- **RAG (Generación Aumentada por Recuperación):** busca las reglas normativas más similares por coseno antes de que el LLM responda.
- **LoRA / PEFT:** técnica de ajuste fino eficiente que congela el LLM base y entrena solo el `0.44%` de parámetros más 4 cabezales de riesgo.
- **Calibración $T$ y Regla $p_{\max} < 0.85$:** ajusta las probabilidades del modelo y escala automáticamente el nivel de riesgo cuando la confianza es baja.
- **Softmax con Temperatura ($\tau$):** controla el determinismo del texto generado ($\tau = 0.15$ preciso para banca vs. $\tau = 1.10$ creativo/variable).
- **HITL (*Human-in-the-Loop*):** retiene cambios críticos o fuera del rol del usuario hasta que un aprobador autorizado los valide con comentario ($\ge 10$ caracteres).
- **GraphRAG (Neo4j + SHA-256):** grafo de auditoría criptográfica donde el sistema escribe cada operación y el LLM puede consultar el historial en vivo.

*(Consulta el glosario completo de 17 términos en [`ai-service/README.md#9`](ai-service/README.md#9-glosario-técnico-del-proyecto)).*

---

## 9. Referencias Oficiales y Fuentes del Proyecto

### Modelos de IA y Plataformas (Hugging Face)
- **Qwen2.5-0.5B-Instruct (Backbone LoRA + Decoder local):** [https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Qwen2.5-1.5B-Instruct (Decoder experimento $\tau$ en Colab):** [https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Multilingual-E5-Small (Transformer Encoder para RAG):** [https://huggingface.co/intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- **Qwen2-VL-2B-Instruct (Modelo Multimodal Visión-Lenguaje):** [https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
- **Hugging Face Transformers & PEFT (LoRA):** [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers) · [https://huggingface.co/docs/peft](https://huggingface.co/docs/peft)

### Frameworks, Bases de Datos e Infraestructura
- **PyTorch (Redes Neuronales y Diferenciación Automática):** [https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)
- **Neo4j AuraDB y Driver Oficial de Python:** [https://neo4j.com/cloud/platform/aura-graph-database/](https://neo4j.com/cloud/platform/aura-graph-database/) · [https://neo4j.com/docs/python-manual/current/](https://neo4j.com/docs/python-manual/current/)
- **FastAPI (Microservicio REST y Swagger OpenAPI):** [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- **Docker y Docker Compose:** [https://docs.docker.com/compose/](https://docs.docker.com/compose/)
- **Google Colaboratory (GPU T4):** [https://colab.research.google.com/](https://colab.research.google.com/)
- **SQLite3 (Motor SQL embebido en Python):** [https://docs.python.org/3/library/sqlite3.html](https://docs.python.org/3/library/sqlite3.html)
- **NLTK (Procesamiento de lenguaje natural y tokenización):** [https://www.nltk.org/](https://www.nltk.org/)
- **Prototipo Core Bancario Base (FinAegis Core Banking Prototype Laravel):** [https://github.com/FinAegis/core-banking-prototype-laravel](https://github.com/FinAegis/core-banking-prototype-laravel)

### Referencias Académicas Fundamentales
- Vaswani et al. (2017). *Attention Is All You Need* (Arquitectura Transformer y Atención $Q,K,V$): [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*: [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG)*: [https://arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
- Guo et al. (2017). *On Calibration of Modern Neural Networks* (Temperature Scaling & ECE): [https://arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599)
- Wang et al. (2024). *Multilingual E5 Text Embeddings*: [https://arxiv.org/abs/2402.05672](https://arxiv.org/abs/2402.05672)
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort* (Ley de Zipf en corpus lingüísticos).
