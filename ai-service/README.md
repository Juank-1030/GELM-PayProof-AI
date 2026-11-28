# GELM-PayProof-AI — Microservicio de IA Generativa Híbrida y Gobernanza (`ai-service/`)

> **Idioma / Language:** 🇪🇸 **Español** (`ai-service/README.md` · [`README.md`](../README.md)) · 🇺🇸 **[English (`README.en.md`)](../README.en.md)**  
> **Autores:** **Juan Carlos Bohorquez** · **Julian Eduardo Arenas**

Sistema funcional de **Inteligencia Artificial Generativa Híbrida** aplicado a la **gestión, auditoría, evaluación crediticia y asesoría estratégica sobre nóminas y operaciones bancarias**, integrando **RAG con Transformer Encoder**, **Fine-Tuning LoRA propio (`peft`)**, **Red Neuronal PyTorch desde cero (`CreditRiskMLP`)**, **LLM Generativo Decoder con control de temperatura ($\tau$)**, **Módulo Multimodal (`Qwen2-VL`)**, **SQL seguro en memoria** y **GraphRAG / Auditoría SHA-256 en Neo4j AuraDB**.

---

## Índice de Contenidos

1. [Problema Práctico y Justificación de GenAI](#1-problema-práctico-y-justificación-de-genai)
2. [Arquitectura General y Estructura del Código](#2-arquitectura-general-y-estructura-del-código)
3. [Paso a Paso: Ejecución Local con Docker (Consola Web + API)](#3-paso-a-paso-ejecución-local-con-docker-consola-web--api)
4. [Paso a Paso: Entrenamiento Completo en Google Colab (GPU T4)](#4-paso-a-paso-entrenamiento-completo-en-google-colab-gpu-t4)
5. [Paso a Paso: Ejecución de Pruebas Automatizadas (`pytest`)](#5-paso-a-paso-ejecución-de-pruebas-automatizadas-pytest)
6. [Guía de Uso de la Consola Web y Endpoints REST](#6-guía-de-uso-de-la-consola-web-y-endpoints-rest)
7. [Resultados Cuantitativos y Evaluación del Sistema](#7-resultados-cuantitativos-y-evaluación-del-sistema)
8. [Limitaciones Observadas y Evidencia del Sistema Real](#8-limitaciones-observadas-y-evidencia-del-sistema-real)
9. [Glosario Técnico del Proyecto](#9-glosario-técnico-del-proyecto)
10. [Referencias Oficiales y Fuentes del Proyecto](#10-referencias-oficiales-y-fuentes-del-proyecto)

---

## 1. Problema Práctico y Justificación de GenAI

### El problema real
En áreas de **banca, tesorería y nómina**, los analistas y directivos reciben archivos CSV heterogéneos (columnas en distinto orden, encabezados con preámbulos como `"Generado automáticamente"`, delimitadores `;` o `,`, montos en distintos formatos como `$ 5.850.000` o `4500`) sobre los que necesitan:
- Consultar subconjuntos en lenguaje natural (*"empleados de ventas con salario menor a 4 millones"*, *"top 10 salario neto"*).
- Aplicar cambios controlados según el **rol jerárquico** (evitando que un operador modifique salarios masivos o borre registros sin aprobación **Human-in-the-Loop** ni comentario justificativo).
- Bloquear ataques internos o de ingeniería social (*fraccionamiento de aumentos*, *exfiltración a correos externos*, *desactivación de auditoría SHA-256*).
- Recibir **consejos accionables** basados en datos reales (dónde falta personal por área/ciudad, cobertura por ausentismo, anomalías salariales y duplicados).

### ¿Por qué GenAI aporta valor frente a una solución tradicional y frente a un LLM puro?

| Enfoque | Capacidades | Fallas críticas resueltas por nuestra arquitectura |
|---|---|---|
| **Software tradicional (CRUD / filtros fijos)** | Preciso en cálculos y permisos fijos. | Rígido: exige formatos fijos de CSV, no entiende lenguaje natural con typos ni números en palabras, no cita políticas normativas ni redacta diagnósticos ejecutivos. |
| **Solo LLM Generativo (Modelo 4A en nuestra consola)** | Comprende lenguaje natural y redacta con fluidez. | **Alucina** montos y reglas, no puede editar de forma exacta un CSV de 2.800 filas sin truncarse y es vulnerable a *prompt injection*. |
| **GELM-PayProof-AI — Fusión Híbrida (Modelo 4B)** | **RAG + LoRA entrenado + Tools seguros (CSV/SQL/Neo4j) + Decoder $\tau$**. | Entiende lenguaje natural libre, fundamenta cada dictamen en las 7 políticas reales, valida riesgo con un Transformer reentrenado con LoRA, ejecuta cambios auditables con hash SHA-256 y genera recomendaciones sin inventar cifras. |

> En la consola web (`http://localhost:8001/`), el modo **`Comparar todos`** ejecuta y muestra lado a lado los 5 componentes (**Modelo 1 RAG**, **Modelo 2 LoRA**, **Modelo 3 CSV/SQL**, **Modelo 4A LLM Puro** y **Modelo 4B Fusión Híbrida**) para evidenciar esta diferencia en vivo.

---

## 2. Arquitectura General y Estructura del Código

```mermaid
flowchart LR
    U["Usuario + Rol + CSV libre"] --> API["FastAPI Orchestrator (main.py)"]
    API --> RAG["Modelo 1: RAG Encoder\nmultilingual-e5-small + Coseno\n(7 politicas .md + subida en vivo)"]
    API --> LORA["Modelo 2: Clasificador LoRA\nQwen2.5-0.5B + PEFT + 4 Cabezales\n+ Calibracion T + Regla p<0.85"]
    API --> CSV["Modelo 3: CSV Workspace & Advisor\nParser NLP + SQLite SELECT seguro\n+ Consejos Area x Ciudad + HITL"]
    RAG --> LLM["Modelo 4B: LLM Generativo Decoder\nQwen2.5-0.5B/1.5B (Softmax tau)\nBackbone compartido en RAM"]
    LORA --> LLM
    CSV --> LLM
    API --> MLP["Modulo Credito: CreditRiskMLP\nPyTorch nn.Module (12->32->16->1)"]
    API --> VIS["Modulo Multimodal: Qwen2-VL\nAtencion Q,K,V + Regla 3C"]
    LLM --> NEO["Neo4j AuraDB (GraphRAG)\nAuditoria SHA-256 bidireccional"]
```

### Mapa de archivos (`ai-service/`)

```text
ai-service/
├── app/
│   ├── main.py                  # Servidor FastAPI, consola web Light/Dark, endpoints REST y precarga de backbone compartido
│   ├── corpus_pipeline.py       # Evidencia 1: Limpieza Regex/NLTK, vocabulario |V|, ventana K y Ley de Zipf
│   ├── rag_engine.py            # Evidencia 3: Encoder intfloat/multilingual-e5-small, tensores (N,K,L) y similitud coseno
│   ├── credit_mlp.py            # Evidencia 2: Red neuronal PyTorch nn.Module (12->32->16->1, ReLU, Sigmoid, Regla 6C)
│   ├── kev_classifier.py        # Sistema 1: SecureDBMultiHeadLoRA (PEFT LoRA + 4 cabezales + Calibración T + Regla p<0.85)
│   ├── llm_explainer.py         # Evidencia 4: Decoder Qwen2.5 (Transformers v5), Softmax(tau), modo Asesor y generate_batch
│   ├── kev_vision.py            # Multimodal: Atención Scaled Dot-Product (Q,K,V) + validación visual Qwen2-VL-2B-Instruct
│   ├── csv_workspace.py         # Gestor CSV libre (preámbulos, ;/,, typos, números en palabras, HITL, Guardar vs Original)
│   ├── csv_advisor.py           # Motor de consejos estratégicos (Área × Ciudad, contratación, anomalías) + SQLite SELECT seguro
│   └── neo4j_monitor.py         # Auditoría SHA-256 en Neo4j AuraDB + GraphRAG bidireccional + espejo local y export Cypher
├── training/
│   ├── generate_dataset.py      # Generador reproducible del dataset SecureDB + PayProof (1,320 casos, 6 clases x 220)
│   ├── generate_credit_dataset.py # Generador del dataset crediticio (1,000 solicitudes balanceadas)
│   ├── train_credit_mlp.py      # Entrenamiento PyTorch desde cero + sensibilidad α ∈ {0.001, 0.01, 0.1} + gráfica BCE
│   └── train_kev_lora.py        # Fine-tuning LoRA (peft) en GPU T4 + calibración L-BFGS de temperatura T + métricas ECE/Brier
├── notebooks/
│   └── GELM_PayProof_AI_Colab_Master.ipynb  # Cuaderno maestro reproducible en Google Colab GPU T4 (Pasos 0 al 9)
├── data/
│   ├── policies/                # 7 políticas normativas Markdown (01..07 SecureDB, KYC/AML, MCP, Crédito y PayProof)
│   ├── credit/                  # Dataset crediticio JSONL (1,000) + ejemplo_clientes.csv
│   ├── empleados_demo.csv       # CSV inicial de empleados con columnas desordenadas
│   └── risk_dataset.jsonl       # Dataset consolidado SecureDB (+ train/val/test.jsonl)
├── artifacts/                   # Pesos entrenados en Colab (kev_lora_securedb/, credit_mlp.pt, gráficas y Cypher)
├── docs/evidencias/             # Capturas verificables del entrenamiento en Colab y el grafo en vivo en Neo4j AuraDB
├── tests/                       # 10 suites automatizadas con pytest
├── Dockerfile                   # Imagen reproducible Python 3.11 + PyTorch CPU + Transformers v5
├── docker-compose.yml           # Orquestación local con volúmenes en vivo y caché persistente de Hugging Face
├── .env.example                 # Plantilla de variables de entorno (sin secretos)
└── requirements.txt             # Dependencias fijadas
```

---

## 3. Paso a Paso: Ejecución Local con Docker (Consola Web + API)

### Requisitos previos
- **Docker Desktop** instalado y en ejecución.
- *(Opcional)* Cuenta gratuita de **Neo4j AuraDB** para ver el grafo de auditoría en vivo (si no configuras credenciales, el sistema activa automáticamente el **espejo local** y nunca falla).

### Paso 1 — Clonar el repositorio y entrar a `ai-service/`
```bash
git clone https://github.com/Juank-1030/GELM-PayProof-AI.git
cd GELM-PayProof-AI/ai-service
```

### Paso 2 — Configurar variables de entorno (`.env`)
Copia la plantilla y, si tienes Neo4j AuraDB, pega tus credenciales en `.env` (**nunca subas `.env` a GitHub**, está protegido por `.gitignore`):

```bash
# En Windows (CMD / PowerShell)
copy .env.example .env

# En Linux / macOS
cp .env.example .env
```

Contenido recomendado de `.env`:
```env
RAG_BACKEND=transformer
RAG_MODEL_NAME=intfloat/multilingual-e5-small
LLM_BACKEND=transformers
LLM_MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
LLM_MAX_NEW_TOKENS=190
LOW_MEMORY_MODE=false
NEO4J_AUTO_CONNECT=true
NEO4J_URI=neo4j+s://<tu-instancia>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=<tu-password>
```

### Paso 3 — Colocar los pesos entrenados (si entrenaste en Colab)
Descomprime el archivo `artifacts.zip` descargado desde Colab dentro de `ai-service/artifacts/`, verificando que existan:
- `ai-service/artifacts/credit_mlp.pt`
- `ai-service/artifacts/kev_lora_securedb/governance_meta.json`
- `ai-service/artifacts/kev_lora_securedb/decision_heads.pt`
- `ai-service/artifacts/kev_lora_securedb/lora_adapter/`

*(Si omites este paso, el servicio igual arranca entrenando `CreditRiskMLP` en ~3 s y usando el respaldo heurístico para el clasificador hasta que cargues los pesos de Colab).*

### Paso 4 — Construir y levantar el microservicio
```bash
docker compose up --build -d
```

Sigue los logs para ver la precarga del backbone unificado (`~20 s` la primera vez mientras descarga modelos en el volumen `hf_cache`):
```bash
docker compose logs -f
```

### Paso 5 — Abrir la consola web y la documentación API
- **Consola Web Interactiva (Modo Claro / Oscuro):** [http://localhost:8001/](http://localhost:8001/)
- **Documentación interactiva Swagger / OpenAPI:** [http://localhost:8001/docs](http://localhost:8001/docs)
- **Estado de salud de los modelos y Neo4j:** [http://localhost:8001/health](http://localhost:8001/health)

> **Nota sobre reinicios rápidos:** Como `docker-compose.yml` monta `./app`, `./data` y `./artifacts` como volúmenes en vivo, tras modificar código o actualizar `artifacts/` basta con ejecutar `docker compose restart` (o `docker compose up -d --force-recreate` si cambiaste `.env`).

### Alternativa sin Docker (Python 3.11+ local)
```bash
cd ai-service
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

---

## 4. Paso a Paso: Entrenamiento Completo en Google Colab (GPU T4)

Todo el entrenamiento neuronal y la generación de evidencias reproducibles se ejecutan en [notebooks/GELM_PayProof_AI_Colab_Master.ipynb](notebooks/GELM_PayProof_AI_Colab_Master.ipynb):

1. **Abrir el notebook en Colab:**
   - Entra a [Google Colab](https://colab.research.google.com/), selecciona **`Archivo -> Abrir cuaderno -> GitHub`**, pega `https://github.com/Juank-1030/GELM-PayProof-AI` y abre `ai-service/notebooks/GELM_PayProof_AI_Colab_Master.ipynb`.
2. **Activar GPU T4:**
   - Ve a **`Entorno de ejecución -> Cambiar tipo de entorno de ejecución -> GPU T4`**.
3. **Configurar Secretos de Neo4j (opcional pero recomendado para Paso 8):**
   - En el panel izquierdo de Colab haz clic en el ícono de llave (**🔑 Secretos**) y agrega con acceso habilitado: `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`.
4. **Ejecutar todas las celdas (`Entorno de ejecución -> Ejecutar todas`):**
   - **Paso 0:** Clona/actualiza el repo, desinstala `torchao` incompatible en Colab e instala `requirements.txt`.
   - **Paso 1:** Ejecuta toda la suite automatizada `!pytest -v`.
   - **Evidencia 1:** Limpia las 7 políticas, calcula reducción de ruido y genera `evidencia1_ley_zipf.png`.
   - **Evidencia 2:** Entrena desde cero `CreditRiskMLP` en PyTorch para $\alpha \in \{0.001, 0.01, 0.1\}$ y guarda `credit_mlp.pt` + `evidencia2_curva_aprendizaje_bce.png`.
   - **Evidencia 3:** Indexa el RAG con `intfloat/multilingual-e5-small` y verifica similitudes coseno.
   - **Paso 5 (Fine-Tuning LoRA):** Regenera `1,320` ejemplos balanceados (`generate_dataset.py --per-class 220`), entrena `Qwen/Qwen2.5-0.5B-Instruct` con **LoRA (`r=16, α=32`)** en ~73 s, calibra $T$ sobre `val.jsonl`, evalúa `test.jsonl` (132 muestras) y prueba en vivo peticiones reales en lenguaje natural.
   - **Evidencia 4:** Genera `evidencia4_softmax_temperatura.png` y compara respuestas reales de `Qwen/Qwen2.5-1.5B-Instruct` a $\tau = 0.15$ vs. $\tau = 1.10$.
   - **Paso 7:** Demuestra Atención $(Q,K,V)$ y valida 2 comprobantes bancarios (íntegro vs. adulterado) con `Qwen/Qwen2-VL-2B-Instruct`.
   - **Paso 8:** Registra los escenarios en vivo en **Neo4j AuraDB** con firma `SHA-256` y genera `neo4j_monitoring_graph.png` + `neo4j_audit_graph.cypher`.
   - **Paso 9:** Empaqueta y descarga automáticamente **`artifacts.zip`** a tu computadora.
5. **Integrar en tu Docker local:**
   - Descomprime `artifacts.zip` dentro de `ai-service/artifacts/` y ejecuta `docker compose up -d --force-recreate`.

---

## 5. Paso a Paso: Ejecución de Pruebas Automatizadas (`pytest`)

El proyecto incluye **10 archivos de pruebas unitarias e integración** en `ai-service/tests/`:

| Archivo de test | Qué verifica |
|---|---|
| `tests/test_corpus_pipeline.py` | Limpieza Regex/NLTK, reducción de ruido, ventanas $K$ con solapamiento y monotonicidad de la Ley de Zipf. |
| `tests/test_rag_cosine.py` | Recuperación RAG, similitud del coseno explícita y ranking normativo sobre `data/policies/`. |
| `tests/test_credit_mlp.py` | Red `CreditRiskMLP(nn.Module)`, normalización de 12 features, entrenamiento BCE y reglas 6C (KYC obligatorio). |
| `tests/test_kev_classifier.py` | Calibración de temperatura $T$ (reducción real de NLL y ECE), escalamiento automático por $p_{\max} < 0.85$ y bloqueo `prohibido`. |
| `tests/test_temperature_softmax.py` | Ecuación $P(x_i) = e^{x_i/\tau}/\sum e^{x_k/\tau}$ y entropía de Shannon $H(P)$ creciente con $\tau$. |
| `tests/test_kev_vision.py` | Atención por producto punto escalado $(Q,K,V)$ y detección de comprobantes adulterados (Regla 3C). |
| `tests/test_neo4j_monitor.py` | Firma criptográfica SHA-256, espejo local, exportación Cypher y resumen del dashboard. |
| `tests/test_csv_workspace.py` | Preámbulos, delimitador `;`, typos, números en palabras (`"4 millones"`), edición sin comillas, HITL, rollback, modo guardar vs. sin guardar y desambiguación de segundo apellido. |
| `tests/test_csv_advisor.py` | Diagnóstico Área × Ciudad, consejos de contratación, duplicados, SQL seguro (`SELECT` permitido, `DROP`/`DELETE` bloqueados con `PermissionError`) y GraphRAG Neo4j. |
| `tests/test_api_main.py` | Pruebas de integración HTTP (`TestClient`) de `/`, `/health`, `/v1/analyze-operation`, `/v1/credit/predict` y `/v1/credit/predict-csv`. |

### Cómo correr todas las pruebas (con reporte de cobertura)
**Opción A — Dentro del contenedor Docker (sin instalar Python en tu PC):**
```bash
cd ai-service
docker compose up -d
docker compose exec ai-service pytest -v --cov=app --cov-report=term-missing
```
*(Si usas un contenedor anterior a la incorporación de `pytest-cov`, ejecuta una sola vez `docker compose exec ai-service pip install -q pytest-cov`).*

**Opción B — En Google Colab o entorno Python local:**
```bash
cd ai-service
pip install -q -r requirements.txt
pytest -v --cov=app --cov-report=term-missing
```

### Evidencia verificada de pruebas y cobertura (`45 passed · 84% cobertura total`)

| Suites ejecutadas (`45 passed`, parte 1) | Resumen final y tabla de cobertura por módulo (`84%`) |
|---|---|
| ![Pytest 45 Passed Parte 1](docs/evidencias/pytest_45_passed_parte1.jpg) | ![Pytest Cobertura 84%](docs/evidencias/pytest_45_passed_cobertura_84.jpg) |

---

## 6. Guía de Uso de la Consola Web y Endpoints REST

### Pestañas de la Consola (`http://localhost:8001/`)
1. **CSV libre y comparar:**
   - Sube cualquier `.csv` (sin importar el orden de columnas ni el delimitador), alterna entre **CSV Actual**, **CSV Original** y **Comparar Original vs Modificado**, busca en todo el archivo o ábrelo en **Pantalla completa**.
   - Haz clic en **`Diagnóstico y consejos IA`** para ver KPIs, anomalías y recomendaciones de contratación al instante, o en **`Subir política RAG (.md/.txt)`** para enseñarle nuevas reglas corporativas al RAG en segundos.
   - Elige el **Modo de ejecución** (`Fusión híbrida`, `Instantáneo <0.5s`, `Comparar todos`, `Solo LoRA`, `Solo RAG`, `Solo LLM puro`) y el **Modo de guardado** (**Guardar y seguir modificando el CSV nuevo** vs. **Solo modificar el CSV Original sin guardar**).
   - Al editar, visualiza la **vista previa exacta del CSV descargable completo** (filas modificadas en verde + todas las no modificadas) y descárgalo con un clic.
2. **Crédito PyTorch:** Sube un CSV de solicitudes o usa el ejemplo de 10 clientes para obtener probabilidades y dictámenes de `CreditRiskMLP`.
3. **Experimento temperatura:** Contrasta una misma pregunta normativa con $\tau = 0.15$ (bancario determinístico) vs. $\tau = 1.10$ (alta variabilidad).
4. **Validación visual:** Contrasta un comprobante bancario íntegro frente a uno adulterado bajo la Regla 3C.

### Jerarquía de Roles y Catálogo de Reglas (Políticas `01`–`07`)
- **4 niveles de autoridad en `ROLE_RANK` (`app/csv_workspace.py`):**
  - **Rango 0 (Solo lectura):** `Agente IA / RPA`, `TransferAgent`, `FinancialAgent`, `ComplianceAgent` → solo `0_ninguno` (`automatico`); nunca auto-aprueban escrituras.
  - **Rango 1:** `Operador N1`, `Tesorería / Operador de pagos`, `Cuentas por pagar` → hasta `1_bajo` (1 campo no financiero) con comentario $\ge 10$ caracteres.
  - **Rango 2:** `Supervisor N2`, `Nómina / Recursos Humanos`, `Cumplimiento (KYC-AML)`, `Auditor` → hasta `2_medio` (2–10 cambios no financieros o 1 campo PII).
  - **Rango 3:** `Administrador N3`, `Aprobador (CFO / Director)`, `Seguridad (SOC / CISO)`, `Administrador de políticas` → `3_alto` (1 cambio financiero) y `4_critico` (lotes financieros con confirmación reforzada). Ningún rol puede ejecutar acciones `prohibido`.
- **7 políticas normativas en `data/policies/`:** **01** (`1A–1F` matriz de riesgo y SLA), **02** (`2A–2E` modificadores `+1/+2`, no delegación, independencia del rol, HITL $\ge 10$ caracteres, $p_{\max}<0.85$ y SHA-256), **03** (`3A–3C` KYC/AML y visión `KevImage`), **04** (`4A–4C` herramientas MCP), **05** (`5A–5D` acciones prohibidas e inyección), **06** (`6A–6C` scoring `CreditRiskMLP`, cuota $\le 28\%$, DTI $\le 40\%$, KYC obligatorio) y **07** (`7A–7D` PayProof, `payload_hash`/`HASH_MISMATCH`, nómina y anti-smurfing). Consulta el desglose regla por regla en [`README.md#3`](../README.md#3-reglas-normativas-políticas-0107-y-jerarquía-de-roles).

### Endpoints principales de la API
| Método y Ruta | Descripción |
|---|---|
| `GET /` · `GET /health` · `GET /docs` | Consola web, verificación de modelos/Neo4j y Swagger interactivo. |
| `POST /v1/analyze-operation` | Orquestador principal (RAG + LoRA + CSV/SQL/Advisor/GraphRAG + Decoder + Neo4j). |
| `POST /v1/csv/load` · `GET /v1/csv/all` · `GET /v1/csv/download` | Carga libre de CSV, inspección (`current`, `original`, `diff`, `download_preview`) y descarga UTF-8 BOM. |
| `POST /v1/csv/approve` · `POST /v1/csv/switch-version` · `POST /v1/csv/commit-ephemeral` | Flujo HITL, deshacer/restaurar versión y guardar vista previa temporal. |
| `GET /v1/csv/diagnostics` · `POST /v1/csv/sql` | Diagnóstico proactivo con consejos Área × Ciudad y motor SQLite de solo lectura (`SELECT`). |
| `POST /v1/rag/query` · `POST /v1/rag/upload-policy` | Búsqueda semántica por coseno e indexación dinámica de nuevas políticas. |
| `POST /v1/credit/predict` · `POST /v1/credit/predict-csv` | Evaluación individual y en lote con `CreditRiskMLP`. |
| `POST /v1/temperature-compare` · `POST /v1/vision/validate-demo` · `GET /v1/neo4j/insights` | Experimento $\tau$, validación visual de recibos y consultas GraphRAG sobre Neo4j. |

---

## 7. Resultados Cuantitativos y Evaluación del Sistema

Todos los resultados siguientes provienen de las corridas verificables guardadas en `ai-service/artifacts/`:

### Evidencia 1 — Preprocesamiento de Corpus y Ley de Zipf (`evidencia1_corpus_stats.json`)
- **Documentos indexados:** 7 políticas normativas (`46` fragmentos con ventana $K=90$, solapamiento $15$).
- **Reducción de ruido:** `22,217 -> 19,300` caracteres (**-13.13%**) y vocabulario `|V|` compacto de `1,451 -> 930` tokens (`883` de contenido), siguiendo la distribución potencial de la Ley de Zipf.

![Evidencia 1: Distribución de Frecuencias vs Ley de Zipf en Google Colab](docs/evidencias/colab_evidencia1_zipf.jpg)

### Evidencia 2 — Red Neuronal PyTorch `CreditRiskMLP` (`credit_mlp_metrics.json`)
Entrenada 80 épocas con `SGD (momentum=0.9)` y `F.binary_cross_entropy` sobre 1,000 solicitudes (`800` train / `100` val / `100` test):

| Tasa de aprendizaje ($\alpha$) | Loss inicial | Loss final train | Loss final val | Val Accuracy |
|---:|---:|---:|---:|---:|
| `0.001` | `0.69221` | `0.08282` | `0.06464` | `100.0%` |
| `0.010` | `0.68580` | `0.00233` | `0.00167` | `100.0%` |
| **`0.100` (óptima)** | **`0.61274`** | **`0.00012`** | **`0.00008`** | **`100.0%`** |

- **Métricas en `credit_test.jsonl` (100 casos):** `BCE Loss = 0.00123`, `Accuracy = 1.00`, `Precision = 1.00`, `Recall = 1.00`, `F1 = 1.00`, `ROC-AUC = 1.00`.

![Evidencia 2: Convergencia BCE Loss y Exactitud según tasa de aprendizaje alfa en PyTorch](docs/evidencias/colab_evidencia2_pytorch_bce.jpg)

### Fine-Tuning LoRA del Clasificador SecureDB (`kev_lora_securedb/governance_meta.json`)
Entrenado en **Google Colab GPU T4 (`cuda`)** sobre `1,320` casos balanceados (`220` por clase, split 80/10/10):
- **Parámetros entrenados:** `2,177,040` de `496,209,808` (**0.439%**) mediante adaptador LoRA (`r=16, α=32`) en `q_proj, k_proj, v_proj, o_proj` + 4 cabezales lineales.
- **Convergencia (3 épocas, `73.36 s`):** Multi-head Cross-Entropy Loss `4.27515 -> 0.03019 -> 0.00049`.
- **Resultados sobre `test.jsonl` (132 muestras, 22 por clase):**
  - `test_risk_accuracy = 1.00` · `test_forbidden_recall = 1.00` · `test_reversible_accuracy = 1.00` · `test_alert_accuracy = 1.00`
  - Calibración de temperatura: $T = 0.9968$ · `ECE = 0.0001` · `Brier Score = 0.0` · Latencia en GPU: **`10.28 ms/muestra`**.

### Evidencia 4 — Efecto de la Temperatura ($\tau$) en Softmax y Decoder Transformers v5
Contraste entre temperatura baja ($\tau = 0.15$, entropía $H = 0.01$ bits, `max P = 1.00`, determinístico para banca) frente a $\tau = 0.7$ ($H = 1.05$ bits) y $\tau = 1.2$ ($H = 1.69$ bits, alta variabilidad) ejecutado sobre `Qwen/Qwen2.5-1.5B-Instruct` en GPU T4:

![Evidencia 4: Efecto de la Temperatura tau en la Distribución Softmax](docs/evidencias/colab_evidencia4_softmax_tau.png)

### Paso 7 — Módulo Multimodal (`Qwen2-VL-2B-Instruct`) y Atención $(Q, K, V)$
Verificación numérica de los pesos de atención $\text{softmax}(QK^T / \sqrt{d_k}) = [0.4852, 0.2292, 0.2856]$ y validación visual zero-shot sobre comprobantes bancarios (íntegro vs. adulterado):

![Paso 7: Atención Q,K,V y Comprobantes Bancarios en Qwen2-VL](docs/evidencias/colab_paso7_multimodal_qwen2vl.png)

### Paso 8 — Redes de Auditoría y Monitoreo en Grafo con Neo4j AuraDB (En Vivo)
Cada decisión de los modelos de IA (`KevLoRA-SecureDB`, `CreditRiskMLP-PyTorch`, `Qwen2-VL-Multimodal`, `fusion`, `compare_all`) queda trazada con firma **SHA-256**, relacionando `(:Usuario)-[:SOLICITA]->(:Operacion)`, `[:EVALUADA_POR]->(:ModeloIA)`, `[:SUSTENTADA_EN]->(:ReglaNormativa)` y `[:REQUIERE_AUTORIDAD]->(:RolSecureDB)`.

**1. Grafo completo en Neo4j AuraDB Studio (`48` nodos, `111` relaciones: `19` operaciones, `6` modelos IA, `14` reglas RAG, `5` roles SecureDB y `4` usuarios):**

![Neo4j AuraDB Grafo Completo](docs/evidencias/neo4j_aura_grafo_completo.jpg)

**2. Vista enfocada de las últimas 6 operaciones en Neo4j AuraDB (`26` nodos, `33` relaciones completas):**

![Neo4j AuraDB Últimas 6 Operaciones](docs/evidencias/neo4j_aura_ultimas_operaciones.jpg)

**3. Grafo etiquetado de los 4 escenarios integrados exportado desde Colab (con similitudes coseno `0.85–0.88` y decisiones de cada modelo):**

![Grafo de Monitoreo Neo4j con Etiquetas de Modelos y Reglas RAG](docs/evidencias/colab_paso8_grafo_monitoreo.jpg)

### Optimización de Latencia en Inferencia Local (CPU Docker)
- **Antes:** `~66.7 s` en `compare_all` debido a recargas alternadas entre LoRA y Decoder (~24 s) + dos generaciones secuenciales de 380 tokens (~42 s).
- **Después:** Backbone unificado (`AutoModelForCausalLM` + `PeftModel.disable_adapter()`) en `bfloat16` (~0.98 GB en RAM, `0 s` de recarga) + generación en lote (`generate_batch`) + dictámenes concisos (~110 tokens) + modo `fast_instant` (`<0.5 s` ejecutando RAG + LoRA + CSV + Neo4j).

---

## 8. Limitaciones Observadas y Evidencia del Sistema Real

Como parte de la evaluación rigurosa, documentamos con transparencia las limitaciones observadas durante las pruebas reales del sistema:

1. **Techo de métricas (`1.00`) sobre datasets sintéticos y generalización *Out-of-Distribution* (OOD):**
   - Tanto `risk_dataset.jsonl` (1,320 casos) como `credit_risk_dataset.jsonl` (1,000 casos) fueron generados de forma controlada y balanceada. En pruebas reales tempranas comprobamos que, cuando el usuario escribía una frase coloquial fuera de las plantillas iniciales (ej. *"Dame un listado de todos los empleados del area de ventass"*), el primer LoRA generó un falso positivo (`4_critico`) por asociar la palabra *"empleados"* a lotes salariales.
   - **Mitigación aplicada:** Se amplió el generador con lenguaje coloquial y typos en las 6 clases, se reentrenó el LoRA y se estableció una capa neuro-simbólica que combina el conteo exacto de filas del CSV con el clasificador neuronal. Sin embargo, ante frases totalmente inéditas o ataques ofuscados muy sutiles, un dataset 100% real anotado por humanos seguirá siendo necesario en producción.
2. **Capacidad expresiva del Decoder `Qwen2.5-0.5B-Instruct` en CPU:**
   - Para ejecutar localmente en laptops con 2 GB de VRAM / CPU dentro de Docker sin depender de APIs de pago, se eligió `Qwen2.5-0.5B-Instruct`. Aunque en **Modo 4B (Fusión Híbrida)** redacta correctamente al recibir hechos concretos del RAG y del CSV, en **Modo 4A (LLM Puro)** evidencia alucinaciones claras (por ejemplo, afirmar que *"el área de Ventas no requiere ningún empleado"*). Modelos de mayor escala (`1.5B` en Colab o `7B` cuantizados en producción) ofrecen mayor calidad de redacción en español.
3. **Latencia en CPU frente a GPU:**
   - En GPU T4 la clasificación LoRA tarda `~10 ms` y la generación `<1 s`; en CPU dentro de Docker/WSL2 la generación autoregresiva sigue limitada por el ancho de banda de memoria (~4–9 s por respuesta). Por eso se habilitó el modo **`Instantáneo (<0.5 s)`** para ediciones repetitivas.
4. **Alcance del traductor NLP-a-SQL y del módulo multimodal en local:**
   - El generador SQL seguro cubre consultas de ranking (`Top N`), salario neto, filtros por área/ciudad/año y agrupaciones multidimensionales (`Área × Ciudad`), pero consultas relacionales entre múltiples tablas o expresiones matemáticas arbitrarias requerirían un traductor Text-to-SQL fino dedicado.
   - El modelo visual `Qwen/Qwen2-VL-2B-Instruct` se ejecuta en **Google Colab GPU T4**; en el contenedor local CPU se ejecuta el validador estructural heurístico de la Regla 3C para mantener el consumo de RAM por debajo de 2 GB.
5. **Persistencia en memoria del CSV activo:**
   - Las ediciones del CSV se mantienen en memoria durante la sesión del contenedor (con exportación inmediata a CSV descargable y auditoría permanente en Neo4j AuraDB); reiniciar el contenedor recarga el CSV inicial hasta subir nuevamente el archivo descargado.

---

## 9. Glosario Técnico del Proyecto

| Término / Módulo | Definición clara en el contexto de GELM-PayProof-AI |
|---|---|
| **Atención $(Q, K, V)$** | Mecanismo matemático $\text{Attention}(Q,K,V)=\text{softmax}(QK^T/\sqrt{d_k})V$ usado en Transformers y verificado numéricamente en `kev_vision.py`. |
| **Backbone compartido (`disable_adapter`)** | Técnica de eficiencia en memoria donde una única copia de `Qwen2.5-0.5B` en `bfloat16` sirve tanto al clasificador LoRA (adaptador activo) como al LLM Decoder (adaptador desactivado), evitando recargas de disco. |
| **Brier Score y ECE** | Métricas de calibración probabilística (*Expected Calibration Error* y error cuadrático medio de probabilidades) que miden si la confianza reportada por el modelo coincide con su acierto real. |
| **Calibración de Temperatura ($T$)** | Ajuste post-entrenamiento de un escalar $T>0$ vía L-BFGS sobre `val.jsonl` para evitar sobreconfianza en los *logits* del clasificador LoRA. |
| **Comentario justificativo (Regla 2D)** | Justificación obligatoria de mínimo 10 caracteres exigida para cualquier modificación del CSV; queda ligada al registro de auditoría. |
| **CreditRiskMLP** | Red neuronal perceptrón multicapa (`12 -> 32 -> 16 -> 1`) implementada desde cero en PyTorch (`nn.Module`) para estimar probabilidad de aprobación crediticia con pérdida BCE. |
| **GraphRAG (Neo4j AuraDB)** | Integración bidireccional con base de datos en grafos: el sistema **escribe** cada operación con hash SHA-256 (`Usuario -> Operacion -> ModeloIA / ReglaNormativa / RolSecureDB`) y también **lee** el grafo para responder preguntas de auditoría. |
| **HITL (*Human-in-the-Loop*)** | Mecanismo de retención preventiva: cuando una edición supera el rango del rol solicitante o requiere confirmación de Nivel 4, queda pendiente (`APR-XXXXXX`) hasta que un aprobador autorizado la libere. |
| **Ley de Zipf** | Propiedad estadística del lenguaje ($f \propto 1/r$) verificada sobre las 7 políticas normativas tras limpieza Regex/NLTK en `corpus_pipeline.py`. |
| **LoRA / PEFT** | *Low-Rank Adaptation*: técnica de fine-tuning eficiente que congela los pesos base del LLM y entrena solo matrices de bajo rango (`r=16`, 0.44% de parámetros) más nuestros 4 cabezales de decisión. |
| **Modo Guardar vs. Sin Guardar** | Control explícito sobre el CSV: permite acumular ediciones consecutivas sobre el nuevo CSV o evaluar cada cambio contra el CSV Original limpio con vista previa exacta del archivo descargable (`download_preview`). |
| **PayProof / SecureDB** | Marco de gobernanza de 6 niveles (`0_ninguno`, `1_bajo`, `2_medio`, `3_alto`, `4_critico`, `prohibido`) que clasifica toda acción por su impacto real (no por el cargo del solicitante) y bloquea exfiltración, fraccionamiento o alteración de logs. |
| **RAG (*Retrieval-Augmented Generation*)** | Recuperación semántica de fragmentos normativos mediante embeddings densos (`intfloat/multilingual-e5-small`) y **similitud del coseno** antes de que el LLM genere su respuesta. |
| **Regla de escalamiento ($p_{\max} < 0.85$)** | Regla de seguridad 2E: si la probabilidad máxima del clasificador LoRA cae por debajo de `85%`, escala automáticamente la operación al siguiente nivel jerárquico (tope en `4_critico`). |
| **SHA-256** | Firma criptográfica de 64 caracteres hexadecimales generada sobre cada evento auditable antes de almacenarlo en Neo4j para garantizar trazabilidad e inmutabilidad. |
| **Softmax con Temperatura ($\tau$)** | $P(x_i)=e^{x_i/\tau}/\sum_k e^{x_k/\tau}$: valores bajos ($\tau=0.15$) concentran la probabilidad en respuestas precisas y determinísticas para banca; valores altos ($\tau=1.10$) aumentan entropía y variabilidad. |
| **SQL Seguro en Memoria (`SELECT`)** | Sandboxing con `sqlite3` en memoria sobre el CSV activo que habilita rankings (`Top N`), salario neto y cruces `Área × Ciudad`, rechazando con error `403` cualquier instrucción de escritura o borrado. |

---

## 10. Referencias Oficiales y Fuentes del Proyecto

### Modelos de Hugging Face
- **Qwen/Qwen2.5-0.5B-Instruct** *(Backbone LoRA + Decoder local en CPU)*: [https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Qwen/Qwen2.5-1.5B-Instruct** *(Decoder para experimento de temperatura $\tau$ en Colab GPU)*: [https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **intfloat/multilingual-e5-small** *(Transformer Encoder multilingüe para RAG)*: [https://huggingface.co/intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- **Qwen/Qwen2-VL-2B-Instruct** *(Modelo Multimodal Visión-Lenguaje para comprobantes)*: [https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
- **Documentación Hugging Face Transformers & PEFT:** [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers) · [https://huggingface.co/docs/peft](https://huggingface.co/docs/peft)

### Herramientas, Bases de Datos e Infraestructura
- **PyTorch:** [https://pytorch.org/docs/stable/](https://pytorch.org/docs/stable/)
- **Neo4j AuraDB y Driver Python:** [https://neo4j.com/cloud/platform/aura-graph-database/](https://neo4j.com/cloud/platform/aura-graph-database/) · [https://neo4j.com/docs/python-manual/current/](https://neo4j.com/docs/python-manual/current/)
- **FastAPI & OpenAPI Swagger:** [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
- **Docker Compose:** [https://docs.docker.com/compose/](https://docs.docker.com/compose/)
- **Google Colaboratory (GPU T4):** [https://colab.research.google.com/](https://colab.research.google.com/)
- **SQLite3 (`sqlite3` Python):** [https://docs.python.org/3/library/sqlite3.html](https://docs.python.org/3/library/sqlite3.html)
- **NLTK:** [https://www.nltk.org/](https://www.nltk.org/)
- **Prototipo Core Banking Base (FinAegis Laravel):** [https://github.com/FinAegis/core-banking-prototype-laravel](https://github.com/FinAegis/core-banking-prototype-laravel)

### Artículos Científicos y Fundamentos Teóricos
- Vaswani et al. (2017). *Attention Is All You Need*: [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*: [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: [https://arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
- Guo et al. (2017). *On Calibration of Modern Neural Networks* (Temperature Scaling & ECE): [https://arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599)
- Wang et al. (2024). *Multilingual E5 Text Embeddings*: [https://arxiv.org/abs/2402.05672](https://arxiv.org/abs/2402.05672)
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*.

---

## Autores

- **Juan Carlos Bohorquez**
- **Julian Eduardo Arenas**
