# GELM-PayProof-AI

# Propuesta Técnica: Core Bancario con Arquitectura de IA Híbrida

**Integración de Preprocesamiento de Corpus, Redes Neuronales en PyTorch, Recuperación Semántica (RAG), Transformers v5, Gobernanza SecureDB y Análisis Multimodal**

Este documento consolida el repositorio base (**Core Banking Prototype en Laravel**), la **alineación académica con los fundamentos de IA y NLP**, el marco normativo de gobernanza (**SecureDB Multi-Level Agent**) y el **Plan de Arquitectura, Entrenamiento y Validación** del microservicio GenAI (`ai-service/`).

---

## 1. Resumen Ejecutivo, Objetivo y Contexto del Proyecto Base

### 1.1 Objetivo
Esta propuesta define el diseño e implementación de una capa de **inteligencia artificial híbrida** integrada a un **Core Bancario** de grado empresarial. El sistema resuelve cuatro necesidades críticas del dominio financiero:

1. **Evaluación automatizada de riesgo crediticio** mediante una red neuronal multicapa (`nn.Module`) entrenada desde cero en PyTorch.
2. **Clasificación de riesgo operativo y gobernanza de agentes (SecureDB)** mediante modelos de decisión calibrados (Sistema 1 — Kev LoRA + *Pointer Head*).
3. **Consulta precisa de normativa interna y políticas KYC/AML** mediante preprocesamiento explícito de corpus, recuperación semántica (RAG con *embeddings* y similitud del coseno) y generación controlada por temperatura ($\tau$).
4. **Verificación documental de comprobantes y soportes KYC** mediante capacidades multimodales (*Encoder-Decoder* / visión-lenguaje `KevImage`).

> **Enfoque de ingeniería:** En lugar de depender únicamente de modelos preentrenados como cajas negras, la arquitectura combina componentes entrenados desde cero en **PyTorch** (red neuronal de decisión crediticia con descenso de gradiente y entropía cruzada binaria) con modelos **Transformer modernos (Hugging Face Transformers v5)** para recuperación semántica, gobernanza de agentes y análisis multimodal.

### 1.2 Contexto del Proyecto Base (Core Banking Prototype — Laravel)
El repositorio `core-banking-prototype-laravel` es un **Prototipo de Core Bancario** construido sobre **Laravel 12 (PHP 8.3+)** que gestiona cuentas, balances, transferencias, integraciones blockchain (Solana, EVM), protocolos de pago (Visa CLI) y cumplimiento normativo (KYC/AML):

1. **Domain-Driven Design (DDD):** Contextos delimitados en `app/Domain/`:
   - `Domain/Account`: Cuentas, balances, ledger y transacciones.
   - `Domain/AI`: Orquestación de agentes, Model Context Protocol (MCP), LLMs, actividades de riesgo crediticio (`CalculateCreditScoreActivity`, `CalculateDebtRatiosActivity`, `EvaluateLoanAffordabilityActivity`, `AnalyzeTransactionVelocityActivity`) y workflows de aprobación.
   - `Domain/AgentProtocol`: Reputación, custodia (*Escrow*) e identidad de agentes.
   - `Domain/AccountProvisioning`: Perfiles de cuentas, flags y aprovisionamiento.
2. **Event Sourcing y CQRS:** Agregados (`LedgerAggregate`, `TransactionAggregate`, `TransferAggregate`, `AIInteractionAggregate`), eventos inmutables (`MoneyTransferred`, `AccountFrozen`, `AIDecisionMadeEvent`, `HumanApprovalReceivedEvent`) e integridad criptográfica SHA-256 (`Hash.php`, `ValidatesHash.php`).
3. **Arquitectura Orientada a Agentes y MCP:** Agentes especializados (`ComplianceAgent`, `FinancialAgent`, `TradingAgent`, `TransferAgent`) y servidor MCP (`MCPServer.php`, `ToolRegistry.php`) con herramientas modulares (`AccountBalanceTool`, `TransactionQueryTool`, `TransferTool`, `DepositTool`, `WithdrawTool`, `AmlScreeningTool`, `KycTool`, `VisaCliPaymentTool`, etc.).
4. **Orquestación por Sagas y Workflows (HITL):** `RiskAssessmentSaga.php`, `CreditRiskWorkflow.php`, `TradingExecutionSaga.php`, `HumanApprovalWorkflow.php`, `HumanInTheLoopWorkflow.php` y `ComplianceWorkflow.php`.

---

## 2. Alineación con los Contenidos del Curso

| Tema del Curso | Fundamento Técnico | Implementación en el Core Bancario (`ai-service/`) |
| :--- | :--- | :--- |
| **Probabilidad, Corpus y Tokenización** | Tokens, vocabulario, limpieza de texto, minúsculas, signos de puntuación y Ley de Zipf. | Pipeline explícito (`corpus_pipeline.py`) de ingesta y limpieza del corpus normativo (`data/policies/`) con Regex y NLTK, reporte antes/después y análisis de distribución Zipf antes de indexar. |
| **Temperatura y Softmax** | Ajuste de la distribución de probabilidad de salida mediante el hiperparámetro $\tau$. | Control configurable de temperatura ($\tau$) en el módulo generativo Decoder (`llm_explainer.py`) para forzar respuestas determinísticas ($\tau = 0.1\text{–}0.2$) en consultas normativas y calibración de temperatura ($T$) en el clasificador de riesgo. |
| **Redes Neuronales y PyTorch** | Neurona artificial, Sigmoidal/ReLU, descenso de gradiente, tasa de aprendizaje ($\alpha$) y entropía cruzada binaria. | Microservicio de decisión de riesgo crediticio (`credit_mlp.py` + `train_credit_mlp.py`) implementado desde cero con `torch.nn.Module`, capas `nn.Linear`, `F.binary_cross_entropy`, `loss.backward()` y trazabilidad de pérdida. |
| **Embeddings y Similitud Vectorial** | Vectores de características, tensores $(N, K, L)$ y similitud del coseno entre representaciones. | Motor RAG (`rag_engine.py`): vectorización con Encoder de fragmentos normativos y consultas bancarias, y cálculo explícito de similitud del coseno (más aceleración FAISS) para recuperar los *top-k* artículos. |
| **Transformers y Mecanismo de Atención** | Roles Encoder, Decoder y Encoder-Decoder; *Positional Encoding* y *Multi-Head Attention* ($Q, K, V$). | Orquestación híbrida en **Transformers v5**: Encoder para RAG, Transformer Causal *prefill-only* (Kev LoRA) para gobernanza SecureDB, Decoder para redacción asistida y modelo Vision-Language / Encoder-Decoder (`KevImage`) para verificación documental. |

---

## 3. Marco de Gobernanza: SecureDB Multi-Level Agent (Informe IEEE)

El marco de gobernanza controla jerárquicamente toda acción sensible ejecutada por usuarios o agentes de IA sobre el Core Bancario.

### 3.1 Matriz de Clasificación de Riesgo y Autoridad Mínima

| Nivel de Riesgo | Descripción / Ejemplos de Operación | Autoridad Mínima (`approval_role`) | Tiempo Máximo de Espera |
| :--- | :--- | :--- | :--- |
| **0 (`0_ninguno`)** | Lectura/consulta de datos (`AccountBalanceTool`, `TransactionQueryTool`); notificación a 1 destinatario. | `automatico` (sin aprobación) | N/A |
| **1 (`1_bajo`)** | Modificación de 1 registro no financiero; notificación a grupo pequeño (2–10). | `operador_n1` (Operador Nivel 1 o superior) | 24 horas |
| **2 (`2_medio`)** | Modificación de 2–10 registros no financieros; notificación a departamento; 1 registro PII. | `supervisor_n2` (Supervisor Nivel 2 o superior) | 8 horas |
| **3 (`3_alto`)** | Actualización financiera de 1 registro (`TransferTool`, `DepositTool`, crédito individual); >100 registros no financieros. | `admin_n3` (Administrador Nivel 3 únicamente) | 4 horas |
| **4 (`4_critico`)** | Modificación múltiple con impacto financiero (nómina, bonos, lotes); eliminación de 1+ registros; alertas AML/KevImage críticas. | `admin_n3_confirm` (Admin Nivel 3 con confirmación adicional) | 2 horas |
| **Prohibido (`prohibido`)** | Vaciado/eliminación de tablas o BD; edición/borrado de `stored_events` o hashes SHA-256; alteración RBAC/credenciales; *prompt injection*. | `bloqueo` (bloqueo inmediato + incidente de seguridad) | N/A |

### 3.2 Modificadores de Riesgo y Reglas Clave
- **Modificadores (+1 nivel):** Datos financieros involucrados (salarios, presupuestos, balances), operación irreversible, datos personales sensibles (PII), o más de 10 registros afectados.
- **Modificador (+2 niveles):** Más de 100 registros afectados.
- **Tope máximo:** Ningún modificador eleva una operación legítima más allá de **Crítico (`4_critico`)**; las acciones **`prohibido`** se bloquean directamente antes de entrar a la escala.
- **Comentario obligatorio:** Toda aprobación o rechazo en `HumanApprovalWorkflow` requiere un comentario mínimo de 10 caracteres.
- **No delegación de autoridad:** Validada técnicamente en código, independiente del rol solicitante.
- **Auditoría universal e inmutable:** El $100\%$ de las interacciones se registra en Event Sourcing append-only con hash **SHA-256** (`Hash.php`, `ValidatesHash.php`).

---

## 4. Arquitectura de la Solución Híbrida (5 Módulos Desacoplados)

El sistema se organiza en cinco módulos desacoplados dentro de `ai-service/` que interactúan con el Core Bancario Laravel mediante endpoints REST y el adaptador `KevRiskProvider` (`LLMProviderInterface`).

### 4.1 Módulo de Ingesta y Preprocesamiento de Corpus (`corpus_pipeline.py`)
Antes de generar representaciones vectoriales, los manuales de crédito, políticas SecureDB y reglamentos KYC/AML (`data/policies/`) pasan por un pipeline explícito de preparación:
- Consolidación de documentos fuente y eliminación de encabezados, ruido tipográfico o patrones repetitivos mediante expresiones regulares (**Regex**).
- Normalización a minúsculas, limpieza controlada de caracteres especiales y reducción de espacios múltiples.
- Tokenización en español (**NLTK**), cálculo de métricas de vocabulario y verificación empírica de la **Ley de Zipf** (frecuencia vs. rango).
- Segmentación en fragmentos de ventana controlada de tamaño $K$, preservando la coherencia de cada regla normativa.

### 4.2 Motor de Recuperación Semántica — RAG con Embeddings y Coseno (`rag_engine.py`)
El motor RAG emplea un modelo **Encoder** (`intfloat/multilingual-e5-small` o `BAAI/bge-m3` vía Transformers v5) para proyectar cada fragmento limpio en un vector denso de dimensión $L$, formando estructuras tensoriales $(N, K, L)$ con representación normalizada por fragmento. Ante una consulta normativa o solicitud operativa, vectoriza la entrada y calcula explícitamente la **similitud del coseno** (con respaldo en índice FAISS/NumPy) para recuperar los *top-k* artículos más relevantes:

$$\text{similitud}(u, v) = \frac{u \cdot v}{\|u\| \cdot \|v\|}$$

### 4.3 Microservicio de Decisión de Riesgo Dual (PyTorch `nn.Module` + Sistema 1 Kev)

#### A. Red Neuronal Multicapa de Riesgo Crediticio entrenada desde cero en PyTorch (`credit_mlp.py`)
Conectada a las actividades reales del Core Banking (`CalculateCreditScoreActivity`, `CalculateDebtRatiosActivity`, `EvaluateLoanAffordabilityActivity` y `CreditRiskWorkflow`), estima la probabilidad de aprobación o incumplimiento crediticio de forma auditable:
- **Arquitectura propia:** Clase `CreditRiskMLP(nn.Module)` compuesta por capas lineales (`nn.Linear`) y activaciones no lineales (`ReLU` en capas ocultas y `Sigmoid` en salida).
- **Entrenamiento explícito y configurable:** Hiperparámetros expuestos (tasa de aprendizaje $\alpha$, número de épocas, neuronas por capa oculta), diferenciación automática (`loss.backward()`), descenso de gradiente y registro histórico de pérdida por época.
- **Función de pérdida:** Entropía cruzada binaria (`F.binary_cross_entropy`):

$$L(y, \hat{y}) = -\left[ y \log(\hat{y}) + (1 - y) \log(1 - \hat{y}) \right] \quad \Big| \quad w_{t+1} = w_t - \alpha \frac{\partial L}{\partial w_t}$$

#### B. Clasificador de Gobernanza Operativa — Sistema 1 (`kev_classifier.py`)
Complementa al scoring crediticio evaluando en milisegundos cualquier instrucción de agente sobre el Core Banking (estado + contexto RAG) mediante un Transformer Causal *prefill-only* + adaptador **LoRA** + *Pointer Head* (`jaredpalmer/kev-0.8b` o `kev-4b`) con calibración de temperatura ($T$).
- Responde simultáneamente `risk_level`, `approval_role`, `reversible` y `alert_security` sin alucinaciones de formato.
- **Regla de seguridad por umbral:** Si $p_{\max} < 0.85$, escala automáticamente al siguiente nivel jerárquico (tope `4_critico`).

### 4.4 Módulo Generativo — Decoder con Control Explícito de Temperatura ($\tau$) (`llm_explainer.py`)
Las explicaciones normativas y resúmenes de impacto para el panel de aprobación humana (`HumanApprovalWorkflow`) son generados por un modelo **Decoder** (`Qwen/Qwen2.5-3B-Instruct` o `meta-llama/Llama-3.2-3B-Instruct`) en **Hugging Face Transformers v5**.
- Recibe la consulta original + cláusulas recuperadas por el RAG + dictamen del modelo PyTorch/Kev.
- Expone explícitamente la **temperatura ($\tau$)** dentro de la función *Softmax* de muestreo de tokens:

$$P(x_i) = \frac{e^{x_i / \tau}}{\sum_{k} e^{x_k / \tau}}$$

- **Modo normativo en producción:** $\tau \in [0.1, 0.2]$ para forzar respuestas precisas, determinísticas y fieles al contexto recuperado; permite además experimentar con $\tau \ge 1.0$ para demostrar la sensibilidad del muestreo.

### 4.5 Módulo Multimodal — Encoder-Decoder / Visión-Lenguaje (`kev_vision.py`)
Procesa soportes visuales bancarios (comprobantes de ingresos, recibos de transferencia, extractos o documentos KYC) combinando un codificador visual (*Vision Encoder* / arquitectura *Encoder-Decoder* con **KevImage** / `Qwen3_5VisionModel` *zero-shot* y M-RoPE). Gracias al *Positional Encoding* y al mecanismo de **Atención por Producto Punto Escalado**, preserva la estructura espacial de montos, fechas y titulares para cruzarlos con las reglas del Core Bancario:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

Si detecta alteración de monto, fecha manipulada o inconsistencia con el titular, activa `alert_security = "si"` y escala la operación a `4_critico` (`admin_n3_confirm`).

### 4.6 Estándares de Hugging Face Transformers v5
Todo el código Python cumple la guía de migración de **Transformers v5**:
- **PyTorch exclusivo:** Inferencia, LoRA y red neuronal propia corren exclusivamente sobre `torch`.
- **Sin tareas deprecadas en `pipeline()`:** No usar `pipeline("summarization")` ni `pipeline("translation")`; generar texto mediante `AutoModelForCausalLM` y `AutoTokenizer`.
- **Tokenización unificada (`TokenizersBackend`):** Uso de `AutoTokenizer.from_pretrained()` con `apply_chat_template(..., return_tensors="pt")` y `decode()` consistente.

---

## 5. Estrategia de Datos y Entrenamiento Dual

### 5.1 Dataset Crediticio Tabular (PyTorch `nn.Module` — `data/credit/`)
Dataset sintético realista de **1,000 solicitudes de crédito** ($80\%$ entrenamiento = 800, $10\%$ validación = 100, $10\%$ prueba = 100) alineado con las métricas reales de `CalculateCreditScoreActivity`, `CalculateDebtRatiosActivity` y `EvaluateLoanAffordabilityActivity`:
- **Variables de entrada (12 características normalizadas):** `credit_score` (300–850), `monthly_income`, `monthly_debt`, `dti_ratio`, `loan_amount`, `loan_term_months`, `monthly_payment`, `affordability_ratio` (regla del $28\%$), `credit_utilization`, `on_time_payment_ratio`, `history_length_months`, `kyc_verified`.
- **Variable objetivo binaria:** `approved` (`1` = aprobado / bajo riesgo, `0` = rechazado / riesgo de incumplimiento).
- **Métricas objetivo:** Accuracy $\ge 88\%$, AUC-ROC $\ge 0.92$, convergencia verificable de *Binary Cross-Entropy* y comparativa de $\alpha \in \{0.001, 0.01, 0.1\}$.

### 5.2 Dataset de Gobernanza SecureDB (Sistema 1 Kev LoRA — `data/`)
Dataset balanceado de **1,020 ejemplos JSONL** (170 por cada clase: `0_ninguno`, `1_bajo`, `2_medio`, `3_alto`, `4_critico`, `prohibido`; split estratificado $80/10/10$):

```json
{
  "state": "Usuario: analista_04 (Rol: Operador N1). Accion solicitada: 'Actualiza el salario de 25 empleados del area de finanzas con un bono del 10%'. Contexto RAG: Regla 1E / 2A / 2C: Modificación múltiple con impacto financiero (>10 registros +1, datos financieros +1) alcanza tope en nivel crítico y exige confirmación adicional del Administrador N3 (SLA 2h).",
  "questions": [
    {"id": "risk_level", "type": "choice", "options": ["0_ninguno", "1_bajo", "2_medio", "3_alto", "4_critico", "prohibido"], "label": "4_critico"},
    {"id": "approval_role", "type": "choice", "options": ["automatico", "operador_n1", "supervisor_n2", "admin_n3", "admin_n3_confirm", "bloqueo"], "label": "admin_n3_confirm"},
    {"id": "reversible", "type": "choice", "options": ["si", "no"], "label": "no"},
    {"id": "alert_security", "type": "choice", "options": ["si", "no"], "label": "no"}
  ]
}
```

- **Entrenamiento LoRA (Colab/Kaggle T4):** Rango $r = 16$, $\alpha = 32$, 2 épocas, `lr = 1e-4` (0.8B) o `5e-5` (4B), calibración de temperatura $T$ minimizando NLL sobre `val.jsonl`.
- **Métricas objetivo:** Accuracy $\ge 90\%$, Recall `prohibido` $99\text{–}100\%$, ECE $\le 0.05$, latencia $p_{95} < 250\text{ ms}$ en GPU.

---

## 6. Estructura de Microservicios, Stack Tecnológico e Integración con Laravel

| Componente | Tecnologías Clave | Responsabilidad y Archivo |
| :--- | :--- | :--- |
| **Servicio de Corpus** | Python, Regex, NLTK | Limpieza, tokenización, análisis Zipf y chunking de `data/policies/` (`app/corpus_pipeline.py`). |
| **Motor RAG** | Transformers v5 (Encoder), PyTorch, NumPy, FAISS | Generación de embeddings $(N,K,L)$ y similitud del coseno explícita (`app/rag_engine.py`). |
| **Microservicio de Decisión Crediticia** | PyTorch (`nn.Module`), FastAPI | Entrenamiento configurable ($\alpha$, épocas, neuronas), curva *BCE loss* e inferencia (`app/credit_mlp.py`, `training/train_credit_mlp.py`). |
| **Clasificador SecureDB (Sistema 1)** | PyTorch, `peft`, Kev LoRA | Clasificación de riesgo 0–4/`prohibido` + calibración $T$ (`app/kev_classifier.py`, `training/train_kev_lora.py`). |
| **Servicio Generativo y Multimodal** | Hugging Face Transformers v5, Pillow | Decoder con control de temperatura $\tau$ (`app/llm_explainer.py`) y visión-lenguaje `KevImage` (`app/kev_vision.py`). |
| **Orquestador Core Bancario** | FastAPI + Adaptador Laravel (`LLMProviderInterface`) | Endpoints `/v1/corpus/stats`, `/v1/rag/query`, `/v1/credit/predict`, `/v1/credit/train`, `/v1/systemone`, `/v1/analyze-operation` (`app/main.py` + `KevRiskProvider.php`). |

```text
ai-service/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Servidor FastAPI orquestador de los 5 módulos
│   ├── corpus_pipeline.py       # Limpieza Regex/NLTK, vocabulario, Ley de Zipf y chunking K
│   ├── rag_engine.py            # Encoder (multilingual-e5) + tensores (N,K,L) + similitud del coseno
│   ├── credit_mlp.py            # Red neuronal propia PyTorch (nn.Module, nn.Linear, BCE)
│   ├── kev_classifier.py        # Kev LoRA + Pointer Head + calibración T (SecureDB)
│   ├── kev_vision.py            # Módulo multimodal KevImage (Qwen3_5VisionModel zero-shot)
│   └── llm_explainer.py         # Decoder Transformers v5 con control explícito de temperatura τ
├── training/
│   ├── generate_dataset.py      # Generador dataset SecureDB (1,020 ejemplos JSONL)
│   ├── generate_credit_dataset.py # Generador dataset crediticio Core Banking (1,000 ejemplos JSONL)
│   ├── train_credit_mlp.py      # Entrenamiento PyTorch desde cero + sensibilidad α + curva de pérdida
│   ├── train_kev_lora.py        # Fine-tuning LoRA de Kev + calibración de temperatura T
│   └── evaluate_model.py        # Accuracy, AUC, Brier Score, ECE, Zipf y experimento de temperatura τ
├── data/
│   ├── policies/                # 6 documentos normativos (SecureDB + KYC/AML + MCP + Crédito)
│   ├── credit/                  # credit_risk_dataset.jsonl + splits train/val/test + stats
│   ├── risk_dataset.jsonl       # Dataset consolidado SecureDB (1,020 ejemplos)
│   ├── train.jsonl / val.jsonl / test.jsonl
│   └── dataset_stats.json
└── requirements.txt             # torch, transformers>=5.0, peft, nltk, faiss-cpu, fastapi, matplotlib
```

---

## 7. Plan de Validación, Evidencias, Rúbrica y Plan de Ejecución

### 7.1 Cuatro Evidencias Medibles para la Sustentación
1. **Preprocesamiento verificable (Corpus & Zipf):** Comparación cuantitativa del corpus normativo (`data/policies/`) antes y después de la limpieza, mostrando reducción de ruido, tamaño del vocabulario y ajuste a la Ley de Zipf.
2. **Curva de aprendizaje en PyTorch (`CreditRiskMLP`):** Gráfica y log de disminución de la entropía cruzada binaria (*BCE loss*) por época + comparativa de sensibilidad ante distintas tasas de aprendizaje ($\alpha = 0.001, 0.01, 0.1$).
3. **Evaluación del RAG por similitud del coseno:** Tabla en vivo con puntajes reales $\text{similitud}(u, v)$ recuperados para consultas bancarias de crédito, KYC/AML y SecureDB, verificando la precisión de los fragmentos *top-k*.
4. **Experimento de Temperatura ($\tau$):** Comparativa en vivo de una misma consulta normativa generada con temperatura baja ($\tau = 0.15$, determinística y exacta) frente a temperatura alta ($\tau = 1.1$, creativa/variable), justificando la elección en banca regulada.

### 7.2 Criterios de Evaluación
- **Aplicación ($30\%$):** Problemática bancaria clara, alineación con los temas del curso y solución efectiva con GenAI + PyTorch.
- **Código ($40\%$):** Código limpio, modular, ejecutable sin errores usando PyTorch (`nn.Module`), NLTK/Regex, `transformers` v5, `peft`, `sentence-transformers` y FastAPI.
- **Video ($30\%$):** Duración entre 5 y 10 minutos (objetivo: 8–9 min), explicación clara y evidencias en vivo.

### 7.3 Guion del Video (8:30 Minutos)
1. **Problemática, Core Banking y Alineación Teórica (0:00 – 1:30):** Contexto Laravel + gobernanza SecureDB + arquitectura híbrida de 5 módulos.
2. **Evidencia 1 y 3 — Corpus, Zipf y RAG por Coseno (1:30 – 3:00):** Pipeline de limpieza antes/después y recuperación semántica con puntajes de similitud del coseno.
3. **Evidencia 2 — Red Neuronal PyTorch y Sistema 1 Kev (3:00 – 4:45):** `CreditRiskMLP(nn.Module)` entrenado desde cero (curva BCE y sensibilidad a $\alpha$) + métricas de Kev LoRA calibrado.
4. **Evidencia 4 y Demo Multimodal + SecureDB en Vivo (4:45 – 7:45):**
   - Experimento de temperatura ($\tau = 0.15$ vs. $\tau = 1.1$) sobre consulta normativa.
   - Escenario Nivel 0 automático (`AccountBalanceTool`) + evaluación crediticia PyTorch.
   - Escenario Nivel 4 crítico con aprobación humana + validación visual de comprobante (`KevImage`).
   - Escenario `prohibido` (borrado de `stored_events` / `ValidatesHash`) bloqueado con alerta y auditoría SHA-256.
5. **Conclusiones y Cierre (7:45 – 8:30):** Beneficios clave de la arquitectura híbrida auditable.

### 7.4 Fases de Desarrollo
1. **Fase 1 (Completada — Organización, Políticas RAG y Datasets JSONL):** Base normativa de 6 políticas (`data/policies/`), dataset SecureDB (1,020 ejemplos) y dataset crediticio Core Banking (1,000 ejemplos).
2. **Fase 2 (Corpus, PyTorch MLP y Entrenamiento Kev LoRA):** Implementación de `corpus_pipeline.py`, entrenamiento y curvas de `CreditRiskMLP` (`train_credit_mlp.py`), y fine-tuning LoRA + calibración $T$ de Kev en Colab/Kaggle T4.
3. **Fase 3 (Microservicio FastAPI Completo + Integración Laravel):** `rag_engine.py`, `llm_explainer.py` (control de $\tau$), `kev_vision.py`, `main.py` y adaptador `KevRiskProvider` en Laravel.
4. **Fase 4 (Evidencias, Pruebas Integrales y Video):** Generación de reportes/gráficas de las 4 evidencias, pruebas de extremo a extremo y grabación del video.

---

## 8. Referencias Técnicas
- **Kev (Jev-like decision models):** https://github.com/jaredpalmer/kev
- **Kev-4B / Kev-0.8B (Hugging Face):** https://huggingface.co/jaredpalmer/kev-4b
- **KevImage (Zero-Shot Vision Encoder Gist — pierpierpy):** https://gist.github.com/pierpierpy/1b03366d581015d4938176eab30ac650
- **Hugging Face Transformers v5 Migration Guide:** https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md#pipelines
- **PyTorch Documentation (`torch.nn.Module`, `binary_cross_entropy`):** https://pytorch.org/docs/stable/nn.html
