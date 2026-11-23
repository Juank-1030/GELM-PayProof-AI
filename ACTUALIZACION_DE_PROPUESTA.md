# Actualización de Propuesta Técnica y Plan de Implementación (1 Semana)

**Proyecto:** GELM-PayProof-AI — Core Bancario con Arquitectura de IA Híbrida, Gobernanza SecureDB y Monitoreo en Neo4j  
**Modalidad de Ejecución:** 100% ejecutable en **Google Colab (GPU T4)** + Repositorio modular con suite de pruebas (`pytest`), **sin despliegue en servidores externos**.

---

## 1. Resumen Ejecutivo y Estrategia de Viabilidad (Entrega en 1 Semana)

Para garantizar una entrega sólida, sin riesgos de tiempos de cómputo ni cuellos de botella de infraestructura en el plazo de **una semana**, la propuesta adopta una **estrategia híbrida pragmática**:

1. **Sin despliegue de infraestructura pesada:** Todo el sistema se empaqueta en módulos Python limpios dentro de `ai-service/` y se orquesta en un **Notebook maestro de Google Colab** que corre de principio a fin en **menos de 8 minutos**.
2. **Entrenamiento dual viable:**
   - **Red Neuronal propia desde cero en PyTorch (`nn.Module`):** Aplicada a datos tabulares de **Riesgo Crediticio** (1,000 registros con 12 variables financieras). Al ser una arquitectura tabular compacta (~1,000 parámetros), **entrena desde cero en 5 segundos** y permite demostrar explícitamente la neurona artificial, función Sigmoidal, Entropía Cruzada Binaria (*BCE*), `loss.backward()` y el efecto de la tasa de aprendizaje ($\alpha$).
   - **Modelos Transformer preentrenados + Fine-Tuning ligero (LoRA):** En lugar de entrenar un LLM desde cero (inviable en tiempo), utilizamos modelos preentrenados de Hugging Face (**Transformers v5**) para **RAG (Encoder)**, **Generación controlada por temperatura $\tau$ (Decoder)**, **Análisis Multimodal (Encoder-Decoder)** y aplicamos un **Fine-Tuning rápido con LoRA (~4–5 min en Colab T4)** sobre nuestro dataset `risk_dataset.jsonl` (1,020 ejemplos) para la clasificación de gobernanza **SecureDB**.
3. **Monitoreo y trazabilidad en grafo con Neo4j:** Cada decisión crediticia, recuperación RAG y evaluación SecureDB se registra como nodos y relaciones en **Neo4j** (compatible con *Neo4j AuraDB Free* desde Colab y con modo local/exportador *Cypher* de respaldo).
4. **Calidad verificada con Tests (`pytest`):** Suite de pruebas unitarias automatizadas ejecutable directamente desde Colab (`!pytest -v`).

---

## 2. Alineación Exacta con las Notas y Contenidos del Curso

| Tema de las Notas del Curso | Conceptos y Fórmulas Clave | Qué se Implementará en el Proyecto | Archivo / Evidencia |
| :--- | :--- | :--- | :--- |
| **1. Probabilidad, Corpus y Tokenización** | Tokens, vocabulario ($V$), limpieza con Regex, normalización a minúsculas, signos de puntuación, ventanas de contexto ($K$) y **Ley de Zipf** ($f \propto 1/r$). | Pipeline que toma las 6 políticas bancarias (`data/policies/`), elimina ruido y encabezados, tokeniza en español, segmenta en ventanas $K$ y grafica la curva frecuencia-rango (Ley de Zipf) comparando el corpus **antes vs. después**. | `app/corpus_pipeline.py` <br> **Evidencia 1** |
| **2. Embeddings y Similitud Vectorial (RAG)** | Vectores densos de dimensión $L$, tensores $(N, K, L)$ y **Similitud del Coseno**: <br> $\text{sim}(u, v) = \frac{u \cdot v}{\|u\| \cdot \|v\|}$ | Motor RAG con un Transformer **Encoder** preentrenado (`intfloat/multilingual-e5-small`) que vectoriza los fragmentos limpios y calcula explícitamente la similitud del coseno en PyTorch/NumPy para recuperar el *top-k* normativo. | `app/rag_engine.py` <br> **Evidencia 3** |
| **3. Redes Neuronales y PyTorch** | Neurona artificial ($z = w^T x + b$), activación **Sigmoidal** ($\sigma(z)$) y ReLU, **Entropía Cruzada Binaria (BCE)** y descenso de gradiente ($w_{t+1} = w_t - \alpha \frac{\partial L}{\partial w_t}$). | Clase `CreditRiskMLP(nn.Module)` con capas `nn.Linear`, ciclo de entrenamiento explícito (`loss.backward()`, actualización con learning rate $\alpha$) sobre `credit_risk_dataset.jsonl` y comparativa de curvas de pérdida para $\alpha \in \{0.001, 0.01, 0.1\}$. | `app/credit_mlp.py` <br> `training/train_credit_mlp.py` <br> **Evidencia 2** |
| **4. Temperatura ($\tau$) y Softmax** | Control de la distribución de probabilidad sobre el vocabulario: <br> $P(x_i) = \frac{e^{x_i / \tau}}{\sum_k e^{x_k / \tau}}$ | Módulo generativo con Transformer **Decoder** preentrenado que redacta el dictamen normativo controlando $\tau$: modo determinístico bancario ($\tau = 0.15$) frente a modo creativo/variable ($\tau = 1.1$). | `app/llm_explainer.py` <br> **Evidencia 4** |
| **5. Transformers y Mecanismo de Atención** | Roles **Encoder**, **Decoder** y **Encoder-Decoder**; *Positional Encoding* y Atención por Producto Punto Escalado: <br> $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ | 1) **Encoder** en RAG.<br>2) **Fine-Tuning LoRA** de modelo preentrenado para clasificar riesgo SecureDB (Niveles 0–4 y `prohibido`).<br>3) **Encoder-Decoder Multimodal** para extraer y validar montos/fechas de comprobantes visuales. | `app/kev_classifier.py` <br> `app/kev_vision.py` <br> `training/train_kev_lora.py` |
| **6. Monitoreo en Base de Datos de Grafos** | Trazabilidad auditable de decisiones de IA, reglas aplicadas y autoridad requerida. | Conector **Neo4j** que registra en tiempo real el grafo de decisión: `(:Usuario)-[:SOLICITA]->(:Operacion)-[:EVALUADA_POR]->(:ModeloIA)-[:SUSTENTADA_EN]->(:ReglaRAG)`. | `app/neo4j_monitor.py` |

---

## 3. Selección y Rol de los Modelos (Clarificación Técnica)

Para no sobrecargar Google Colab ni mezclar conceptos, utilizaremos exactamente **1 red propia en PyTorch** y **modelos preentrenados ligeros de Hugging Face** donde cada uno cumple un rol pedagógico específico de tus notas:

1. **Modelo 1 — Red Neuronal Propia (`CreditRiskMLP` en PyTorch `nn.Module`):**
   - **Origen:** Creada y entrenada 100% desde cero por nosotros.
   - **Tamaño / Tiempo:** 3 capas `nn.Linear` (12 $\rightarrow$ 32 $\rightarrow$ 16 $\rightarrow$ 1 neurona Sigmoidal). Entrena en **5 segundos**.
   - **Propósito:** Evaluar solicitudes de crédito (`aprobado = 1` / `rechazado = 0`) y demostrar matemáticamente el entrenamiento en PyTorch (*BCE loss* y tasa de aprendizaje $\alpha$).
2. **Modelo 2 — Transformer Encoder Preentrenado (`intfloat/multilingual-e5-small`):**
   - **Origen:** Modelo preentrenado de Hugging Face (~450 MB, listo para usar).
   - **Propósito:** Transformar el corpus normativo limpio en tensores de embeddings $(N, K, L)$ y calcular la **similitud del coseno** en el motor RAG.
3. **Modelo 3 — Transformer Preentrenado con Fine-Tuning LoRA (`Qwen2.5-0.5B/1.5B` o `kev-0.8b`):**
   - **Origen:** Modelo preentrenado existente al que le aplicamos **Fine-Tuning con `peft` (LoRA)** en Colab usando nuestro dataset `risk_dataset.jsonl` (1,020 ejemplos).
   - **Propósito:** Clasificar operaciones bancarias según la matriz **SecureDB** (`0_ninguno` a `4_critico` y `prohibido`) y actuar como **Decoder** con control explícito de **Temperatura ($\tau$)** para explicar la decisión.
4. **Modelo 4 — Transformer Multimodal Preentrenado (Visión-Lenguaje / `Qwen2-VL-2B-Instruct` o `KevImage`):**
   - **Origen:** Modelo preentrenado *zero-shot* (sin necesidad de reentrenar imágenes).
   - **Propósito:** Demostrar la arquitectura **Encoder-Decoder** y la atención $Q,K,V$ leyendo un comprobante bancario válido vs. un comprobante adulterado.

---

## 4. Detalle de Lo Que Se Implementará por Módulo

### 4.1. Insumos y Datasets (YA COMPLETADOS al 100%)
- **Corpus Normativo RAG (`ai-service/data/policies/`):** 6 documentos normativos (Matriz SecureDB, Modificadores, KYC/AML, Herramientas MCP, Acciones Prohibidas y Política de Riesgo Crediticio).
- **Dataset de Gobernanza SecureDB (`ai-service/data/risk_dataset.jsonl`):** 1,020 ejemplos balanceados (170 por clase) con splits `train.jsonl` (816), `val.jsonl` (102) y `test.jsonl` (102).
- **Dataset de Riesgo Crediticio (`ai-service/data/credit/credit_risk_dataset.jsonl`):** 1,000 solicitudes de crédito balanceadas (500 aprobadas / 500 rechazadas) con 12 variables financieras normalizadas y splits 800/100/100.

### 4.2. Módulos de Código a Implementar Ahora (`ai-service/`)
1. **`app/corpus_pipeline.py` (Preprocesamiento y Ley de Zipf):**
   - Carga los `.md` de `data/policies/`, aplica limpieza con expresiones regulares, normalización a minúsculas y tokenización en español.
   - Calcula estadísticas **antes y después** (total de tokens, tamaño de vocabulario $|V|$, porcentaje de reducción de ruido, top-20 tokens más frecuentes y tabla de rango vs. frecuencia para graficar la **Ley de Zipf**).
   - Segmenta el texto en ventanas de tamaño $K$ preservando el identificador de cada regla (`Regla 1A`, `Regla 6B`, etc.).
2. **`app/rag_engine.py` (Embeddings $(N,K,L)$ y Similitud del Coseno):**
   - Codifica los fragmentos con el modelo **Encoder** y construye la representación tensorial.
   - Implementa la función explícita `cosine_similarity_matrix(query_vec, doc_matrix)` siguiendo la ecuación $\frac{u \cdot v}{\|u\|\|v\|}$ en PyTorch/NumPy y retorna los *top-k* fragmentos con su puntaje exacto.
3. **`app/credit_mlp.py` y `training/train_credit_mlp.py` (Red Neuronal PyTorch):**
   - Define `class CreditRiskMLP(nn.Module)` con capas `nn.Linear`, activaciones `ReLU` y salida `Sigmoid`.
   - Implementa el bucle de entrenamiento con `F.binary_cross_entropy`, `loss.backward()` y descenso de gradiente.
   - Ejecuta el experimento comparativo con tres tasas de aprendizaje ($\alpha \in \{0.001, 0.01, 0.1\}$), guarda los pesos (`credit_mlp.pt`) y genera la gráfica de curvas de aprendizaje.
4. **`app/kev_classifier.py` y `training/train_kev_lora.py` (Fine-Tuning de Modelo Preentrenado — SecureDB):**
   - Ajusta mediante **LoRA (`peft`)** el modelo preentrenado sobre `train.jsonl`, calibra la temperatura $T$ sobre `val.jsonl` y evalúa *Accuracy*, *Recall* en `prohibido` y *ECE* sobre `test.jsonl`.
   - Incluye regla de seguridad por umbral ($p_{\max} < 0.85 \rightarrow$ escalamiento automático de nivel).
5. **`app/llm_explainer.py` (Decoder y Experimento de Temperatura $\tau$):**
   - Utiliza `AutoModelForCausalLM` y `AutoTokenizer` (**Transformers v5**, sin pipelines deprecados).
   - Expone el parámetro `temperature` ($\tau$) y una función demostrativa de `scaled_softmax(logits, tau)` para comparar matemática y textualmente una respuesta normativa con $\tau = 0.15$ vs. $\tau = 1.10$.
6. **`app/kev_vision.py` (Validación Multimodal de Comprobantes):**
   - Genera 2 comprobantes sintéticos de prueba (uno legítimo y uno con monto/fecha alterados) y los analiza con el modelo multimodal, verificando consistencia con la operación solicitada.
7. **`app/neo4j_monitor.py` (Monitoreo y Auditoría en Neo4j):**
   - Conecta con **Neo4j** (vía driver oficial `neo4j` hacia AuraDB) y cuenta con un **modo espejo en memoria + exportador Cypher/Grafo NetworkX** para que funcione en Colab incluso sin credenciales externas.
   - Registra cada operación evaluada, el puntaje del modelo PyTorch, las reglas RAG recuperadas por coseno, el nivel de riesgo SecureDB y alertas de seguridad (`alert_security`).
8. **`tests/` (Suite de Pruebas Unitarias con `pytest`):**
   - `test_corpus_pipeline.py`
   - `test_rag_cosine.py`
   - `test_credit_mlp.py`
   - `test_temperature_softmax.py`
   - `test_neo4j_monitor.py`
9. **`notebooks/GELM_PayProof_AI_Colab_Master.ipynb` (Notebook Maestro para Google Colab):**
   - Cuaderno autocontenido y ordenado por las secciones de la rúbrica, listo para abrir en Colab, ejecutar todas las celdas en `< 8` minutos, visualizar las gráficas, ver el grafo de monitoreo Neo4j y grabar el video de sustentación.

---

## 5. Las 4 Evidencias Medibles + Monitoreo Neo4j para el Video

Durante el video de sustentación (8 minutos) mostraremos directamente en el Notebook de Colab:

1. **Evidencia 1 (Corpus y Ley de Zipf):** Tabla comparativa antes/después de limpiar `data/policies/` + gráfica log-log de la Ley de Zipf.
2. **Evidencia 2 (Curva de Aprendizaje en PyTorch):** Gráfica de disminución de *Binary Cross-Entropy* a lo largo de las épocas para $\alpha = 0.001, 0.01, 0.1$ y métricas de precisión sobre `credit_test.jsonl`.
3. **Evidencia 3 (RAG por Similitud del Coseno):** Consulta bancaria en vivo mostrando los fragmentos normativos recuperados y sus puntajes exactos $\text{sim}(u,v) \in [0, 1]$.
4. **Evidencia 4 (Experimento de Temperatura $\tau$):** Comparación lado a lado de la respuesta del Decoder con $\tau = 0.15$ (determinística y apegada a la norma) frente a $\tau = 1.1$ (variable), junto con la distribución de probabilidad Softmax.
5. **Demostración Integrada + Grafo Neo4j:** Ejecución de los 4 casos bancarios (Nivel 0 lectura, Nivel 3/4 crédito y nómina, comprobante visual adulterado y bloqueo de acción `prohibido`) visualizando el grafo de auditoría generado en **Neo4j**.

---

## 6. Cronograma de Ejecución (1 Semana)

| Día | Actividad Principal | Entregable Verificable |
| :---: | :--- | :--- |
| **Día 1 (Hoy)** | Organización de `ai-service/`, 6 políticas RAG y generación de los 2 datasets JSONL (1,020 SecureDB + 1,000 Crédito). | **100% Completado** (`data/policies/`, `data/*.jsonl`, `data/credit/*.jsonl`). |
| **Día 2** | Implementación de `corpus_pipeline.py`, `rag_engine.py`, `credit_mlp.py` y `train_credit_mlp.py`. | Evidencias 1, 2 y 3 funcionando con gráficas y métricas. |
| **Día 3** | Implementación de `llm_explainer.py` (Temperatura $\tau$), `kev_classifier.py`, `train_kev_lora.py` y `kev_vision.py`. | Fine-tuning LoRA, Evidencia 4 ($\tau$) y validación visual de comprobantes. |
| **Día 4** | Implementación del monitor en grafo `neo4j_monitor.py` y suite completa de pruebas `tests/` (`pytest`). | Todos los tests pasando (`pytest -v`) y grafo Neo4j/Cypher generado. |
| **Día 5** | Ensamblaje del Notebook Maestro `GELM_PayProof_AI_Colab_Master.ipynb` y prueba completa en Google Colab (GPU T4). | Notebook ejecutado de principio a fin con todas las salidas guardadas. |
| **Días 6–7** | Revisión final de código, ensayo del guion de 8 minutos y grabación del video de sustentación. | Repositorio final + Video de 8 minutos listo para entrega. |
