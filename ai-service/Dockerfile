FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

# Dependencias del sistema mínimas para Pillow y compilaciones ligeras
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Instalar PyTorch CPU primero (imagen mucho más liviana y rápida en Windows/Docker Desktop)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Instalar resto de dependencias del proyecto
COPY requirements.txt .
RUN grep -v "^torch" requirements.txt > requirements-no-torch.txt \
    && pip install --no-cache-dir -r requirements-no-torch.txt \
    && python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

# Copiar código, políticas, datasets y tests
COPY pytest.ini .
COPY app ./app
COPY data ./data
COPY training ./training
COPY tests ./tests

RUN mkdir -p /app/artifacts

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
