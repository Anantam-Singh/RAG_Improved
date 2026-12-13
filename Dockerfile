# PrecisionRAG API + web app (CPU). Models are downloaded on the first start and cached in the /app/.cache volume.
#   docker compose up -d        → http://localhost:8765
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEVICE=cpu QDRANT_URL=http://qdrant:6333 HF_HOME=/app/.cache/hf MODELS_DIR=/app/.cache/models

WORKDIR /app

# CPU-only PyTorch first (the default wheel bundles CUDA and is several GB larger)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
COPY requirements.txt .
RUN grep -vE '^(torch|ragas|langchain|datasets|matplotlib|pytest)' requirements.txt > requirements.serve.txt \
 && pip install -r requirements.serve.txt

COPY precisionrag ./precisionrag
COPY api ./api
COPY web ./web
COPY results ./results
COPY eval ./eval
COPY config.yaml .

RUN useradd --create-home --uid 10001 app && mkdir -p /app/data /app/.cache && chown -R app /app
USER app

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/health/live', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8765", "--proxy-headers", "--forwarded-allow-ips", "*"]
