FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_CACHE=/opt/grantmatch/hub \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=1 MLFLOW_HTTP_REQUEST_TIMEOUT=5
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/base.txt
# pip no admite extras en constraints (snowflake-connector-python[pandas])
RUN sed 's/\[[^]]*\]//' /tmp/base.txt > /tmp/constraints.txt
COPY tests/fixtures/modelo/requirements.txt /tmp/modelo.txt
COPY api/requirements.txt /tmp/api.txt
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -c /tmp/constraints.txt -r /tmp/modelo.txt -r /tmp/api.txt pyarrow==17.0.0 \
    && pip check
COPY src/__init__.py src/contrato.py src/espacios.py src/candidatos_clasicos.py src/pipeline.py src/texto.py src/prediccion.py ./src/
COPY api/preparar_minilm.py ./api/
RUN python -m api.preparar_minilm
ENV HF_HUB_OFFLINE=1
COPY tests/fixtures/modelo/MLmodel tests/fixtures/modelo/input_example.json ./tests/fixtures/modelo/
COPY api/main.py api/esquemas.py api/registro.py ./api/
RUN useradd --create-home --uid 10001 grantmatch \
    && mkdir -p /app/data/api && chown -R grantmatch /app/data
ENV GRANTMATCH_REGISTRO_DIR=/app/data/api
VOLUME /app/data/api
USER grantmatch
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
