# Rol 3. Una imagen, dos servicios del compose (contexto de build: proyecto_final/):
#   tablero    → streamlit (CMD por defecto), puerto 8501
#   monitoreo  → `command: sleep infinity`; kestra/monitoreo.yml hace
#                `docker exec grantmatch-monitoreo python -m monitoreo.correr --lote <id>`
# Servicios separados: si el tablero se cae, el monitoreo sigue corriendo.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app

COPY monitoreo/tablero/requirements.txt /tmp/requirements.txt
# torch en versión CPU (la de PyPI en Linux trae CUDA, ~2.5 GB), igual que batch/Dockerfile del Rol 1
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /tmp/requirements.txt
# El modelo de embeddings queda en la imagen: monitorear un lote no descarga nada
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Solo lo que usa el monitoreo: el contrato, el pipeline (mismas features que el modelo) y monitoreo/.
# PROD.LOTES trae las columnas crudas (sin coseno): el coseno se calcula con src/texto.py, el mismo
# código del modelo, y la caché data/processed/emb_*.parquet si está montada. Si aun así no se puede,
# el monitoreo lo registra como alerta `feature_no_monitoreada`, no lo calla.
# monitoreo/referencia.json (cuantiles de 2024, sin datos) va dentro de la imagen: no hace falta pares_train.
COPY src/__init__.py src/contrato.py src/pipeline.py src/texto.py src/tracking.py src/datos.py /app/src/
COPY monitoreo /app/monitoreo
COPY docs/seleccion.json /app/docs/seleccion.json

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "monitoreo/tablero/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
