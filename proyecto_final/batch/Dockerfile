# [ROL 1] Imagen del flujo batch (kestra/produccion_lotes.yml). Desde proyecto_final/:
#   docker build -f batch/Dockerfile -t grantmatch-batch:local .
FROM python:3.11-slim

# libgomp: lo necesita LightGBM (por si el champion pasa a ser el challenger)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# torch en versión CPU: la de PyPI en Linux trae CUDA (~2.5 GB)
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
# El modelo de embeddings queda dentro de la imagen: puntuar no descarga nada
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY src ./src
# src/prediccion.py:firma_entrada() lee la firma del modelo de tests/fixtures aunque el modelo venga
# del registry; sin estos archivos `predecir` falla dentro de la imagen.
COPY tests/fixtures/modelo/MLmodel tests/fixtures/modelo/input_example.json ./tests/fixtures/modelo/
COPY tests/fixtures/champion.json ./tests/fixtures/champion.json
