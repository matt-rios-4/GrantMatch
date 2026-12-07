"""Contrato de interfaces del proyecto final (PSet 3 + PSet 4). Lo mantiene el Tech Lead: si cambias algo aquí, avisa al equipo."""
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[1]
load_dotenv(RAIZ / ".env")  # MLFLOW_TRACKING_URI, OPENALEX_MAILTO, ...
DATA = RAIZ / "data"
CRUDOS = DATA / "raw"
PROCESADOS = DATA / "processed"
FIXTURES = RAIZ / "tests" / "fixtures"

# Snapshot de la OBT del PSet 2 (OBT.OBT_AWARD_WORK exportada de Snowflake a CSV)
CSV_OBT = CRUDOS / "obt_award_work_full.csv"
TABLA_ORIGEN = "OBT.OBT_AWARD_WORK"

# Salidas del Rol 1
PARES_TRAIN = PROCESADOS / "pares_train.parquet"
PARES_TEST = PROCESADOS / "pares_test.parquet"
MANIFEST = PROCESADOS / "manifest.json"
EMB_WORKS = PROCESADOS / "emb_works.parquet"
EMB_AWARDS = PROCESADOS / "emb_awards.parquet"
MODELO_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"

# Muestra chica para desarrollar sin los datos reales (no sirve para reportar métricas)
MUESTRA = FIXTURES / "pares_muestra.parquet"
MANIFEST_MUESTRA = FIXTURES / "manifest_muestra.json"

# Llaves y target
GRUPO = "work_key"
LLAVES = ["work_key", "award_key"]
TARGET = "label"
COLUMNAS_TEXTO = ["award_title", "award_description", "work_title", "work_abstract"]

# Corte temporal: train/CV con 2017-2024, prueba con 2025; 2026 queda fuera (año incompleto)
ANIOS_TRAIN = (2017, 2024)
ANIO_TEST = 2025
NEGATIVOS_POR_POSITIVO = 4
SEMILLA = 42

# Validación y métricas
N_FOLDS = 5            # GroupKFold por work_key
K = 3                  # top-3 avisos por publicación, como en el PSet 1
METRICA_TECNICA = "ap"  # average precision (PR-AUC)
METRICA_NEGOCIO = "p_at_3"

# MLflow
EXPERIMENTO = "grantmatch"
MODELO_REGISTRADO = "grantmatch-modelo"
FASES = ("baseline", "candidato", "ablacion", "tuning", "final")
FAMILIAS = ("dummy", "regla", "lineal", "bagging", "boosting", "red_neuronal", "sota")

# ---------------------------------------------------------------------------
# PSet 4: servicio, simulación, monitoreo y reentrenamiento
# ---------------------------------------------------------------------------
import os

DOCS = RAIZ / "docs"
SELECCION = DOCS / "seleccion.json"  # números del PSet 3 (CV, umbral, run_ids)

# Modelo en producción: siempre por alias, nunca por archivo copiado
ALIAS_CHAMPION = "champion"
ALIAS_CHALLENGER = "challenger"
URI_MODELO = os.getenv("GRANTMATCH_MODELO_URI", f"models:/{MODELO_REGISTRADO}@{ALIAS_CHAMPION}")
RUN_ID_PSET3 = "c8b890ff52e74715bf1d1ef5ba95b89b"  # versión 1, HGB tuneado
MODELO_FIXTURE = FIXTURES / "modelo"               # mlflow.sklearn.save_model de la versión 1 (CI)
MUESTRA_FIXTURE = FIXTURES / "muestra_test.parquet"  # muestra fija de test para reproducir la métrica

# Decisión (PSet 3): umbral que minimiza el costo esperado en los OOF de la CV
UMBRAL = 0.09524484365908052
DECISION_POSITIVA = "alertar"      # se envía el aviso del award al investigador
DECISION_NEGATIVA = "no_alertar"
COSTO_FP_USD = 2.0
COSTO_FN_USD = 20.0

# Deriva conceptual: AP de cada lote frente a la CV del champion (GroupKFold, PSet 3)
CV_AP_MEDIA = 0.4179075930800596
CV_AP_STD = 0.007163619758154137
CV_P3_MEDIA = 0.363985644922947
CV_P3_STD = 0.0031397074000554534

# Respaldo: la regla de negocio del PSet 3 reemplaza al modelo
VAR_RESPALDO = "GRANTMATCH_RESPALDO"  # "1" fuerza el respaldo (interruptor)
FAMILIA_RESPALDO = "regla"

# Simulación: 2025 en lotes mensuales; el target de un lote llega un lote después
LOTES = [f"{ANIO_TEST}-{m:02d}" for m in range(1, 13)]
LOTE_DERIVA = f"{ANIO_TEST}-13D"   # copia alterada de 2025-12 (la alteración la documenta el Rol 1)
RETRASO_TARGET_LOTES = 1

# Snowflake: esquema de producción en la base del PSet 2
ESQUEMA_PROD = "PROD"
TABLA_LOTES = f"{ESQUEMA_PROD}.LOTES"
TABLA_PREDICCIONES = f"{ESQUEMA_PROD}.PREDICCIONES"
TABLA_MONITOREO = f"{ESQUEMA_PROD}.MONITOREO"
TABLA_ALERTAS = f"{ESQUEMA_PROD}.ALERTAS"

# MLflow: fase de las corridas del PSet 4
FASES = FASES + ("reentrenamiento",)
MLFLOW_URI_DOCKER = "http://mlflow:5000"  # dentro de la red del compose; desde el host, MLFLOW_TRACKING_URI
