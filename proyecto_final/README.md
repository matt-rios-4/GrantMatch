# GrantMatch · Proyecto final (PSets 1–4)

Recomendador de awards para publicaciones: dado un work de OpenAlex, puntúa los awards vigentes y avisa al investigador de los que probablemente lo financian. Roles, contrato de interfaces y checklist: [docs/ROLES.md](docs/ROLES.md).

> **Estado:** rama base del PSet 4. Este README se completa al integrar los PRs de cada rol. Las secciones marcadas *(pendiente)* las llena el rol indicado.

## Estructura

| Carpeta | Qué hay | Viene de |
|---|---|---|
| `kestra/` | flujos: `ingesta.yml`, `produccion_lotes.yml`, `monitoreo.yml`, `reentrenamiento.yml` | PSet 2 + PSet 4 |
| `dbt/` | Silver y Gold (star schema) | PSet 2 |
| `spark/` | OBT `OBT.OBT_AWARD_WORK` | PSet 2 |
| `src/`, `notebooks/01–05`, `scripts/` | datos, features, candidatos, tuning, selección | PSet 3 |
| `src/prediccion.py`, `api/` | servicio de predicción | PSet 4 |
| `monitoreo/`, `notebooks/06–07` | simulación, deriva, alertas y tablero | PSet 4 |
| `tests/` | pruebas del PSet 3 y del servicio | PSet 3 + PSet 4 |
| `docs/` | decisiones, evidencia CSV, memos (`historial/`) y `cambios.md` | todos |

`../pset_2/` y `../pset_3/` quedan congelados como historial: no se editan.

## Setup

Python 3.11 y Docker (OrbStack o Docker Desktop).

```bash
cd proyecto_final
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env      # completar Snowflake, KESTRA_PASSWORD y, si aplica, los volúmenes del PSet 3
```

**macOS:** LightGBM necesita `libomp` (`brew install libomp`).

**Snowflake** (la cuenta de prueba del PSet 2 venció):

1. Crear una cuenta de prueba nueva en https://signup.snowflake.com (30 días: crearla cerca de la entrega).
2. En un worksheet, como `ACCOUNTADMIN`, ejecutar `docs/snowflake_setup.sql` y asignar `PSET2_ROLE` a cada usuario (`GRANT ROLE PSET2_ROLE TO USER <usuario>;`).
3. Completar `SNOWFLAKE_ACCOUNT` (con región, p. ej. `AB12345.us-east-2.aws`), `SNOWFLAKE_USER` y `SNOWFLAKE_PASSWORD` en `.env`. Si la cuenta exige MFA, usar llave RSA (`SNOWFLAKE_PRIVATE_KEY_FILE`; los flows de Kestra usan password).
4. Ejecutar `sql/produccion.sql` (crea `PROD.LOTES`, `PREDICCIONES`, `EVALUACION`, `MONITOREO` y `ALERTAS`).
5. Cargar los lotes: `python -m src.lotes --snowflake` (necesita `data/processed/pares_test.parquet`, el mismo archivo con el que se evaluó el champion).
6. Construir la imagen del flujo batch: `docker build -f batch/Dockerfile -t grantmatch-batch:local .`

## Levantar la infraestructura

```bash
mkdir -p data/api && chmod 777 data/api   # registro de la API (el contenedor corre sin privilegios)
docker compose up -d --build              # Kestra, Spark, dbt, MLflow, API, tablero, monitoreo e imagen batch
```

| Servicio | URL |
|---|---|
| Kestra | http://localhost:8080 |
| Spark | http://localhost:8090 |
| MLflow | http://localhost:5050 |
| API | http://localhost:8000 |
| Tablero | http://localhost:8501 |

El registry con el champion vive en el MLflow del PSet 3. Para reutilizarlo, en `.env`: `VOL_MLFLOW_DB=pset_3_mlflow-db` y `VOL_MLFLOW_ARTIFACTS=pset_3_mlflow-artifacts`.

**Sin el registry del Tech Lead** (cualquier otra máquina): `tests/fixtures/modelo/` es una copia del champion (versión 1, run `c8b890ff…`) exportada con `mlflow.sklearn.save_model`; reproduce exacto el AP y el p@3 de test (Δ = 0). Para tener `models:/grantmatch-modelo@champion` en tu MLflow local:

```bash
docker compose up -d mlflow
python scripts/registrar_champion.py   # crea la versión y el alias; si @champion ya existe, no toca nada
```

La corrida importada lleva el tag `run_id_original`; el run_id que se reporta es el original (`tests/fixtures/champion.json`). El Tech Lead regenera la copia con `python scripts/exportar_champion.py --verificar`.

## Orden de ejecución desde cero

1. **Fuente → Raw → Bronze:** `kestra/ingesta.yml` *(Rol 1)*
2. **Silver → Gold:** `dbt build` (lo dispara la ingesta)
3. **OBT:** `spark/run_obt.sh` (lo dispara la ingesta)
4. **EDA y modelo:** `notebooks/01–05` (ver la sección de notebooks del PSet 3 en `../pset_3/README.md`)
5. **Registro:** `models:/grantmatch-modelo@champion` (versión 1)
6. **API:** `docker compose up -d api` (imagen `ghcr.io/matt-rios-4/grantmatch-api:<sha>` de `cd.yml`; `API_TAG` en `.env` fija la versión) (o `uvicorn api.main:app` con `MLFLOW_TRACKING_URI`). Detalle, registro de predicciones y recarga del modelo en [`api/README.md`](api/README.md).

   ```bash
   python3 -c 'import json; d=json.load(open("tests/fixtures/modelo/input_example.json"), parse_constant=lambda _: None); print(json.dumps({"pares": [dict(zip(d["columns"], d["data"][0]))]}))' > /tmp/par.json
   curl -s -X POST localhost:8000/predecir -H 'content-type: application/json' --data @/tmp/par.json
   # [{"id_prediccion":"f7f9db9e-...","ts":"2026-12-12T18:49:49+00:00","work_key":"W2608013916","award_key":"G4634043522",
   #   "probabilidad":0.2869,"decision":"alertar","modelo_version":"1","modelo_run_id":"c8b890ff...","respaldo":false}]
   curl -s localhost:8000/modelo; curl -s localhost:8000/metricas
   ```
7. **Simulación:** flow `produccion_simulacion` (recorre `kestra/produccion_lotes.yml` lote por lote). Después, `python -m src.produccion exportar --destino snowflake` (`docs/predicciones.csv`) y `notebooks/06_simulacion_produccion.ipynb`
8. **Monitoreo:** `kestra/monitoreo.yml` y tablero *(Rol 3)*
9. **Reentrenamiento:** `kestra/reentrenamiento.yml` *(Tech Lead)*

## Pruebas

```bash
.venv/bin/python -m pytest tests -x
```

En CI (GitHub Actions) no hay MLflow ni Snowflake: el modelo sale de `tests/fixtures/modelo/`.
