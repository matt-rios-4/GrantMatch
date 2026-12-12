# Kestra

UI: http://localhost:8080 (usuario y clave en `KESTRA_USER` / `KESTRA_PASSWORD` del `.env`).
Los `.yml` de esta carpeta los importa el servicio `kestra-deploy` del compose (namespace `grantmatch`) en cada `docker compose up`; tras editar uno: `docker compose up kestra-deploy`.
Credenciales en los flows: `{{ envs.snowflake_user }}`, `{{ envs.snowflake_password }}`, … (nunca en el código).

| Flow | Qué hace |
|---|---|
| `smoke_snowflake.yml` | Comprueba la conexión a Snowflake |
| `ingesta.yml` | OpenAlex S3 → BRONZE (`COPY INTO`) → `dbt build` → OBT de Spark. Trigger diario, works incremental por watermark, retry exponencial, backfill por rango y `concurrency: 1` |
| `produccion_lotes.yml` | Un lote: lo lee de `PROD.LOTES`, predice, guarda en `PROD.PREDICCIONES` y une los targets que ya llegaron (`PROD.EVALUACION`) |
| `reentrenamiento.yml` | Reentrena con los hiperparámetros del champion, compara champion y challenger en un lote etiquetado, aplica la regla de promoción y espera aprobación humana (`Pause`) antes de mover el alias. Ver [docs/reentrenamiento.md](../docs/reentrenamiento.md) |
| `produccion_simulacion.yml` | Los 13 lotes en orden (una ejecución de `produccion_lotes` por lote) y el cierre |

Detalle de la ingesta en [docs/ingesta_kestra.md](../docs/ingesta_kestra.md).

## Antes de la simulación (una vez)

```bash
# 1) Crear las tablas PROD: ejecutar sql/produccion.sql en un worksheet de Snowflake
# 2) Cargar los lotes (necesita data/processed/pares_test.parquet)
python -m src.lotes --snowflake
# 3) Construir la imagen del flujo batch
docker build -f batch/Dockerfile -t grantmatch-batch:local .
```

El champion debe estar en el registry del MLflow del compose (ver `VOL_MLFLOW_*` en `.env.example`).
