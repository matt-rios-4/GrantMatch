# API de GrantMatch

FastAPI con el mismo `src/prediccion.py` que usa el batch. El modelo se carga al arrancar desde `GRANTMATCH_MODELO_URI` (por defecto `models:/grantmatch-modelo@champion`; también acepta `models:/grantmatch-modelo/<version>`).

| Endpoint | Uso |
|---|---|
| `POST /predecir` | pares crudos → `id_prediccion` (uuid4), `ts` (UTC), probabilidad, decisión, versión y run del modelo |
| `GET /salud`, `GET /modelo` | estado y versión activa |
| `GET /metricas` | conteo por código HTTP y latencia p50/p95 del proceso (en memoria) |
| `POST /respaldo`, `POST /recargar` | administración; requieren `Authorization: Bearer $GRANTMATCH_TOKEN_ADMIN` |

## Registro en disco

`GRANTMATCH_REGISTRO_DIR` (por defecto `data/api/`; en Docker `/app/data/api`, montado desde `./data/api`) recibe JSONL por día UTC, solo anexando. Si escribir falla, se registra el error y la respuesta sale igual.

- `predicciones/AAAA-MM-DD.jsonl`: una línea por predicción con las columnas de `PROD.PREDICCIONES` (`id_prediccion, ts, lote_id` nulo, `work_key, award_key, entradas, probabilidad, decision, modelo_version, modelo_run_id, respaldo, latencia_ms`) más `fuente="api"`. `entradas` omite los textos largos (como en `PROD.LOTES`). `latencia_ms` es la de la solicitud dividida entre el número de pares, igual que el batch.
- `solicitudes/AAAA-MM-DD.jsonl`: `ts, ruta, metodo, codigo, latencia_ms` de cada solicitud, incluidos los 422 y 5xx. Es la fuente de las métricas de sistema del monitoreo.

Carga a Snowflake (idempotente por `id_prediccion`, variables `SNOWFLAKE_*` del `.env`):

```bash
python scripts/cargar_registro_api.py [--dia AAAA-MM-DD]
```

El contenedor corre como uid 10001. Si el bind mount no es escribible: `mkdir -p data/api && chmod 777 data/api`.

## Recargar el modelo y rollback

Sin reconstruir la imagen:

```python
from mlflow import MlflowClient
MlflowClient().set_registered_model_alias("grantmatch-modelo", "champion", "1")  # versión destino
```

```bash
curl -s -X POST localhost:8000/recargar -H "Authorization: Bearer $GRANTMATCH_TOKEN_ADMIN"
curl -s localhost:8000/modelo   # version y run_id nuevos
```

Si la nueva versión no carga o falla la comprobación, se conserva la actual y responde 503. Con `GRANTMATCH_RESPALDO=1` responde 409.

## Prueba con muestra fija

`scripts/generar_muestra_test.py` toma 300 publicaciones completas de `pares_test.parquet` (semilla 42) y guarda `tests/fixtures/muestra_test.parquet` y `muestra_test.json` (n, sha256 y AP / p@3 del modelo registrado sobre la muestra). `tests/test_modelo.py` carga el modelo exportado y compara con tolerancia 1e-6: la inferencia es determinista con sklearn y MiniLM fijados, y la tolerancia cubre diferencias de BLAS entre macOS y el CI.

La muestra no puede reproducir el AP del test completo (0,3939), porque es un subconjunto: lo que verifica es que el modelo cargado da la misma métrica que el modelo registrado sobre esas mismas filas. El AP del test completo lo verifica `scripts/exportar_champion.py --verificar` (Δ = 0). `muestra_test.json` guarda ambos números para contraste.
