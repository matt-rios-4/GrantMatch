# PSet 3: modelado de GrantMatch

Clasificador de pares publicación–award para recomendar qué awards financiaron una publicación. Roles, contrato de interfaces y checklist: [docs/ROLES.md](docs/ROLES.md).

## Setup

Python 3.11.

```bash
cd pset_3
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
# o: python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env
```

**macOS:** LightGBM necesita `libomp` (`brew install libomp`); sin ella el candidato `lightgbm` no se puede importar y falla con un mensaje claro. Los demás candidatos no la necesitan.

## Datos

**Origen (Snowflake).** El PSet 2 terminó en `OBT.OBT_AWARD_WORK` en Snowflake: la tabla la produce el job de Spark del PSet 2 y las variables de conexión (`SNOWFLAKE_*`) están descritas en `pset_2/.env.example`. La cuenta de prueba ya venció, así que el PSet 3 **no se conecta a Snowflake** y no incluye un cargador para ello. La tabla se exportó completa a CSV antes de vencer; ese snapshot, identificado por su sha256, es la fuente de los datos:

- Bajar `obt_award_work_full.csv` (155 MB, [Drive del equipo](https://drive.google.com/drive/folders/1R5fdg2A-RmjSpoBZN5QAoK0HI69aw6cr)) a `pset_3/data/raw/`. No se versiona: pasa el límite de 100 MB de GitHub.
- Comprobar que es el mismo snapshot: `shasum -a 256 data/raw/obt_award_work_full.csv` debe dar `ef2b43871376f294d3f15613890694c8017ba53f61d6ec00089cd3d0d4ac3052`.
- `python -m src.datos` genera los pares con negativos, los abstracts de OpenAlex y los embeddings en `data/processed/` (ver ROLES). `--solo-pares` genera solo los pares, sin texto, y se niega a pisar pares que ya tienen texto. Deja `manifest.json` con los hashes del snapshot, de train y de test.
- Split temporal: train 2017-2024 y test 2025 (`pares_test.parquet`, que solo usa `05_seleccion`). `05` verifica el hash del test contra el manifest antes de evaluar.
- Las tablas de embeddings son solo una caché: el coseno del modelo se calcula siempre desde el texto del par, así que las predicciones no dependen de que existan ni de `GRANTMATCH_MUESTRA`.
- Sin esos archivos, todo corre sobre `tests/fixtures/pares_muestra.parquet`, una muestra de 400 publicaciones con negativos al azar. Sirve para desarrollar, **no** para reportar métricas.

## MLflow

Requiere Docker (OrbStack o Docker Desktop) corriendo.

```bash
docker compose up -d          # postgres + servidor MLflow, UI en el puerto 5050
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:5050   # 200 si responde
open http://127.0.0.1:5050
```

`MLFLOW_TRACKING_URI` (por defecto `http://127.0.0.1:5050`) se lee de `.env`. Experimento `grantmatch`, modelo registrado `grantmatch-modelo` (alias `champion` y `challenger`). Las corridas se registran solo a través de `src/tracking.py`. El servidor es liviano pero comparte RAM con los entrenamientos: no corras varios notebooks a la vez.

Exportar las corridas a un CSV versionable: `python scripts/exportar_corridas.py` deja `docs/corridas.csv` (una fila por corrida, sin corridas de test). Para reproducir el campeón en un proceso nuevo: `python scripts/verificar_champion.py` (carga `models:/grantmatch-modelo@champion`, puntúa el test y exige el mismo AP registrado).

## Notebooks

En orden, cada uno con *Restart & Run All* y outputs guardados. Para ejecutarlos desde la terminal, con la ruta de `libomp` que trae torch (macOS):

```bash
DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.11/site-packages/torch/lib TOKENIZERS_PARALLELISM=false \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/<nb>.ipynb
```

| # | Notebook | Qué hace | Tiempo aprox. (Mac 16 GB, datos reales) | Requiere |
|---|---|---|---|---|
| 1 | `01_eda` | datos, target y cobertura de texto | minutos | datos en `data/processed/` |
| 2 | `02_features` | features y revisión de fuga | minutos | idem |
| 3 | `03_baseline_candidatos` | baselines y una corrida por familia | decenas de minutos | MLflow; `ANTHROPIC_API_KEY` **solo** para la evaluación con LLM (queda en caché en disco `data/processed/llm/`; sin llave se reutiliza la caché) |
| 4 | `04_tuning` | búsqueda aleatoria (30 configuraciones × 3 modelos) | más de una hora | MLflow, libomp |
| 5 | `05_seleccion` | ganador vs segundo, CV aleatoria vs grupo, costo y umbral, reentrenamiento en todo train, test 2025 una sola vez, registro y reproducción | decenas de minutos | MLflow, libomp, `pares_test.parquet`, árbol git limpio |

`05` se niega a correr si el experimento ya tiene corridas `final` o si `src/` tiene cambios sin commitear (el tag `git_commit` terminaría en `-dirty`). Para ensayarlo sin tocar el experimento real: `GRANTMATCH_EXPERIMENTO=grantmatch-dev-05 GRANTMATCH_MODELO=grantmatch-dev-modelo` (con `GRANTMATCH_MUESTRA=1` usa las fixtures y escribe en `data/processed/dev_05`).

## Pruebas

```bash
.venv/bin/python -m pytest tests -x
```

La suite es pequeña pero tarda unos 10 minutos (entrena modelos de juguete y usa un MLflow sqlite temporal, no el servidor). Para tocar una sola pieza: `.venv/bin/python -m pytest tests/test_seleccion.py -x`. En macOS, exporta antes `DYLD_FALLBACK_LIBRARY_PATH` como arriba si la suite incluye LightGBM.
