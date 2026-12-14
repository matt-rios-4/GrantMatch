# Roles, ownership y contrato de interfaces (PSet 4 · Proyecto final)

Cada rol es dueño de sus archivos. **No editen archivos de otro rol sin avisar.** Cada uno trabaja en su rama (`pset4/rol1-datos`, `pset4/rol2-api`, `pset4/rol3-monitoreo`) partiendo de `main` y abre PR contra `main`. El Tech Lead revisa, integra y deja todo corriendo con un solo `docker compose up`.

Todo el proyecto vive en `proyecto_final/` (estructura del enunciado). La rama base del Tech Lead ya trae ahí el PSet 2 (`kestra/`, `dbt/`, `spark/`) y el PSet 3 (`src/`, `notebooks/01–05`, `tests/`). Nadie trabaja en `pset_2/` ni en `pset_3/`: quedan congelados como historial.

| Rol | Persona | Dueño de | Sección del documento técnico |
|---|---|---|---|
| 1. Datos y simulación | Ríos | `kestra/ingesta.yml`, `kestra/produccion_lotes.yml`, `src/lotes.py`, `sql/produccion.sql`, `notebooks/06_simulacion_produccion.ipynb`, `docs/predicciones.csv` | §3 Datos, §7 (construcción de lotes y deriva inducida) |
| 2. API, pruebas y CI | Díaz | `api/` (`main.py`, `esquemas.py`, `Dockerfile`), `src/prediccion.py`, `tests/test_contrato.py`, `tests/test_modelo.py`, `tests/test_comportamiento.py`, `tests/test_respaldo.py`, `tests/fixtures/`, `.github/workflows/ci.yml` | §5 Despliegue (servicio, pruebas, qué queda fuera de CI) |
| 3. Monitoreo y ética | Paredes | `monitoreo/` (`deriva.py`, `alertas.py`, `metricas.py`, `tablero/`), `kestra/monitoreo.yml`, `notebooks/07_analisis_monitoreo.ipynb`, `docs/monitoreo.csv`, `docs/alertas.csv` | §7 (alertas, gráficos, diagnóstico), §8 Ética (subgrupos, costo del error) |
| 4. Tech Lead | Cazares | `src/contrato.py`, `src/reentrenar.py`, `kestra/reentrenamiento.yml`, `.github/workflows/cd.yml`, `docker-compose.yml`, `.env.example`, `README.md`, `docs/` (resto), memo, presentación y video | §1, §2, §4, §6, §8.3–8.5, §9, §10 y la integración |

Dependencias nuevas: cada rol las agrega a `requirements.txt` (o `api/requirements.txt`) con versión fija en su PR.

## Decisiones ya tomadas (el Tech Lead las cambia aquí y avisa)

- **Patrón: batch.** La revisión de convocatorias del PSet 1 es semanal y el aviso exige ≥ 14 días hasta el cierre: una predicción con horas de retraso no cambia nada. El volumen es bajo (~650 publicaciones nuevas al mes en 2025, ~12 000 pares). La API se construye igual (la pide el enunciado) y sirve para consultas puntuales.
- **Modelo:** `models:/grantmatch-modelo@champion` (versión 1, HGB, run `c8b890ff52e74715bf1d1ef5ba95b89b`). Challenger del PSet 3: versión 2 (LightGBM).
- **Umbral y decisión:** probabilidad ≥ **0,0952** → `"alertar"` (se le envía el aviso al investigador); si no, `"no_alertar"`. Además se reporta el top-3 por publicación (métrica de negocio p@3).
- **Costos (PSet 3):** FP = USD 2, FN = USD 20. Línea base de negocio: la regla del PSet 3 (familia `regla`); "no hacer nada" = no alertar (costo = todos los FN).
- **Lotes:** las publicaciones de **2025**, ordenadas por fecha de publicación, en **12 lotes mensuales** (`lote_id` = `2025-01` … `2025-12`). El target de un lote se considera disponible **un lote después** (horizonte de verificación del vínculo award–publicación): el lote `t` se puntúa en `t` y se evalúa en `t+1`.
- **Lote con deriva inducida:** `lote_id = 2025-13D`, copia de `2025-12` con la alteración documentada por el Rol 1 (propuesta: desplazar `coseno_embeddings` y la proporción de `mismo_topic`, que son las dos features más importantes según la permutación del PSet 3).
- **Reentrenamiento:** ventana = todo el histórico (2017–2024) + los lotes con target ya disponible; mismos hiperparámetros del champion, sin tuning. Se evalúan champion y challenger en el último lote etiquetado que ninguno vio.

## Contrato de interfaces

Las constantes viven en [`src/contrato.py`](../src/contrato.py).

**Snowflake (Rol 1 crea con `sql/produccion.sql`, todos consumen).** Esquema `PROD` en la base del PSet 2:

| Tabla | Grano | Columnas clave |
|---|---|---|
| `PROD.LOTES` | un par `(work_key, award_key)` por lote | `lote_id`, `fecha_lote`, `fecha_target_disponible`, `es_deriva`, las columnas crudas que espera el pipeline, `label` |
| `PROD.PREDICCIONES` | una predicción | `id_prediccion` (uuid), `ts`, `lote_id`, `work_key`, `award_key`, `entradas` (VARIANT), `probabilidad`, `decision`, `modelo_version`, `modelo_run_id`, `respaldo` (bool), `latencia_ms` |
| `PROD.MONITOREO` | una métrica por lote | `lote_id`, `ts`, `tipo` (`sistema`/`modelo`/`datos`), `metrica`, `feature` (nullable), `valor`, `umbral`, `alerta` (bool) |
| `PROD.ALERTAS` | una alerta disparada | `id_alerta`, `ts`, `lote_id`, `metrica`, `valor`, `umbral`, `severidad`, `destinatario`, `accion` |

**Predicción (Rol 2 produce, Roles 1 y 4 consumen).** `src/prediccion.py` es el único lugar donde se aplica el umbral y se arma la respuesta:
- `cargar_modelo(uri=contrato.URI_MODELO) -> (modelo, info)`: carga por alias; si falla, devuelve la línea base y `info.respaldo = True`.
- `predecir(df: DataFrame, modelo, info) -> DataFrame` con `probabilidad`, `decision`, `modelo_version`, `modelo_run_id`, `respaldo`.
- La API (`POST /predecir`) y el flujo batch (`produccion_lotes.yml`) llaman a esa misma función: la regla de decisión no se copia.
- Interruptor de respaldo: variable de entorno `GRANTMATCH_RESPALDO=1` (y endpoint protegido `POST /respaldo` con token de `.env`).
- `api/esquemas.py`: modelo Pydantic generado a partir de la firma registrada en MLflow (tipos, rangos y categorías); 422 con el campo que falló.

**Monitoreo (Rol 3 produce, Rol 4 consume).**
- Referencia: distribución de entrenamiento (`data/processed/pares_train.parquet`), guardada una sola vez como `monitoreo/referencia.json` (cuantiles y frecuencias, no los datos; se regenera con `python -m monitoreo.deriva --construir`).
- `deriva.py`: `psi(ref, lote, bins)`, `ks(...)`, `chi2(...)` por feature. Alerta por PSI; la prueba estadística es el respaldo.
- Deriva conceptual: AP del lote frente a la media ± std de la CV del PSet 3 (0,4179 ± 0,0072; en `docs/seleccion.json`).
- `alertas.py` escribe en `PROD.ALERTAS` y en el log de Kestra; el Rol 4 dispara `reentrenamiento.yml` leyendo esa tabla.

**MLflow (Rol 4).** Experimento `grantmatch`, registry `grantmatch-modelo`. Reentrenamiento con tag `fase=reentrenamiento` y `motivo`; el nuevo modelo se registra con alias `challenger`. Nadie más llama a `mlflow.log_*` ni mueve alias.

**CI.** En GitHub Actions no hay MLflow ni Snowflake: las pruebas usan el modelo exportado con `mlflow.sklearn.save_model` en `tests/fixtures/modelo/` y una muestra fija `tests/fixtures/muestra_test.parquet` (la exporta el Rol 2 desde la versión 1).
- GitHub **solo ejecuta** workflows en `.github/workflows/` de la **raíz** del repo. Los archivos reales van ahí (`ci.yml` con `working-directory: proyecto_final` y `paths: proyecto_final/**`); `proyecto_final/.github/workflows/` lleva una copia idéntica porque el enunciado pide esa estructura, y `ci.yml` falla si las copias difieren (`diff -r`).
- Las pruebas del PSet 3 que dependen de `lightgbm`/`sentence-transformers` necesitan esas librerías en el runner (Ubuntu ya trae `libomp`); torch en versión CPU.

**Snowflake (bloqueante, Rol 1 primero).** La cuenta de prueba del PSet 2 **venció** (ver `../pset_3/README.md`). Hay que crear una cuenta nueva, correr `docs/snowflake_setup.sql` y la ingesta hasta la OBT (`kestra/ingesta.yml`), y crear `PROD.*` con `sql/produccion.sql`. Mientras tanto, los Roles 2 y 3 desarrollan contra `data/processed/pares_test.parquet` (Drive del equipo) y la muestra de `tests/fixtures/`.

## Orden y dependencias

1. **Rama base (Tech Lead, lista):** `proyecto_final/` con PSet 2 + PSet 3, `contrato.py` con las constantes del PSet 4, compose unificado (Kestra, Spark, dbt, MLflow; API y tablero en el perfil `app` hasta que existan sus Dockerfile), `.env.example`, README y stubs con las firmas de `src/prediccion.py`, `src/lotes.py`, `src/reentrenar.py` y `monitoreo/`. Los flujos del PSet 2 ya están renombrados a `kestra/ingesta.yml` (namespace `grantmatch`, contenedores `grantmatch-*`).
2. **En paralelo:** Rol 1 (tablas y lotes), Rol 2 (API contra la muestra), Rol 3 (deriva contra `pares_test.parquet` partido por mes, sin esperar Snowflake).
3. **Integración (Tech Lead):** `reentrenamiento.yml`, ciclo completo sobre el lote con deriva, rollback, `cd.yml`, resultado de negocio, memo, presentación y video.

## Flujo de PRs

1. `git switch -c pset4/<rol> origin/main` (después de que se mergee la rama base).
2. Antes del PR: `python -m pytest tests -x` en verde.
3. PR con qué cambia y cómo se probó. El Tech Lead revisa e integra.

---

## Checklist de entrega (rúbrica del PSet 4)
- [ ] Patrón de despliegue y servicio de predicción (15 %): `docs/despliegue.md`, `api/`
- [ ] Pruebas automáticas y CI/CD (10 %): `tests/`, `ci.yml`, `cd.yml` con imagen en GHCR
- [ ] Reentrenamiento, promoción y rollback (10 %): `reentrenamiento.yml`, regla de promoción, evidencia
- [ ] Simulación de producción y métricas de monitoreo (10 %): 12 lotes + lote con deriva, `PROD.MONITOREO`
- [ ] Deriva de datos, deriva conceptual y alertas (10 %): PSI/KS/χ², tabla de diagnóstico, `monitoreo.yml`, tablero
- [ ] Ética operativa, criterios de retirada y respaldo (10 %): subgrupos, costo del error, ≥ 3 criterios, interruptor
- [ ] Resultado de negocio y presentación ejecutiva (15 %): métrica por lote vs línea base, 10–12 diapositivas
- [ ] Integración end-to-end, correcciones, reproducibilidad y documento técnico (20 %): README desde cero, `docs/cambios.md`, CSV de evidencia, memo ≤ 12 págs, video ≤ 7 min
