# Ensayo real de punta a punta (PSet 4)

Fecha: 13-14 de diciembre de 2026 (UTC 02:17 a 03:20 del día 14). Stack: `docker compose` del PR #25 con Kestra v1.3.37, MLflow 2.17.2 (registry copiado del PSet 3: `grantmatch-modelo@champion` v1), API, tablero y monitoreo, contra Snowflake (`PSET2_DB`, `PSET2_ROLE`). Todo corrió en un Mac de 10 CPU y 16 GB.

Evidencia: `predicciones.csv` (154 925 filas, 25 MB, desde `PROD.PREDICCIONES`), `monitoreo.csv`, `alertas.csv`, `corridas.csv`, `reentrenamientos.csv` y capturas en `figuras/ensayo/`. `PROD.EVALUACION` (154 925 filas, 17 MB) no se versiona; sus aciertos están resumidos por lote en la tabla de abajo.

## 1. Ejecuciones de Kestra

| Flujo | ID | Estado | Duración |
|---|---|---|---|
| `smoke_test_snowflake` | `77nRFzvZj3TuRtgefACnUe` | SUCCESS | 9 s |
| `ingest_openalex_bronze` (1.ª, falló en `log_summary`, ver §6) | `7G7Nqjlqc6b71zoV7K9Z9t` | FAILED | 149 s (la carga de Bronze sí terminó) |
| `ingest_openalex_bronze` (2.ª: nada nuevo que cargar, dbt y Spark) | `ve9Js4QBaaRN7pDZcwjAU` | SUCCESS | 521 s (dbt 116 s, Spark OBT 399 s) |
| `produccion_simulacion` (13 lotes + cierre) | `6OKIiGPNbubked4zhtGoRj` | SUCCESS | 1 256 s |
| `reentrenamiento` disparado por 2025-02 | `2KOaJkVTAmSPfYY5famSSc` | rechazado por una persona (FAILED en el log final por un template, ver §6) | 695 s |
| `reentrenamiento` disparado por 2025-03 | `7L8DdyDFDFkFePEAelhuhx` | rechazado (igual) | 974 s |
| `reentrenamiento` en cola por 2025-11 y 2025-12 | `31WALgNlp595CJNUIKgAHd`, `6UoLh3rcTlnRHroT1yxmPZ` | KILLED a mano, no entrenaron | 268 s y 167 s en cola |
| `reentrenamiento` disparado por 2025-13D | `6NI1pFzWkoETtfTXkCWCxb` | SUCCESS, rechazado por una persona | 625 s (entrenar 8 min 13 s) |
| `monitoreo` (13 lotes, 2.ª pasada con el arreglo del §5) | ver `/executions` de `grantmatch` | SUCCESS (13) | 25 a 55 s cada uno |

`produccion_lotes`, un lote por ejecución (todas SUCCESS):

| Lote | ID | Estado | Duración |
|---|---|---|---|
| 2025-01 | `4fOeXvkSEyGpJ6Gc8XQ8Q` | SUCCESS | 124 s |
| 2025-02 | `5sWFvVCUZXXbeiMwIGJgd7` | SUCCESS | 91 s |
| 2025-03 | `1JUyZNK0214PrfrwG7y3zM` | SUCCESS | 115 s |
| 2025-04 | `18C5ERSBhdvaXCXixDFOTh` | SUCCESS | 104 s |
| 2025-05 | `3xg6ZrWcrSn6fwU04joCXo` | SUCCESS | 112 s |
| 2025-06 | `2j8m3sfLGn0YiPLr3beDAA` | SUCCESS | 101 s |
| 2025-07 | `zVeOrRwks28Vq08FztLFe` | SUCCESS | 86 s |
| 2025-08 | `7MFD9RkWgH2dMc0EFZP3Ok` | SUCCESS | 97 s |
| 2025-09 | `3CwXfTT8XlGPG680ptLBJz` | SUCCESS | 93 s |
| 2025-10 | `4gbNtNkl581pFNbPZBpvx3` | SUCCESS | 81 s |
| 2025-11 | `5JPmLTpdUKS9a7M0sasI6J` | SUCCESS | 83 s |
| 2025-12 | `44mSeT2w4hH07etoMNml0e` | SUCCESS | 97 s |
| 2025-13D | `2azMmToodyQ9jMXZfOpSxx` | SUCCESS | 39 s |

La primera pasada de monitoreo (disparada por el trigger de `produccion_lotes`) tomó 2 minutos por lote; las ejecuciones de la segunda pasada están en la UI de Kestra (`figuras/ensayo/kestra_ejecuciones.png`).

## 2. Ingesta, dbt y OBT (parcial a propósito)

La ingesta usó los valores por defecto del flujo: catálogos completos (topics, funders, awards) y de works solo la partición más reciente del snapshot (2026-10-14), `works_files_per_day = 2`, `works_initial_days = 1`. De la carga de Bronze a la OBT pasaron unos 12 minutos. No es una reproducción completa de la OBT del PSet 3: los lotes ya estaban en `PROD.LOTES`.

| Capa | Tabla | Filas |
|---|---|---|
| Bronze | `RAW_OPENALEX_AWARDS` | 17 927 707 |
| Bronze | `RAW_OPENALEX_FUNDERS` | 41 799 |
| Bronze | `RAW_OPENALEX_TOPICS` | 4 516 |
| Bronze | `RAW_OPENALEX_WORKS` | 630 612 |
| Silver | `SLV_AWARDS` / `SLV_AWARDS_HISTORY` | 17 927 707 / 17 927 707 |
| Silver | `SLV_FUNDERS`, `SLV_TOPICS` | 41 799, 4 516 |
| Silver | `SLV_WORKS` / `SLV_WORKS_HISTORY` | 630 612 / 630 612 |
| Silver | `SLV_WORK_AUTHORSHIPS` | 2 825 459 |
| Silver | `SLV_WORK_AWARDS` | 261 633 |
| Gold | `DIM_AWARD`, `FACT_AWARDS` | 17 927 707 |
| Gold | `DIM_WORK` | 630 612 |
| Gold | `DIM_AUTHOR`, `DIM_FUNDER`, `DIM_INSTITUTION`, `DIM_TOPIC`, `DIM_DATE` | 1 566 520, 41 800, 37 553, 4 517, 31 412 |
| Gold | `BRG_WORK_AUTHOR` | 2 825 459 |
| Gold | `FACT_AWARD_WORKS` | **261 633** |
| OBT | `OBT_AWARD_WORK` | **261 633** (261 633 pares distintos) |

dbt: `PASS=127 WARN=0 ERROR=0`. La cifra de 261 633 pares coincide con el snapshot que cita el memo, así que se reproduce de punta a punta.

Diferencia con la OBT del PSet 3 (1 882 074 filas): no se pudo explicar con una prueba, solo con lo observable. Esta ingesta toma 2 archivos de una sola partición de works (630 612 works, de los que solo 261 633 pares award-work cruzan con awards), mientras que la OBT del PSet 3 salió de una carga de works más amplia hecha en el PSet 2 y de una cuenta de Snowflake que ya venció. Queda como limitación del memo: la ingesta de Kestra demuestra el flujo, no regenera el universo de entrenamiento.

## 3. Lote a lote: real contra local

Real = `PROD.MONITOREO`/`PROD.ALERTAS` de este ensayo (tras el arreglo del §5). Local = `docs/monitoreo.csv` y `docs/alertas.csv` que había en `main` (simulación sin Kestra). En negrita, las diferencias.

| Lote | AP real | AP local | p@3 real | p@3 local | PSI máx real | PSI máx local | Altas real | Altas local | Avisos real | Avisos local | Costo USD real | Costo USD local |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-01 | 0.4135 | 0.4135 | **0.3614** | 0.3530 | 0.033 | 0.033 | 0 | 0 | 0 | 0 | 31 776 | 31 776 |
| 2025-02 | 0.3819 | 0.3819 | **0.3373** | 0.3482 | 0.075 | 0.075 | **1** | 0 | 0 | 0 | 12 992 | 12 992 |
| 2025-03 | 0.3859 | 0.3859 | **0.3475** | 0.3410 | 0.060 | 0.060 | 0 | 0 | 1 | 1 | 16 412 | 16 414 |
| 2025-04 | 0.4139 | 0.4138 | **0.3553** | 0.3495 | 0.022 | 0.022 | 0 | 0 | 0 | 0 | 12 720 | 12 720 |
| 2025-05 | 0.3911 | 0.3908 | **0.3610** | 0.3396 | 0.019 | 0.019 | 0 | 0 | 0 | 1 | 18 626 | 18 626 |
| 2025-06 | 0.3978 | 0.3978 | **0.3501** | 0.3394 | 0.024 | 0.024 | 0 | 0 | 0 | 1 | 15 512 | 15 512 |
| 2025-07 | 0.3921 | 0.3921 | 0.3416 | 0.3416 | 0.035 | 0.035 | 0 | 0 | 0 | 0 | 12 292 | 12 292 |
| 2025-08 | 0.3827 | 0.3827 | 0.3469 | 0.3486 | 0.040 | 0.040 | 0 | 0 | 1 | 1 | 16 726 | 16 724 |
| 2025-09 | 0.3870 | 0.3874 | **0.3422** | 0.3466 | 0.057 | 0.057 | 0 | 0 | 1 | 1 | 12 248 | 12 248 |
| 2025-10 | 0.4146 | 0.4147 | **0.3470** | 0.3651 | 0.031 | 0.031 | 0 | 0 | 0 | 0 | 12 974 | 12 992 |
| 2025-11 | 0.3781 | 0.3781 | **0.3254** | 0.3480 | 0.032 | 0.032 | **1** | 0 | 0 | 0 | 13 172 | 13 172 |
| 2025-12 | 0.3617 | 0.3617 | **0.3237** | 0.3405 | 0.051 | 0.051 | 0 | 0 | 2 | 1 | 16 886 | 16 886 |
| 2025-13D | 0.2741 | 0.2741 | **0.2757** | 0.2829 | 1.936 | 1.936 | 5 | 5 | 1 | 1 | 18 410 | 18 410 |

Lectura:
- AP, costo y PSI coinciden con lo local (AP hasta la cuarta cifra salvo ±0,0004; PSI idéntico). Las predicciones de Kestra son las mismas que las locales.
- **p@3 difiere hasta 0,02 por lote** y de ahí las diferencias en alertas (ver §4).
- Costo total de los 13 lotes con el modelo: USD 210 746 (memo: 210 764; diferencia de 18 USD por los mismos empates). Sin modelo: USD 619 700 (igual). La regla (USD 608 174) no se re-midió: el monitoreo no la calcula.
- 13D: PSI de coseno 1,378, `embeddings_disponibles` 1,936 y `coincidencia_tema` 0,991; AP 0,2741; 5 alertas altas, como en local.
- Avisos (k = 2): en AP salen 03, 08, 09 y 12 (igual que local); en p@3 sale 12 y **no** 05 ni 06 (cambia por los empates).

## 4. Hallazgo: los empates hacen que la p@3 dispare reentrenamientos falsos

El champion asigna **el mismo puntaje a ~75 % de las filas dentro de cada publicación** (fracción de filas empatadas por publicación: 0,73 a 0,76 según el lote). `src/tracking.precision_at_k` rompe los empates con un número aleatorio con semilla fija **por posición de fila**, así que la p@3 depende del orden en que lleguen las filas. Con orden determinista por `(work_key, award_key)` (el de `src/produccion.py`), 40 semillas dan:

| Lote | p@3 con la semilla por defecto | media de 40 semillas | desv. est. | mín – máx |
|---|---|---|---|---|
| 2025-01 | 0,3614 | 0,3545 | 0,0046 | 0,3418 – 0,3647 |
| 2025-02 | 0,3373 | 0,3433 | 0,0075 | 0,3282 – 0,3614 |
| 2025-11 | 0,3254 | 0,3378 | 0,0075 | 0,3211 – 0,3535 |
| 2025-12 | 0,3237 | 0,3317 | 0,0067 | 0,3177 – 0,3441 |

Las alertas **altas** de `p_at_3_rel` en 2025-02 (0,4754 contra piso 0,4795) y 2025-11 (0,4776 contra 0,4818) caen dentro de ese ruido: son falsas alarmas por desempate, no pérdida de desempeño (el AP, que no depende de empates, es idéntico al local). Efecto en el flujo real: 2025-02 y 2025-03 dispararon dos reentrenamientos completos (v3 y v4; ambos MANTENER, p@3 del challenger +0,0000 y +0,0023 contra el umbral de 0,0031) y 2025-11 y 2025-12 dejaron dos más en cola, que se cancelaron. El único reentrenamiento legítimo es el de 2025-13D. Para la sección 7 del memo: el monitoreo detectó un problema real (los empates), pero el diseño de la alerta de p@3 necesita un desempate invariante al orden (por ejemplo hash de `work_key`/`award_key`, o promedio sobre semillas) y un piso que contemple una desviación de ~0,007. No se cambió el código de la métrica en este PR para no mover las referencias de la CV; queda como recomendación.

## 5. Hallazgo y arreglo: orden de filas en la lectura de Snowflake (PSI falso)

La primera pasada de monitoreo dio **alertas altas de PSI** en lotes normales (`psi[authors_count]` entre 0,26 y 0,61 en 01, 03, 05, 08, 10, 11, 12 y 13D; `psi[work_type]` 0,31 en 03), cuando localmente el PSI normal es menor que 0,09.

Causa (defecto de código, no de datos): `monitoreo/almacen.leer` hacía `select * from PROD.LOTES` y `PROD.PREDICCIONES` **sin ORDER BY**. Snowflake no garantiza orden y el monitoreo alinea ambas tablas por posición para resumir `authors_count` y `work_type` sobre publicaciones únicas (`monitoreo/metricas.py`). Con el orden desalineado (coincidencia de `work_key` por posición: 0,5 %), la máscara de únicas elegía filas cualesquiera, el PSI se medía sobre pares ponderados por número de awards (media de 60,8 autores contra una referencia de publicaciones únicas) y salía 0,256 en vez de 0,0055.

Verificación: se comparó `PROD.LOTES` de 2025-01 con `data/produccion/lotes/2025-01.parquet` local: mismas 23 070 filas y mismas distribuciones (`authors_count` media 60,774, desv. 335,49, mín 1, máx 2 397; idénticas) una vez ordenadas por `(work_key, award_key)`. Con las dos tablas ordenadas, el PSI de `authors_count` da 0,005471 (igual que local) y el de `work_type` 0,032775.

Arreglo (`monitoreo/almacen.py`, función `consulta`): las lecturas de LOTES, PREDICCIONES y EVALUACION llevan `ORDER BY lote_id, work_key, award_key`, igual que `src/produccion.py`. Prueba: `tests/test_monitoreo.py::test_lectura_snowflake_ordena_las_tablas_por_par`. Se reconstruyó la imagen `grantmatch-monitoreo`, se vaciaron `PROD.MONITOREO` y `PROD.ALERTAS` y se re-ejecutó `monitoreo` para los 13 lotes en orden con `disparar_reentrenamiento = false` y `cierre` solo en 2025-13D. Resultado: PSI máximo normal entre 0,019 y 0,075 (local: igual), sin alertas de PSI en lotes normales.

Los reentrenamientos de 2025-02 y 2025-03 (§4) salieron de la alerta de p@3, no del PSI, así que el arreglo no los habría evitado.

## 6. Reentrenamiento, rollback y respaldo

**Reentrenamiento de 2025-13D** (`6NI1pFzWkoETtfTXkCWCxb`, motivo `alerta de ap; p_at_3_rel en 2025-13D`): entrena con histórico y lotes 2025-01..2025-11, evalúa en 2025-12.

| | AP | p@3 | Costo USD |
|---|---|---|---|
| champion v1 | 0,3617 | 0,3237 | 16 886 |
| challenger v5 | 0,3646 | 0,3237 | 16 134 |

Regla: mejora de p@3 +0,0000 (se exige > 0,0031) y AP +0,0028 (cumple): **MANTENER**. La ejecución quedó en `Pause`; se reanudó por la API de Kestra (`POST /executions/{id}/resume` con `aprobar=false`) con el motivo de la regla. `decidir` dejó los tags `decision_regla=mantener`, `decision_humana=rechazado` y el champion sigue en la v1. Local: champion 0,3617 / 0,3405 / 16 886 contra challenger 0,3648 / 0,3411 / 16 160. Cambia solo p@3 del champion por los empates (§4), y el veredicto es el mismo.

**Rollback (simulacro aprobado)** (salida resumida):
```
== 1. mover champion a v5 (promoción de emergencia)
{"desde": 1, "a": 5, ...}   GET /modelo -> version 5, run_id 28813872...
== 2. rollback al tag champion_anterior
{"desde": 5, "a": 1, ...}   GET /modelo -> version 1, run_id c8b890ff...
```
Al final `champion` queda en v1 (tag `ultimo_rollback` y `champion_anterior=5` en el modelo registrado). Como `.env` no trae `GRANTMATCH_TOKEN_ADMIN` (vacío: la API responde "Administración deshabilitada" en `/respaldo` y `/recargar`), la API se recargó **reiniciando el contenedor** en lugar de `POST /recargar`.

**Respaldo:** tampoco se pudo probar `POST /respaldo` por la falta del token (no se generó uno nuevo). Se probó el mismo mecanismo con la variable de entorno `GRANTMATCH_RESPALDO=1` (`docker compose up -d api`): `GET /modelo` devuelve `{"nombre":"regla","version":"regla","respaldo":true}` y `POST /predecir` responde con `modelo_version: "regla"`, `respaldo: true` (probabilidad 0,3775, `no_alertar`); al quitar la variable vuelve `grantmatch-modelo` v1 (probabilidad 0,2869, `alertar`). Pendiente para el Tech Lead: definir `GRANTMATCH_TOKEN_ADMIN` en `.env` y repetir `POST /respaldo` y `POST /recargar`.

## 7. Correcciones hechas al repositorio

1. `kestra/reentrenamiento.yml`: en Kestra 1.3.37 `Pause` no admite `inputs` (el flujo se rechazaba al desplegar); se cambió a `onResume` y las referencias a `outputs.esperar_aprobacion.onResume.*`.
2. `kestra/reentrenamiento.yml`: la tarea `resultado` falla cuando se rechaza porque `champion_anterior` no existe; ahora `?? 'sin cambio'`.
3. `kestra/ingesta.yml`: `log_summary` fallaba con Bronze vacío (`LAST_LOADED` nulo no viene en la fila); ahora `?? 'ninguna (Bronze vacío)'`.
4. `monitoreo/almacen.py`: `ORDER BY` en las lecturas por par (§5), con prueba.
5. `docker-compose.yml`: el puerto de MLflow en el host es `${MLFLOW_PORT:-5050}`, porque el MLflow del PSet 3 sigue ocupando el 5050 en la máquina del ensayo (aquí `MLFLOW_PORT=5051`, URL http://localhost:5051).

Del entorno (no versionado): `KESTRA_PASSWORD` no cumplía la política de Kestra (8+ caracteres con mayúscula, minúscula y número; faltaba una minúscula) y Kestra lo rechazó en silencio con un 401; se le agregó un sufijo. `KESTRA_USER` está vacío y se usa el valor por defecto `admin@grantmatch.local`. La imagen de la API se construyó localmente (compose lo hace si GHCR no baja). Los volúmenes del registry se copiaron a `grantmatch_mlflow_*` para no compartir Postgres con el MLflow del PSet 3.

## 8. Observaciones menores

- El tablero muestra «Reentrenamientos 0» aunque hubo tres: no lee las corridas de MLflow del ensayo.
- Con el registry copiado del PSet 3 había además una versión 2 (`challenger` del PSet 3); los reentrenamientos de este ensayo crearon v3, v4 y v5 (todas rechazadas, sin alias).
- `corridas.csv` y `reentrenamientos.csv` salen del MLflow real (`scripts/exportar_corridas.py`); `reentrenamientos.csv` trae 3 corridas (v3, v4, v5), de las que solo la v5 es legítima.
- Subgrupos (`subgrupos.csv`) y memo del Rol 3 no se regeneraron en este ensayo.

## 9. Capturas

`figuras/ensayo/`: `kestra_ejecuciones.png`, `kestra_topologia_simulacion.png`, `kestra_gantt_simulacion.png`, `mlflow_modelos.png`, `mlflow_experimento.png`, `tablero.png`. Sin credenciales (el login de Kestra se hizo por script y la captura es posterior).
