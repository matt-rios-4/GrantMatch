# Documento técnico, parte del Rol 1 (§3 Datos y §7 lotes y deriva)

> Borrador para el Tech Lead. Las cifras de ingesta y calidad son las de la entrega del PSet 2 (4-oct-2026); las de lotes salen de `notebooks/06_simulacion_produccion.ipynb`.

## 3. Datos

**Ingesta.** `kestra/ingesta.yml` hace `COPY INTO` desde el bucket público de OpenAlex a `BRONZE`, sin pasar archivos por la máquina local, y después dispara `dbt build` y el job de Spark. Los catálogos (topics, funders, awards) se cargan completos; works, por partición `updated_date` con un tope de archivos por día, porque un día completo pesa 136,6 GB. Corre a diario, aunque OpenAlex publica snapshots periódicos: sin snapshot nuevo termina en 15 s.

**Retries, idempotencia y backfill.** Las tareas de Snowflake reintentan con backoff exponencial (30 s a 10 min, 5 intentos). Re-ejecutar no duplica: `COPY INTO` salta los archivos ya cargados, `ON_ERROR = ABORT_STATEMENT` evita cargas parciales y `concurrency: 1` impide dos cargas a la vez. Los históricos se cargan con `backfill_from` y `backfill_to`; el watermark no retrocede.

**Calidad.** Se perfilaron 32 métricas sobre 17,1 M de awards y 1,98 M de works. La regla: ninguna corrección borra un registro válido por un campo malo.

| Problema | Evidencia | Decisión |
|---|---|---|
| Awards sin descripción | 70,6 % | Se conservan con `has_description = false` |
| Awards sin topic | 93,0 % | Miembro `UNKNOWN` de `dim_topic` |
| Awards sin monto | 62,8 % | Se deja nulo: no falta al azar, depende del funder |
| Fin antes del inicio | 2,6 % de los que tienen ambas fechas | `end_date` nulo y bandera |
| Works fechados el 1 de enero | 24,3 % (0,27 % esperado) | Se conserva; el análisis temporal usa el año |
| Works sin abstract | 27,9 % | Se conservan; queda el título |

**Capas.** Bronze guarda el registro original en `VARIANT` con su archivo de origen. Silver (dbt) tipa, limpia y deduplica, con historial *append* y estado actual por *merge*. Gold es un star schema con dos hechos: `fact_awards` (grano: un award) y `fact_award_works` (grano: un par award × publicación), con dimensiones de award, funder, topic, institution, date, work y author, y un puente work–author. Son 109 tests de dbt.

**OBT.** `OBT.OBT_AWARD_WORK` tiene el mismo grano que `fact_award_works`. Los autores, la única relación muchos a muchos, se agregan por work antes de unir. El job aborta sin escribir si una dimensión no es única, si un join deja huérfanos o si el conteo difiere del hecho base (1 882 074 = 1 882 074). Unir el puente sin agregar habría dado 12,5 veces más filas.

**Del dato al modelo.** El entrenamiento usa un snapshot de la OBT exportado a CSV el 23-oct-2026 (261 633 filas, `sha256 ef2b4387…`). Cada predicción se rastrea así: `PROD.PREDICCIONES.modelo_run_id` → corrida de MLflow (parámetros `datos_tabla`, `datos_corte`, `datos_hash`, `datos_hash_obt_csv`) → snapshot de la OBT → `GOLD.FACT_AWARD_WORKS` y sus dimensiones.

> **Pendiente de confirmar antes de entregar:** el snapshot de entrenamiento (261 633 filas) no tiene el mismo tamaño que la OBT del memo del PSet 2 (1 882 074). Hay que explicar de qué corrida o filtro salió.

**Batch y no streaming.** La fuente publica snapshots, la revisión de convocatorias es semanal y el volumen es bajo (unas 650 publicaciones y 12 000 pares al mes). Haría falta streaming con un feed de convocatorias en tiempo real o decisiones con ventana de horas.

## 7. Simulación: construcción de los lotes

**Lotes.** El conjunto de prueba (publicaciones de 2025, posteriores al corte de entrenamiento) se parte por mes de publicación en 12 lotes, `2025-01` a `2025-12`, con todos los pares de cada publicación. El target de un lote se considera disponible un lote después. De febrero a diciembre hay entre 545 y 656 publicaciones por lote (9 870 a 13 110 pares); enero tiene 1 222 (23 070 pares), porque 582 están fechadas el 1 de enero, que es lo que OpenAlex pone cuando solo conoce el año.

**Flujo.** `kestra/produccion_lotes.yml` procesa un lote por ejecución: lo lee de `PROD.LOTES`, lo puntúa con la misma función que usa la API (`src/prediccion.py`), guarda `PROD.PREDICCIONES` y une en `PROD.EVALUACION` solo los targets cuya fecha ya llegó. Un lote ya puntuado no se repite y la escritura es transaccional. La latencia registrada es el tiempo del bloque dividido para sus pares.

**Lote con deriva (`2025-13D`).** Copia de `2025-12` con dos alteraciones sobre columnas crudas; llaves y target no cambian.

| Qué se alteró | Feature | Antes (`2025-12`) | Después |
|---|---|---|---|
| `award_title` y `award_description` vacíos en el 100 % de las filas | `coseno_embeddings` disponible | 20,6 % | 0 % |
| El 30 % de los pares, al azar, hereda el topic de la publicación (5 columnas) | `mismo_topic` = 1 | 1,9 % | 31,6 % |

Frente a los 12 lotes sin alterar, el PSI de `2025-13D` es 1,19 en el coseno con el cálculo exploratorio del notebook 06 y 1,38 con el del monitoreo (que cuenta el texto vacío como un bin de faltantes); en `mismo_topic` es 0,97. El de los demás lotes no pasa de 0,003 en el notebook. El AP cae de 0,362 (`2025-12`) a 0,274 y precision@3 de 0,341 a 0,283.

> Las predicciones de la simulación salen de `tests/fixtures/modelo` (el champion v1, `GRANTMATCH_MODELO_URI`) con `--exigir-modelo`: `respaldo = False` en los 13 lotes. Camino Snowflake y registry real sin probar en esta corrida.

**Umbral de deriva conceptual.** El AP de los lotes sin alterar va de 0,362 a 0,415 (media 0,392) y 8 de los 12 quedan bajo el piso del aviso (`media_CV − 2·σ_total`). La CV se hizo con 2017–2024 y su σ no captura la variación entre años, así que el monitoreo conserva la CV como referencia pero elige el múltiplo k con esta simulación (k = 6 para el AP): con él, ningún lote normal pide reentrenar y `2025-13D` sí (detalle en el memo del Rol 3).

**Qué limita las conclusiones.** Los lotes son el conjunto de prueba reordenado, no tráfico real. Los negativos son los generados en el PSet 3 (4 por positivo), así que la tasa de positivos es 20 % en todos los lotes y no se puede observar un cambio en la tasa base.
