# Memo PSet 4: secciones del Rol 3 (Paredes)

> Generado con `python -m monitoreo.reporte` desde: **PROD.MONITOREO / PROD.ALERTAS (corridas de Kestra)**. Cada número sale de `docs/monitoreo.csv`,
> `docs/alertas.csv` y `docs/subgrupos.csv`; las figuras están en `docs/figuras/07_*.png`. Si cambian los
> datos, se vuelve a correr el comando: nada se copia a mano.

## §7 Simulación, monitoreo y alertas (parte de monitoreo)

**Qué se mide.** `kestra/monitoreo.yml` corre solo después de cada lote (trigger al terminar `produccion_lotes.yml`) con
`monitoreo/correr.py` y guarda una fila por métrica en `PROD.MONITOREO`:
- **Sistema.** El patrón es batch: importa que el lote termine y llegue a tiempo. Duración del lote, filas sin
  puntuar (5xx), errores 4xx, volumen, uso del respaldo y latencia p50/p95 por predicción.
- **Modelo, el mismo día.** Distribución de las probabilidades, tasa de `alertar` y **PSI de las probabilidades
  contra el primer lote**: la señal temprana, porque el AP llega un lote después.
- **Modelo, un lote después.** AP, p@3 y p@3 relativa a su techo, con su error estándar (bootstrap de
  publicaciones), y el costo de falsos positivos y falsos negativos.
- **Datos.** % de faltantes, % fuera del rango de train, % de categorías no vistas, y si una feature del modelo
  no se pudo calcular (el coseno sin embeddings): queda registrado, no se omite en silencio.

**Referencia de la deriva: el último año de train (2024), no 2017–2024.** Varias features tienen tendencia en el
tiempo (`anios_desde_inicio_award` crece con la fecha de publicación; la cobertura de texto cambia por año). En la
muestra del repositorio, un lote de 2024 contra 2017–2019 da PSI ≈ 2 en esa feature y contra 2023 ≈ 0.1. Con los
datos reales, en el primer lote de 2025, `anios_desde_inicio_award` da PSI 0.07 contra 2017–2024 y 0.02 contra 2024.

**La alerta la decide el PSI; la prueba estadística confirma.** Con miles de pares, KS y χ² rechazan cualquier
diferencia mínima, y los pares de una publicación no son independientes (en la muestra, dos mitades sin deriva
dan p < 0.001). Regla: **PSI ≥ max(0.25, PSI nulo)** y KS/χ² con p < 0.01/k (Bonferroni). El PSI nulo es el
percentil 95 del PSI de un lote del mismo tamaño sacado de la referencia (el ruido de muestreo). Entre 0.10 y
0.25 queda como aviso. Las features de la publicación se miden sobre publicaciones únicas (~19 pares por
publicación) y las categorías con < 1 % se juntan: sin esos dos ajustes, dos mitades de la muestra daban PSI de
0.15 a 0.24 por puro ruido; con ellos, ninguna pasa de 0.06.

**Deriva conceptual.** La referencia es la CV del PSet 3, como pide el enunciado (AP 0.418 ± 0.007,
p@3 0.364 ± 0.003). Piso de cada lote: `media_CV − k·σ_total`, con
`σ_total = √(σ_CV²/5 + se_lote²)`: `σ_CV/√5` es la incertidumbre de la media de la CV y `se_lote` el ruido del
lote (bootstrap de publicaciones). Hay dos niveles:
- **Alerta (severidad Alta, dispara el reentrenamiento):** un lote con AP < `media_CV − k·σ_total`, con **k = 6** para
  el AP y **k = 3** para la p@3 relativa a su techo (que cambia por mes: en estos lotes, de 0.668 a
  0.713). Los k los elige la simulación, no la curva normal.
- **Aviso (severidad Media, no reentrena):** AP < `media_CV − 2·σ_total` durante 2 lotes seguidos.

**Falsas alarmas de desempeño que piden reentrenar en los lotes sin alterar: 0.** Se explican en la sección de falsas alarmas y calibración de más abajo.

### Falsas alarmas y cómo se calibró el umbral

**Por qué k sale de la simulación.** Con k = 2 (el 95 % de una normal) y la σ de la CV, 8 de los 12 lotes normales
con target de 2025 habrían pedido reentrenar sin que nada cambiara. La σ de la CV mide la variación entre
pliegues del mismo período; no captura la variación entre años ni entre meses: el test de 2025 ya había quedado
0.024 bajo la CV en el PSet 3. Por eso el multiplicador se mide: **k es el menor valor entero o medio (2; 2.5; 3; …) con
el que ningún lote normal de 2025 cae bajo el piso** (`python -m monitoreo.reporte --calibrar`, resultado en
`monitoreo/referencia_desempeno.json`). Con la referencia fija en la CV, el AP necesario fue k = 6 y para la p@3
relativa k = 3. El lote alterado `2025-13D` no entra en la calibración.

| Lote | AP | se (bootstrap) | k necesario | Piso del aviso (k = 2) | Piso de la alerta | Resultado |
|---|---|---|---|---|---|---|
| 2025-01 | 0.413 | 0.0080 | 0.5 | 0.401 | 0.366 | normal |
| 2025-02 | 0.382 | 0.0126 | 2.8 | 0.392 | 0.340 | bajo el aviso |
| 2025-03 | 0.386 | 0.0091 | 3.3 | 0.399 | 0.360 | bajo el aviso |
| 2025-04 | 0.414 | 0.0100 | 0.4 | 0.397 | 0.355 | normal |
| 2025-05 | 0.391 | 0.0102 | 2.5 | 0.397 | 0.354 | bajo el aviso |
| 2025-06 | 0.398 | 0.0103 | 1.9 | 0.396 | 0.353 | normal |
| 2025-07 | 0.392 | 0.0101 | 2.4 | 0.397 | 0.354 | bajo el aviso |
| 2025-08 | 0.383 | 0.0122 | 2.8 | 0.393 | 0.342 | bajo el aviso |
| 2025-09 | 0.387 | 0.0101 | 2.9 | 0.397 | 0.354 | bajo el aviso |
| 2025-10 | 0.415 | 0.0104 | 0.3 | 0.396 | 0.353 | normal |
| 2025-11 | 0.378 | 0.0110 | 3.5 | 0.395 | 0.349 | bajo el aviso |
| 2025-12 | 0.362 | 0.0090 | 5.9 | 0.399 | 0.361 | bajo el aviso |
| 2025-13D | 0.274 | 0.0072 | 18.2 | 0.402 | 0.370 | **ALERTA** |

**Falsas alarmas documentadas (avisos).** Con el piso del aviso (k = 2, 2 lotes seguidos) los lotes sin alterar dieron:
`ap` en 2025-03; `p_at_3_rel` en 2025-05; `p_at_3_rel` en 2025-06; `ap` en 2025-08; `ap` en 2025-09; `ap` en 2025-12. Son las falsas alarmas que el enunciado pide documentar: el aviso las ve, no reentrena, y la
alerta (k = 6) las deja pasar. Costo de la calibración: el piso queda más bajo y la alerta llega más tarde ante
una caída lenta, pero sigue atrapando una caída grande (`2025-13D`: AP 0.274, piso
0.370).

**Ruido de datos: `pct_fuera_de_rango`.** Con el umbral fijo de 5 %, `authors_count` salía de rango en lotes normales
(máximo en los lotes sin alterar: 7.1 %): el rango se calcula con 2024 y el 0.1 %–99.9 % de
una feature de cola larga se queda corto en meses normales. Por la misma lógica (el umbral sale de la simulación) **la alerta pasa a 7.5 %**, el máximo de los
lotes normales redondeado al medio punto; sigue siendo de severidad Baja (informativa).

**Horizonte del target.** El monitoreo lee el label de `PROD.EVALUACION` (lo que el Rol 1 une cuando el reloj
alcanza `fecha_target_disponible`) y exige `fecha_target_disponible ≤ reloj`; si la tabla no tiene el lote, lo toma de
`PROD.LOTES` con la misma validación. El reloj es la fecha del lote que se procesa. Con `--cierre` (el último lote,
`2025-13D`) **el reloj se adelanta un mes, al fin de la simulación**, que es cuando llega el target del último lote:
así se evalúa a sí mismo, y es la única excepción.

**Tabla de alertas** (`A.tabla_reglas()`):

| Métrica | Umbral | Ventana | Severidad | Quién la recibe | Acción | ¿Reentrena? |
|---|---|---|---|---|---|---|
| `psi` | max(0.25, PSI nulo p95) | 1 lote | Alta | Equipo de datos (Rol 1) | Revisar la fuente y la ingesta del lote; cruzar con el desempeño cuando llegue el target. | No |
| `psi[coseno_embeddings]` | max(0.1, PSI nulo p95) | 2 lotes | Media | Equipo de datos (Rol 1) | El coseno es la feature más importante (0.150 en permutación): revisar la caché de embeddings y la cobertura de texto. | No |
| `psi_prediccion` | > 0.25 | 1 lote | Media | Tech Lead (dueño del modelo) | Las probabilidades cambiaron frente al primer lote en producción: revisar las features con PSI alto y anticipar el desempeño; no reentrena hasta que llegue el target. | No |
| `feature_no_monitoreada` | > 0.0 | 1 lote | Alta | Equipo de datos (Rol 1) | Una feature del modelo no se pudo calcular en el monitoreo (p. ej. el coseno sin embeddings): el lote se está vigilando a ciegas en esa feature. | No |
| `pct_faltantes` | > 0.1 | 1 lote | Media | Equipo de datos (Rol 1) | Más de 10 puntos de faltantes sobre los de train: revisar los joins de la OBT y la descarga de textos. | No |
| `pct_categorias_no_vistas` | > 0.05 | 1 lote | Baja | Equipo de datos (Rol 1) | Categoría nueva en OpenAlex: mapearla o aceptarla (el modelo la trata como infrecuente). | No |
| `pct_fuera_de_rango` | 7.5% (máximo de los lotes normales, de la simulación) | 1 lote | Baja | Equipo de datos (Rol 1) | Valores fuera del rango de train: revisar unidades y la fuente. El umbral (por defecto 5 %) lo sube la simulación al máximo de los lotes normales: `authors_count` ya pasaba de 5 % sin que nada cambiara. | No |
| `ap` | media_CV − 6·√(std_CV²/5 + se_lote²)  (k de la simulación) | 1 lote | Alta | Tech Lead (dueño del modelo) | Disparar reentrenamiento.yml (ventana: histórico + lotes con target). | Sí |
| `p_at_3_rel` | (p@3/techo): media_CV − 3·√(std_CV²/5 + se_lote²)  (k de la simulación) | 1 lote | Alta | Tech Lead (dueño del modelo) | Disparar reentrenamiento.yml; si sigue bajo tras reentrenar, evaluar el respaldo. | Sí |
| `ap` | media_CV − 2·√(std_CV²/5 + se_lote²) | 2 lotes | Media | Tech Lead (dueño del modelo) | Aviso: AP bajo la media de la CV en 2 lotes seguidos, sin llegar al piso de la alerta. No reentrena; vigilar el lote siguiente. | No |
| `p_at_3_rel` | (p@3/techo): media_CV − 2·√(std_CV²/5 + se_lote²) | 2 lotes | Media | Tech Lead (dueño del modelo) | Aviso: p@3 relativa baja en 2 lotes seguidos, sin llegar al piso de la alerta. No reentrena. | No |
| `latencia_p95_ms` | 3 × mediana de los lotes anteriores | 1 lote | Media | Rol 2 (API) | La latencia p95 triplicó la mediana de los lotes anteriores: revisar el modelo cargado y los recursos del contenedor. | No |
| `tasa_error_5xx` | > 0.01 | 1 lote | Alta | Rol 2 (API) | Más de 1 % de filas sin puntuar: revisar la carga del modelo y el log de la API. | No |
| `tasa_respaldo` | > 0.0 | 1 lote | Alta | Tech Lead (dueño del modelo) | El servicio está usando la regla de negocio: confirmar si fue el interruptor o una falla de carga. | No |

**Cuándo se reentrena.** Solo las alertas de desempeño (Alta) piden reentrenar; los avisos y la deriva de datos
sola no (enunciado 7.1). Se pide en el primer lote en que se cumple la alerta y, si sigue baja, cada 3 lotes: es lo
que toma reentrenar, aprobar y ver el efecto. En la simulación la primera alerta de desempeño es la de
`2025-13D` y el reentrenamiento se dispara al procesar `2025-13D`.

**Resultados** (`07_psi_por_lote.png`, `07_desempeno_por_lote.png`):
- **Lotes sin alterar (12):** PSI máximo
  0.075 (`work_type`), con PSI nulo máximo 0.032.
  Alertas de deriva: **0**. Falsas alarmas de desempeño que reentrenan: **0**;
  avisos: `ap` en 2025-03; `p_at_3_rel` en 2025-05; `p_at_3_rel` en 2025-06; `ap` en 2025-08; `ap` en 2025-09; `ap` en 2025-12.
- **Desempeño:** AP mensual de 0.362 a 0.415; p@3 relativa de 0.490 a
  0.547.
- **Lote con deriva `2025-13D`:** disparó `ap`, `p_at_3_rel`, `pct_faltantes[coseno_embeddings]`, `psi[coincidencia_tema]`, `psi[coseno_embeddings]`, `psi[embeddings_disponibles]`. Las features que más se movieron: `embeddings_disponibles` 1.94, `coseno_embeddings` 1.38, `mismo_subfield` 0.99. El PSI de
  las predicciones fue 0.191: no pasó 0.25, así que no adelantó la alerta. El AP fue 0.274 (piso
  0.370).

**Diagnóstico** (tabla 6.2):

| Entradas | Desempeño | Diagnóstico | Acción en GrantMatch |
|---|---|---|---|
| Cambian | Se mantiene | Deriva de datos sin impacto | Revisar la fuente (Rol 1) y documentar. No se reentrena |
| Cambian | Cae | Deriva de datos con impacto | Reentrenar con el histórico más los lotes con target; si el challenger no gana, revisar las features que derivaron |
| Estables | Cae | Deriva conceptual | Reentrenar; si sigue bajo la línea base de negocio, pasar al respaldo |

En la simulación, `2025-13D` fue **deriva de datos con impacto**.

## §8 Ética y retirada (8.1 y 8.2)

**8.1 Desempeño por subgrupo** (`monitoreo/etica.py`, `docs/subgrupos.csv`; pares de los lotes sin alterar con
target). El error lo sufre el **investigador** (la publicación es su perfil), así que los grupos se definen por
él; `is_global_south` de la OBT describe al financiador y no se usa.

| Subgrupo | Por qué importa | Recall | AP | Tasa de `alertar` | ¿Brecha de recall mayor que el ruido? |
|---|---|---|---|---|---|
| Región del investigador (Sur Global si algún autor es del Sur) | Los que más dependen de fondos externos no deberían recibir peores avisos | Sur Global: 94.7 % / Norte Global: 86.6 % | Sur Global: 0.329 / Norte Global: 0.456 | Sur Global: 68.0 % / Norte Global: 57.6 % | **Sí**: brecha 0.081 vs 2·se = 0.007 (peor: Norte Global) |
| Con / sin texto | Sin abstract el modelo solo ve metadatos: desventaja sin haber hecho nada distinto | Sin texto: 89.2 % / Con texto: 84.6 % | Sin texto: 0.285 / Con texto: 0.765 | Sin texto: 70.2 % / Con texto: 29.0 % | **Sí**: brecha 0.045 vs 2·se = 0.012 (peor: Con texto) |
| Dominio (peor y mejor con casos suficientes) | `Physical Sciences` es el 57.4 % de los pares: los dominios chicos tienen menos ejemplos | Social Sciences: 86.6 % / Life Sciences: 91.8 % | Social Sciences: 0.450 / Life Sciences: 0.402 | Social Sciences: 60.7 % / Life Sciences: 61.7 % | **Sí**: brecha 0.052 vs 2·se = 0.020 (peor: Social Sciences) |

**Cómo se juzga una brecha:** con el **recall** (el falso negativo es el error que nadie ve); solo en grupos con
≥ 100 publicaciones y ≥ 50 positivos (con 100 publicaciones, el se de la p@3 es ≈ √(p(1−p)/(3n)) ≈ 0.028); y
cuenta si supera 2 errores estándar de una diferencia de proporciones.

**Lectura de los datos:**

- **Región del investigador:** el recall más bajo es el de **Norte Global** (86.6 %) frente a Sur Global (94.7 %), una brecha mayor que el ruido (2·se = 0.007). A cambio, Sur Global recibe más avisos que no le sirven: falsas alarmas en el 61.4 % de sus pares no pertinentes, contra 50.4 %. No es un grupo mejor tratado: paga con fatiga de alertas lo que gana en recall.
- **Con o sin texto:** el recall más bajo es el de **Con texto** (84.6 %) frente a Sin texto (89.2 %), una brecha mayor que el ruido (2·se = 0.012). A cambio, Sin texto recibe más avisos que no le sirven: falsas alarmas en el 65.0 % de sus pares no pertinentes, contra 19.7 %. No es un grupo mejor tratado: paga con fatiga de alertas lo que gana en recall.
- **Dominio:** el recall más bajo es el de **Social Sciences** (86.6 %) frente a Life Sciences (91.8 %), una brecha mayor que el ruido (2·se = 0.020).
- **Sin dato de región del investigador (311 publicaciones):** recall de **38.6 %**, contra 86.6 % del peor grupo con dato. No es una población sino un dato que falta, y por eso no se juzga como brecha, pero el error cae sobre personas: sin países de los autores, la feature `pais_funder_en_autores` vale 0 siempre, y el modelo pierde una de sus señales más fuertes. Es el grupo al que más le falla GrantMatch, y nadie lo ve en el promedio.

Las brechas significativas pasan a ser condición de retirada por grupo (§8.3), vigiladas en la dirección en que aparecieron, junto con el recall de las publicaciones sin país.

**8.2 Quién paga cada error:**

| Error | Costo | Quién lo asume | ¿Puede reclamar? |
|---|---|---|---|
| Falso positivo: se alerta un award que no era para el investigador | USD 2 | El investigador pierde minutos leyendo y descartando; si se repite, deja de abrir los avisos y GrantMatch lo pierde | Sí: lo ve y puede marcarlo como irrelevante |
| Falso negativo: no se alerta un award que sí era para él | USD 20 | El investigador y su institución no se enteran de una convocatoria a la que podían aplicar; el financiador recibe menos postulaciones pertinentes | No: nadie ve el aviso que no llegó |

**Reparto del costo** (`07_costo_por_lote.png`): en los lotes sin alterar, el modelo costó USD
192354 frente a USD 575840 de no hacer nada,
y el **34.5 %** del costo vino de falsos negativos. Por eso el umbral es bajo
(0.0952) y el recall se vigila por grupo: el error que más cuesta es el que nadie puede reclamar.
