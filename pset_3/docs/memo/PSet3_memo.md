# GrantMatch: experimentación y selección del modelo (PSet 3)

<p class="sub"><b>Equipo GrantMatch</b> (Cazares, Ríos, Díaz, Paredes) · Ciencia de Datos · 2026-11-29 · Repositorio: <code>https://github.com/matt-rios-4/GrantMatch</code> (carpeta <code>pset_3/</code>, rama <code>pset3/lead</code>) · Evidencia de corridas: <code>pset_3/docs/corridas.csv</code> · Decisión detallada: <code>pset_3/docs/decision_modelo.md</code></p>

**Problema.** Dada una publicación, ordenar los awards candidatos y alertar los 3 más probables (clasificador de pares publicación–award). Los positivos son los pares observados en OpenAlex (OBT del PSet 2, snapshot 2026-10-23, sha256 `ef2b4387…`); los negativos se generan (4 por positivo, mitad al azar y mitad difíciles: mismo país del funder o mismo topic). **Resultado:** el campeón es `hist_gradient_boosting` tuneado (AP test 0,3939, p@3 test 0,3477), pero **su ventaja sobre LightGBM es un empate técnico**; la elección es de despliegue, no de calidad.

## 1. EDA

Train: 804 250 pares, 57 columnas (26 con nulos reales y 34 con algún faltante si se cuentan centinelas `-1`/`UNKNOWN`), 39 474 publicaciones (2017–2024), 144 751 awards; 20 % de positivos por construcción (160 850). El test (2025) no se abrió en el EDA. Se usó **Spearman** y no Pearson porque las numéricas tienen colas muy largas y varias son binarias; ninguna variable cruda supera |ρ| = 0,13 con el target (la mayor, `funded_outputs_count`, 0,122, resulta ser fuga). Atípicos con IQR y Z ≥ 3 (anexo A1): en colas largas el Z subestima (`cited_by_count`: 9,8 % por IQR, 0,6 % por Z).

| Hallazgo | Evidencia | Qué cambia en el experimento |
|---|---|---|
| El techo de p@3 es 0,69 | 36,0 % de las publicaciones tiene 1 award, 19,9 % tiene 2, solo 44,1 % tiene ≥ 3; el azar da 0,20 | Los modelos se comparan en [0,20; 0,69]; se reporta AP además de p@3 (el p@3 satura) |
| Pocas publicaciones pesan mucho | Mediana 2 awards, máximo 1 609; el 1 % de las publicaciones concentra el 14,2 % de los positivos | `GroupKFold` por publicación y tope de 500 pares por publicación en la submuestra de CV |
| La popularidad del award es un atajo | AUC 0,31 en CV como puntaje (invertido daría 0,69): un award popular está en 26,5 % de los positivos y 76,3 % de los negativos; `funded_outputs_count` AUC 0,586 cuenta publicaciones futuras | `award_key`, `funder_award_id`, popularidad e historial del award **prohibidos** como features |
| El topic del award casi no existe | `UNKNOWN` en 96,5 % de los awards únicos; solo 4,4 % de los pares tiene topic de award | La regla de negocio (topic > subfield > field > domain > país) colapsa a "país"; `UNKNOWN` nunca cuenta como coincidencia |
| El texto del award falta | Abstract en 78,1 % de los pares, pero título de award en 23,0 % y descripción en 17,1 % | El coseno de embeddings vale en ~23 % de los pares: lleva indicador `embeddings_disponibles` e imputación con la mediana de train |
| Los negativos delatan metadatos | Con fecha de inicio: 17,8 % de positivos vs 24,0 % de negativos; con topic: 2,4 % vs 5,0 %. Se corrigió un caso previo (topic en 10,3 % de negativos, ahora 5,0 %) | Features que dependen de fecha o topic traen señal parcialmente artificial: se auditan por tipo de negativo (§2) |

<div class="row" markdown="1">
<div markdown="1"><img src="../figuras/01_spearman_heatmap.png"><div class="cap">Fig. 1. Spearman con el target (muestra de 200 000 pares).</div></div>
<div><img src="../figuras/01_awards_por_publicacion.png"><img src="../figuras/01_cobertura_texto.png"><div class="cap">Fig. 2. Awards por publicación (techo de p@3) y cobertura de texto.</div></div>
</div>

## 2. Features

Una sola preparación para todos los modelos tabulares (`src/pipeline.py`): `construir_features` calcula las features **fila a fila, sin estadísticos aprendidos** (por eso no hay fuga al construirlas sobre todo train) y `preprocesador()` (imputación, one-hot con `min_frequency=20`, escalado) vive en un `Pipeline` que se ajusta solo con el pliegue de entrenamiento; los notebooks lo importan. Se verificó que el atajo por pliegue y el preprocesador sobre columnas crudas dan la misma matriz. Se predice "al llegar la publicación y recomendar awards del catálogo": todo insumo existe en ese momento (catálogo del award, registro de OpenAlex de la publicación, encoder MiniLM preentrenado y fijo).

| Feature derivada | Origen (EDA) | Existe al predecir porque… | Codificación | Aporte: ΔAP al quitarla (ablación drop-one, 5 pliegues, HGB default, submuestra 20 %) |
|---|---|---|---|---|
| `coseno_embeddings` + `embeddings_disponibles` | texto parcial | ambos textos existen; encoder fijo | numérica, NaN→mediana train, escalada; indicador 0/1 | **+0,108 ± 0,003** (el indicador solo: −0,0004) |
| `pais_funder_en_autores` | la regla colapsa a país | país del funder (catálogo) y afiliaciones (registro) | binaria 0/1 | **+0,060 ± 0,013** |
| `mismo_topic/subfield/field/domain` | topic `UNKNOWN` | topics del catálogo y del registro | binaria; ausencia ≠ coincidencia | +0,003 ± 0,004 (no distinguible de 0) |
| `anios_desde_inicio_award` | cobertura de fechas | año actual y fecha de inicio del award | numérica, mediana si falta (~77 %) | +0,004 ± 0,005 (no distinguible de 0) |

Categóricas (`funding_type`, 77 % faltante; `work_type`): `desconocido` + one-hot; categorías con < 20 pares van a "infrecuente", que también recibe las nuevas en inferencia. **Prueba de no fuga.** (i) Una celda de `02_features` verifica que ninguna columna prohibida está en la lista de features. (ii) `funded_outputs_count` y la popularidad, si se colaran, darían AP 0,345 y 0,370 (invertida), bien por encima de la mejor feature legítima (0,282): por eso están fuera. (iii) **Matiz honesto:** `pais_funder_en_autores` aporta +0,060 pero no discrimina los negativos difíciles, que se construyen eligiendo awards del país de algún autor: vale 1 en 96,9 % de ellos, 86,9 % de los positivos y 22,8 % de los negativos al azar (anexo A2). Su aporte viene de separar los negativos al azar; frente a los difíciles es casi inútil, y esa parte del problema la resuelve el coseno.

## 3. Preparación y validación

- **División.** Temporal, única: train/CV = publicaciones 2017–2024 (804 250 pares); **test = 2025** (143 960 pares, 28 792 positivos, 7 795 publicaciones), que predice el futuro como en producción y solo se usa una vez (`05_seleccion`, con el hash del archivo verificado contra el manifest). Cada publicación va completa a un solo split; 2026 se excluye por incompleto.
- **Esquema de CV.** `GroupKFold(5)` por `work_key`: en producción llegan publicaciones nuevas con su lista completa de candidatos, y es el único esquema donde el p@3 por publicación tiene sentido. No se usa `TimeSeriesSplit`: el corte temporal ya separa el test y, dentro de train, lo que debe quedar junto es cada publicación con todos sus pares. Para comparar candidatos y tunear se fijó **una submuestra** (20 % de las publicaciones completas, 159 650 pares, 7 895 publicaciones, tope 500 pares por publicación, semilla 42) con **los mismos 5 pliegues guardados** (`pliegues_cv.parquet`) en 03, 04 y 05. Contraste con CV aleatoria en §7.
- **Métricas.** *Técnica, igual para todos:* average precision (AP), robusta a la prevalencia de 20 % (azar = 0,20), y p@3 por publicación. *De negocio:* p@3 es la métrica operativa (las 3 alertas del PSet 1) y, para reflejar el error más caro (un award financiador que no se alerta, FN), el **costo esperado en USD** con FP = USD 2 (≈ 5 min de revisión a USD 25/h) y FN = USD 20 (≈ 1 h de rastreo), ratio 10:1. **Estos costos son supuestos del equipo, no medidos** (los PSet 1 y 2 no traen cifras); por eso se reporta sensibilidad (§7). La métrica no se cambió durante el experimento.

## 4. Diseño experimental

<div class="row" markdown="1">
<div markdown="1">

**109 corridas** en el experimento `grantmatch` (todas exportadas a `docs/corridas.csv`, sin corridas de prueba):

| Fase | Corridas |
|---|---|
| `baseline` (dummy, regla de negocio) | 2 |
| `candidato` (8 modelos + LLM) | 9 |
| `ablacion` (HGB sin coseno, SOTA con TF-IDF, CV aleatoria) | 3 |
| `tuning` (3 padres + 3 × 30 hijas anidadas) | 93 |
| `final` (campeón y challenger) | 2 |

**Qué registra cada corrida** (solo a través de `src/tracking.py`): *parámetros* (hiperparámetros completos y `random_state`, esquema de CV, supuestos de costo); *datos* (tabla `OBT.OBT_AWARD_WORK`, fecha de corte 2026-10-23, nº de filas, hash sha256 de los pares y del CSV de la OBT, hash del test en las finales); *métricas* (AP y p@3 de train, media, std y cada pliegue de CV, brecha, segundos de fit y de CV, y en las finales test, costo y umbral); *tags* (`fase`, `familia`, `git_commit` del árbol limpio, `rol_modelo`); *artefacto* (pipeline entrenado con `mlflow.sklearn.log_model`, firma e `input_example`; `extra_pip_requirements` para reconstruir el entorno). El ganador se reproduce desde `models:/grantmatch-modelo@champion` con |Δ| = 0.

El preprocesamiento es idéntico para todos; las dos redes y el SOTA difieren solo en la entrada (§5). El LLM se evalúa aparte, sobre las mismas filas.

</div>
<div><img src="../figuras/mlflow_comparacion_compacta.png"><div class="cap">Fig. 3. Captura de la UI de MLflow (2.17): comparación de las corridas <code>final</code> de campeón y challenger. La captura completa y la de los 3 padres de tuning están en el anexo A5.</div></div>
</div>

## 5. Resultados: línea base y candidatos

Todos con hiperparámetros por defecto, misma preparación, mismos pliegues y misma métrica (`s fit`: segundos de ajuste en la submuestra; `s CV`: 5 pliegues; LR: tasa de aprendizaje por defecto). La brecha es AP train − AP CV.

{{TABLA_CANDIDATOS}}

<div class="fig"><img src="../figuras/03_ap_p3_cv.png" style="width:49%"><img src="../figuras/03_brecha_train_cv.png" style="width:49%"><div class="cap">Fig. 4. AP y p@3 de CV (media ± std) y brecha train–CV por modelo.</div></div>

- **Línea base.** La ingenua (`dummy_prior`, AP 0,201 = prevalencia) fija el piso. La de negocio es la regla de recomendación del PSet 1 (mismo topic > subfield > field > domain > país); como el topic casi no existe (§1), equivale a "mismo país" y llega a 0,254. **Todos los candidatos superan a las dos**; el más débil, `sota_embeddings` (solo el coseno), llega a 0,285.
- **Sobreajuste, con números.** `random_forest`, `extra_trees` y `mlp_embeddings` (768 columnas de interacción) tienen brecha de 0,11–0,13: memorizan; su AP de CV queda por debajo del de boosting. La regresión logística no sobreajusta (0,002) pero se queda en 0,398: poca capacidad. Boosting y `mlp_tabular` están en 0,018–0,020.
- **El coseno es lo que importa.** Quitarlo baja a HGB de 0,403 a 0,300; reemplazar embeddings por TF-IDF baja el SOTA de 0,285 a 0,272.
- **Empate entre los cuatro primeros.** Los cuatro mejores (MLP, HGB, LightGBM, RF) quedan a menos de 0,009 de AP, con std entre pliegues de 0,005–0,007. El 3.º (LightGBM) supera al 4.º (RF) por 0,0003: **empate técnico y corte frágil**. Se mantuvo el criterio fijado antes (top-3 por AP) sin reabrirlo; RF ya tenía brecha 0,12 y el p@3 más bajo de los cuatro.
- **LLM por prompting (zero-shot, Claude Haiku).** En 300 publicaciones con las mismas filas, el LLM obtiene AP 0,486 y p@3 0,412, frente a 0,421 y 0,328 de LightGBM (el mejor entrenable en esa muestra), a USD 0,072 (anexo A4). Rinde más, pero **no puede ser campeón**: no es un `Pipeline` registrable, depende de una API externa, cuesta y tarda por llamada, solo se evaluó en una muestra y no pasó por la CV ni el test. Queda como línea para el PSet 4 (reordenar con el LLM los candidatos del modelo).

## 6. Tuning

**Método.** Búsqueda aleatoria (`ParameterSampler`, semilla 42) de **30 configuraciones por modelo** para los 3 mejores candidatos (`mlp_tabular`, `hist_gradient_boosting`, `lightgbm`), sobre la misma submuestra y los mismos 5 pliegues; cada configuración es una corrida hija anidada de un padre por modelo (90 hijas). Se eligió aleatoria sobre exhaustiva porque los espacios tienen 5–8 dimensiones mezclando escalas; se justifica la escala de cada rango: **log** para tasas, regularización y tamaños enteros (árboles, hojas, épocas, `min_samples_leaf`), **uniforme** para rangos acotados a menos de un orden de magnitud (`subsample`, `colsample_bytree`, `max_features`). Sin parada temprana interna: su 10 % de validación al azar mezclaría pares de la misma publicación, así que el número de árboles o épocas se tunea directamente. Criterio de mejora (fijado antes): Δ debe superar la mayor std entre pliegues del default o del tuneado, por separado en AP y p@3.

{{TABLA_ESPACIOS_COMPACTO}}

{{TABLA_TUNING}}

<div class="fig"><img src="../figuras/04_default_vs_tuneado.png" style="width:49%"><img src="../figuras/04_ap_vs_hiperparametro.png" style="width:49%"><div class="cap">Fig. 5. Izquierda: default vs mejor tuneado (AP y p@3, ± std). Derecha: AP de las 30 configuraciones frente a la tasa de aprendizaje (escala log); estrella = mejor, banda = default ± std.</div></div>

- **HGB (+0,0148) y LightGBM (+0,0134) mejoran** el AP porque superan su std entre pliegues (0,0072 y 0,0057); **el MLP (+0,0027) no mejora** (dentro del ruido, 0,0047). **En p@3 ninguno mejora** (Δ ≤ 0,001 en valor absoluto, dentro del ruido): el tuning mejora el ordenamiento global (AP) pero no el top-3 por publicación.
- **Sensibilidad.** Los defaults eran razonables y la mediana de las 30 configuraciones queda alrededor de 0,407–0,410, cerca del default (0,403–0,411); el beneficio está en la cola buena del espacio, no en el promedio. Las configuraciones ganadoras bajan la tasa de aprendizaje de HGB a 0,018 (default 0,1) con 695 iteraciones, a costa de más brecha (0,019 → 0,029) y de ~4 veces más tiempo de ajuste (3,0 → 12,0 s). Mejor MLP: `learning_rate_init` 1,1·10⁻⁴, pegado al borde inferior del rango (10⁻⁴); no se amplió porque el MLP no era el candidato a ganar. Detalle y mejores configuraciones en anexos A3 y A4.

## 7. Decisión

**Ganador: `hist_gradient_boosting` (tuneado, config. 5), run `c8b890ff52e74715bf1d1ef5ba95b89b`, versión 1 de `grantmatch-modelo`, alias `champion`.** Segundo: `lightgbm` (config. 23), run `64dd9badb7ab4c7ea8e5cbbc2c96c186`, versión 2, alias `challenger`. Ambos se reentrenaron en todo train (804 250 pares) con la configuración elegida y se evaluaron **una sola vez** en el test 2025.

| | Campeón (HGB) | Challenger (LightGBM) |
|---|---|---|
| AP CV GroupKFold (media ± std) | 0,4179 ± 0,0072 | 0,4162 ± 0,0056 |
| p@3 CV | 0,3640 ± 0,0031 | 0,3636 ± 0,0038 |
| **AP test 2025** | **0,3939** | 0,3888 |
| **p@3 test 2025** | **0,3477** | 0,3484 |
| Fit en todo train / inferencia (s por 1 000 pares) | 63 s / 0,017 | 13 s / 0,013 |
| Costo en test con umbral OOF (USD) | 192 354 (umbral 0,0952) | 192 512 (umbral 0,0862) |

**Por qué gana, y por qué no es contundente.** El criterio (AP de CV de las versiones tuneadas) se fijó antes de ver el test. Pareado por pliegue: ΔAP = +0,0017, con desviación de la diferencia de 0,0040 y std entre pliegues de 0,0072; HGB gana 3 de 5 pliegues. En p@3, Δ = +0,0003 (std 0,0038). **La diferencia no supera la variación entre pliegues**; en test HGB gana en AP (+0,005) y pierde en p@3 (−0,0007). Es un empate técnico. El desempate por costo y explicabilidad no contradice el orden pero tampoco lo favorece con claridad: LightGBM entrena 5 veces más rápido, pero exige el paquete `lightgbm` y `libomp` del sistema, y HGB no agrega dependencias al servicio del PSet 4. La importancia por permutación (5 pliegues × 3 repeticiones) es casi idéntica ({{TEXTO_PERMUTACION}}; caída de AP): ninguno es más interpretable. `lightgbm` queda de challenger si el costo de entrenamiento pasa a pesar más.

**Test frente a CV.** El AP cae de 0,418 (CV) a 0,394 (test) en los dos modelos (−0,024 y −0,027): el test es un año posterior y más difícil (deriva temporal); al ser la misma caída, no altera la comparación.

**CV aleatoria frente a por grupo** (corrida `ablacion`, run `9b42b448…`): AP 0,4213 vs 0,4179 (Δ +0,0033, menor que la std de 0,0072, con signo cambiante entre pliegues): aquí la fuga entre pares de la misma publicación **no infla el AP de forma medible**. El p@3 baja de 0,364 a 0,239 pero **no es comparable**: la CV aleatoria deja ~4 candidatos por publicación y pliegue y el top-3 casi toma toda la lista. Se mantiene GroupKFold por fidelidad a producción, no porque la aleatoria sea "optimista".

<div class="fig"><img src="../figuras/05_ganador_vs_segundo.png" style="width:100%"><div class="cap">Fig. 6. Campeón frente a segundo: AP y p@3 de CV por pliegue (puntos), e importancia por permutación del campeón.</div></div>

**Métrica de negocio y umbral.** Con el umbral que minimiza el costo esperado en los OOF de la CV (no en test), HGB alerta 11,3 pares por publicación con recall 0,885 y precisión 0,288; el costo en test es USD 192 354 (USD 24,7 por publicación: FN 66 380 + FP 125 974).

{{TABLA_POLITICAS}}

El top-3 es una política con presupuesto fijo de alertas: con 20 % de positivos y FN diez veces más caro, deja pasar ~3 de cada 4 positivos (recall 0,28) y cuesta 2,3 veces más que el umbral. Combinarlos (~2,8 alertas, precisión 0,356) no mejora el costo. La decisión **es sensible al ratio FN:FP** (anexo A6): por debajo de ~3:1 conviene casi no alertar; desde 5:1 el umbral baja hasta alertar casi todo y, desde 20:1, cuesta casi lo mismo que alertar todo; con ≥ 5:1 el umbral supera siempre al top-3 puro. Antes de operar hay que medir el ratio real.

<div class="fig"><img src="../figuras/05_costo_vs_umbral.png" style="width:49%"><img src="../figuras/05_curva_pr_test.png" style="width:44%"><div class="cap">Fig. 7. Costo esperado por par frente al umbral (OOF, HGB) para varios ratios FN:FP; curva precisión–recall en test (círculo: umbral OOF; cuadrado: top-3).</div></div>

## 8. Limitaciones

1. **Hiperparámetros elegidos en el 20 %.** El tuning y la comparación corren en la submuestra (159 650 de 804 250 pares); el reentrenamiento usa la configuración elegida sin volver a buscar. La mejor configuración se escogió con los mismos pliegues con que se reporta su CV: la mejora de HGB (+0,015) es una cota optimista. El umbral de costo (0,095) se eligió con scores OOF de modelos entrenados en esa submuestra y se aplica al modelo reentrenado en todo train, cuya calibración puede diferir; en test dio recall 0,885 y precisión 0,288, coherentes con la CV.
2. **Campeón y challenger no se distinguen** (ΔAP +0,0017 frente a std 0,0072, 3 de 5 pliegues). La CV aleatoria se evaluó solo con el campeón: con él la fuga no movió el AP (Δ +0,0033 < std), y el challenger comparte features y familia (boosting de árboles), así que no se esperaba otro resultado; lo mismo entre el 3.º y el 4.º del ranking de candidatos (0,0003). La selección entre ellos es de despliegue.
3. **Costos supuestos.** USD 2/20 los fijó el equipo; el umbral y el costo absoluto cambian con el ratio (de USD 53 756 a 217 794 entre 1:1 y 50:1).
4. **Negativos sintéticos 1:4.** El 20 % de positivos no es la tasa base en producción: precisión, recall y costos absolutos no se extrapolan. Los positivos son solo los observados (un award real no registrado en OpenAlex cuenta como negativo). El 49 % de los negativos son "difíciles" casi solo por país.
5. **Pistas por construcción.** La vigencia de la mayoría de los awards es inferida (solo 18,1 % de los awards únicos tiene fecha de inicio): el 34,8 % de los negativos de train usa awards cuyo primer positivo observado es posterior al año del par, contra 0 % de los positivos; no hay fuga hacia el test, pero un modelo con año y antigüedad puede explotarla. Además `pais_funder_en_autores` no separa los negativos difíciles (96,9 % vs 86,9 %).
6. **Texto y cobertura.** El texto del award falta en ~8 de cada 10 pares (23,0 % con título, 17,1 % con descripción), lo que acota lo que pueden aprender los modelos basados en embeddings.
7. **Deriva temporal.** AP de CV 0,418 frente a 0,394 en test 2025: hay que reentrenar periódicamente.
8. **LLM.** Gana en 300 publicaciones (AP 0,486) pero no se evaluó con CV ni test, y no es registrable; la comparación es sobre una muestra pequeña.
9. **Operativas.** El `pyfunc` registrado exige `float64` en enteras y `object` en texto (se puntúa con `mlflow.sklearn.load_model`); las corridas son locales (servidor en Docker en la máquina del equipo).

<div class="anexos" markdown="1">

## Anexos

### A1. EDA complementario

<div class="fig"><img src="../figuras/01_boxplots_atipicos.png" style="width:100%"><div class="cap">Boxplots (escala log10) de las numéricas con colas largas.</div></div>
<div class="row" markdown="1">
<div markdown="1"><img src="../figuras/01_faltantes.png"><div class="cap">Valores faltantes por columna (train).</div></div>
<div><img src="../figuras/01_target_desbalance.png"><img src="../figuras/01_vigencia.png"><div class="cap">Desbalance del target (1:4 por construcción) y vigencia de negativos frente a positivos.</div></div>
</div>

### A2. Features: evidencia

<div class="fig"><img src="../figuras/02_aporte_features.png" style="width:100%"><div class="cap">AP univariada y ablación drop-one por feature.</div></div>
<div class="fig"><img src="../figuras/02_ap_por_tipo_negativo.png" style="width:60%"><div class="cap">AP univariada según el tipo de negativo: <code>pais_funder_en_autores</code> rinde contra los negativos al azar, no contra los difíciles.</div></div>

### A3. Mejores configuraciones del tuning y espacios completos

{{TABLA_MEJORES_HP}}

{{TABLA_ESPACIOS}}

### A4. LLM frente a los modelos en las mismas 300 publicaciones

{{TABLA_LLM}}

### A5. Capturas de MLflow

<div class="fig"><img src="../figuras/mlflow_comparacion_champion_challenger.png" style="width:62%"><div class="cap">Comparación campeón (<code>c8b890ff…</code>) frente a challenger (<code>64dd9bad…</code>). El gráfico de coordenadas paralelas no se renderizó (Chrome headless sin WebGL).</div></div>
<div class="fig"><img src="../figuras/mlflow_comparacion_tuning_padres.png" style="width:62%"><div class="cap">Comparación de los tres padres de tuning (<code>f500254f…</code>, <code>a1659517…</code>, <code>105999d5…</code>): espacio, mejor configuración y métricas por defecto frente a la mejor.</div></div>
<div class="fig"><img src="../figuras/mlflow_experimento.png" style="width:80%"><div class="cap">Lista del experimento <code>grantmatch</code> (corridas anidadas colapsadas bajo cada padre de tuning).</div></div>

### A6. Ganador y segundo por pliegue; sensibilidad al costo; CV aleatoria

{{TABLA_PLIEGUES}}

Sensibilidad (HGB; umbral reelegido en OOF para cada ratio; costo en test, USD):

{{TABLA_SENSIBILIDAD}}

<div class="fig"><img src="../figuras/05_cv_aleatoria_vs_grupo.png" style="width:80%"><div class="cap">AP y p@3 por pliegue: GroupKFold frente a KFold aleatoria (campeón).</div></div>

</div>
