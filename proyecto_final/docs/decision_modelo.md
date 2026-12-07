# Decisión del modelo final

Todo sale de `notebooks/05_seleccion.ipynb` (ejecución definitiva sobre datos reales, commit `534daad`, árbol limpio). Números detallados en `docs/seleccion.json` y los CSV `docs/*_test.csv`, `docs/sensibilidad_costos.csv`, `docs/cv_aleatoria_vs_grupo.csv`; corridas en `docs/corridas.csv`.

## Resultado

| | Campeón | Challenger |
|---|---|---|
| Modelo | `hist_gradient_boosting` | `lightgbm` |
| Registry `grantmatch-modelo` | versión **1**, alias `champion` | versión **2**, alias `challenger` |
| Corrida `fase=final` | `c8b890ff52e74715bf1d1ef5ba95b89b` | `64dd9badb7ab4c7ea8e5cbbc2c96c186` |
| AP CV (GroupKFold, media ± std) | 0,4179 ± 0,0072 | 0,4162 ± 0,0056 |
| p@3 CV | 0,3640 ± 0,0031 | 0,3636 ± 0,0038 |
| **AP test 2025** | **0,3939** | 0,3888 |
| **p@3 test 2025** | **0,3477** | 0,3484 |
| Fit en todo train (804 250 pares) | 63 s | 13 s |
| Inferencia (s por 1 000 pares) | 0,017 | 0,013 |

Test: 143 960 pares, 7 795 publicaciones, evaluado **una sola vez** por modelo (hash verificado contra el manifest). El AP de test es 0,024 por debajo del de CV en ambos modelos: el test 2025 es un año posterior y más difícil; la brecha es la misma para los dos, así que no cambia la comparación.

Reproducción en un proceso nuevo: `scripts/verificar_champion.py` carga `models:/grantmatch-modelo@champion` (versión 1), puntúa el test y reproduce AP 0,3939344370131193 y p@3 0,34774428052170187 con |Δ| = 0.

## Por qué este modelo y no el segundo

El criterio (AP de CV de las versiones tuneadas) se fijó antes de ver el test. **La diferencia no es significativa:** ΔAP = +0,0017 (HGB − LightGBM), con desviación de la diferencia pareada 0,0040 y std entre pliegues 0,0072; HGB gana 3 de 5 pliegues. En p@3 la diferencia es +0,0003 (std 0,0038). En test, HGB gana en AP (+0,005) y pierde en p@3 (−0,0007): otra vez un empate práctico.

El campeón es, por tanto, el primero del ranking por AP, y el desempate por costo y explicabilidad **no lo contradice, pero tampoco lo favorece con claridad**:

- **Costo:** LightGBM entrena 5 veces más rápido (13 s frente a 63 s en todo train) e infiere algo más rápido; HGB solo usa scikit-learn.
- **Despliegue:** LightGBM exige el paquete `lightgbm` y `libomp` del sistema (en macOS, `brew install libomp`); HGB no añade dependencias. Para un servicio del PSet 4 eso pesa a favor de HGB.
- **Explicabilidad:** la importancia por permutación (5 pliegues × 3 repeticiones) es casi idéntica en los dos: `coseno_embeddings` (caída de AP 0,150 en HGB; 0,152 en LightGBM) y `pais_funder_en_autores` (0,079) dominan, seguidas de `mismo_topic` (0,022) y `authors_count` (0,017). Ninguno es más interpretable que el otro. La oclusión local permite explicar pares concretos en ambos.

LightGBM queda como `challenger` listo para sustituirlo si el costo de entrenamiento importa más que la dependencia de `libomp`.

## Métrica de negocio, costo y umbral

- Métrica de negocio: precision@3 por publicación (alertas top-3 del PSet 1).
- **Supuestos de costo (propios, no medidos; el PSet 1 y el 2 no traen cifras):** falsa alerta (FP) = USD 2 (≈ 5 min de revisión a USD 25/h); award financiador no alertado (FN, el error más caro) = USD 20 (≈ 1 h de rastreo manual); ratio base 10:1.
- Umbral elegido minimizando el costo esperado en los **OOF de la CV** (no en test): **0,0952** (HGB) y 0,0862 (LightGBM).
- En test con ese umbral (HGB): recall 0,885, precisión 0,288, 11,3 alertas por publicación, costo total USD 192 354 (USD 24,7 por publicación: FN 66 380 + FP 125 974). Sin alertas costaría USD 575 840; alertando todo, USD 230 336; con top-3 puro, USD 443 706.
- **Relación con el top-3:** son políticas distintas. El top-3 fija un presupuesto de alertas por publicación (3) y es la métrica de ranking; con 20 % de positivos y FN 10 veces más caro que FP, 3 alertas dejan pasar casi tres de cada cuatro positivos (recall 0,28), por eso su costo es 2,3 veces el del umbral. Combinar top-3 y umbral da ~2,8 alertas por publicación con precisión 0,356, sin mejorar el costo.

Sensibilidad al ratio FN:FP (HGB, umbral reelegido en OOF para cada ratio, costo en test en USD):

| ratio | umbral | recall | precisión | costo umbral | costo top-3 | sin alertas | alertar todo |
|---|---|---|---|---|---|---|---|
| 1:1 | 0,585 | 0,08 | 0,86 | 53 756 | 71 826 | 57 584 | 230 336 |
| 2:1 | 0,329 | 0,10 | 0,71 | 105 866 | 113 146 | 115 168 | 230 336 |
| 5:1 | 0,187 | 0,85 | 0,31 | 154 194 | 237 106 | 287 920 | 230 336 |
| 10:1 | 0,095 | 0,88 | 0,29 | 192 354 | 443 706 | 575 840 | 230 336 |
| 20:1 | 0,037 | 0,99 | 0,22 | 208 526 | 856 906 | 1 151 680 | 230 336 |
| 50:1 | 0,018 | 1,00 | 0,22 | 217 794 | 2 096 506 | 2 879 200 | 230 336 |

La decisión es sensible al ratio: por debajo de ~3:1 conviene casi no alertar (solo los pares muy seguros), por encima de ~5:1 el umbral baja hasta alertar casi todo, y a partir de 20:1 ya cuesta casi lo mismo que alertar todo (el modelo discrimina poco en ese régimen). Con cualquier ratio de 5:1 o más, el umbral supera siempre al top-3 puro. Antes de operar hay que medir el ratio real.

## CV aleatoria frente a GroupKFold

Evaluación del campeón con `KFold(5, shuffle, 42)` sin agrupar en la misma submuestra (corrida `fase=ablacion`, `esquema_cv=aleatorio`, run `9b42b448e0714fdbafcbf328577216a2`). El 100 % de las publicaciones queda repartido entre varios pliegues.

- **AP:** 0,4213 (aleatoria) frente a 0,4179 (GroupKFold), Δ = +0,0033, menor que la std entre pliegues (0,0072) y con signo cambiante entre pliegues. En esta submuestra la fuga **no infla el AP de forma medible**: los pares de una publicación tienen etiquetas distintas y reconocer la publicación aporta poco.
- **p@3:** 0,2388 frente a 0,3640 (Δ = −0,125). **No es comparable**: la CV aleatoria deja ~4 candidatos por publicación y pliegue, así que el top-3 es casi toda la lista y la precisión tiende a la prevalencia.
- Se usa GroupKFold porque simula lo que ocurre en producción (publicaciones nuevas con su lista completa) y es la única en la que el p@3 por publicación tiene sentido; además protege frente a modelos que memoricen la publicación. El resultado honesto es que aquí la fuga no cambió el AP, no que la CV aleatoria sea "optimista".
- Solo se evaluó con el campeón: el challenger (LightGBM) usa las mismas features y es también boosting de árboles, y con el campeón el efecto ya quedó dentro del ruido; repetirlo no cambia la elección del esquema.

## Limitaciones

- Los hiperparámetros se eligieron en una submuestra del 20 % (máx. 500 pares por publicación), no en todo el train; el reentrenamiento usa 804 250 pares con esa misma configuración.
- Campeón y challenger son prácticamente indistinguibles en AP y p@3 (diferencias dentro del ruido entre pliegues); la elección entre ellos es de costo y despliegue, no de calidad.
- Los costos son supuestos; el umbral y el costo absoluto dependen del ratio FN:FP (ver sensibilidad).
- Los negativos se muestrean 1:4: el 20 % de positivos de los datos no es la tasa base en producción, así que precisión, recall y costos absolutos no se extrapolan directamente.
- El AP cae de 0,418 (CV) a 0,394 (test 2025): hay deriva temporal; conviene reentrenar periódicamente.
- **LLM:** en 300 publicaciones (mismas filas) el LLM zero-shot rindió más (AP 0,486, p@3 0,412) que cualquier modelo entrenable, pero no entra al test ni es campeón: no es un `Pipeline` registrable, cuesta y tarda por llamada, solo se evaluó en una muestra y depende de una API externa. Línea futura (PSet 4): reordenamiento híbrido de los candidatos del modelo con el LLM.
- El pyfunc registrado exige `float64` en columnas enteras y `object` (no `string` de pandas) en las de texto; relevante para el servicio del PSet 4. Para puntuar con garantías se usa `mlflow.sklearn.load_model`.
