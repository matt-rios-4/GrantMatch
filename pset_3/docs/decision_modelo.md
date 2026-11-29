# Decisión del modelo final (BORRADOR: se completa con la ejecución definitiva de `05_seleccion`)

## Resultado

- **Campeón:** `{{GANADOR}}`, `grantmatch-modelo@champion` = versión `{{V_CHAMPION}}`, corrida `{{RUN_CHAMPION}}`.
- **Challenger:** `{{SEGUNDO}}`, `@challenger` = versión `{{V_CHALLENGER}}`, corrida `{{RUN_CHALLENGER}}`.
- Test 2025 (7 795 publicaciones, evaluado una sola vez): AP `{{TEST_AP}}`, precision@3 `{{TEST_P3}}` (CV de referencia: AP `{{CV_AP}}`, p@3 `{{CV_P3}}`).
- Reproducción en un proceso nuevo: `scripts/verificar_champion.py`, |Δ AP| = `{{DELTA}}`.

## Por qué este modelo y no el segundo

`{{TABLA_PAREADA}}`. Criterio fijado antes de ver el test: AP de CV (GroupKFold) de las versiones tuneadas. `{{LA_DIFERENCIA_SUPERA_O_NO_LA_VARIACION}}`. Desempate por costo y explicabilidad: `{{TIEMPOS_DEPENDENCIAS_IMPORTANCIA}}`.

## Métrica de negocio, costo y umbral

- Métrica de negocio: precision@3 por publicación.
- Supuestos de costo (propios, no medidos): FP = USD 2 (5 min de revisión a USD 25/h); FN = USD 20 (1 h de rastreo manual); ratio 10:1.
- Umbral `{{UMBRAL}}`, elegido minimizando el costo esperado en los OOF de la CV. En test: costo `{{COSTO}}`, recall `{{RECALL}}`, precisión `{{PRECISION}}`, alertas por publicación `{{ALERTAS}}`.
- Sensibilidad al ratio 1:1 a 50:1: `{{SENSIBILIDAD}}`.
- Relación con el top-3: `{{TOP3_VS_UMBRAL}}`.

## CV aleatoria vs GroupKFold

`{{TABLA_CV_ALEATORIA}}`: la CV aleatoria reparte publicaciones entre pliegues y está sesgada; por eso se usa GroupKFold.

## Limitaciones

- Los hiperparámetros se eligieron en una submuestra del 20 % (máx. 500 pares por publicación), no en todo el train.
- Los costos son supuestos; el resultado depende del ratio FN:FP (ver sensibilidad).
- Los negativos se muestrean 1:4: el 20 % de positivos de los datos no es la tasa base en producción, así que precisión y costo absolutos no se extrapolan directamente.
- El LLM rindió más que los modelos entrenables en 300 publicaciones, pero no es registrable ni se evaluó en el test completo; queda como trabajo futuro (PSet 4: reordenamiento híbrido).
- El pyfunc registrado exige `float64` en las columnas enteras y `object` (no `string` de pandas) en las de texto; relevante para el servicio del PSet 4.
