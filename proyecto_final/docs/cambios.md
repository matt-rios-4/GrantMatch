# Cambios respecto a los PSets 1–3

Cada observación recibida en la calificación de los PSets anteriores, qué se cambió y en qué archivo. También las decisiones que cambiaron (target, horizonte, métrica, umbral, fuente de datos, grano de la OBT).

## Observaciones de la calificación

| PSet | Observación | Qué cambiamos | Archivo |
|---|---|---|---|
| 1 | *(pendiente: copiar la retroalimentación de D2L)* | | |
| 2 | *(pendiente)* | | |
| 3 | *(pendiente)* | | |

## Decisiones actualizadas

| Decisión | Antes | Ahora | Por qué | Dónde se actualizó |
|---|---|---|---|---|
| Fuente de datos | Snowflake (cuenta de prueba del PSet 2) | *(pendiente: cuenta nueva)* | la cuenta de prueba venció | `README.md`, `.env.example` |
| Base del modelo | OBT del memo del PSet 2 (1 882 074 pares, 4-oct) | snapshot `obt_award_work_full.csv` (261 633 pares, sha256 `ef2b4387…`, exportado el 23-oct) | es con lo que se entrenó y evaluó el champion; los 28 792 positivos de 2025 son los del test. La diferencia de tamaño con la OBT del PSet 2 está pendiente de explicar con la cuenta nueva de Snowflake | `docs/decision_modelo.md`, memo |
| Estructura del repo | `pset_2/`, `pset_3/` separados | un solo proyecto en `proyecto_final/` | lo pide el PSet 4 | todo el repo |
