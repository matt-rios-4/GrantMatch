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
| Umbral de aviso y juicio humano | PSet 1: top-3 por persona y semana, y p ≥ 0,70 con probabilidad calibrada; el orientador revisa todo caso dudoso | Umbral de costo 0,0952 (≈ 11,6 alertas por publicación, recall 0,88); el top-3 pasa a ser la presentación (destacado), no la regla; el humano revisa publicaciones sin país de autor, una muestra semanal de 50 avisos del top-3 y los lotes retenidos; aprueba cada promoción de modelo | con p ≥ 0,70 solo se recupera el 8 % de los positivos y ~7 000 avisos al mes no se revisan uno a uno | `docs/criterio_retirada.md` §8.5 |
| Patrón de despliegue | PSet 1: revisión semanal, sin patrón definido | Batch (lote mensual de snapshot, revisión semanal); la API queda para consultas puntuales | tolera 7 días y los datos cambian ~1 vez al mes | `docs/despliegue.md` |
| Línea base de negocio | Regla del PSet 1/3 evaluada por ranking (p@3) | Además, la regla como **decisión** (`predict`) y no hacer nada, con costo FP = USD 2 y FN = USD 20 | el enunciado pide la métrica de negocio lote por lote; la regla apenas alerta (~0,5 por publicación) y cuesta ≈ no hacer nada | `src/negocio.py`, `notebooks/08_resultado_negocio.ipynb` |
