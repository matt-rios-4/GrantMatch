# Despliegue: patrón, servicio y qué se mide (§1)

## Decisión: batch

**Batch**: el flujo `kestra/produccion_lotes.yml` puntúa cada lote y guarda `PROD.PREDICCIONES`; el equipo y los investigadores consumen esa tabla. La API se construye igual (la pide el enunciado) y sirve para consultas puntuales, no para el flujo principal.

### Los cuatro criterios, con números

| Criterio | Caso de GrantMatch | Número | Patrón que favorece |
|---|---|---|---|
| Latencia de la decisión | La revisión de convocatorias del PSet 1 es **semanal** y el aviso solo se envía si faltan **≥ 14 días** al cierre. Una predicción con 7 días de antigüedad llega al aviso con ≥ 7 días de margen | Tolera **hasta 7 días** (no segundos) | Batch |
| Frecuencia de los datos | OpenAlex publica **snapshots periódicos**; la ingesta corre a diario, pero sin snapshot nuevo termina en 15 s sin cambiar nada. El target de un lote tarda **un lote (~1 mes)** en llegar | Cambian los datos **~1 vez al mes**: puntuar más seguido repite las mismas probabilidades | Batch |
| Volumen | En 2025, de febrero a diciembre: **545 a 656 publicaciones y 9 870 a 13 110 pares por lote** (media 598 y 10 990; enero tiene 1 222 y 23 070 porque 582 publicaciones están fechadas el 1 de enero). Unos **360 pares por día** | Un lote entero se puntúa en **0,2 a 0,7 s** en la simulación (`duracion_lote_s`) | Batch |
| Costo de una predicción desactualizada | Un par cambia de decisión solo si cambian la publicación o el award; ninguno cambia en una semana. El error que se evita (USD 20 por FN, 10 veces el FP) solo ocurre si el aviso sale con menos de 14 días de margen, y el ciclo semanal lo evita | **~0** dentro de 7 días; el costo crece solo si el snapshot lleva más de un mes sin actualizarse | Batch |

Latencia medida del servicio (uvicorn local, CPU, modelo del champion con MiniLM, 40 peticiones): **49 ms** (p95 50 ms) para un par y **68 ms** (p95 71 ms) para 100 pares. Un lote de 11 000 pares por la API sería ~110 peticiones, unos 8 s. La latencia no es el cuello de botella: lo que decide es que nadie necesita la respuesta en el momento.

### Qué se pierde con el patrón descartado (online)

Con online, cada vez que se publica una publicación o aparece un award se puntuaría en el acto. Lo que ganamos con batch y perderíamos con online:

- **Reproducibilidad.** Cada lote queda como una tabla con `modelo_run_id` y versión; auditar o recalcular un mes es repetir un flujo. Online exige guardar la entrada de cada petición para poder reconstruirla.
- **Monitoreo simple.** La deriva y el desempeño se miden por lote (PSI, AP un lote después). En online habría que agregar ventanas móviles y el AP seguiría llegando con un lote de retraso.
- **Costo y operación.** Un job de segundos al mes frente a un servicio con disponibilidad 24/7, autoescalado y alertas de guardia para ~360 pares al día.
- **Aprobar antes de publicar.** Con un lote se puede detener y revisar (criterio de retirada, §8) antes de enviar los avisos; en online la predicción ya salió.

Lo que sí se pierde con batch: un aviso de una publicación nueva tarda hasta un ciclo (7 días, el del snapshot o el de la revisión) en existir, y la consulta puntual de "¿encaja este par?" no tiene respuesta inmediata (para eso queda la API).

### Qué tendría que cambiar para que online fuera adecuado

Online sería el patrón correcto si **(1)** la acción dependiera de la respuesta en segundos, por ejemplo un buscador donde el investigador escribe su publicación y recibe los awards en la pantalla; **(2)** la fuente entregara datos en continuo y no por snapshots (un feed de convocatorias con cierres en horas, no ≥ 14 días); o **(3)** el volumen subiera a un orden donde esperar al lote acumulara retrasos (millones de pares al día). Cualquiera de las tres cambia el número de la primera fila de la tabla de "7 días" a "segundos".

## El servicio

`api/main.py` (FastAPI, imagen `api/Dockerfile`) carga el modelo **por alias** (`models:/grantmatch-modelo@champion`), nunca desde un archivo copiado, y llama a la misma `src/prediccion.py` que el flujo batch: el umbral (0,0952) y la decisión existen en un solo lugar.

| Ruta | Para qué |
|---|---|
| `POST /predecir` | Pares → probabilidad, decisión, versión y `run_id`. Entrada inválida: 422 con el campo |
| `GET /salud`, `GET /modelo` | Disponibilidad y qué versión sirve (`respaldo` verdadero o falso) |
| `POST /respaldo` | Interruptor (token de administración): ver [`criterio_retirada.md`](criterio_retirada.md) y [`evidencia_respaldo.md`](evidencia_respaldo.md) |
| `POST /recargar` | Vuelve a leer el alias del registry sin reconstruir la imagen (token) |

### Pasar a una versión nueva y volver a la anterior

El código se despliega solo (`cd.yml`); **el modelo no**: la imagen no lleva el modelo, lo trae del registry, así que cambiar de modelo es mover un alias.

1. **Subir.** El reentrenamiento (`src/reentrenar.py`, ver [`reentrenamiento.md`](reentrenamiento.md)) registra la versión nueva con el alias `challenger`. Si la regla de promoción la acepta **y una persona aprueba**, `python -m src.reentrenar decidir --aprobar --motivo "..."` mueve `champion` a esa versión y guarda la anterior en `champion_anterior`.
2. **Que la API la tome.** `POST /recargar` (con el token) y se comprueba con `GET /modelo`: la versión y el `run_id` deben ser los nuevos. Verificar un par conocido antes de enviar el siguiente lote.
3. **Volver.** `python -m src.reentrenar rollback` (o `--a-version N`) mueve `champion` a la versión anterior, deja el tag `ultimo_rollback` con fecha y versiones, y se repite `POST /recargar`. Es la misma operación al revés, sin reconstruir imagen.
4. **Si el registry no responde o el modelo falla:** `cargar_modelo` cae a la regla de negocio (`respaldo = true` en cada predicción) y la alerta `tasa_respaldo > 0` avisa. El interruptor manual hace lo mismo a voluntad.

La versión servida hoy es la 1 (HGB, `run_id c8b890ff52e74715bf1d1ef5ba95b89b`, el del PSet 3); la 2 (LightGBM) es el challenger del PSet 3.

## Qué se mide y por qué esas métricas

Todo cae en `PROD.MONITOREO` (una fila por métrica y lote; `docs/monitoreo.csv`).

**Sistema** (es batch: importa que el lote termine, completo y a tiempo):

| Métrica | Por qué | Referencia en la simulación |
|---|---|---|
| `tasa_error_5xx`, `filas_fallidas` | Un par sin puntuar es un aviso que no sale, y nadie lo ve (un FN invisible) | 0 en los 13 lotes; alerta si > 1 % |
| `tasa_respaldo` | Dice si el servicio está usando la regla en vez del modelo, a propósito o por una falla | 0 en los 13 lotes; alerta si > 0 |
| `duracion_lote_s`, `latencia_p50/p95_ms` | Que el lote cierre antes de la revisión semanal; que el servicio no se degrade | 0,2 a 0,7 s por lote; p95 de 0,02 a 0,06 ms por par en el flujo batch; alerta si triplica la mediana |
| `volumen` | Un lote vacío o triplicado indica un problema de ingesta antes que de modelo | 9 870 a 13 110 pares (enero 23 070) |

**Modelo** (el valor real llega un lote después, así que hay una señal el mismo día y otra con el target):

| Métrica | Por qué |
|---|---|
| `psi_prediccion`, `tasa_alertar`, `alertas_por_publicacion` | **El mismo día**, sin target: si las probabilidades cambian frente al primer lote, algo cambió antes de que el AP lo muestre (en `2025-13D`, 0,19 contra 0,02 a 0,07 en los lotes normales) |
| `ap`, `p_at_3_rel`, `recall` | **Un lote después**, con el target: es la deriva conceptual; se comparan con la CV del PSet 3 con un piso que sale de la simulación |
| `costo_usd`, `costo_no_hacer_nada_usd` | La métrica de negocio: lo que cuesta el error frente a no actuar. De aquí sale el criterio de retirada |

**Datos:** PSI y KS/χ² por feature, faltantes, valores fuera de rango, categorías nuevas y features no calculables (el coseno sin embeddings). La deriva de datos avisa; solo el desempeño reentrena.

El resultado de negocio lote por lote está en [`resultado_negocio.csv`](resultado_negocio.csv) y `notebooks/08_resultado_negocio.ipynb`.
