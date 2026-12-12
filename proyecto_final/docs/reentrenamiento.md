# Reentrenamiento, promoción y rollback

Código: `src/reentrenar.py` (`python -m src.reentrenar entrenar | comparar | decidir | rollback`). Flujo: `kestra/reentrenamiento.yml`. Pruebas: `tests/test_reentrenar.py`.

## Disparador

- **Por desempeño** (el principal): la alerta de desempeño del monitoreo (Rol 3, `kestra/monitoreo.yml`) se cumple en su ventana de N lotes consecutivos y llama a `reentrenamiento` con `motivo` y `lote_id`. La deriva de datos sin caída de desempeño **no** reentrena (enunciado 7.1).
- **Por calendario**: el trigger `calendario` del flujo (cada 3 meses de simulación), aunque no haya alertas. Viene `disabled: true`; se activa desde la UI de Kestra.

## Ventana de datos

Todo el histórico (`pares_train`, 2017-2024) **más** los lotes de 2025 cuyo target ya llegó al momento del disparo, **menos** el lote etiquetado más reciente, que se reserva para comparar.

- *Cuyo target ya llegó*: el lote debe tener evaluación en el almacén (`lotes_evaluados`) y su `fecha_target_disponible` (`RETRASO_TARGET_LOTES` = 1 lote) no puede pasar de la fecha del lote que dispara. Un lote sin target nunca entra.
- *Todo el histórico y no una ventana móvil*: 2025 aporta ~8 % de los pares y el modelo no mostró deriva conceptual fuerte (el AP de los lotes se mantiene dentro de la CV); una ventana móvil descartaría ~92 % de los datos para reaccionar a un cambio que el monitoreo no vio. Ponderar los lotes recientes sería el siguiente paso si la deriva fuera gradual.
- *Lote reservado*: ni el champion ni el challenger lo vieron, así que la comparación es limpia. Si el reservado es el lote con deriva (copia alterada de 2025-12), su origen también queda fuera del entrenamiento: son los mismos pares y labels.
- *Sin tuning*: el challenger usa la misma preparación (`pipeline.modelo`) y clona los hiperparámetros `modelo__*` del champion en el registry.

## Regla de promoción

Constante `REGLA_PROMOCION` en `src/reentrenar.py`. En el **mismo lote etiquetado**, el challenger reemplaza al champion si:

1. su **precision@3 supera a la del champion por más de una desviación estándar de la CV** (`CV_P3_STD` = 0,0031), y
2. su **AP no cae más de una desviación estándar de la CV** (`CV_AP_STD` = 0,0072).

Usa la métrica de negocio (p@3) y la variación entre pliegues (enunciado §4). El costo (FP = 2 USD, FN = 20 USD) se reporta para ambos con el umbral del champion (`contrato.UMBRAL`), porque ese umbral salió de los OOF del champion y no se reajusta con un lote. `comparar` deja el resultado en la corrida del challenger (métricas `eval_*`, tag `decision_regla = promover | mantener`, artefacto `comparacion.json`).

## Por qué el modelo no se promueve solo

El **código** se despliega solo (CD: imagen de la API con el hash del commit tras pruebas en verde), porque una imagen construida y probada es determinista y reversible con otro tag. El **modelo** no: su calidad depende de los datos de un lote, la regla mide un lote con ruido, y un champion peor degrada decisiones de negocio sin que ninguna prueba unitaria falle. Por eso la regla solo **recomienda** y el flujo se detiene en una tarea `Pause` hasta que una persona aprueba o rechaza (con motivo).

- Aprobar: `champion` pasa a la versión del challenger; la versión anterior queda en el tag `champion_anterior` del modelo registrado.
- Rechazar: el champion queda intacto; el motivo va a los tags `decision_humana` y `motivo_decision` de la corrida y de la versión.
- En ambos casos se quita el alias `challenger` (la versión queda en el registry con sus tags) para que el siguiente ciclo no compare contra un candidato resuelto.

La API toma el cambio sin reconstruir la imagen: `POST /recargar` y `GET /modelo`.

## Rollback

Mover el alias, sin reentrenar ni reconstruir nada:

```bash
python -m src.reentrenar rollback                # a la versión del tag champion_anterior
python -m src.reentrenar rollback --a-version 1  # o a una versión concreta
curl -X POST http://localhost:8000/recargar && curl http://localhost:8000/modelo   # debe mostrar la versión restaurada
```

Queda registrado en el modelo registrado: tag `ultimo_rollback` (fecha, desde, a) y `champion_anterior` apuntando a la versión retirada (otro `rollback` deshace el primero). Las predicciones siguen indicando la versión que las generó (`modelo_version` en `PREDICCIONES`).
