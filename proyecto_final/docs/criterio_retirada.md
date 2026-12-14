# Criterios de retirada, interruptor de respaldo y supervisión humana (§8.3 a 8.5)

Cada condición usa una métrica que el monitoreo **ya registra** en `PROD.MONITOREO` (`docs/monitoreo.csv`) o que `monitoreo/etica.py` calcula por subgrupo (`docs/subgrupos.csv`). Los umbrales salen de los 13 lotes de la simulación (12 normales de 2025 y `2025-13D`, con deriva inducida); los números de negocio, de [`resultado_negocio.csv`](resultado_negocio.csv). Quién asume cada error (§8.2): `monitoreo/etica.py` (`QUIEN_PAGA`) y [`memo_rol3.md`](memo_rol3.md).

Dos niveles de respuesta: **ajustar** (el modelo sigue sirviendo mientras se corrige) y **retirar** (el servicio pasa a la regla de negocio, el modo de respaldo, o se detienen los avisos).

## Las condiciones

| # | Condición | Métrica (monitoreo) | Umbral | Ventana | Respuesta |
|---|---|---|---|---|---|
| 1 | **Negocio:** el modelo deja de ahorrar | `costo_usd` / `costo_no_hacer_nada_usd` | **Ajuste:** ≥ 0,60. **Retiro:** ≥ 0,98 (ya no le gana a la regla) | Ajuste: 1 lote. Retiro: **2 lotes seguidos, aun después de reentrenar** | Ajuste: reentrenar y revisar el cociente FN/FP. Retiro: **modo de respaldo** y retirar el modelo |
| 2 | **Desempeño:** deriva conceptual | `ap` y `p_at_3_rel` frente al piso (`media_CV − k·σ`, k = 6 y 3) | AP < piso (0,34 a 0,37 según el lote) o p@3 rel. < piso | 1 lote reentrena; **2 lotes seguidos bajo el piso con el challenger ya evaluado** retira | Reentrenar (alerta existente); si persiste: respaldo y pausa de avisos |
| 3 | **Subgrupos:** el modelo falla a un grupo | `recall` por subgrupo (`subgrupos.csv`, de `etica.py`) | (a) brecha de recall Norte/Sur Global > **0,10**; (b) recall de cualquier grupo con ≥ 100 publicaciones **< 0,50** | Ventana móvil de **6 lotes** (un grupo chico no junta 100 publicaciones antes) | Ajuste: umbral propio del grupo o revisión humana de sus avisos; si no se corrige en 2 ventanas, aviso al patrocinador |
| 4 | **Sistema:** el servicio no puntúa | `tasa_error_5xx`, `filas_fallidas`, `tasa_respaldo` | `tasa_error_5xx` > **0,01**; `tasa_respaldo` > 0 sin interruptor activo | 1 lote | El lote **no se publica**; reintento. Si se repite en 2 lotes: respaldo mientras se arregla la carga |
| 5 | **Datos:** deriva con impacto y sin arreglo por reentrenar | `psi` > 0,25 en `coseno_embeddings` o `coincidencia_tema` (confirmado por KS/χ²) **y** `ap` bajo el piso **y** challenger rechazado por la regla de promoción | los tres a la vez | 1 lote | **Pausa del lote**: no se envían los avisos, se corrige la fuente y se vuelve a puntuar. No se usa el respaldo (ver abajo) |
| 6 | **Carga sobre las personas** | `alertas_por_publicacion`, `tasa_alertar` | > **15** alertas por publicación o `tasa_alertar` > **0,75** | 2 lotes seguidos | Revisar el umbral y mostrar solo el top-3; el humano decide (§8.5) |

### Por qué esos umbrales (con los datos de la simulación)

1. **Negocio.** El modelo cuesta entre **0,303 y 0,385** del costo de no hacer nada en los 12 lotes normales (ahorra 61 a 70 %), y **0,42** en `2025-13D` con la deriva. La regla cuesta entre **0,985 y 1,000** (apenas alerta ~0,5 pares por publicación, recall 0,04): perder contra ella equivale a ahorrar nada. 0,60 deja ~1,5 veces el peor lote normal (0,385) y detecta una pérdida de más de la mitad del ahorro; 0,98 es el punto donde "el modelo ya no aporta" y tiene sentido el respaldo. **El respaldo no mejora el costo**: es el modo seguro (casi no envía nada), por eso solo se usa cuando el modelo ya no le gana a la regla, o cuando es inseguro (condiciones 4 y 5). `costo_regla_usd` no se guarda hoy en `PROD.MONITOREO`; `src/negocio.py` lo calcula, y como la regla cuesta ~99 % de no hacer nada, `costo_no_hacer_nada_usd` es su proxy hasta que el Rol 3 la agregue.
2. **Desempeño.** El AP de los lotes normales va de 0,362 a 0,415 y `2025-12` (0,3617) quedó a 0,001 del piso (0,3607): con k = 2 ocho de los doce lotes normales habrían pedido reentrenar, por eso el monitoreo usa k = 6 (calibrado, ver `memo_rol3.md`). En `2025-13D` el AP es 0,274 (piso 0,370). Se exigen dos lotes seguidos para retirar porque el lote siguiente lo vuelve a medir con otro `se_lote` y un solo lote malo puede ser ruido.
3. **Subgrupos.** Con los 12 lotes: recall **0,947** (Sur Global) y **0,866** (Norte Global), brecha **0,081**, significativa pero menor que 0,10; por texto, 0,045; por dominio, 0,052. 0,10 es 1,2 veces la brecha de hoy: avisa antes de que el grupo con menos recall pierda una de cada cuatro oportunidades. **La condición (b) ya se incumple hoy**: las 311 publicaciones de país desconocido tienen recall **0,386** (el modelo alerta poco en ellas: tasa de alerta 0,27 contra 0,58 a 0,68; la causa no está investigada). Es un ajuste inmediato: esas publicaciones van a revisión humana (§8.5) y se investiga por qué `author_country_codes` viene vacío.
4. **Sistema.** `tasa_error_5xx` es 0 y `tasa_respaldo` es 0 en los 13 lotes, así que cualquier valor positivo es una anomalía, no ruido. Un lote con filas sin puntuar son avisos que no salen y nadie ve (FN invisibles, §8.2); 1 % es el umbral de la alerta ya implementada en `monitoreo/alertas.py` (`errores`, `respaldo`).
5. **Datos con impacto.** Es lo que pasó en `2025-13D`: PSI 1,38 en el coseno y 0,99 en la coincidencia de tema, AP 0,274 bajo el piso 0,370, y el challenger del reentrenamiento (AP 0,2777 contra 0,2741; costo USD 17 644 contra 18 410) **no pasó la regla de promoción** (Δp@3 > 0,0031 y ΔAP ≥ −0,0072). Reentrenar no arregla un problema de la fuente: ese lote tiene el texto vacío y el topic heredado. La respuesta correcta es **retener el lote**, no el respaldo: aun degradado el modelo costó USD 18 410 y la regla USD 35 656 (la alteración copia el topic, que son las features de la regla).
6. **Carga.** Los lotes normales dan 10,2 a 12,6 alertas por publicación (tasa 0,58 a 0,65) y `2025-13D` 13,3 (0,67). 15 y 0,75 dejan margen sobre el peor lote y marcan que el umbral de costo se está volviendo ruido para la persona que lee.

### Riesgo operativo y ético de cada condición

1. **Negocio.** Operativo: seguir alertando con un modelo que ya no ahorra gasta tiempo de los investigadores (FP, USD 2 cada uno) sin recuperar convocatorias (FN, USD 20). Ético: los supuestos de costo (FN = 10 FP) son nuestros, no medidos con usuarios; una decisión de retiro que dependa de ellos debe revisarse con el patrocinador.
2. **Desempeño.** Operativo: el AP llega un lote tarde, así que se pueden enviar avisos de un mes con un modelo ya degradado (por eso `psi_prediccion` es la señal del mismo día). Ético: un modelo que cae sin avisar sigue pareciendo autoridad.
3. **Subgrupos.** Ético: el investigador del Sur Global es el que más depende de fondos externos y hoy tiene mejor recall (0,947) con peor precisión (más avisos descartables); el grupo de país desconocido pierde casi dos de cada tres convocatorias (recall 0,386) sin que nadie lo vea (el FN no se reclama). Operativo: con grupos chicos las brechas son ruido: por eso el mínimo de 100 publicaciones.
4. **Sistema.** Operativo: pasar al respaldo por una falla de carga cambia silenciosamente la calidad del aviso; por eso `tasa_respaldo > 0` es alerta de severidad Alta aun cuando el servicio "funciona".
5. **Datos.** Operativo: puntuar un lote con el texto vacío manda avisos basados en nada; ético: se presentarían como recomendaciones. Retener el lote es lo único que evita el daño; costo: un mes de retraso, dentro de la tolerancia de 7 a 14 días solo si se corrige pronto.
6. **Carga.** Ético: la fatiga de alertas hace que el investigador deje de abrir los avisos, incluido el que sí era; el modelo "gana" en costo pero pierde al usuario.

## 8.4 Interruptor de respaldo

El respaldo es la regla de negocio del PSet 3 (`ReglaNegocio`: exige coincidencia temática; `modelo_version = "regla"`, `respaldo = true` en cada predicción). Se activa de dos maneras:

- **Variable de entorno `GRANTMATCH_RESPALDO=1`**: fuerza el respaldo en ese proceso, sirve para el flujo batch (se configura al lanzar el lote en Kestra) y para arrancar la API en respaldo. Mientras esté puesta, `POST /respaldo {"activo": false}` responde 409.
- **Endpoint `POST /respaldo`** con `Authorization: Bearer <GRANTMATCH_TOKEN_ADMIN>` y cuerpo `{"activo": true|false}`. Cambia el proceso de la API sin reiniciarlo. Sin token o con uno incorrecto responde 401; sin `GRANTMATCH_TOKEN_ADMIN` configurado, 503. El token vive en el `.env` local o en el gestor de secretos, nunca en el repo.

**Demostración real** (API con uvicorn, modelo del champion, token aleatorio solo en variable de entorno): [`evidencia_respaldo.md`](evidencia_respaldo.md). Resumen: el mismo par que el modelo alertaba con probabilidad 0,287 pasa a `no_alertar` con el respaldo (la regla exige coincidencia temática), `GET /salud` marca `respaldo: true`, y al desactivarlo la predicción vuelve a 0,287 con la versión 1. Sin token: 401.

Quién lo activa: el responsable operativo del modelo (Tech Lead), ante las condiciones 1 (retiro), 2 (retiro) y 4. Costo de activarlo: la regla alerta ~0,5 pares por publicación (recall 0,04, precisión 0,16), así que el respaldo es seguro pero casi no entrega avisos; se desactiva en cuanto se recupera el modelo (`POST /respaldo {"activo": false}` y `POST /recargar`).

## 8.5 Supervisión humana

**Qué definimos en el PSet 1.** El criterio humano interviene en tres puntos: validar el catálogo, resolver requisitos ambiguos y revisar **todo caso marcado como dudoso**; el aviso se enviaba con top-3 por persona y semana y, con probabilidad calibrada, **p ≥ 0,70**.

**Cómo se comporta el modelo.** Con el umbral de costo (0,0952): **11,6 alertas por publicación** en promedio (mediana 7; hay publicaciones con cientos de candidatos), recall 0,88, precisión 0,29. Sobre los 12 lotes con target:

| Banda de probabilidad | Alertas por publicación | Precisión | Parte de los positivos recuperados |
|---|---|---|---|
| 0,0952 a 0,2 | 1,16 | 0,12 | 4 % |
| 0,2 a 0,4 | 9,95 | 0,29 | 85 % |
| 0,4 a 0,7 | 0,17 | 0,54 | 3 % |
| ≥ 0,70 | 0,29 | 0,91 | 8 % |

**Qué cambia, y por qué.**

1. **Se abandona el p ≥ 0,70.** Las probabilidades se concentran entre 0,2 y 0,4: con 0,70 solo se recuperaría el 8 % de los positivos (recall ≈ 0,08). El piso es el umbral de costo (0,0952), no una probabilidad alta.
2. **"Revisar todo caso dudoso" ya no es viable.** El modelo marca ~11,6 alertas por publicación: unos 7 000 avisos al mes. Ninguna persona los revisa uno a uno. Se acota la revisión humana a tres cosas medibles:
   - **Publicaciones de país de autor desconocido** (recall 0,386, condición 3): unas 26 por lote, ~6 por semana, revisión completa.
   - **Una muestra semanal de 50 avisos del top-3** etiquetada por el orientador con la rúbrica del PSet 1: da una precisión observada sin esperar el target de un lote después (señal temprana de la deriva conceptual).
   - **Los lotes retenidos** por la condición 5 y las decisiones de retirada.
3. **El investigador ve el top-3 destacado.** La lista completa por encima del umbral se conserva (el FN cuesta 10 veces el FP) pero se **ordena por probabilidad y se destaca el top-3** (p@3 0,35 contra 0,26 de la regla): el top-3 deja de ser la regla de decisión y pasa a ser la presentación, para frenar la fatiga de alertas (condición 6).
4. **Decisión humana en el reentrenamiento.** Es una **pausa de aprobación**: el pipeline entrena y compara, pero no mueve el alias `champion` sin una persona (`python -m src.reentrenar decidir --aprobar|--rechazar --motivo "..."`). Se vio en `2025-13D`: la regla de promoción dijo mantener y el ciclo exige que una persona lo confirme con `decidir --rechazar`. Quien decide mira el delta frente a la regla, el costo y los subgrupos, no solo el AP.
5. **Lo que no cambia:** validación del catálogo y requisitos ambiguos siguen siendo humanos; el aviso es informativo (nadie pierde una beca por un aviso); la persona que lee conserva la última decisión de postular.

**Límites.** Todo esto es un diseño: no hay un orientador real ni un piloto en la simulación. La carga humana de 6 publicaciones y 50 avisos semanales es una estimación a validar con el patrocinador.
