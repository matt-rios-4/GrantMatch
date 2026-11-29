# Rol 3: modelos avanzados y SOTA, para el Tech Lead

Código: `src/candidatos_avanzados.py` (candidatos), `src/texto.py` (receta de texto y embeddings, compartida con el pipeline). Tests: `tests/test_candidatos_avanzados.py`, `tests/test_texto.py`.

## Los candidatos

`A.candidatos()` devuelve los cinco candidatos de las familias boosting, red neuronal y SOTA. Todos llevan los hiperparámetros por defecto de sklearn/LightGBM, más `random_state` y lo estrictamente necesario (documentado en el docstring del módulo).

| Nombre | Familia | Entrada | Canal de texto | ¿Tiene `espacio`? |
|---|---|---|---|---|
| `hist_gradient_boosting` | boosting | preparación base | coseno MiniLM (1 columna) + indicador | sí |
| `lightgbm` | boosting | preparación base | coseno MiniLM (1 columna) + indicador | sí |
| `mlp_tabular` | red_neuronal | preparación base | coseno MiniLM (1 columna) + indicador | sí |
| `mlp_embeddings` | red_neuronal | base + interacción del par | coseno + w·a y \|w−a\| (768 columnas) | sí |
| `sota_embeddings` | sota | solo el coseno | coseno ordenado | no |

- `mlp_tabular` y `mlp_embeddings` son la misma red sobre la misma base; la única diferencia es la interacción completa de embeddings. Comparar las dos mide cuánto aporta el vector completo frente al coseno.
- La familia `sota` es el LLM con Claude (`src/llm.py`, lo corre el Tech Lead) más `sota_embeddings`.
- **Ablaciones** (`A.ablaciones()`, fuera de `candidatos()` y de la cuenta de familias): `ablacion_hgb_sin_coseno` (boosting sin el coseno de embeddings) y `control_sota_tfidf` (el SOTA con TF-IDF en vez de embeddings). Se corren aparte, para el memo.

## Texto y embeddings: una sola receta

Todo vive en `src/texto.py` y **no lee el entorno**: las predicciones no cambian con variables de entorno ni con que existan o no las tablas de embeddings.

- Receta de texto: `texto_work(df)` y `texto_award(df)` dan `"título. cuerpo"` recortado a `MAX_CARACTERES_TEXTO` (2 000), idéntica a `datos._texto_completo` (hay un test de paridad).
- El coseno se calcula siempre desde el TEXTO del par con el mismo codificador MiniLM del Rol 1 (`all-MiniLM-L6-v2`, normalizado). `emb_works.parquet` y `emb_awards.parquet` son solo una **caché de lectura**: si la llave está, se lee; si no, se codifica el texto.
- Un par sin texto da NaN más un indicador `falta_texto`/`embeddings_disponibles`; la imputación (media de train) ocurre dentro del pipeline y usa solo lo aprendido en `fit`.
- El coseno se redondea a 5 decimales para que el ruido de coma flotante (~1e-7) entre la caché y la codificación al vuelo no cambie los cortes de los árboles.

## 1. Lo único obligatorio: armar con `A.armar` en 03 y 04

Una sola preparación para todos los modelos tabulares (`pipeline.preprocesador()`: salida densa, `sparse_threshold=0`). Los candidatos con entrada distinta (texto crudo, interacción) pasan por `armar`:

```python
from src import candidatos_avanzados as A

# antes:  pipeline.modelo(c["estimador"])
modelo = A.armar(c["estimador"])
```

- Para los que no usan una entrada especial, incluidos todos los de `candidatos_clasicos`, `armar` es exactamente `pipeline.modelo()`. Se puede usar para todos sin distinguir.
- El último paso siempre se llama `modelo`, así que los prefijos `modelo__` de los espacios funcionan igual.
- Si alguien usa `pipeline.modelo()` con un candidato que necesita otra entrada, falla con un mensaje que dice que se use `armar`.

## 2. Tuning (04)

- **Protocolo:** el tuning corre sobre una submuestra de ~20 % de **publicaciones completas** (`datos.submuestra_publicaciones(pares, 0.2, semilla, max_pares_por_publicacion=...)`, con `GroupKFold` por `work_key`); el ganador se reentrena con todo train.
- **Cuántas configuraciones:** los espacios dan 30 configuraciones distintas y válidas. Hay un test que lo comprueba.
- **Escala de la búsqueda:** `loguniform` para tasas y regularización, `A.loguniform_int` para tamaños enteros (árboles, hojas, épocas, capas), y `uniform` para los rangos acotados a menos de un orden de magnitud (`subsample`, `colsample_bytree`, `max_features`).
- **Sin parada temprana interna:** su 10 % de validación al azar mezcla pares de la misma publicación. El número de árboles o épocas se tunea directamente.

```python
import mlflow
from sklearn.model_selection import ParameterSampler

c = todos[nombre]
with mlflow.start_run(run_name=f"tuning_{nombre}"):
    for i, params in enumerate(ParameterSampler(c["espacio"], n_iter=30, random_state=C.SEMILLA)):
        modelo = A.armar(c["estimador"]).set_params(**params)
        tracking.registrar_corrida(modelo, f"{nombre}_{i:02d}", c["familia"], "tuning", X, y, g,
                                   params_extra={"padre": nombre}, nested=True, guardar_modelo=False)
```

**Al terminar:** si las mejores configuraciones quedan en un borde de algún rango, hay que ampliar ese rango y repetir la búsqueda.

## 3. Diagnóstico para 03/05 (opcional, sirve para el memo)

```python
oof = A.predicciones_cv(A.armar(c["estimador"]), X, y, g)   # puntajes fuera de fold, mismo GroupKFold
A.desglose(X, y, oof, g)   # ap y p@3: todos / con_texto / sin_texto / neg_azar / neg_dificil
```

`neg_azar` y `neg_dificil` aparecen solo si el Rol 1 guarda la columna `tipo_negativo` en los pares.

## 4. Dependencias y primera corrida

- `requirements.txt` fija `lightgbm==4.5.0` y `sentence-transformers==3.3.1`, que trae torch.
  - En Linux conviene instalar antes torch para CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
  - **En macOS, `libomp` es obligatoria para LightGBM** (`brew install libomp`). Sin ella `import lightgbm` falla; el módulo lo importa de forma perezosa y, si no está, lanza un `RuntimeError` con ese mensaje solo al pedir el candidato `lightgbm`. El resto de los candidatos no la necesita.
- **Primera corrida:** baja `all-MiniLM-L6-v2` (unos 90 MB) de Hugging Face, una sola vez.
- **Velocidad:** con `emb_works.parquet` y `emb_awards.parquet` del Rol 1 los vectores se leen por llave y es rápido. Sin ellos se codifica el texto de cada par, más lento, pero con el mismo resultado.

## 5. MLflow y PSet 4

- El modelo guardado **no** incluye las tablas de embeddings: pesa poco y calcula el embedding de una publicación o award nuevo desde su texto.
- `tracking.registrar_corrida` declara `extra_pip_requirements` (`sentence-transformers`, `transformers`, `torch`, `lightgbm`, con las versiones de `requirements.txt`) para que el entorno que se reconstruya desde MLflow pueda puntuar.
- Para servirlo en el PSet 4, el contenedor necesita esos paquetes y el modelo MiniLM. Se puede descargar al construir la imagen, para no depender de internet al arrancar.

## 6. Memo

La sección "Modelos avanzados y SOTA" la manda el Rol 3 aparte. Sus números se llenan con las corridas de 03 y 04 sobre los datos reales. Los criterios de decisión ya están fijados en esa sección, antes de ver los resultados.
