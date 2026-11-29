# Rol 3: modelos avanzados y SOTA, para el Tech Lead

Código: `src/candidatos_avanzados.py`. Tests: `tests/test_candidatos_avanzados.py`.

## Los candidatos

| Nombre | Familia | ¿Usa texto? | ¿Tiene `espacio`? |
|---|---|---|---|
| `hist_gradient_boosting` | boosting | no | sí |
| `lightgbm` | boosting | no | sí |
| `mlp_tabular` | red_neuronal | no | sí |
| `mlp_embeddings` | red_neuronal | sí | sí |
| `sota_embeddings` | sota | sí | no (embeddings fijos) |
| `sota_tfidf` | sota | sí (control) | no |
| `hgb_embeddings` | sota | sí | sí |

## 1. Lo único obligatorio: armar con `A.armar` en 03 y 04

Los candidatos que usan texto necesitan las columnas crudas (`work_key`, `award_key`, títulos y abstracts), pero el preprocesador de `pipeline.modelo()` se las quita. Hay que cambiar una línea:

```python
from src import candidatos_avanzados as A

# antes:  pipeline.modelo(c["estimador"])
modelo = A.armar(c["estimador"])
```

- Para los que no usan texto, incluidos todos los de `candidatos_clasicos`, `armar` es exactamente `pipeline.modelo()`. Se puede usar para todos sin distinguir.
- El último paso siempre se llama `modelo`, así que los prefijos `modelo__` de los espacios funcionan igual.
- Si alguien usa `pipeline.modelo()` con un candidato de texto, falla con un mensaje que dice que se use `armar`.

## 2. Tuning (04)

- **Cuántas configuraciones:** los espacios dan 30 configuraciones distintas y válidas. Hay un test que lo comprueba.
- **Escala de la búsqueda:** tasas y regularización en `loguniform`; tamaños enteros (árboles, hojas, épocas) en `A.loguniform_int`, que tiene `.rvs()` y funciona igual con `RandomizedSearchCV` o con `ParameterSampler`.
- **Sin parada temprana interna:** su 10 % de validación al azar mezcla pares de la misma publicación. El número de árboles o épocas se tunea directamente.

Ejemplo con corridas anidadas, usando `tracking`:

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

- `requirements.txt` agrega `lightgbm==4.5.0` y `sentence-transformers==3.3.1`, que trae torch.
  - En Linux conviene instalar antes torch para CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
  - En Mac, LightGBM puede pedir `brew install libomp`.
- **Primera corrida:** baja `all-MiniLM-L6-v2` (unos 90 MB) de Hugging Face, una sola vez.
- **Velocidad:** con `emb_works.parquet` y `emb_awards.parquet` del Rol 1 los embeddings se leen por llave y es rápido. Sin ellos se calculan desde el texto en cada fold, que es más lento.
- **Para el Rol 1:** en `construir_embeddings` conviene usar `A.texto_work(df)` y `A.texto_award(df)`, para que sus vectores sean los mismos que se calculan al predecir.

## 5. MLflow y PSet 4

- El modelo guardado **no** incluye las tablas de embeddings: pesa poco y calcula el embedding de una publicación o award nuevo desde su texto.
- Para servirlo en el PSet 4, el contenedor necesita `sentence-transformers` y el modelo MiniLM. Se puede descargar al construir la imagen, para no depender de internet al arrancar.

## 6. Memo

La sección "Modelos avanzados y SOTA" la manda el Rol 3 aparte. Sus números se llenan con las corridas de 03 y 04 sobre los datos reales. Los criterios de decisión ya están fijados en esa sección, antes de ver los resultados.
