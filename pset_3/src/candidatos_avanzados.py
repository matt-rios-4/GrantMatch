"""Boosting, red neuronal y SOTA con embeddings. Dueño: Rol 3.

Mismo contrato que candidatos_clasicos.candidatos(): {nombre: {"familia", "estimador", "espacio"}}.
Cada estimador se envuelve con `armar(estimador)`, que delega en `pipeline.modelo()` salvo en los
que necesitan texto crudo o una entrada distinta (ver `ENTRADA` más abajo). Los prefijos de `espacio`
son siempre "modelo__", porque el último paso de lo que devuelve `armar` se llama "modelo".

Hiperparámetros: los candidatos llevan los valores por DEFECTO de sklearn/LightGBM, más `random_state`
y lo estrictamente necesario, que queda explícito:
- HistGradientBoosting: `early_stopping=False`. Su parada temprana ("auto" con más de 10 000 filas)
  aparta un 10 % al azar y mezcla pares de la misma publicación entre entrenamiento y validación
  (la fuga que GroupKFold evita afuera). El número de iteraciones se tunea en el espacio.
- LightGBM: `n_jobs=1` (resultado determinista y RAM acotada) y `subsample_freq=1` (sin esto
  `subsample` del espacio no hace nada; con `subsample=1.0`, el valor por defecto, no cambia nada).
El tuning vive en `espacio`: tasas y regularización en escala log (`loguniform`), tamaños enteros en
escala log (`loguniform_int`) y rangos acotados a menos de un orden de magnitud (`subsample`,
`colsample_bytree`, `max_features`) en escala uniforme. Sin `class_weight`: `ap` y `p_at_3` solo miden
el orden y el peso de clase casi solo cambia la escala de la probabilidad.

Texto y embeddings (todo en `src/texto.py`): el coseno MiniLM sale siempre del TEXTO del par y las
tablas de Rol 1 son solo una caché de lectura. Qué canal de texto usa cada candidato:
- `hist_gradient_boosting`, `lightgbm`, `mlp_tabular`: preparación base de `pipeline` (metadatos +
  el coseno de embeddings como una sola columna, con su indicador de texto disponible).
- `mlp_embeddings`: la misma base MÁS la interacción completa del par (w·a y |w−a|, 768 columnas
  estandarizadas). La única diferencia con `mlp_tabular` es esa entrada.
- `sota_embeddings`: solo el coseno, ordenado (más una logística monótona para dar probabilidades).
- La familia `sota` incluye además el LLM con Claude (`src/llm.py`), que corre el Tech Lead.

Ablaciones (`ablaciones()`, fuera de `candidatos()` y del conteo de familias): boosting sin el coseno
de embeddings y el control TF-IDF del SOTA.
"""
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src import contrato as C
from src import pipeline as P
from src import tracking
from src.espacios import loguniform_int
from src.texto import InteraccionEmbeddings, SimilitudPar, texto_award, texto_work

__all__ = ["loguniform_int", "SimilitudPar", "InteraccionEmbeddings", "texto_work", "texto_award"]

WORK, AWARD = C.LLAVES


def _lightgbm():
    """Import perezoso: en macOS lightgbm necesita libomp y sin ella ni siquiera se puede importar."""
    try:
        import lightgbm
    except (ImportError, OSError) as e:
        raise RuntimeError(
            "No se pudo importar lightgbm. En macOS instala libomp (`brew install libomp`); en "
            f"cualquier sistema revisa `pip install lightgbm==4.5.0`. Error original: {e}"
        ) from e
    return lightgbm


# ---------------------------------------------------------------- estimadores


class RankingSimilitud(ClassifierMixin, BaseEstimator):
    """SOTA puro: ordena los awards de cada publicación por similitud del texto.

    Probabilidad = logística sobre [similitud, falta_texto]: monótona en la similitud (no cambia
    el orden entre pares con texto) y aprende cuánto vale un par sin texto.
    """

    ENTRADA = "crudas"

    def __init__(self, fuente: str = "embeddings"):
        self.fuente = fuente

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.similitud_ = SimilitudPar(self.fuente).fit(X)
        self.calibrador_ = LogisticRegression().fit(self.similitud_.transform(X), y)
        return self

    def decision_function(self, X) -> np.ndarray:
        check_is_fitted(self, "calibrador_")
        return self.calibrador_.decision_function(self.similitud_.transform(X))

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "calibrador_")
        return self.calibrador_.predict_proba(self.similitud_.transform(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class HGBSinEmbeddings(HistGradientBoostingClassifier):
    """HistGradientBoosting sin el coseno de embeddings: solo metadatos (ablación)."""

    ENTRADA = "tabular"


class MLPConEmbeddings(MLPClassifier):
    """MLP con la preparación base (metadatos + coseno) y, además, la interacción completa de
    embeddings del par (w·a y |w−a|). La diferencia con un MLP sobre la base es esa entrada."""

    ENTRADA = "features+embeddings"


def armar(estimador) -> Pipeline:
    """Pipeline completo de un candidato. Para los de candidatos_clasicos y los tabulares de
    aquí es exactamente pipeline.modelo(); el último paso siempre se llama "modelo"."""
    entrada = getattr(estimador, "ENTRADA", "features")
    if entrada == "features":
        return P.modelo(estimador)
    if entrada == "crudas":
        return Pipeline([("modelo", estimador)])
    if entrada == "tabular":  # ablación: la base sin el coseno de embeddings
        return Pipeline([("prep", P.preprocesador(incluir_embeddings=False)), ("modelo", estimador)])
    if entrada == "features+embeddings":
        extra = make_pipeline(InteraccionEmbeddings(), StandardScaler())
        return Pipeline([
            ("prep", FeatureUnion([("base", P.preprocesador()), ("interaccion", extra)])),
            ("modelo", estimador),
        ])
    raise ValueError(f"ENTRADA desconocida: {entrada}")


# ---------------------------------------------------------------- diagnóstico (para 03/05)


def predicciones_cv(modelo, X, y, grupos, n_folds: int = C.N_FOLDS) -> np.ndarray:
    """Puntajes fuera de fold con el mismo GroupKFold que tracking.validar."""
    puntaje = np.empty(len(y), dtype=float)
    for tr, va in GroupKFold(n_splits=n_folds).split(X, y, grupos):
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        puntaje[va] = tracking.puntuar(m, X.iloc[va])
    return puntaje


def desglose(X: pd.DataFrame, y, puntaje, grupos) -> pd.DataFrame:
    """ap y p@3 por subconjunto: pares con y sin texto en ambos lados y, si Rol 1 deja la
    columna `tipo_negativo` ("azar"/"dificil"), positivos contra cada tipo de negativo."""
    y, puntaje, grupos = np.asarray(y), np.asarray(puntaje), np.asarray(grupos)
    con_texto = ((texto_work(X) != "") & (texto_award(X) != "")).to_numpy()
    subconjuntos = {"todos": np.ones(len(y), bool), "con_texto": con_texto, "sin_texto": ~con_texto}
    if "tipo_negativo" in X.columns:
        tipo = X["tipo_negativo"].to_numpy()
        for t in pd.unique(tipo[y == 0]):
            subconjuntos[f"neg_{t}"] = (y == 1) | (tipo == t)
    filas = []
    for nombre, m in subconjuntos.items():
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            continue
        filas.append({
            "subconjunto": nombre, "pares": int(m.sum()), "positivos": int(y[m].sum()),
            C.METRICA_TECNICA: average_precision_score(y[m], puntaje[m]),
            C.METRICA_NEGOCIO: tracking.precision_at_k(y[m], puntaje[m], grupos[m]),
        })
    return pd.DataFrame(filas).set_index("subconjunto")


# ---------------------------------------------------------------- candidatos


def _espacio_hgb() -> dict:
    return {
        "modelo__learning_rate": loguniform(1e-2, 3e-1),
        "modelo__max_iter": loguniform_int(50, 800),
        "modelo__max_leaf_nodes": loguniform_int(4, 128),
        "modelo__min_samples_leaf": loguniform_int(5, 500),
        "modelo__l2_regularization": loguniform(1e-4, 1e1),
        "modelo__max_features": uniform(0.3, 0.7),
    }


def _espacio_lgbm() -> dict:
    return {
        "modelo__learning_rate": loguniform(1e-2, 3e-1),
        "modelo__n_estimators": loguniform_int(50, 800),
        "modelo__num_leaves": loguniform_int(4, 128),
        "modelo__min_child_samples": loguniform_int(5, 500),
        "modelo__subsample": uniform(0.5, 0.5),
        "modelo__colsample_bytree": uniform(0.3, 0.7),
        "modelo__reg_lambda": loguniform(1e-3, 1e1),
        "modelo__reg_alpha": loguniform(1e-3, 1e0),
    }


def _espacio_mlp(capas) -> dict:
    return {
        "modelo__hidden_layer_sizes": capas,
        "modelo__alpha": loguniform(1e-5, 1e0),
        "modelo__learning_rate_init": loguniform(1e-4, 1e-2),
        "modelo__max_iter": loguniform_int(20, 300),
        "modelo__batch_size": [64, 128, 256],
    }


def candidatos() -> dict[str, dict]:
    return {
        # ---- boosting (preparación base de pipeline)
        "hist_gradient_boosting": {
            "familia": "boosting",
            "estimador": HistGradientBoostingClassifier(early_stopping=False, random_state=C.SEMILLA),
            "espacio": _espacio_hgb(),
        },
        "lightgbm": {
            "familia": "boosting",
            "estimador": _lightgbm().LGBMClassifier(
                subsample_freq=1, random_state=C.SEMILLA, n_jobs=1, verbose=-1,
            ),
            "espacio": _espacio_lgbm(),
        },
        # ---- red neuronal
        # Control: la misma red sobre la base (metadatos + un coseno). Si no gana al boosting, la
        # red solo vale la pena con el vector completo del par (mlp_embeddings).
        "mlp_tabular": {
            "familia": "red_neuronal",
            "estimador": MLPClassifier(random_state=C.SEMILLA),
            "espacio": _espacio_mlp([(32,), (64,), (64, 32), (128, 64)]),
        },
        "mlp_embeddings": {
            "familia": "red_neuronal",
            "estimador": MLPConEmbeddings(random_state=C.SEMILLA),
            "espacio": _espacio_mlp([(64,), (128,), (256,), (128, 64), (256, 64)]),
        },
        # ---- SOTA con embeddings (el LLM de la misma familia lo corre el Tech Lead con src/llm.py)
        "sota_embeddings": {  # ranking puro por coseno: sin hiperparámetros (embeddings fijos)
            "familia": "sota",
            "estimador": RankingSimilitud("embeddings"),
            "espacio": {},
        },
    }


def ablaciones() -> dict[str, dict]:
    """Comparaciones para el memo; no son candidatos ni cuentan como familia.
    Se registran con su `familia` real y `params_extra={"ablacion": nombre}`."""
    return {
        "ablacion_hgb_sin_coseno": {  # ¿cuánto aporta el coseno de embeddings al boosting?
            "familia": "boosting",
            "estimador": HGBSinEmbeddings(early_stopping=False, random_state=C.SEMILLA),
            "espacio": _espacio_hgb(),
        },
        "control_sota_tfidf": {  # si los embeddings no le ganan a TF-IDF, la semántica no aporta
            "familia": "sota",
            "estimador": RankingSimilitud("tfidf"),
            "espacio": {},
        },
    }
