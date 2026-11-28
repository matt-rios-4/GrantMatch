"""Boosting, red neuronal y SOTA con embeddings. Dueño: Rol 3.

Mismo contrato que candidatos_clasicos.candidatos(): {nombre: {"familia", "estimador", "espacio"}}.
Cada estimador se envuelve con `armar(estimador)`, que delega en `pipeline.modelo()` salvo en los
que necesitan texto o llaves (ver `ENTRADA` más abajo). Los prefijos de `espacio` son siempre
"modelo__", porque el último paso de lo que devuelve `armar` se llama "modelo".

Decisiones (detalle en docs del memo, sección "Modelos avanzados y SOTA"):
- Sin early stopping interno: HGB y MLP apartan un 10 % al azar para parar, y ese corte mezcla
  pares de la misma publicación entre entrenamiento y validación (la fuga que GroupKFold evita
  afuera). En su lugar se tunea el número de árboles / épocas.
- Tasas y regularización en escala log (loguniform); tamaños enteros también en escala log
  (`loguniform_int`), porque sin conocer el tamaño final de los datos conviene cubrir dos
  órdenes de magnitud de forma pareja en vez de gastar la búsqueda en una sola zona.
- Sin `class_weight` en los espacios: `ap` y `p_at_3` solo miden el orden, y el peso de clase
  casi solo cambia la escala de la probabilidad.

Embeddings (`all-MiniLM-L6-v2`, contrato.MODELO_EMBEDDINGS):
- Se buscan por llave en los archivos del Rol 1 (contrato.EMB_WORKS / EMB_AWARDS), que sirven
  de caché; si una llave no está (publicación o award nuevo, p. ej. al servir en el PSet 4), el
  embedding se calcula en el momento con el texto. El modelo entrenado no guarda las tablas: el
  artefacto en MLflow es liviano y funciona con datos que no vio.
- Un par sin texto en alguno de los lados no tiene similitud: se imputa con la media de train y
  se agrega la marca `falta_texto`, en vez de un 0 que castigaría al par.
"""
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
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

WORK, AWARD = C.LLAVES


# ---------------------------------------------------------------- distribuciones


class loguniform_int:
    """Enteros en escala log entre a y b (inclusive), para RandomizedSearchCV."""

    def __init__(self, a: int, b: int):
        self.a, self.b = a, b
        self._d = loguniform(a, b + 1)

    def rvs(self, size=None, random_state=None):
        x = np.floor(self._d.rvs(size=size, random_state=random_state)).astype(int)
        return np.clip(x, self.a, self.b) if size is not None else int(min(max(x, self.a), self.b))

    def __repr__(self):
        return f"loguniform_int({self.a}, {self.b})"


# ---------------------------------------------------------------- texto y embeddings


def texto_work(df: pd.DataFrame) -> pd.Series:
    """Título + abstract. Rol 1 debería usar la misma receta en construir_embeddings."""
    return _unir(df, ["work_title", "work_abstract"])


def texto_award(df: pd.DataFrame) -> pd.Series:
    """Título + descripción del award."""
    return _unir(df, ["award_title", "award_description"])


def _unir(df: pd.DataFrame, columnas) -> pd.Series:
    partes = [df[c].astype(object).where(df[c].notna(), "").astype(str).str.strip() for c in columnas]
    texto = partes[0]
    for p in partes[1:]:
        texto = texto.str.cat(p, sep=". ").str.strip(". ")
    return texto.fillna("")


@lru_cache(maxsize=1)
def _codificador():
    from sentence_transformers import SentenceTransformer  # import perezoso: torch es pesado

    return SentenceTransformer(C.MODELO_EMBEDDINGS, device="cpu")


def _codificar(textos: list[str]) -> np.ndarray:
    """Embeddings normalizados (norma 1) de una lista de textos."""
    return _codificador().encode(
        textos, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)


@lru_cache(maxsize=4)
def _tabla(ruta: str, llave: str, _mtime: float) -> pd.DataFrame:
    df = pd.read_parquet(ruta)
    if llave in df.columns:
        df = df.set_index(llave)
    vectores = [c for c in df.columns if df[c].dtype == object]
    if len(vectores) == 1:  # una columna con el vector completo
        M = np.vstack(df[vectores[0]].to_numpy()).astype(np.float32)
    else:                   # una columna numérica por dimensión
        M = df.select_dtypes("number").to_numpy(np.float32)
    M /= np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)
    return pd.DataFrame(M, index=df.index.astype(str))


def _caché(ruta, llave: str) -> pd.DataFrame | None:
    return _tabla(str(ruta), llave, ruta.stat().st_mtime) if ruta.exists() else None


def _vectores(claves: pd.Series, textos: pd.Series, ruta, llave: str) -> np.ndarray:
    """Embedding por fila: de la caché del Rol 1 si la llave existe, si no del texto.
    Filas sin llave conocida y sin texto quedan en NaN."""
    claves = claves.astype(str).to_numpy()
    textos = textos.to_numpy()
    n = len(claves)
    tabla = _caché(ruta, llave)
    en_caché = np.zeros(n, dtype=bool)
    out = None
    if tabla is not None:
        idx = tabla.index.get_indexer(claves)
        en_caché = idx >= 0
        out = np.full((n, tabla.shape[1]), np.nan, dtype=np.float32)
        out[en_caché] = tabla.to_numpy()[idx[en_caché]]
    calcular = ~en_caché & (textos != "")
    if calcular.any():
        únicos, inversa = np.unique(textos[calcular], return_inverse=True)
        nuevos = _codificar(list(únicos))
        if out is None:
            out = np.full((n, nuevos.shape[1]), np.nan, dtype=np.float32)
        out[calcular] = nuevos[inversa]
    if out is None:  # nada que calcular ni caché: la dimensión no importa
        out = np.full((n, 1), np.nan, dtype=np.float32)
    return out


def _revisar_columnas(X) -> None:
    necesarias = set(C.LLAVES) | {"work_title", "award_title"}
    if not isinstance(X, pd.DataFrame) or not necesarias <= set(X.columns):
        raise ValueError(
            "Este estimador necesita las columnas crudas (llaves y texto). "
            "Arma el modelo con candidatos_avanzados.armar(), no con pipeline.modelo()."
        )


def vectores_par(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(W, A): embedding de la publicación y del award de cada par."""
    W = _vectores(X[WORK], texto_work(X), C.EMB_WORKS, WORK)
    A = _vectores(X[AWARD], texto_award(X), C.EMB_AWARDS, AWARD)
    return W, A


# ---------------------------------------------------------------- transformadores


class SimilitudPar(TransformerMixin, BaseEstimator):
    """Columnas crudas → [similitud, falta_texto].

    fuente="embeddings": coseno de all-MiniLM-L6-v2 (significado).
    fuente="tfidf": coseno TF-IDF ajustado en train (palabras compartidas); sirve de control.
    La similitud faltante se imputa con la media de train y se marca en `falta_texto`.
    """

    def __init__(self, fuente: str = "embeddings"):
        self.fuente = fuente

    def _similitud(self, X: pd.DataFrame) -> np.ndarray:
        if self.fuente == "embeddings":
            W, A = vectores_par(X)
            if W.shape[1] != A.shape[1]:  # uno de los lados quedó sin ningún vector
                return np.full(len(X), np.nan)
            return np.einsum("ij,ij->i", W, A)  # NaN si falta un lado
        tw, ta = texto_work(X), texto_award(X)
        Mw, Ma = self.tfidf_.transform(tw), self.tfidf_.transform(ta)
        sim = np.asarray(Mw.multiply(Ma).sum(axis=1)).ravel()
        sim[(tw == "").to_numpy() | (ta == "").to_numpy()] = np.nan
        return sim

    def fit(self, X, y=None):
        _revisar_columnas(X)
        if self.fuente == "tfidf":
            corpus = pd.concat([texto_work(X), texto_award(X)])
            self.tfidf_ = TfidfVectorizer(min_df=2, sublinear_tf=True, stop_words="english")
            self.tfidf_.fit(corpus[corpus != ""])
        elif self.fuente != "embeddings":
            raise ValueError("fuente debe ser 'embeddings' o 'tfidf'")
        sim = self._similitud(X)
        self.media_ = float(np.nanmean(sim)) if np.isfinite(sim).any() else 0.0
        self.cobertura_ = float(np.isfinite(sim).mean())
        return self

    def transform(self, X) -> np.ndarray:
        check_is_fitted(self, "media_")
        _revisar_columnas(X)
        sim = self._similitud(X)
        falta = ~np.isfinite(sim)
        return np.column_stack([np.where(falta, self.media_, sim), falta.astype(float)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"sim_{self.fuente}", f"falta_texto_{self.fuente}"], dtype=object)


class InteraccionEmbeddings(TransformerMixin, BaseEstimator):
    """Columnas crudas → [w·a elemento a elemento, |w − a|, falta_texto] (768 + 1 columnas).

    Es la representación estándar de un par de oraciones (InferSent/SBERT): le deja a la red
    aprender qué dimensiones del significado importan, en vez de resumirlo en un solo coseno.
    """

    def fit(self, X, y=None):
        _revisar_columnas(X)
        return self

    def transform(self, X) -> np.ndarray:
        _revisar_columnas(X)
        W, A = vectores_par(X)
        if W.shape[1] != A.shape[1]:
            d = max(W.shape[1], A.shape[1])
            W = W if W.shape[1] == d else np.full((len(X), d), np.nan, np.float32)
            A = A if A.shape[1] == d else np.full((len(X), d), np.nan, np.float32)
        falta = ~(np.isfinite(W).all(axis=1) & np.isfinite(A).all(axis=1))
        W, A = np.nan_to_num(W), np.nan_to_num(A)
        return np.hstack([W * A, np.abs(W - A), falta[:, None]]).astype(np.float32)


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


class HGBConSimilitud(HistGradientBoostingClassifier):
    """HistGradientBoosting con las features del Rol 2 + similitud de embeddings."""

    ENTRADA = "features+similitud"


class MLPConEmbeddings(MLPClassifier):
    """MLP con las features del Rol 2 + la interacción completa de embeddings del par."""

    ENTRADA = "features+embeddings"


def armar(estimador) -> Pipeline:
    """Pipeline completo de un candidato. Para los de candidatos_clasicos y los tabulares de
    aquí es exactamente pipeline.modelo(); el último paso siempre se llama "modelo"."""
    entrada = getattr(estimador, "ENTRADA", "features")
    if entrada == "features":
        return P.modelo(estimador)
    if entrada == "crudas":
        return Pipeline([("modelo", estimador)])
    if entrada == "features+similitud":
        extra = SimilitudPar("embeddings")
    elif entrada == "features+embeddings":
        extra = make_pipeline(InteraccionEmbeddings(), StandardScaler())
    else:
        raise ValueError(f"ENTRADA desconocida: {entrada}")
    return Pipeline([
        ("prep", FeatureUnion([("tabular", P.preprocesador()), ("texto", extra)])),
        ("modelo", estimador),
    ])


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
        "modelo__max_features": loguniform(0.3, 1.0),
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
    hgb = dict(early_stopping=False, max_iter=300, learning_rate=0.05, random_state=C.SEMILLA)
    mlp = dict(early_stopping=False, max_iter=100, random_state=C.SEMILLA)
    return {
        # ---- boosting (features tabulares del Rol 2)
        "hist_gradient_boosting": {
            "familia": "boosting",
            "estimador": HistGradientBoostingClassifier(**hgb),
            "espacio": _espacio_hgb(),
        },
        "lightgbm": {
            "familia": "boosting",
            "estimador": lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, subsample_freq=1,
                random_state=C.SEMILLA, n_jobs=1, verbose=-1,  # n_jobs=1: resultado determinista
            ),
            "espacio": {
                "modelo__learning_rate": loguniform(1e-2, 3e-1),
                "modelo__n_estimators": loguniform_int(50, 800),
                "modelo__num_leaves": loguniform_int(4, 128),
                "modelo__min_child_samples": loguniform_int(5, 500),
                "modelo__subsample": loguniform(0.5, 1.0),
                "modelo__colsample_bytree": loguniform(0.3, 1.0),
                "modelo__reg_lambda": loguniform(1e-3, 1e1),
                "modelo__reg_alpha": loguniform(1e-3, 1e0),
            },
        },
        # ---- red neuronal
        # control: la misma red sobre las features tabulares; si no gana al boosting, la red
        # solo vale la pena con texto (mlp_embeddings).
        "mlp_tabular": {
            "familia": "red_neuronal",
            "estimador": MLPClassifier(hidden_layer_sizes=(64, 32), **mlp),
            "espacio": _espacio_mlp([(32,), (64,), (64, 32), (128, 64)]),
        },
        "mlp_embeddings": {
            "familia": "red_neuronal",
            "estimador": MLPConEmbeddings(hidden_layer_sizes=(128,), **mlp),
            "espacio": _espacio_mlp([(64,), (128,), (256,), (128, 64), (256, 64)]),
        },
        # ---- SOTA con embeddings
        "sota_embeddings": {  # ranking puro por coseno: sin hiperparámetros (embeddings fijos)
            "familia": "sota",
            "estimador": RankingSimilitud("embeddings"),
            "espacio": {},
        },
        "sota_tfidf": {       # control: si los embeddings no le ganan, la semántica no aporta
            "familia": "sota",
            "estimador": RankingSimilitud("tfidf"),
            "espacio": {},
        },
        "hgb_embeddings": {   # el SOTA combinado con las señales tabulares
            "familia": "sota",
            "estimador": HGBConSimilitud(**hgb),
            "espacio": _espacio_hgb(),
        },
    }
