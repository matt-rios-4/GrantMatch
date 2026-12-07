"""Features disponibles al recomendar y pipeline completo de GrantMatch."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import texto

NIVELES_TEMA = ["topic_name", "subfield_name", "field_name", "domain_name"]
FEATURES_REGLA = [
    "mismo_topic", "mismo_subfield", "mismo_field", "mismo_domain",
    "pais_funder_en_autores",
]
FEATURES_EMB = ["coseno_embeddings", "embeddings_disponibles"]
FEATURES_NUM_TABULARES = [
    *FEATURES_REGLA, "anios_desde_inicio_award", "duration_days",
    "institutions_count", "authors_count",
]
FEATURES_NUM = FEATURES_NUM_TABULARES + FEATURES_EMB
FEATURES_CAT = ["funding_type", "work_type"]


def _tema(serie: pd.Series) -> pd.Series:
    tema = serie.astype("string").str.strip().str.casefold()
    return tema.mask(tema.isin(["", "unknown", "-1"]))


@lru_cache(maxsize=4096)
def _paises_autores(valor: str) -> frozenset[str]:
    try:
        paises = json.loads(valor)
    except json.JSONDecodeError:
        return frozenset()
    if not isinstance(paises, list):
        return frozenset()
    return frozenset(p.strip().upper() for p in paises if isinstance(p, str))


def _coincidencias(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for nivel in NIVELES_TEMA:
        award = _tema(df[f"award_{nivel}"])
        work = _tema(df[f"work_{nivel}"])
        coincide = award.eq(work).fillna(False)
        if nivel == "topic_name" and {"work_topic_key", "award_topic_key"}.issubset(df.columns):
            award_key = _tema(df["award_topic_key"])
            work_key = _tema(df["work_topic_key"])
            coincide = award_key.eq(work_key).where(
                award_key.notna() & work_key.notna(), coincide
            )
        out[f"mismo_{nivel.removesuffix('_name')}"] = coincide.astype(float)

    autores = df["author_country_codes"].astype("string").fillna("")
    funder = df["funder_country_code"].astype("string").str.strip().str.upper().fillna("")
    out["pais_funder_en_autores"] = [
        float(len(f) == 2 and f in _paises_autores(p)) for f, p in zip(funder, autores)
    ]
    return out[FEATURES_REGLA]


def construir_features(df: pd.DataFrame, *, incluir_embeddings: bool = True) -> pd.DataFrame:
    """Deriva features por fila a partir de los metadatos del par."""
    out = _coincidencias(df)
    publicacion = pd.to_numeric(df["publication_year"], errors="coerce").astype(float)
    inicio = pd.to_numeric(df["award_start_year"], errors="coerce").astype(float)
    out["anios_desde_inicio_award"] = publicacion.where(publicacion > 0) - inicio.where(inicio > 0)
    for columna in ["duration_days", "institutions_count", "authors_count"]:
        valores = pd.to_numeric(df[columna], errors="coerce").astype(float)
        out[columna] = valores.where(valores.ge(0))
    for columna in FEATURES_CAT:
        valores = df[columna].astype("string").str.strip().replace("", pd.NA)
        out[columna] = valores.astype(object).where(valores.notna(), np.nan)

    columnas = FEATURES_NUM_TABULARES
    if incluir_embeddings:
        # NaN si falta texto en un lado: lo imputa el pipeline con la mediana de train. Se redondea a
        # 5 decimales: los árboles cortan en valores exactos y el vector de la caché difiere del
        # calculado al vuelo en ~1e-7; sin redondear, un par en el borde de un corte cambiaría de hoja.
        coseno = np.round(texto.coseno_par(df).astype(float), 5)
        out["coseno_embeddings"] = coseno
        out["embeddings_disponibles"] = np.isfinite(coseno).astype(float)
        columnas = FEATURES_NUM
    return out[columnas + FEATURES_CAT]


def preprocesador(*, incluir_embeddings: bool = True) -> Pipeline:
    """Preparación base de todos los modelos tabulares. Recibe columnas crudas.

    `incluir_embeddings=False` existe solo para la ablación "sin coseno de embeddings".
    """
    numericas = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    categoricas = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="desconocido"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
    )
    columnas = FEATURES_NUM if incluir_embeddings else FEATURES_NUM_TABULARES
    return Pipeline([
        ("features", FunctionTransformer(construir_features, kw_args={"incluir_embeddings": incluir_embeddings})),
        # denso siempre: HistGradientBoosting y MLP no aceptan sparse (sparse_threshold=0)
        ("columnas", ColumnTransformer([
            ("num", numericas, columnas),
            ("cat", categoricas, FEATURES_CAT),
        ], sparse_threshold=0)),
    ])


def modelo(estimador) -> Pipeline:
    """Recibe columnas crudas y devuelve el pipeline entrenable y registrable."""
    from src.candidatos_clasicos import ReglaNegocio

    if isinstance(estimador, ReglaNegocio):
        prep = FunctionTransformer(_coincidencias)
    else:
        prep = preprocesador()
    return Pipeline([("prep", prep), ("modelo", estimador)])
