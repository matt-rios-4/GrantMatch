"""Features disponibles al recomendar y pipeline completo de GrantMatch."""

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import contrato as C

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


@lru_cache(maxsize=2)
def _leer_embeddings(ruta, llave, firma):
    """Carga una tabla por entidad. La firma invalida la caché si se vuelve a publicar."""
    tabla = pd.read_parquet(ruta)
    columnas = sorted(c for c in tabla if c.startswith("e") and c[1:].isdigit())
    if not columnas:
        raise ValueError(f"No hay columnas de embeddings en {ruta}")
    llaves = pd.Index(tabla[llave].astype("string"))
    vectores = tabla[columnas].to_numpy(dtype=np.float32, copy=True)
    normas = np.linalg.norm(vectores, axis=1)
    validos = llaves.notna() & np.isfinite(normas) & (normas > 0)
    llaves = llaves[validos]
    if llaves.has_duplicates:
        raise ValueError(f"Llaves de embeddings duplicadas en {ruta}")
    vectores = vectores[validos] / normas[validos, None]
    return llaves, columnas, vectores


def _similitud_embeddings(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    coseno = np.zeros(len(df), dtype=np.float32)
    disponibles = np.zeros(len(df), dtype=bool)
    fuentes = [(C.EMB_WORKS, C.LLAVES[0]), (C.EMB_AWARDS, C.LLAVES[1])]
    if os.getenv("GRANTMATCH_MUESTRA") == "1" or not all(
        llave in df and ruta.is_file() for ruta, llave in fuentes
    ):
        return coseno, disponibles

    tablas = []
    for ruta, llave in fuentes:
        estado = ruta.stat()
        indice, columnas, vectores = _leer_embeddings(
            ruta, llave, (estado.st_mtime_ns, estado.st_size)
        )
        posiciones = indice.get_indexer(df[llave].astype("string"))
        tablas.append((posiciones, columnas, vectores))

    (work, columnas_work, v_work), (award, columnas_award, v_award) = tablas
    if columnas_work != columnas_award:
        raise ValueError("Las tablas de embeddings tienen dimensiones incompatibles")
    disponibles = (work >= 0) & (award >= 0)
    pares = np.flatnonzero(disponibles)
    # Limita las copias de vectores incluso cuando hay cientos de miles de pares.
    tamano_bloque = 8192
    for inicio in range(0, len(pares), tamano_bloque):
        bloque = pares[inicio:inicio + tamano_bloque]
        coseno[bloque] = np.einsum("ij,ij->i", v_work[work[bloque]], v_award[award[bloque]])
    return np.clip(coseno, -1, 1), disponibles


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
        coseno, disponibles = _similitud_embeddings(df)
        out["coseno_embeddings"] = coseno
        out["embeddings_disponibles"] = disponibles.astype(float)
        columnas = FEATURES_NUM
    return out[columnas + FEATURES_CAT]


def preprocesador(*, incluir_embeddings: bool = False) -> Pipeline:
    numericas = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    categoricas = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="desconocido"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20),
    )
    columnas = FEATURES_NUM if incluir_embeddings else FEATURES_NUM_TABULARES
    return Pipeline([
        ("features", FunctionTransformer(construir_features, kw_args={"incluir_embeddings": incluir_embeddings})),
        ("columnas", ColumnTransformer([
            ("num", numericas, columnas),
            ("cat", categoricas, FEATURES_CAT),
        ])),
    ])


def modelo(estimador) -> Pipeline:
    """Recibe columnas crudas y devuelve el pipeline entrenable y registrable."""
    from src.candidatos_clasicos import ReglaNegocio

    if isinstance(estimador, ReglaNegocio):
        prep = FunctionTransformer(_coincidencias)
    else:
        prep = preprocesador(incluir_embeddings=True)
    return Pipeline([("prep", prep), ("modelo", estimador)])
