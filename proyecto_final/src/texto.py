"""Texto del par, embeddings MiniLM y similitud: una sola implementación para todos.

- Receta de texto (`texto_completo`, `texto_work`, `texto_award`): la usa `datos` para calcular
  la caché de embeddings y la usan los modelos al predecir, así ambos ven el mismo texto.
- El embedding de un par se calcula siempre a partir de su TEXTO con `all-MiniLM-L6-v2`. Las
  tablas `emb_works`/`emb_awards` del Rol 1 son solo una caché de lectura por llave: dan el
  mismo vector (hasta ~1e-6) y, si no existen o falta una llave, se calcula al vuelo. Un par
  sin texto en alguno de los lados no tiene similitud (NaN).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from src import contrato as C

WORK, AWARD = C.LLAVES
MAX_CARACTERES_TEXTO = 2000  # abstracts y descripciones se recortan: MiniLM lee ~256 tokens
DIM_EMBEDDING = 384
BLOQUE = 8192  # filas por bloque al armar matrices de vectores (acota la memoria)


# ---------------------------------------------------------------- receta de texto


def texto_completo(titulo: pd.Series, cuerpo: pd.Series) -> pd.Series:
    """'título. cuerpo' (lo que exista de los dos); vacío si no hay ninguno."""
    titulo = titulo.fillna("").astype(str).str.strip()
    cuerpo = cuerpo.fillna("").astype(str).str.strip()
    junto = (titulo + ". " + cuerpo).where((titulo != "") & (cuerpo != ""), titulo + cuerpo)
    return junto.str.slice(0, MAX_CARACTERES_TEXTO)


def _columna(df: pd.DataFrame, nombre: str) -> pd.Series:
    return df[nombre] if nombre in df else pd.Series(None, index=df.index, dtype=object)


def texto_work(df: pd.DataFrame) -> pd.Series:
    return texto_completo(_columna(df, "work_title"), _columna(df, "work_abstract"))


def texto_award(df: pd.DataFrame) -> pd.Series:
    return texto_completo(_columna(df, "award_title"), _columna(df, "award_description"))


# ---------------------------------------------------------------- codificador y caché


@lru_cache(maxsize=1)
def _codificador():
    from sentence_transformers import SentenceTransformer  # import perezoso: torch es pesado

    return SentenceTransformer(C.MODELO_EMBEDDINGS, device="cpu")


def codificar(textos: list[str]) -> np.ndarray:
    """Embeddings normalizados (norma 1) de una lista de textos."""
    return _codificador().encode(
        textos, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    ).astype(np.float32)


@lru_cache(maxsize=2)
def _leer_cache(ruta, llave, firma):
    """Tabla del Rol 1 (`llave` + e000..e383). La firma invalida la caché si se vuelve a publicar."""
    tabla = pd.read_parquet(ruta)
    columnas = sorted(c for c in tabla if c.startswith("e") and c[1:].isdigit())
    if not columnas:
        raise ValueError(f"No hay columnas de embeddings en {ruta}")
    llaves = pd.Index(tabla[llave].astype("string"))
    vectores = tabla[columnas].to_numpy(dtype=np.float32, copy=True)
    normas = np.linalg.norm(vectores, axis=1)
    validos = np.asarray(llaves.notna()) & np.isfinite(normas) & (normas > 0)
    llaves, vectores = llaves[validos], vectores[validos] / normas[validos, None]
    if llaves.has_duplicates:
        raise ValueError(f"Llaves de embeddings duplicadas en {ruta}")
    return llaves, vectores


class _Vectores:
    """Embedding por fila, de la caché por llave si existe y si no del texto.

    Las filas con texto vacío no tienen vector (`valido` es False y `tomar` devuelve NaN).
    """

    def __init__(self, claves, textos: pd.Series, ruta, llave: str):
        textos = textos.to_numpy(dtype=object)
        n = len(textos)
        con_texto = textos != ""
        self.cache = None
        self.pos_cache = np.full(n, -1)
        if claves is not None and ruta.is_file():
            estado = ruta.stat()
            indice, self.cache = _leer_cache(str(ruta), llave, (estado.st_mtime_ns, estado.st_size))
            if self.cache.shape[1] != DIM_EMBEDDING:
                raise ValueError(f"{ruta} no tiene {DIM_EMBEDDING} dimensiones")
            pos = indice.get_indexer(claves.astype("string"))
            self.pos_cache = np.where(con_texto, pos, -1)
        faltan = con_texto & (self.pos_cache < 0)
        self.pos_nuevo = np.full(n, -1)
        self.nuevos = np.empty((0, DIM_EMBEDDING), dtype=np.float32)
        if faltan.any():
            unicos, inversa = np.unique(textos[faltan], return_inverse=True)
            self.nuevos = codificar(list(unicos))
            self.pos_nuevo[faltan] = inversa
        self.valido = con_texto

    def tomar(self, filas: np.ndarray) -> np.ndarray:
        out = np.full((len(filas), DIM_EMBEDDING), np.nan, dtype=np.float32)
        if self.cache is not None:
            en = self.pos_cache[filas] >= 0
            out[en] = self.cache[self.pos_cache[filas[en]]]
        nuevo = self.pos_nuevo[filas] >= 0
        out[nuevo] = self.nuevos[self.pos_nuevo[filas[nuevo]]]
        return out


def _lados(X: pd.DataFrame):
    """Vectores de publicación y award de cada par. Solo se codifican los pares con texto en los dos lados."""
    tw, ta = texto_work(X), texto_award(X)
    ambos = ((tw != "") & (ta != "")).to_numpy()
    tw, ta = tw.where(ambos, ""), ta.where(ambos, "")
    claves = lambda col: X[col] if col in X else None  # noqa: E731
    return (
        _Vectores(claves(WORK), tw, C.EMB_WORKS, WORK),
        _Vectores(claves(AWARD), ta, C.EMB_AWARDS, AWARD),
        ambos,
    )


def coseno_par(X: pd.DataFrame) -> np.ndarray:
    """Coseno MiniLM entre el texto de la publicación y el del award; NaN si falta un lado."""
    vw, va, ambos = _lados(X)
    out = np.full(len(X), np.nan, dtype=np.float32)
    pares = np.flatnonzero(ambos)
    for i in range(0, len(pares), BLOQUE):
        b = pares[i:i + BLOQUE]
        out[b] = np.einsum("ij,ij->i", vw.tomar(b), va.tomar(b))
    return np.clip(out, -1, 1)


def interaccion_par(X: pd.DataFrame) -> np.ndarray:
    """[w·a, |w − a|, falta_texto] por par (2·384 + 1 columnas); ceros si falta un lado."""
    vw, va, ambos = _lados(X)
    out = np.zeros((len(X), 2 * DIM_EMBEDDING + 1), dtype=np.float32)
    out[:, -1] = ~ambos
    pares = np.flatnonzero(ambos)
    for i in range(0, len(pares), BLOQUE):
        b = pares[i:i + BLOQUE]
        w, a = vw.tomar(b), va.tomar(b)
        out[b, :DIM_EMBEDDING] = w * a
        out[b, DIM_EMBEDDING:-1] = np.abs(w - a)
    return out


# ---------------------------------------------------------------- transformadores


def revisar_columnas(X) -> None:
    if not isinstance(X, pd.DataFrame) or not {"work_title", "award_title"} <= set(X.columns):
        raise ValueError(
            "Este estimador necesita las columnas crudas (títulos, abstracts y llaves). "
            "Arma el modelo con candidatos_avanzados.armar(), no con pipeline.modelo()."
        )


class SimilitudPar(TransformerMixin, BaseEstimator):
    """Columnas crudas → [similitud, falta_texto].

    fuente="embeddings": coseno de all-MiniLM-L6-v2 (significado).
    fuente="tfidf": coseno TF-IDF ajustado solo con el texto de train (palabras compartidas).
    La similitud faltante se imputa con la media de train y se marca en `falta_texto`.
    """

    def __init__(self, fuente: str = "embeddings"):
        self.fuente = fuente

    def _similitud(self, X: pd.DataFrame) -> np.ndarray:
        if self.fuente == "embeddings":
            return coseno_par(X).astype(float)
        tw, ta = texto_work(X), texto_award(X)
        Mw, Ma = self.tfidf_.transform(tw), self.tfidf_.transform(ta)
        sim = np.asarray(Mw.multiply(Ma).sum(axis=1)).ravel()
        sim[(tw == "").to_numpy() | (ta == "").to_numpy()] = np.nan
        return sim

    def fit(self, X, y=None):
        revisar_columnas(X)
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
        revisar_columnas(X)
        sim = self._similitud(X)
        falta = ~np.isfinite(sim)
        return np.column_stack([np.where(falta, self.media_, sim), falta.astype(float)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"sim_{self.fuente}", f"falta_texto_{self.fuente}"], dtype=object)


class InteraccionEmbeddings(TransformerMixin, BaseEstimator):
    """Columnas crudas → [w·a elemento a elemento, |w − a|, falta_texto] (769 columnas).

    Es la representación estándar de un par de oraciones (InferSent/SBERT): le deja a la red
    aprender qué dimensiones del significado importan, en vez de resumirlas en un solo coseno.
    """

    def fit(self, X, y=None):
        revisar_columnas(X)
        return self

    def transform(self, X) -> np.ndarray:
        revisar_columnas(X)
        return interaccion_par(X)
