import inspect

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier

from src import contrato as C
from src import datos, pipeline, texto


@pytest.fixture(scope="module")
def xyg():
    return datos.separar_xy(datos.cargar_pares("train"))


def test_el_preprocesador_devuelve_denso_aunque_haya_muchas_categorias(xyg, sin_descargas):
    """Con muchas categorías la salida de un ColumnTransformer por defecto sale sparse (densidad < 0.3)
    y HistGradientBoosting revienta con 'Sparse data was passed'. No depende del tamaño de los datos."""
    X, y, _ = xyg
    X = X.copy()
    rng = np.random.default_rng(0)
    X["funding_type"] = rng.choice([f"tipo_{i}" for i in range(60)], len(X))
    X["work_type"] = rng.choice([f"clase_{i}" for i in range(60)], len(X))
    prep = pipeline.preprocesador().fit(X, y)
    Z = prep.transform(X)
    assert not sparse.issparse(Z) and Z.shape[1] > 100
    pipeline.modelo(HistGradientBoostingClassifier(max_iter=5)).fit(X, y)


def test_el_modelo_no_lee_el_entorno_ni_cambia_con_la_cache_de_embeddings(
    xyg, sin_descargas, minilm_falso, monkeypatch, tmp_path
):
    X, y, _ = xyg
    X = X.head(1500)
    y = y[:1500]
    for fuente in (pipeline, texto):
        assert "getenv" not in inspect.getsource(fuente) and "environ" not in inspect.getsource(fuente)

    def nuevo():
        return pipeline.modelo(HistGradientBoostingClassifier(max_iter=30, random_state=C.SEMILLA))

    sin_cache = nuevo().fit(X, y)
    p_sin_cache = sin_cache.predict_proba(X)[:, 1]

    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "emb_works.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "emb_awards.parquet")
    datos.construir_embeddings(X)  # caché con el formato de Rol 1 (llave + e000...)
    assert C.EMB_WORKS.exists()

    for valor in ("1", None):  # con y sin la variable de entorno de la muestra
        if valor is None:
            monkeypatch.delenv("GRANTMATCH_MUESTRA", raising=False)
        else:
            monkeypatch.setenv("GRANTMATCH_MUESTRA", valor)
        np.testing.assert_allclose(sin_cache.predict_proba(X)[:, 1], p_sin_cache, atol=1e-5)
    # reentrenar con la caché presente da lo mismo que entrenar sin ella
    np.testing.assert_allclose(nuevo().fit(X, y).predict_proba(X)[:, 1], p_sin_cache, atol=1e-5)
    # y borrar la caché después de entrenar tampoco cambia nada
    C.EMB_WORKS.unlink(), C.EMB_AWARDS.unlink()
    np.testing.assert_allclose(sin_cache.predict_proba(X)[:, 1], p_sin_cache, atol=1e-5)


def test_par_sin_texto_es_nan_con_indicador_y_se_imputa_con_lo_aprendido_en_fit(xyg, sin_descargas):
    X, y, _ = xyg
    X = X.head(600).copy()
    sin_texto = X.copy()
    sin_texto["work_title"] = None
    sin_texto["work_abstract"] = None
    f = pipeline.construir_features(sin_texto)
    assert f["coseno_embeddings"].isna().all() and (f["embeddings_disponibles"] == 0).all()

    modelo = pipeline.modelo(HistGradientBoostingClassifier(max_iter=5)).fit(X, y[:600])
    num = modelo.named_steps["prep"].named_steps["columnas"].named_transformers_["num"]
    esperado = np.nanmedian(pipeline.construir_features(X)["coseno_embeddings"])
    posicion = pipeline.FEATURES_NUM.index("coseno_embeddings")
    assert num.named_steps["simpleimputer"].statistics_[posicion] == pytest.approx(esperado)
    assert np.isfinite(modelo.predict_proba(sin_texto)).all()


def test_ablacion_sin_embeddings_no_agrega_columnas_de_texto(xyg):
    X, _, _ = xyg
    f = pipeline.construir_features(X.head(10), incluir_embeddings=False)
    assert "coseno_embeddings" not in f and list(f.columns) == pipeline.FEATURES_NUM_TABULARES + pipeline.FEATURES_CAT
    assert isinstance(pipeline.construir_features(X.head(3)), pd.DataFrame)
