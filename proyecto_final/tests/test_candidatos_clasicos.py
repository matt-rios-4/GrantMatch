import inspect
import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler

from src import candidatos_clasicos as K
from src import contrato as C
from src import datos, pipeline, tracking


def test_cumple_el_contrato():
    cands = K.candidatos()
    assert {c["familia"] for c in cands.values()} == {"dummy", "regla", "lineal", "bagging"}
    for c in cands.values():
        assert c.keys() == {"familia", "estimador", "espacio"}
        assert hasattr(c["estimador"], "predict_proba") or hasattr(c["estimador"], "decision_function")
        assert all(k.startswith("modelo__") for k in c["espacio"])
        assert not any("class_weight" in k for k in c["espacio"])


@pytest.mark.parametrize("nombre, defecto", [
    ("logistica", LogisticRegression(random_state=C.SEMILLA)),
    ("random_forest", RandomForestClassifier(random_state=C.SEMILLA)),
    ("extra_trees", ExtraTreesClassifier(random_state=C.SEMILLA)),
])
def test_los_candidatos_llevan_los_hiperparametros_por_defecto(nombre, defecto):
    assert K.candidatos()[nombre]["estimador"].get_params() == defecto.get_params()


@pytest.mark.parametrize("nombre", [n for n, c in K.candidatos().items() if c["espacio"]])
def test_espacio_da_30_configuraciones_validas(nombre):
    c = K.candidatos()[nombre]
    modelo = pipeline.modelo(c["estimador"])
    configs = list(ParameterSampler(c["espacio"], n_iter=30, random_state=C.SEMILLA))
    for params in configs:
        clone(modelo).set_params(**params)
    assert len({str(sorted(p.items())) for p in configs}) == 30


def test_escala_uniforme_para_rangos_acotados_y_log_para_tamanos():
    e = K.candidatos()["random_forest"]["espacio"]
    n = e["modelo__n_estimators"].rvs(size=20_000, random_state=0)
    assert 0.45 < (n < 300).mean() < 0.55  # uniforme: la mitad bajo el punto medio aritmético
    hoja = e["modelo__min_samples_leaf"].rvs(size=20_000, random_state=0)
    assert 0.4 < (hoja < 7).mean() < 0.6  # log: la mitad bajo la media geométrica (~7)
    mf = e["modelo__max_features"].rvs(size=20_000, random_state=0)
    assert mf.min() >= 0.2 and mf.max() <= 1.0 and 0.55 < mf.mean() < 0.65


def test_regla_no_usa_validate_data_y_es_lexicografica():
    assert "_validate_data" not in inspect.getsource(K)
    assert "PSet 1" in K.ReglaNegocio.__doc__
    # 5 niveles (topic, subfield, field, domain, país): cada nivel pesa más que todos los inferiores
    X = pd.DataFrame(list(itertools.product([0, 1], repeat=5)), columns=pipeline.FEATURES_REGLA).astype(float)
    regla = K.ReglaNegocio().fit(X, np.r_[np.zeros(31), 1])
    orden = np.argsort(regla.decision_function(X))
    asc = [tuple(X.iloc[i]) for i in orden]
    assert asc == sorted(asc)  # el orden de puntaje es el orden lexicográfico de las coincidencias
    p = regla.predict_proba(X)
    assert p.shape == (32, 2) and np.allclose(p.sum(axis=1), 1)
    with pytest.raises(ValueError, match="5 columnas"):
        regla.decision_function(np.zeros((2, 3)))


def test_regla_en_el_pipeline_y_dummy_corren_sobre_la_muestra():
    X, y, g = datos.separar_xy(datos.cargar_pares("train"))
    res = tracking.validar(pipeline.modelo(K.ReglaNegocio()), X, y, g)
    assert res["cv_ap_mean"] > y.mean()
    assert 0 <= tracking.validar(pipeline.modelo(DummyClassifier()), X, y, g)["cv_ap_mean"] <= 1
