import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from api.esquemas import EJEMPLO
from src import contrato as C
from src import pipeline
from src import prediccion as servicio


class Probabilidades:
    classes_ = np.array([1, 0])  # clase positiva en la primera columna

    def __init__(self, valores):
        self.valores = np.array(valores)

    def predict_proba(self, X):
        assert C.TARGET not in X
        return np.column_stack([self.valores, 1 - self.valores])


def test_frontera_exacta_sin_redondeo():
    df = pd.DataFrame([EJEMPLO, EJEMPLO], index=[4, 4]).assign(label=[0, 1])
    probs = [C.UMBRAL, np.nextafter(C.UMBRAL, 0)]
    info = servicio.InfoModelo("prueba", "1", "prueba", None, False)
    salida = servicio.predecir(df, Probabilidades(probs), info)
    assert salida.index.tolist() == [4, 4]
    assert salida.decision.tolist() == [C.DECISION_POSITIVA, C.DECISION_NEGATIVA]


@pytest.mark.parametrize("valor", [np.nan, np.inf, -0.01, 1.01])
def test_probabilidad_invalida_es_error_interno(valor):
    info = servicio.InfoModelo("prueba", "1", "prueba", None, False)
    with pytest.raises(servicio.ErrorInferencia):
        servicio.predecir(pd.DataFrame([EJEMPLO]), Probabilidades([valor]), info)


def test_regla_requiere_coincidencia_tematica():
    base = dict(EJEMPLO, author_country_codes="[]", award_topic_key="UNKNOWN", work_topic_key="UNKNOWN")
    for nivel in pipeline.NIVELES_TEMA:
        base["work_" + nivel] = base["award_" + nivel] = None
    coincide = dict(base, award_topic_name="Óptica", work_topic_name="óptica")
    salida = servicio.predecir(pd.DataFrame([base, coincide]), *servicio.cargar_respaldo("prueba"))
    assert salida.probabilidad.iloc[0] == pytest.approx(expit(-1.5))
    assert (salida.probabilidad >= C.UMBRAL).all()
    assert salida.decision.tolist() == [C.DECISION_NEGATIVA, C.DECISION_POSITIVA]


def test_champion_invariante_a_citas_y_conteos_historicos(monkeypatch):
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    modelo, info = servicio.cargar_modelo(C.MODELO_FIXTURE)
    df = pd.DataFrame([EJEMPLO, dict(EJEMPLO, cited_by_count=999, funded_outputs_count=0, fwci=4.2)])
    salida = servicio.predecir(df, modelo, info)
    pd.testing.assert_series_equal(salida.iloc[0], salida.iloc[1], check_names=False)
