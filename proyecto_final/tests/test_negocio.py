"""Pruebas de la métrica de negocio con datos escritos a mano (costos conocidos)."""
import numpy as np
import pandas as pd

from src import contrato as C
from src import negocio as N
from src import pipeline as P


def _feats(topic):
    df = pd.DataFrame(0.0, index=range(len(topic)), columns=P.FEATURES_REGLA)
    df["mismo_topic"] = topic
    return df


def test_costo_conocido():
    y = [1, 1, 0, 0, 0]
    r = N.costo_politica(y, [True, False, True, True, False])
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)
    assert r["costo_usd"] == 2 * C.COSTO_FP_USD + 1 * C.COSTO_FN_USD


def test_no_hacer_nada_son_todos_los_fn():
    y = np.array([1, 0, 1, 1, 0, 0])
    r = N.evaluar_lote("L", y, list("aabbcc"), np.full(6, 0.9), _feats([0] * 6)).set_index("politica")
    assert r.loc["nada", "costo_usd"] == y.sum() * C.COSTO_FN_USD
    assert r.loc["nada", "alertas"] == 0 and r.loc["nada", "fp"] == 0


def test_top3_alerta_tres_por_publicacion():
    puntaje = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    a = N.alertas_top_k(puntaje, ["a"] * 5 + ["b"] * 3)
    assert a.tolist() == [True, True, True, False, False, True, True, True]


def test_modelo_y_regla_por_separado():
    y = np.array([1, 0, 0, 1])
    prob = np.array([0.5, 0.01, 0.2, 0.02])   # umbral 0,0952: alerta 0 y 2
    r = N.evaluar_lote("L", y, list("aabb"), prob, _feats([1, 0, 0, 0])).set_index("politica")
    assert r.loc["modelo", "costo_usd"] == 1 * C.COSTO_FP_USD + 1 * C.COSTO_FN_USD
    assert r.loc["regla", "alertas"] == 1 and r.loc["regla", "fn"] == 1 and r.loc["regla", "fp"] == 0


def test_ahorro_total_y_porcentaje():
    t = pd.DataFrame({"lote_id": ["A", "A", "B", "B"], "politica": ["modelo", "regla"] * 2,
                      "costo_usd": [60.0, 100.0, 40.0, 100.0]})
    a = N.ahorro(t)
    assert a.loc["TOTAL", "ahorro_usd"] == 100.0 and a.loc["TOTAL", "ahorro_pct"] == 50.0
