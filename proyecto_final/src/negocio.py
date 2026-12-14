"""Resultado de negocio (PSet 4, §9). Dueño: Tech Lead.

Costo en USD por lote de cinco políticas sobre los mismos pares: el modelo (decisión por umbral), la
regla de negocio del PSet 3 (`ReglaNegocio.predict`), no hacer nada, el top-3 puro del modelo y la regla con presupuesto top-3. FP y FN cuestan lo
del contrato. Funciones sin estado: reciben las predicciones ya hechas y las features de la regla.
"""
import numpy as np
import pandas as pd

from src import contrato as C
from src import pipeline as P
from src import tracking
from src.candidatos_clasicos import ReglaNegocio

POLITICAS = {"modelo": "Modelo (umbral 0,0952)", "regla": "Regla de negocio (PSet 3)",
             "nada": "No hacer nada", "top3": "Top-3 puro (modelo)", "regla_top3": "Regla en top-3"}


def costo_politica(y, alertar, c_fp: float = C.COSTO_FP_USD, c_fn: float = C.COSTO_FN_USD) -> dict:
    """FP = alerta sobre un par no pertinente; FN = par pertinente sin alerta."""
    y = np.asarray(y).astype(int)
    a = np.asarray(alertar).astype(bool)
    fp, fn = int(((y == 0) & a).sum()), int(((y == 1) & ~a).sum())
    return {"alertas": int(a.sum()), "tp": int(((y == 1) & a).sum()), "fp": fp, "fn": fn,
            "costo_usd": fp * c_fp + fn * c_fn}


def alertas_top_k(puntaje, grupos, k: int = C.K, semilla: int = C.SEMILLA) -> np.ndarray:
    """True en los k pares de mayor puntaje de cada publicación (empates al azar, como `precision_at_k`)."""
    d = pd.DataFrame({"s": np.asarray(puntaje, float), "g": np.asarray(grupos),
                      "r": np.random.default_rng(semilla).random(len(puntaje))})
    orden = d.sort_values(["g", "s", "r"], ascending=[True, False, True])
    rango = orden.groupby("g", sort=False).cumcount()
    out = np.zeros(len(d), dtype=bool)
    out[d.index.get_indexer(orden.index[rango < k])] = True
    return out


def decision_regla(feats: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(alertar, puntaje) de la regla del PSet 3 sobre las 5 features de coincidencia."""
    X = feats[P.FEATURES_REGLA].to_numpy(float)
    regla = ReglaNegocio().fit(np.zeros((2, X.shape[1])), [0, 1])
    return regla.predict(X).astype(bool), regla.decision_function(X)


def evaluar_lote(lote_id: str, y, grupos, prob_modelo, feats_regla: pd.DataFrame) -> pd.DataFrame:
    """Una fila por política: alertas, TP/FP/FN, costo, p@3 y alertas por publicación."""
    y, grupos = np.asarray(y).astype(int), np.asarray(grupos)
    prob_modelo = np.asarray(prob_modelo, float)
    a_regla, s_regla = decision_regla(feats_regla)
    decisiones = {"modelo": (prob_modelo >= C.UMBRAL, prob_modelo), "regla": (a_regla, s_regla),
                  "nada": (np.zeros(len(y), bool), np.zeros(len(y))),
                  "top3": (alertas_top_k(prob_modelo, grupos), prob_modelo),
                  "regla_top3": (alertas_top_k(s_regla, grupos), s_regla)}
    n_pub = max(pd.Series(grupos).nunique(), 1)
    filas = []
    for pol, (alertar, puntaje) in decisiones.items():
        c = costo_politica(y, alertar)
        filas.append({"lote_id": lote_id, "politica": pol, **c, "positivos": int(y.sum()), "publicaciones": n_pub,
                      "p_at_3": tracking.precision_at_k(y, puntaje, grupos) if pol != "nada" else np.nan,
                      "alertas_por_publicacion": c["alertas"] / n_pub, "costo_por_publicacion_usd": c["costo_usd"] / n_pub})
    return pd.DataFrame(filas)


def ahorro(tabla: pd.DataFrame, politica: str = "modelo", frente_a: str = "regla") -> pd.DataFrame:
    """Costo de `politica` frente a `frente_a` lote por lote y en total: USD y % del costo de `frente_a`."""
    c = tabla.pivot_table(index="lote_id", columns="politica", values="costo_usd", aggfunc="sum", sort=False)
    c.loc["TOTAL"] = c.sum()
    out = pd.DataFrame({"costo_politica": c[politica], "costo_referencia": c[frente_a]})
    out["ahorro_usd"] = out["costo_referencia"] - out["costo_politica"]
    out["ahorro_pct"] = 100 * out["ahorro_usd"] / out["costo_referencia"].replace(0, np.nan)
    return out
