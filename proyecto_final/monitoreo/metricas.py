"""Rol 3. Métricas por lote: sistema, modelo y datos, en el formato de PROD.MONITOREO.

Columnas: lote_id, ts, tipo (sistema/modelo/datos/deriva), metrica, feature (o None), valor,
umbral, alerta. El umbral y la alerta los completa `alertas.marcar`; aquí solo se mide.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import contrato as C
from src import tracking

from monitoreo import deriva as D

COLUMNAS = ["lote_id", "ts", "tipo", "metrica", "feature", "valor", "umbral", "alerta"]


def filas(lote_id: str, tipo: str, valores: dict, feature: str | None = None) -> list[dict]:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return [
        {"lote_id": lote_id, "ts": ts, "tipo": tipo, "metrica": m, "feature": feature,
         "valor": (float(v) if v is not None and np.isfinite(v) else np.nan), "umbral": np.nan, "alerta": False}
        for m, v in valores.items()
    ]


# ---------------------------------------------------------------- sistema


def sistema(pred: pd.DataFrame) -> dict:
    """Métricas de sistema del lote.

    El patrón es batch: lo que importa es que el lote termine y llegue a tiempo, no la latencia de
    una petición. Por eso, además de la latencia por predicción (p50/p95, que sí importa en la API
    para consultas puntuales), se mide la duración del lote y las filas que no se puntuaron.
    `http_status` existe cuando las predicciones pasan por la API; en el batch, una fila sin
    probabilidad es un error 5xx (el modelo no respondió).
    """
    n = len(pred)
    lat = pd.to_numeric(pred["latencia_ms"], errors="coerce") if "latencia_ms" in pred else pd.Series(dtype=float)
    if "http_status" in pred:
        status = pd.to_numeric(pred["http_status"], errors="coerce")
        e4, e5 = status.between(400, 499), status.ge(500)
    else:
        e4 = pd.Series(False, index=pred.index)
        e5 = pd.to_numeric(pred.get("probabilidad"), errors="coerce").isna()
    respaldo = pred["respaldo"].astype(bool) if "respaldo" in pred else pd.Series(False, index=pred.index)
    return {
        "latencia_p50_ms": lat.quantile(0.50) if lat.notna().any() else np.nan,
        "latencia_p95_ms": lat.quantile(0.95) if lat.notna().any() else np.nan,
        "duracion_lote_s": lat.sum() / 1000 if lat.notna().any() else np.nan,
        "tasa_error_4xx": e4.mean() if n else np.nan,
        "tasa_error_5xx": e5.mean() if n else np.nan,
        "filas_fallidas": float(e5.sum()),
        "volumen": float(n),
        "tasa_respaldo": respaldo.mean() if n else np.nan,
    }


# ---------------------------------------------------------------- modelo


def costo(y, decision_positiva) -> dict:
    """Costo del error con los supuestos del PSet 3: FP = USD 2 (leer y descartar un aviso),
    FN = USD 20 (perder un award que sí era para el investigador)."""
    y = np.asarray(y).astype(int)
    d = np.asarray(decision_positiva).astype(bool)
    fp = int(((y == 0) & d).sum())
    fn = int(((y == 1) & ~d).sum())
    return {"fp": fp, "fn": fn, "costo_fp_usd": fp * C.COSTO_FP_USD, "costo_fn_usd": fn * C.COSTO_FN_USD,
            "costo_usd": fp * C.COSTO_FP_USD + fn * C.COSTO_FN_USD}


def distribucion(pred: pd.DataFrame, prob_referencia: pd.Series | None = None) -> dict:
    """Distribución de las predicciones y tasa de cada decisión: se mide el mismo día, sin esperar
    el target. Es la señal más temprana: con `prob_referencia` (las del primer lote en producción)
    se calcula su PSI; si el modelo empieza a puntuar distinto, se ve un lote antes que en el AP."""
    p = pd.to_numeric(pred["probabilidad"], errors="coerce")
    alertar = pred["decision"].eq(C.DECISION_POSITIVA)
    out = {
        "prob_media": p.mean(), "prob_p10": p.quantile(0.10), "prob_p50": p.quantile(0.50),
        "prob_p90": p.quantile(0.90), "tasa_alertar": alertar.mean(), "tasa_no_alertar": 1 - alertar.mean(),
        "alertas_por_publicacion": alertar.groupby(pred[C.GRUPO]).sum().mean() if C.GRUPO in pred else np.nan,
    }
    if prob_referencia is not None and len(prob_referencia):
        out["psi_prediccion"] = D.psi(pd.to_numeric(prob_referencia, errors="coerce"), p)
    return out


def desempeno(pred: pd.DataFrame, y, se_boot: bool = True) -> dict:
    """AP, p@3 (cruda y relativa a su techo), sus errores estándar y el costo del error.

    AP: la tasa de positivos de cada lote es fija por construcción (4 negativos por positivo), así
    que el AP de distintos lotes se puede comparar directo. p@3: su techo depende de cuántos awards
    tiene cada publicación (cambia de mes a mes), así que se compara `p_at_3_rel` = p@3 / techo del
    lote contra la de la CV (p@3_CV / techo del train).
    """
    y = np.asarray(y).astype(int)
    p = pd.to_numeric(pred["probabilidad"], errors="coerce").fillna(0).to_numpy()
    g = pred[C.GRUPO].to_numpy()
    alertar = pred["decision"].eq(C.DECISION_POSITIVA).to_numpy()
    techo = D.techo_p3(y, g)
    out = {
        "ap": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        "p_at_3": tracking.precision_at_k(y, p, g),
        "techo_p3": techo,
        "tasa_positivos": y.mean(),
        # con la decisión que recibió el investigador, no con el umbral: con el respaldo activo la
        # decisión la toma la regla de negocio y el umbral del modelo no aplica
        "recall": (alertar & (y == 1)).sum() / max(y.sum(), 1),
    }
    out["p_at_3_rel"] = out["p_at_3"] / techo if techo > 0 else np.nan
    out["ap_se"] = D.error_estandar(y, p, g, "ap") if se_boot else np.nan
    se3 = D.error_estandar(y, p, g, "p_at_3", n_boot=100) if se_boot else np.nan
    out["p_at_3_se"] = se3
    out["p_at_3_rel_se"] = se3 / techo if techo > 0 else np.nan
    c = costo(y, alertar)
    out |= {"costo_usd": c["costo_usd"], "costo_fp_usd": c["costo_fp_usd"], "costo_fn_usd": c["costo_fn_usd"],
            "costo_por_publicacion_usd": c["costo_usd"] / max(pd.Series(g).nunique(), 1),
            "costo_no_hacer_nada_usd": float(y.sum() * C.COSTO_FN_USD)}
    return out


# ---------------------------------------------------------------- datos


def datos(feats: pd.DataFrame, referencia: dict) -> list[tuple[str, str, float]]:
    """(métrica, feature, valor): % de faltantes, % fuera del rango de train (p0.1–p99.9),
    % de categorías no vistas, y `feature_no_monitoreada` = 1 si una feature de la referencia no
    se pudo calcular en el lote (p. ej. el coseno sin embeddings)."""
    out = []
    for col, info in referencia["numericas"].items():
        if col not in feats:
            out.append(("feature_no_monitoreada", col, 1.0))
            continue
        x = pd.to_numeric(feats[col], errors="coerce")
        out.append(("pct_faltantes", col, x.isna().mean()))
        lo, hi = info["rango"]
        if lo is not None and not info.get("discreta"):
            v = x.dropna()
            out.append(("pct_fuera_de_rango", col, ((v < lo) | (v > hi)).mean() if len(v) else np.nan))
    for col, info in referencia["categoricas"].items():
        if col not in feats:
            out.append(("feature_no_monitoreada", col, 1.0))
            continue
        x = feats[col]
        out.append(("pct_faltantes", col, x.isna().mean()))
        v = x.dropna().astype(str)
        out.append(("pct_categorias_no_vistas", col, (~v.isin(set(info["frecuencias"]))).mean() if len(v) else np.nan))
    return out


# ---------------------------------------------------------------- todo junto


def medir_lote(lote_id: str, pred: pd.DataFrame, feats: pd.DataFrame, referencia: dict,
               prob_referencia: pd.Series | None = None) -> pd.DataFrame:
    """Lo que se puede medir el día en que se puntúa el lote (sin target): sistema, distribución de
    las predicciones, datos y deriva. El desempeño se agrega aparte, un lote después
    (`filas_desempeno`)."""
    out = filas(lote_id, "sistema", sistema(pred))
    out += filas(lote_id, "modelo", distribucion(pred, prob_referencia))
    for metrica, feature, valor in datos(feats, referencia):
        out += filas(lote_id, "datos", {metrica: valor}, feature)
    grupos = pred[C.GRUPO].to_numpy() if C.GRUPO in pred and len(pred) == len(feats) else None
    for _, r in D.pruebas(referencia, feats, grupos).iterrows():
        out += filas(lote_id, "deriva", {"psi": r["psi"], "psi_nulo": r["psi_nulo"], "p_valor": r["p_valor"]},
                     r["feature"])
    return pd.DataFrame(out, columns=COLUMNAS)


def filas_desempeno(lote_id: str, pred_etiquetadas: pd.DataFrame) -> pd.DataFrame:
    """Desempeño de un lote cuyo target ya llegó, con el lote_id de ESE lote."""
    d = desempeno(pred_etiquetadas, pred_etiquetadas[C.TARGET])
    return pd.DataFrame(filas(lote_id, "modelo", d), columns=COLUMNAS)
