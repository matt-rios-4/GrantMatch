"""Rol 3. Monitoreo de un lote: lo que corre kestra/monitoreo.yml después de cada lote.

    python -m monitoreo.correr --lote 2025-03
    python -m monitoreo.correr --lote 2025-13D --cierre   # además evalúa el target del propio lote

Pasos:
1. Features del lote recién puntuado → datos y deriva contra la referencia (último año de train).
2. Sistema y distribución de sus predicciones, más el PSI de las predicciones contra el primer lote.
3. El target del lote ANTERIOR ya llegó → AP, p@3 y costo de ese lote.
4. Reglas de alerta → PROD.MONITOREO, PROD.ALERTAS y el log.
5. Un JSON con el resumen para que Kestra decida si dispara reentrenamiento.yml (con período de espera).

`procesar_lote` es la lógica pura, sin leer ni escribir; el notebook 07 la usa con `simular` para
analizar sin tocar las tablas de producción.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src import contrato as C

from monitoreo import alertas as A
from monitoreo import almacen as S
from monitoreo import deriva as D
from monitoreo import metricas as M

log = logging.getLogger("grantmatch.monitoreo")

ORDEN = C.LOTES + [C.LOTE_DERIVA]
LOTE_REFERENCIA_PRED = C.LOTES[0]   # las probabilidades del primer lote son la referencia de psi_prediccion
DESEMPENO = ["ap", "ap_se", "p_at_3", "p_at_3_se", "p_at_3_rel", "p_at_3_rel_se", "techo_p3", "tasa_positivos",
             "recall", "costo_usd", "costo_fp_usd", "costo_fn_usd", "costo_por_publicacion_usd",
             "costo_no_hacer_nada_usd"]


def lote_anterior(lote_id: str, orden: list[str] = ORDEN) -> str | None:
    """El lote cuyo target llega con `lote_id` (RETRASO_TARGET_LOTES = 1)."""
    if lote_id not in orden:
        return None
    i = orden.index(lote_id) - C.RETRASO_TARGET_LOTES
    return orden[i] if i >= 0 else None


def fecha_de_lote(lote_id: str, orden: list[str] = ORDEN) -> pd.Timestamp:
    """Primer día del mes del lote (igual que `src.lotes.fecha_de_lote` del Rol 1)."""
    return pd.Timestamp(C.ANIO_TEST, 1, 1) + pd.DateOffset(months=orden.index(lote_id))


def reloj(lote_id: str, cierre: bool = False, orden: list[str] = ORDEN) -> pd.Timestamp:
    """La fecha "de hoy" de la simulación al procesar `lote_id`: la del lote. Con `cierre` el reloj se
    adelanta RETRASO_TARGET_LOTES meses (el fin de la simulación), que es cuando llega el target del último
    lote: por eso solo el último lote (o el alterado) se evalúa a sí mismo."""
    return fecha_de_lote(lote_id, orden) + (pd.DateOffset(months=C.RETRASO_TARGET_LOTES) if cierre else pd.DateOffset(0))


def unir_target(pred: pd.DataFrame, lote: pd.DataFrame, evaluacion: pd.DataFrame | None = None,
                hoy: pd.Timestamp | None = None) -> pd.DataFrame:
    """Predicciones unidas a su label, solo si el target ya llegó a la fecha `hoy`.

    El label sale de PROD.EVALUACION (la que llena el Rol 1 cuando el reloj alcanza
    `fecha_target_disponible`); si esa tabla no tiene el lote (p. ej. el cierre, que Kestra monitorea antes
    de que el Rol 1 una el último target) se toma de PROD.LOTES. En ambos casos se exige
    `fecha_target_disponible <= hoy`: nunca se usa un label del futuro. Si no, devuelve vacío.
    """
    if pred.empty or lote.empty:
        return pd.DataFrame()
    base = pred.drop(columns=[C.TARGET, "fecha_target_disponible"], errors="ignore")
    if evaluacion is not None and not evaluacion.empty:
        df = base.merge(evaluacion[["id_prediccion", C.TARGET, "fecha_target_disponible"]], on="id_prediccion")
    else:
        if "fecha_target_disponible" not in lote:
            raise ValueError("PROD.LOTES no trae fecha_target_disponible: no se puede validar el horizonte")
        df = base.merge(lote[C.LLAVES + [C.TARGET, "fecha_target_disponible"]], on=C.LLAVES)
    if hoy is not None and len(df) and (pd.to_datetime(df["fecha_target_disponible"]) > hoy).any():
        log.warning("El target de %s llega el %s, después de la fecha de la simulación (%s): no se evalúa todavía.",
                    df["lote_id"].iloc[0], pd.to_datetime(df["fecha_target_disponible"]).max().date(), hoy.date())
        return pd.DataFrame()
    return df.drop(columns="fecha_target_disponible")


def procesar_lote(lote_id: str, lote: pd.DataFrame, pred: pd.DataFrame, ref: dict,
                  etiquetadas: dict[str, pd.DataFrame], hist_mon: pd.DataFrame, hist_al: pd.DataFrame,
                  prob_referencia: pd.Series | None = None, orden: list[str] = ORDEN):
    """Lógica pura de un lote: devuelve (filas de MONITOREO, alertas nuevas, resumen)."""
    feats = D.features(lote)
    mon = M.medir_lote(lote_id, pred, feats, ref, prob_referencia)
    for ev, df in etiquetadas.items():
        if not df.empty:
            mon = pd.concat([mon, M.filas_desempeno(ev, df)], ignore_index=True)
    evaluados = [ev for ev, df in etiquetadas.items() if not df.empty]

    # historial sin las filas que este lote reemplaza (idempotencia), más las nuevas
    base = hist_mon
    if not base.empty:
        quitar = base["lote_id"] == lote_id
        for ev in evaluados:
            quitar |= (base["lote_id"] == ev) & base["metrica"].isin(DESEMPENO)
        base = base[~quitar]
    hist = pd.concat([base, mon], ignore_index=True) if not base.empty else mon
    hist = A.marcar(hist, ref, orden)
    mon = hist.iloc[len(hist) - len(mon):].reset_index(drop=True)

    nuevas = A.evaluar(hist, lote_id, orden, ref)
    for ev in evaluados:
        if ev != lote_id:
            de_ev = A.evaluar(hist, ev, orden, ref)
            de_ev = de_ev[de_ev["metrica"].isin(DESEMPENO)]
            if len(de_ev):
                nuevas = pd.concat([nuevas, de_ev], ignore_index=True) if len(nuevas) else de_ev

    hist_al_previo = hist_al
    if not hist_al.empty:
        hist_al_previo = hist_al[hist_al["lote_id"] != lote_id]
    reentrenar = A.debe_reentrenar(nuevas, hist_al_previo, lote_id, orden)
    deriva_datos = bool(nuevas["metrica"].str.startswith("psi[").any()) if len(nuevas) else False
    cae = None
    if evaluados:
        cae = bool(nuevas["reentrenar"].astype(bool).any()) if len(nuevas) else False
    diag, accion = D.diagnostico(deriva_datos, cae)
    motivo = None
    if len(nuevas) and nuevas["reentrenar"].astype(bool).any():
        motivo = "; ".join(sorted(nuevas.loc[nuevas["reentrenar"].astype(bool), "metrica"].unique()))
    resumen = {"lote_id": lote_id, "lotes_evaluados": evaluados, "alertas": int(len(nuevas)),
               "reentrenar": bool(reentrenar), "motivo": motivo,
               "coseno_monitoreado": not feats.attrs.get("sin_coseno", False),
               "diagnostico": diag, "accion": accion}
    return mon, nuevas, resumen


def _reemplazos(lote_id: str, evaluados: list[str]):
    return [(lote_id, None)] + [(ev, DESEMPENO) for ev in evaluados if ev != lote_id]


def correr(lote_id: str, cierre: bool = False) -> dict:
    """Un lote contra el almacén (Snowflake PROD.* o archivos locales)."""
    ref = D.cargar_referencia()
    lote = S.leer(C.TABLA_LOTES, [lote_id])
    pred = S.leer(C.TABLA_PREDICCIONES, [lote_id])
    if lote.empty or pred.empty:
        raise SystemExit(f"El lote {lote_id} no tiene filas en LOTES o PREDICCIONES: ¿corrió produccion_lotes?")
    previo = lote_anterior(lote_id)
    a_evaluar = [x for x in [previo] + ([lote_id] if cierre else []) if x]
    hoy = reloj(lote_id, cierre)
    etiquetadas = {ev: unir_target(S.leer(C.TABLA_PREDICCIONES, [ev]), S.leer(C.TABLA_LOTES, [ev]),
                                   S.leer(S.TABLA_EVALUACION, [ev]), hoy)
                   for ev in a_evaluar}
    prob_ref = None
    if lote_id != LOTE_REFERENCIA_PRED:
        p0 = S.leer(C.TABLA_PREDICCIONES, [LOTE_REFERENCIA_PRED])
        prob_ref = p0["probabilidad"] if not p0.empty else None

    mon, nuevas, resumen = procesar_lote(lote_id, lote, pred, ref, etiquetadas,
                                         S.leer(C.TABLA_MONITOREO), S.leer(C.TABLA_ALERTAS), prob_ref)
    reemplazar = _reemplazos(lote_id, resumen["lotes_evaluados"])
    S.escribir(mon, C.TABLA_MONITOREO, reemplazar)
    S.escribir(nuevas[A.COLUMNAS] if len(nuevas) else pd.DataFrame(columns=A.COLUMNAS), C.TABLA_ALERTAS, reemplazar)
    A.emitir(nuevas)
    if not resumen["coseno_monitoreado"]:
        log.error("coseno_embeddings no se monitoreó en %s.", lote_id)
    return resumen


def simular(lotes: pd.DataFrame, pred: pd.DataFrame, ref: dict, orden: list[str] = ORDEN,
            evaluacion: pd.DataFrame | None = None):
    """Todos los lotes en memoria, en orden, sin escribir nada: para el notebook 07 y las pruebas.
    Devuelve (MONITOREO, ALERTAS, resúmenes) como quedarían en las tablas. `evaluacion` es PROD.EVALUACION
    (si no, el label sale de `lotes`); el último lote se procesa con `cierre` (reloj adelantado)."""
    mon = pd.DataFrame(columns=M.COLUMNAS)
    al = pd.DataFrame(columns=A.COLUMNAS + ["regla", "reentrenar"])
    resumenes = []
    presentes = [x for x in orden if x in set(lotes["lote_id"])]
    p_ref = pred.loc[pred["lote_id"] == LOTE_REFERENCIA_PRED, "probabilidad"]
    for lote_id in presentes:
        a_evaluar = [x for x in [lote_anterior(lote_id, presentes)] + ([lote_id] if lote_id == presentes[-1] else []) if x]
        hoy = reloj(lote_id, lote_id == presentes[-1])
        etiquetadas = {ev: unir_target(pred[pred["lote_id"] == ev], lotes[lotes["lote_id"] == ev],
                                       None if evaluacion is None else evaluacion[evaluacion["lote_id"] == ev], hoy)
                       for ev in a_evaluar}
        m, nuevas, r = procesar_lote(lote_id, lotes[lotes["lote_id"] == lote_id].reset_index(drop=True),
                                     pred[pred["lote_id"] == lote_id].reset_index(drop=True), ref, etiquetadas,
                                     mon, al, p_ref if lote_id != LOTE_REFERENCIA_PRED else None, presentes)
        quitar = mon["lote_id"] == lote_id
        for ev in r["lotes_evaluados"]:
            quitar |= (mon["lote_id"] == ev) & mon["metrica"].isin(DESEMPENO)
        mon = pd.concat([mon[~quitar], m], ignore_index=True) if len(mon) else m
        if len(nuevas):
            al = pd.concat([al, nuevas], ignore_index=True) if len(al) else nuevas
        resumenes.append(r)
    return mon, al, resumenes


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lote", required=True, help="lote_id recién puntuado, p. ej. 2025-03")
    ap.add_argument("--cierre", action="store_true", help="evaluar también el target del propio lote")
    ap.add_argument("--salida", default="resumen_monitoreo.json")
    args = ap.parse_args(argv)
    resumen = correr(args.lote, args.cierre)
    Path(args.salida).write_text(json.dumps(resumen, ensure_ascii=False, indent=1))
    log.info("Resumen: %s", resumen)
    print("::" + json.dumps({"outputs": resumen}, ensure_ascii=False) + "::", flush=True)  # outputs de Kestra


if __name__ == "__main__":
    main()
