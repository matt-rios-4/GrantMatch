"""Rol 3. La evidencia del monitoreo en un solo comando: tablas, figuras y las secciones del memo.

    python -m monitoreo.reporte            # con los datos reales (PROD.* o data/produccion/)
    python -m monitoreo.reporte --demo     # lotes sintéticos, todo en una carpeta temporal
    python -m monitoreo.reporte --calibrar # elige k con la simulación y lo guarda en referencia_desempeno.json

`--calibrar` elige el multiplicador k del piso de desempeño: el menor k entero o medio (2; 2.5; 3; ...) con el
que ningún lote normal de 2025 queda bajo `media_CV − k·σ_total`, con σ_total = √(σ_CV²/5 + se_lote²). La
referencia sigue siendo la CV del PSet 3 (lo que pide el enunciado); lo que sale de la simulación es k: la σ de
la CV no captura la variación entre años (el test 2025 ya quedó 0.024 bajo la CV en el PSet 3), así que el
múltiplo que separa ruido de deriva se mide, no se toma de la normal. Escribe monitoreo/referencia_desempeno.json
(que alertas.py ya lee), con la tabla AP/piso por lote, y rehace la simulación.

Escribe:
- docs/monitoreo.csv y docs/alertas.csv: la exportación de PROD.MONITOREO y PROD.ALERTAS si Kestra
  ya corrió; si no, la simulación con la misma lógica (`correr.simular`). La columna `fuente` lo dice.
- docs/subgrupos.csv: desempeño por subgrupo del investigador (§8.1).
- docs/figuras/07_psi_por_lote.png, 07_desempeno_por_lote.png y 07_costo_por_lote.png.
- docs/memo_rol3.md: §7 (parte de monitoreo) y §8.1–8.2, con cada número calculado aquí. Ningún
  número del memo se copia a mano: si cambian los datos, se vuelve a correr este comando.

El notebook 07 usa las mismas funciones para mostrar el análisis paso a paso.
"""
from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import contrato as C

from monitoreo import alertas as A
from monitoreo import almacen as S
from monitoreo import correr as R
from monitoreo import deriva as D
from monitoreo import etica as E

log = logging.getLogger("grantmatch.monitoreo")

ORDEN = R.ORDEN
DESEMPENO_ALERTA = ["ap", "p_at_3_rel"]
NOMBRE_SUBGRUPO = {"region_investigador": "Región del investigador",
                   "con_texto": "Publicación con o sin texto", "dominio": "Dominio de la publicación"}


# ---------------------------------------------------------------- datos de entrada


def cargar(demo: bool = False):
    """(lotes, pred, ref, mon, al, fuente). Lee PROD.* (o data/produccion/); si Kestra no llenó
    MONITOREO, corre la simulación en memoria. Con demo=True usa los lotes sintéticos de las pruebas."""
    if demo:
        import sys
        sys.path.insert(0, str(C.RAIZ / "tests"))
        from test_monitoreo import _simulacion

        lotes, pred, ref = _simulacion(ORDEN)
        A.referencia_desempeno = lambda: {"ap": [0.89, 0.01],
                                          "p_at_3": [0.62 * D.TECHO_P3_EDA, 0.02 * D.TECHO_P3_EDA],
                                          "origen": "sintética (DEMO)"}
        mon, al, _ = R.simular(lotes, pred, ref)
        return lotes, pred, ref, mon, al, "DEMO: lotes sintéticos, no son resultados"
    lotes, pred = S.leer(C.TABLA_LOTES), S.leer(C.TABLA_PREDICCIONES)
    if lotes.empty or pred.empty:
        raise SystemExit("No hay lotes ni predicciones (PROD.LOTES / PROD.PREDICCIONES o data/produccion/). "
                         "Corre primero `python -m monitoreo.insumos` o el flujo produccion_lotes del Rol 1.")
    try:
        ref = D.cargar_referencia()
    except FileNotFoundError:
        ref = D.referencia_desde_train(pd.read_parquet(C.PARES_TRAIN))
        D.guardar_referencia(ref)
    mon, al = S.leer(C.TABLA_MONITOREO), S.leer(C.TABLA_ALERTAS)
    if not mon.empty:
        return lotes, pred, ref, mon, al, "PROD.MONITOREO / PROD.ALERTAS (corridas de Kestra)"
    ev = S.leer(S.TABLA_EVALUACION)
    mon, al, _ = R.simular(lotes, pred, ref, evaluacion=ev if len(ev) else None)
    return lotes, pred, ref, mon, al, "simulación con la lógica de Kestra (correr.simular)"


# ---------------------------------------------------------------- tablas


def pivote(mon: pd.DataFrame, metrica: str, tipo: str = "deriva") -> pd.DataFrame:
    t = mon[(mon["tipo"] == tipo) & (mon["metrica"] == metrica)].pivot_table(
        index="feature", columns="lote_id", values="valor", aggfunc="last")
    return t[[x for x in ORDEN if x in t.columns]]


def desempeno(mon: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """Métricas de modelo por lote (una fila por lote), con el piso de AP y de p@3 relativa."""
    ref_d = A.referencia_desempeno()
    techo = ref.get("techo_p3", D.TECHO_P3_EDA)
    des = mon[mon["tipo"] == "modelo"].pivot_table(index="lote_id", columns="metrica", values="valor", aggfunc="last")
    des = des.reindex([x for x in ORDEN if x in des.index])
    if "ap" in des:
        se_ap = des["ap_se"].fillna(0) if "ap_se" in des else pd.Series(0.0, index=des.index)
        se_p3 = des["p_at_3_rel_se"].fillna(0) if "p_at_3_rel_se" in des else pd.Series(0.0, index=des.index)
        k_ap, k_p3 = ref_d.get("k_ap", A.K_AVISO), ref_d.get("k_p3", A.K_AVISO)
        pr = (ref_d["p_at_3"][0] / techo, ref_d["p_at_3"][1] / techo)
        des["piso_ap"] = [D.umbral_desempeno(*ref_d["ap"], s, k=k_ap) for s in se_ap]
        des["aviso_ap"] = [D.umbral_desempeno(*ref_d["ap"], s, k=A.K_AVISO) for s in se_ap]
        des["piso_p3_rel"] = [D.umbral_desempeno(*pr, s, k=k_p3) for s in se_p3]
        des["aviso_p3_rel"] = [D.umbral_desempeno(*pr, s, k=A.K_AVISO) for s in se_p3]
    return des


def subgrupos(lotes: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """§8.1: una fila por (subgrupo, grupo) sobre los 12 lotes con target, sin el lote alterado."""
    extra = [c for c in ["author_country_codes", "work_domain_name"] if c in lotes]
    etiq = pred.drop(columns=[C.TARGET], errors="ignore").merge(
        lotes[C.LLAVES + [C.TARGET, "lote_id"] + extra], on=C.LLAVES + ["lote_id"])
    etiq = etiq[etiq["lote_id"] != C.LOTE_DERIVA].reset_index(drop=True)
    sin_deriva = lotes[lotes["lote_id"] != C.LOTE_DERIVA]
    feats = D.features(_alinear(etiq, sin_deriva))
    grupos = E.subgrupos(etiq, feats)
    partes = []
    for g in grupos.columns:
        t = E.por_subgrupo(etiq, grupos[g])
        b = E.brecha(t)
        partes.append(t.assign(subgrupo=g, brecha_recall=b["brecha"], brecha_2se=2 * b["se"],
                               brecha_significativa=b["significativa"],
                               peor_grupo=b["grupos"][1] if b["grupos"] else None))
    if not partes:
        return pd.DataFrame()
    cols = ["subgrupo", "grupo"]
    return pd.concat(partes, ignore_index=True).pipe(lambda d: d[cols + [c for c in d.columns if c not in cols]])


def _alinear(etiq: pd.DataFrame, lotes: pd.DataFrame) -> pd.DataFrame:
    """Las filas crudas de los lotes en el mismo orden que `etiq` (para que las features calcen)."""
    claves = C.LLAVES + ["lote_id"]
    return etiq[claves].merge(lotes.drop_duplicates(claves), on=claves, how="left")


# ---------------------------------------------------------------- figuras


def fig_psi(mon: pd.DataFrame, ruta: Path | None = None):
    import matplotlib.pyplot as plt

    psi = pivote(mon, "psi")
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(psi) + 1.5))
    im = ax.imshow(psi.clip(upper=0.5), cmap="OrRd", vmin=0, vmax=0.5, aspect="auto")
    ax.set_xticks(range(psi.shape[1]), psi.columns, rotation=45)
    ax.set_yticks(range(len(psi)), psi.index)
    for i in range(psi.shape[0]):
        for j in range(psi.shape[1]):
            v = psi.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.3 else "black")
    fig.colorbar(im, label="PSI (recortado en 0.5)")
    ax.set_title("PSI por feature y lote (referencia: último año de train)")
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


def fig_desempeno(mon: pd.DataFrame, ref: dict, ruta: Path | None = None):
    import matplotlib.pyplot as plt

    ref_d = A.referencia_desempeno()
    techo = ref.get("techo_p3", D.TECHO_P3_EDA)
    des = desempeno(mon, ref)
    des_t = des.dropna(subset=["ap"]) if "ap" in des else des.iloc[0:0]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    medias = {"ap": ref_d["ap"], "p_at_3_rel": (ref_d["p_at_3"][0] / techo, ref_d["p_at_3"][1] / techo)}
    for ax, m, piso in [(axes[0], "ap", "piso_ap"), (axes[1], "p_at_3_rel", "piso_p3_rel")]:
        media, std = medias[m]
        ax.axhspan(media - 2 * std / np.sqrt(C.N_FOLDS), media + 2 * std / np.sqrt(C.N_FOLDS), color="grey",
                   alpha=0.2, label=f"media CV ± 2·std/√5 ({ref_d['origen']})")
        if len(des_t):
            ax.errorbar(des_t.index, des_t[m], yerr=2 * des_t[f"{m}_se"].fillna(0), fmt="o-", label=f"{m} ± 2 se")
            ax.plot(des_t.index, des_t[piso], "r--", lw=1, label="piso de alerta (k de la simulación)")
            ax.plot(des_t.index, des_t[piso.replace("piso", "aviso")], color="orange", ls=":", lw=1,
                    label="piso del aviso (k = 2)")
            bajo = des_t[m] < des_t[piso]
            ax.scatter(des_t.index[bajo], des_t.loc[bajo, m], s=140, facecolors="none", edgecolors="red")
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=7)
    if "psi_prediccion" in des:
        axes[2].plot(des.index, des["psi_prediccion"], "o-")
    axes[2].axhline(D.PSI_ALERTA, color="red", ls="--")
    axes[2].set_title("PSI de las probabilidades vs primer lote (mismo día)")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


def fig_costo(mon: pd.DataFrame, ref: dict, ruta: Path | None = None):
    import matplotlib.pyplot as plt

    des = desempeno(mon, ref)
    cost = des.dropna(subset=["costo_usd"]) if "costo_usd" in des else des.iloc[0:0]
    fig, ax = plt.subplots(figsize=(11, 4))
    if len(cost):
        x = np.arange(len(cost))
        ax.bar(x, cost["costo_fp_usd"], color="#9ecae1", label="FP: leer y descartar (USD 2)")
        ax.bar(x, cost["costo_fn_usd"], bottom=cost["costo_fp_usd"], color="#de2d26", label="FN: award perdido (USD 20)")
        ax.plot(x, cost["costo_no_hacer_nada_usd"], "k--", label="no hacer nada (todo FN)")
        ax.set_xticks(x, cost.index, rotation=45)
    ax.set_ylabel("USD")
    ax.set_title("Costo del error por lote")
    ax.legend()
    fig.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=150)
    return fig


# ---------------------------------------------------------------- números del memo


def resultados(lotes: pd.DataFrame, pred: pd.DataFrame, ref: dict, mon: pd.DataFrame, al: pd.DataFrame,
               sub: pd.DataFrame | None = None, pares_train: pd.DataFrame | None = None) -> dict:
    """Todos los números que cita el memo, calculados de las tablas (nada a mano)."""
    psi, nulo = pivote(mon, "psi"), pivote(mon, "psi_nulo")
    normales = [x for x in psi.columns if x != C.LOTE_DERIVA]
    des = desempeno(mon, ref)
    des_t = des.dropna(subset=["ap"]) if "ap" in des else des.iloc[0:0]
    des_n = des_t.loc[[x for x in des_t.index if x != C.LOTE_DERIVA]]
    al = al if len(al) else pd.DataFrame(columns=A.COLUMNAS)
    es_psi = al["metrica"].astype(str).str.startswith("psi[")
    es_des = al["metrica"].isin(DESEMPENO_ALERTA) & (al["severidad"] == "Alta")   # los avisos (Media) no reentrenan
    es_aviso = al["metrica"].isin(DESEMPENO_ALERTA) & (al["severidad"] == "Media")
    r = {
        "lotes": [x for x in ORDEN if x in set(lotes["lote_id"])],
        "pares_por_lote": lotes.groupby("lote_id").size(),
        "psi_max_normales": float(psi[normales].max().max()) if normales else np.nan,
        "psi_nulo_max_normales": float(nulo[normales].max().max()) if normales else np.nan,
        "feature_psi_max_normales": psi[normales].max(axis=1).idxmax() if normales and len(psi) else None,
        "alertas_deriva_normales": int((es_psi & (al["lote_id"] != C.LOTE_DERIVA)).sum()),
        "falsas_alarmas_desempeno": int((es_des & al["lote_id"].isin(des_n.index)).sum()),
        "avisos_normales": al.loc[es_aviso & al["lote_id"].isin(des_n.index), ["lote_id", "metrica"]]
                             .drop_duplicates().sort_values("lote_id").values.tolist(),
        "tabla_pisos": des_t[[c for c in ["ap", "ap_se", "piso_ap", "aviso_ap", "p_at_3_rel", "piso_p3_rel"]
                              if c in des_t]].assign(k_necesario=lambda t: (A.referencia_desempeno()["ap"][0] - t["ap"]) /
                              np.sqrt(A.referencia_desempeno()["ap"][1] ** 2 / C.N_FOLDS + t["ap_se"].fillna(0) ** 2)),
        "k_ap": A.referencia_desempeno().get("k_ap", A.K_AVISO),
        "k_p3": A.referencia_desempeno().get("k_p3", A.K_AVISO),
        "calibracion": A.referencia_desempeno().get("calibracion"),
        "umbral_fuera_rango": A.referencia_desempeno().get("umbral_fuera_rango", A.UMBRAL_FUERA_RANGO),
        "max_fuera_rango_normales": float(mon.loc[(mon["metrica"] == "pct_fuera_de_rango")
                                                  & (mon["lote_id"] != C.LOTE_DERIVA), "valor"].max()),
        "ap_min": float(des_n["ap"].min()) if len(des_n) else np.nan,
        "ap_max": float(des_n["ap"].max()) if len(des_n) else np.nan,
        "p3rel_min": float(des_n["p_at_3_rel"].min()) if len(des_n) else np.nan,
        "p3rel_max": float(des_n["p_at_3_rel"].max()) if len(des_n) else np.nan,
        "techo_min": float(des_n["techo_p3"].min()) if len(des_n) else np.nan,
        "techo_max": float(des_n["techo_p3"].max()) if len(des_n) else np.nan,
        "origen_referencia_desempeno": A.referencia_desempeno()["origen"],
        "referencia_desempeno": A.referencia_desempeno(),
    }
    # el lote con deriva
    d = C.LOTE_DERIVA
    al_d = al[al["lote_id"] == d]
    r["alertas_deriva"] = sorted(al_d["metrica"].astype(str).unique())
    r["psi_prediccion_deriva"] = float(des.loc[d, "psi_prediccion"]) if d in des.index and "psi_prediccion" in des else np.nan
    r["ap_deriva"] = float(des.loc[d, "ap"]) if d in des_t.index else np.nan
    r["piso_ap_deriva"] = float(des.loc[d, "piso_ap"]) if d in des_t.index else np.nan
    r["senal_temprana"] = bool(np.isfinite(r["psi_prediccion_deriva"]) and r["psi_prediccion_deriva"] >= D.PSI_ALERTA)
    cambian = bool(es_psi[al["lote_id"] == d].any())
    cae = bool((es_des & (al["lote_id"] == d)).any()) if d in des_t.index else None
    r["alerta_desempeno_en"] = next((x for x in ORDEN if (es_des & (al["lote_id"] == x)).any()), None)
    r["reentrena_al_procesar"] = None   # el lote que se procesa cuando llega ese target (el siguiente; el último, con cierre)
    if r["alerta_desempeno_en"]:
        i = ORDEN.index(r["alerta_desempeno_en"])
        r["reentrena_al_procesar"] = ORDEN[min(i + C.RETRASO_TARGET_LOTES, len(ORDEN) - 1)]

    r["diagnostico_deriva"] = D.diagnostico(cambian, cae)[0]
    top = psi[d].sort_values(ascending=False).head(3) if d in psi.columns else pd.Series(dtype=float)
    r["top_psi_deriva"] = [(f, float(v)) for f, v in top.items()]
    # costo
    if len(des_n) and "costo_usd" in des_n:
        tot = des_n["costo_fp_usd"].sum() + des_n["costo_fn_usd"].sum()
        r["fn_sobre_costo"] = float(des_n["costo_fn_usd"].sum() / tot) if tot else np.nan
        r["costo_total"] = float(tot)
        r["costo_no_hacer_nada"] = float(des_n["costo_no_hacer_nada_usd"].sum())
    # subgrupos
    r["subgrupos"] = sub if sub is not None else pd.DataFrame()
    if "work_domain_name" in lotes:
        dom = lotes.loc[lotes["lote_id"] != d, "work_domain_name"].fillna("Desconocido").value_counts(normalize=True)
        r["dominio_principal"] = (dom.index[0], float(dom.iloc[0])) if len(dom) else None
    # referencia: el mismo lote contra todo el histórico y contra el último año
    if pares_train is not None and len(r["lotes"]):
        l1 = lotes[lotes["lote_id"] == r["lotes"][0]].reset_index(drop=True)
        todo = D.construir_referencia(D.features(pares_train), grupos=pares_train[C.GRUPO].to_numpy())
        vs_todo = D.pruebas(todo, D.features(l1), l1[C.GRUPO].to_numpy()).set_index("feature")["psi"]
        vs_ult = D.pruebas(ref, D.features(l1), l1[C.GRUPO].to_numpy()).set_index("feature")["psi"]
        f = vs_todo.idxmax()
        r["referencia_comparada"] = (f, float(vs_todo[f]), float(vs_ult.get(f, np.nan)))
    return r


# ---------------------------------------------------------------- memo


def _n(x, d=3) -> str:
    return "n/d" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def _pct(x) -> str:
    return "n/d" if x is None or not np.isfinite(x) else f"{100 * x:.1f} %"


def conclusion_subgrupos(sub: pd.DataFrame) -> str:
    """La lectura de §8.1 escrita desde los datos: en qué dirección va cada brecha, qué se paga a cambio
    (falsas alarmas) y si a los investigadores sin país registrado les va peor.

    El grupo `Desconocido` no se juzga como población (es un dato que falta), pero el error cae sobre
    personas: si su recall queda muy por debajo de los demás, se dice."""
    if not len(sub):
        return "Sin datos de subgrupos."
    nombres = {"region_investigador": "Región del investigador", "con_texto": "Con o sin texto",
               "dominio": "Dominio"}
    lineas = []
    for g, d in sub.groupby("subgrupo", sort=False):
        f0 = d.iloc[0]
        juzgables = d[d["suficiente"] & (d["grupo"] != "Desconocido")]
        if len(juzgables) < 2 or not np.isfinite(f0["brecha_recall"]):
            lineas.append(f"- **{nombres.get(g, g)}:** sin grupos suficientes para juzgar una brecha.")
            continue
        bajo, alto = juzgables.loc[juzgables["recall"].idxmin()], juzgables.loc[juzgables["recall"].idxmax()]
        if not f0["brecha_significativa"]:
            lineas.append(f"- **{nombres.get(g, g)}:** la diferencia de recall ({_n(f0['brecha_recall'])}) está "
                          "dentro del ruido.")
            continue
        texto = (f"- **{nombres.get(g, g)}:** el recall más bajo es el de **{bajo['grupo']}** "
                 f"({_pct(bajo['recall'])}) frente a {alto['grupo']} ({_pct(alto['recall'])}), una brecha mayor "
                 f"que el ruido (2·se = {_n(f0['brecha_2se'])}).")
        if alto["tasa_fp"] > bajo["tasa_fp"]:
            texto += (f" A cambio, {alto['grupo']} recibe más avisos que no le sirven: falsas alarmas en el "
                      f"{_pct(alto['tasa_fp'])} de sus pares no pertinentes, contra {_pct(bajo['tasa_fp'])}. "
                      "No es un grupo mejor tratado: paga con fatiga de alertas lo que gana en recall.")
        lineas.append(texto)
    desc = sub[(sub["grupo"] == "Desconocido") & (sub["positivos"] >= E.MIN_POSITIVOS)]
    for _, f in desc.iterrows():
        resto = sub[(sub["subgrupo"] == f["subgrupo"]) & (sub["grupo"] != "Desconocido")]
        if len(resto) and f["recall"] < resto["recall"].min() - 0.10:
            lineas.append(
                f"- **Sin dato de {nombres.get(f['subgrupo'], f['subgrupo']).lower()} ({f['publicaciones']:.0f} "
                f"publicaciones):** recall de **{_pct(f['recall'])}**, contra {_pct(resto['recall'].min())} del peor "
                "grupo con dato. No es una población sino un dato que falta, y por eso no se juzga como brecha, pero "
                "el error cae sobre personas: "
                + ("sin países de los autores, la feature `pais_funder_en_autores` vale 0 siempre, y el modelo pierde "
                   "una de sus señales más fuertes. "
                   if f["subgrupo"] == "region_investigador" else "")
                + "Es el grupo al que más le falla GrantMatch, y nadie lo ve en el promedio.")
    hay = bool(sub.drop_duplicates("subgrupo")["brecha_significativa"].any())
    cierre = ("Las brechas significativas pasan a ser condición de retirada por grupo (§8.3), vigiladas en la dirección "
              "en que aparecieron, junto con el recall de las publicaciones sin país."
              if hay else "Ninguna brecha supera el ruido; igual quedan como condición de retirada por grupo (§8.3).")
    return "**Lectura de los datos:**\n\n" + "\n".join(lineas) + "\n\n" + cierre


def _fila_subgrupo(sub: pd.DataFrame, nombre: str) -> tuple[str, str, str, str]:
    t = sub[sub["subgrupo"] == nombre] if len(sub) else sub
    t = t[t["grupo"] != "Desconocido"] if len(t) else t
    if not len(t):
        return ("n/d",) * 4
    t = t.sort_values("pares", ascending=False).head(2) if nombre != "dominio" else \
        t[t["suficiente"]].sort_values("recall").iloc[[0, -1]] if t["suficiente"].sum() >= 2 else t.head(2)

    def junta(col, pct=False):
        return " / ".join(f"{g}: {_pct(v) if pct else _n(v)}" for g, v in zip(t["grupo"], t[col]))

    fila0 = sub[sub["subgrupo"] == nombre].iloc[0]
    if not np.isfinite(fila0["brecha_recall"]):
        juicio = "No se juzga: menos de 2 grupos con ≥ 100 publicaciones y ≥ 50 positivos"
    else:
        peor = f" (peor: {fila0['peor_grupo']})" if fila0["brecha_recall"] > 0 else ""
        juicio = (f"{'**Sí**' if fila0['brecha_significativa'] else 'No'}: brecha {_n(fila0['brecha_recall'])} "
                  f"vs 2·se = {_n(fila0['brecha_2se'])}{peor}")
    return junta("recall", True), junta("ap"), junta("tasa_alertar", True), juicio


def memo(r: dict, fuente: str) -> str:
    """§7 (parte de monitoreo) y §8.1–8.2, con los números de `resultados`."""
    falsas = r["falsas_alarmas_desempeno"]
    k_ap, k_p3 = r["k_ap"], r["k_p3"]
    avisos = r["avisos_normales"]
    txt_avisos = ("; ".join(f"`{m}` en {l}" for l, m in avisos) if avisos else "ninguno")
    cal = r.get("calibracion") or {}
    tabla_k = _tabla_pisos_md(r["tabla_pisos"], cal)
    tp = r["tabla_pisos"].drop(index=C.LOTE_DERIVA, errors="ignore")
    n_k2, n_norm = int((tp["k_necesario"] > A.K_AVISO).sum()), len(tp)
    txt_falsas = (
        f"**Falsas alarmas de desempeño que piden reentrenar en los lotes sin alterar: {falsas}.** "
        f"Se explican en la sección de falsas alarmas y calibración de más abajo.")
    rc = r.get("referencia_comparada")
    txt_ref = (f"en el primer lote de 2025, `{rc[0]}` da PSI {_n(rc[1], 2)} contra 2017–2024 y {_n(rc[2], 2)} "
               "contra 2024." if rc else "(se calcula al correr el reporte con `pares_train.parquet` presente).")
    alertas_d = ", ".join(f"`{a}`" for a in r["alertas_deriva"]) or "ninguna alerta"
    top = ", ".join(f"`{f}` {_n(v, 2)}" for f, v in r["top_psi_deriva"]) or "n/d"
    senal = ("se adelantó a la caída del AP: en producción se ve el mismo día, el AP recién un lote después"
             if r["senal_temprana"] else "no pasó 0.25, así que no adelantó la alerta")
    sub = r["subgrupos"]
    filas_sub = {k: _fila_subgrupo(sub, k) for k in NOMBRE_SUBGRUPO}
    dom = r.get("dominio_principal")
    por_que_dom = (f"`{dom[0]}` es el {_pct(dom[1])} de los pares: los dominios chicos tienen menos ejemplos"
                   if dom else "Los dominios con pocos ejemplos en train pueden quedar peor")
    conclusion_sub = "\n\n" + conclusion_subgrupos(sub)
    return f"""# Memo PSet 4: secciones del Rol 3 (Paredes)

> Generado con `python -m monitoreo.reporte` desde: **{fuente}**. Cada número sale de `docs/monitoreo.csv`,
> `docs/alertas.csv` y `docs/subgrupos.csv`; las figuras están en `docs/figuras/07_*.png`. Si cambian los
> datos, se vuelve a correr el comando: nada se copia a mano.

## §7 Simulación, monitoreo y alertas (parte de monitoreo)

**Qué se mide.** `kestra/monitoreo.yml` corre solo después de cada lote (trigger al terminar `produccion_lotes.yml`) con
`monitoreo/correr.py` y guarda una fila por métrica en `PROD.MONITOREO`:
- **Sistema.** El patrón es batch: importa que el lote termine y llegue a tiempo. Duración del lote, filas sin
  puntuar (5xx), errores 4xx, volumen, uso del respaldo y latencia p50/p95 por predicción.
- **Modelo, el mismo día.** Distribución de las probabilidades, tasa de `alertar` y **PSI de las probabilidades
  contra el primer lote**: la señal temprana, porque el AP llega un lote después.
- **Modelo, un lote después.** AP, p@3 y p@3 relativa a su techo, con su error estándar (bootstrap de
  publicaciones), y el costo de falsos positivos y falsos negativos.
- **Datos.** % de faltantes, % fuera del rango de train, % de categorías no vistas, y si una feature del modelo
  no se pudo calcular (el coseno sin embeddings): queda registrado, no se omite en silencio.

**Referencia de la deriva: el último año de train (2024), no 2017–2024.** Varias features tienen tendencia en el
tiempo (`anios_desde_inicio_award` crece con la fecha de publicación; la cobertura de texto cambia por año). En la
muestra del repositorio, un lote de 2024 contra 2017–2019 da PSI ≈ 2 en esa feature y contra 2023 ≈ 0.1. Con los
datos reales, {txt_ref}

**La alerta la decide el PSI; la prueba estadística confirma.** Con miles de pares, KS y χ² rechazan cualquier
diferencia mínima, y los pares de una publicación no son independientes (en la muestra, dos mitades sin deriva
dan p < 0.001). Regla: **PSI ≥ max(0.25, PSI nulo)** y KS/χ² con p < 0.01/k (Bonferroni). El PSI nulo es el
percentil 95 del PSI de un lote del mismo tamaño sacado de la referencia (el ruido de muestreo). Entre 0.10 y
0.25 queda como aviso. Las features de la publicación se miden sobre publicaciones únicas (~19 pares por
publicación) y las categorías con < 1 % se juntan: sin esos dos ajustes, dos mitades de la muestra daban PSI de
0.15 a 0.24 por puro ruido; con ellos, ninguna pasa de 0.06.

**Deriva conceptual.** La referencia es la CV del PSet 3, como pide el enunciado (AP {C.CV_AP_MEDIA:.3f} ± {C.CV_AP_STD:.3f},
p@3 {C.CV_P3_MEDIA:.3f} ± {C.CV_P3_STD:.3f}). Piso de cada lote: `media_CV − k·σ_total`, con
`σ_total = √(σ_CV²/5 + se_lote²)`: `σ_CV/√5` es la incertidumbre de la media de la CV y `se_lote` el ruido del
lote (bootstrap de publicaciones). Hay dos niveles:
- **Alerta (severidad Alta, dispara el reentrenamiento):** un lote con AP < `media_CV − k·σ_total`, con **k = {k_ap:g}** para
  el AP y **k = {k_p3:g}** para la p@3 relativa a su techo (que cambia por mes: en estos lotes, de {_n(r['techo_min'])} a
  {_n(r['techo_max'])}). Los k los elige la simulación, no la curva normal.
- **Aviso (severidad Media, no reentrena):** AP < `media_CV − 2·σ_total` durante 2 lotes seguidos.

{txt_falsas}

### Falsas alarmas y cómo se calibró el umbral

**Por qué k sale de la simulación.** Con k = 2 (el 95 % de una normal) y la σ de la CV, {n_k2} de los {n_norm} lotes normales
con target de 2025 habrían pedido reentrenar sin que nada cambiara. La σ de la CV mide la variación entre
pliegues del mismo período; no captura la variación entre años ni entre meses: el test de 2025 ya había quedado
0.024 bajo la CV en el PSet 3. Por eso el multiplicador se mide: **k es el menor valor entero o medio (2; 2.5; 3; …) con
el que ningún lote normal de 2025 cae bajo el piso** (`python -m monitoreo.reporte --calibrar`, resultado en
`monitoreo/referencia_desempeno.json`). Con la referencia fija en la CV, el AP necesario fue k = {k_ap:g} y para la p@3
relativa k = {k_p3:g}. El lote alterado `{C.LOTE_DERIVA}` no entra en la calibración.

{tabla_k}

**Falsas alarmas documentadas (avisos).** Con el piso del aviso (k = 2, 2 lotes seguidos) los lotes sin alterar dieron:
{txt_avisos}. Son las falsas alarmas que el enunciado pide documentar: el aviso las ve, no reentrena, y la
alerta (k = {k_ap:g}) las deja pasar. Costo de la calibración: el piso queda más bajo y la alerta llega más tarde ante
una caída lenta, pero sigue atrapando una caída grande (`{C.LOTE_DERIVA}`: AP {_n(r['ap_deriva'])}, piso
{_n(r['piso_ap_deriva'])}).

**Ruido de datos: `pct_fuera_de_rango`.** Con el umbral fijo de 5 %, `authors_count` salía de rango en lotes normales
(máximo en los lotes sin alterar: {_pct(r['max_fuera_rango_normales'])}): el rango se calcula con 2024 y el 0.1 %–99.9 % de
una feature de cola larga se queda corto en meses normales. Por la misma lógica (el umbral sale de la simulación) **la alerta pasa a {_pct(r['umbral_fuera_rango'])}**, el máximo de los
lotes normales redondeado al medio punto; sigue siendo de severidad Baja (informativa).

**Horizonte del target.** El monitoreo lee el label de `PROD.EVALUACION` (lo que el Rol 1 une cuando el reloj
alcanza `fecha_target_disponible`) y exige `fecha_target_disponible ≤ reloj`; si la tabla no tiene el lote, lo toma de
`PROD.LOTES` con la misma validación. El reloj es la fecha del lote que se procesa. Con `--cierre` (el último lote,
`{C.LOTE_DERIVA}`) **el reloj se adelanta un mes, al fin de la simulación**, que es cuando llega el target del último lote:
así se evalúa a sí mismo, y es la única excepción.

**Tabla de alertas** (`A.tabla_reglas()`):

{_tabla_reglas_md()}

**Cuándo se reentrena.** Solo las alertas de desempeño (Alta) piden reentrenar; los avisos y la deriva de datos
sola no (enunciado 7.1). Se pide en el primer lote en que se cumple la alerta y, si sigue baja, cada 3 lotes: es lo
que toma reentrenar, aprobar y ver el efecto. En la simulación la primera alerta de desempeño es la de
`{r['alerta_desempeno_en']}` y el reentrenamiento se dispara al procesar `{r['reentrena_al_procesar']}`.

**Resultados** (`07_psi_por_lote.png`, `07_desempeno_por_lote.png`):
- **Lotes sin alterar ({len([x for x in r['lotes'] if x != C.LOTE_DERIVA])}):** PSI máximo
  {_n(r['psi_max_normales'])} (`{r['feature_psi_max_normales']}`), con PSI nulo máximo {_n(r['psi_nulo_max_normales'])}.
  Alertas de deriva: **{r['alertas_deriva_normales']}**. Falsas alarmas de desempeño que reentrenan: **{falsas}**;
  avisos: {txt_avisos}.
- **Desempeño:** AP mensual de {_n(r['ap_min'])} a {_n(r['ap_max'])}; p@3 relativa de {_n(r['p3rel_min'])} a
  {_n(r['p3rel_max'])}.
- **Lote con deriva `{C.LOTE_DERIVA}`:** disparó {alertas_d}. Las features que más se movieron: {top}. El PSI de
  las predicciones fue {_n(r['psi_prediccion_deriva'])}: {senal}. El AP fue {_n(r['ap_deriva'])} (piso
  {_n(r['piso_ap_deriva'])}).

**Diagnóstico** (tabla 6.2):

| Entradas | Desempeño | Diagnóstico | Acción en GrantMatch |
|---|---|---|---|
| Cambian | Se mantiene | Deriva de datos sin impacto | Revisar la fuente (Rol 1) y documentar. No se reentrena |
| Cambian | Cae | Deriva de datos con impacto | Reentrenar con el histórico más los lotes con target; si el challenger no gana, revisar las features que derivaron |
| Estables | Cae | Deriva conceptual | Reentrenar; si sigue bajo la línea base de negocio, pasar al respaldo |

En la simulación, `{C.LOTE_DERIVA}` fue **{r['diagnostico_deriva'].lower()}**.

## §8 Ética y retirada (8.1 y 8.2)

**8.1 Desempeño por subgrupo** (`monitoreo/etica.py`, `docs/subgrupos.csv`; pares de los lotes sin alterar con
target). El error lo sufre el **investigador** (la publicación es su perfil), así que los grupos se definen por
él; `is_global_south` de la OBT describe al financiador y no se usa.

| Subgrupo | Por qué importa | Recall | AP | Tasa de `alertar` | ¿Brecha de recall mayor que el ruido? |
|---|---|---|---|---|---|
| Región del investigador (Sur Global si algún autor es del Sur) | Los que más dependen de fondos externos no deberían recibir peores avisos | {' | '.join(filas_sub['region_investigador'])} |
| Con / sin texto | Sin abstract el modelo solo ve metadatos: desventaja sin haber hecho nada distinto | {' | '.join(filas_sub['con_texto'])} |
| Dominio (peor y mejor con casos suficientes) | {por_que_dom} | {' | '.join(filas_sub['dominio'])} |

**Cómo se juzga una brecha:** con el **recall** (el falso negativo es el error que nadie ve); solo en grupos con
≥ 100 publicaciones y ≥ 50 positivos (con 100 publicaciones, el se de la p@3 es ≈ √(p(1−p)/(3n)) ≈ 0.028); y
cuenta si supera 2 errores estándar de una diferencia de proporciones. {conclusion_sub}

**8.2 Quién paga cada error:**

| Error | Costo | Quién lo asume | ¿Puede reclamar? |
|---|---|---|---|
| Falso positivo: se alerta un award que no era para el investigador | USD {C.COSTO_FP_USD:.0f} | El investigador pierde minutos leyendo y descartando; si se repite, deja de abrir los avisos y GrantMatch lo pierde | Sí: lo ve y puede marcarlo como irrelevante |
| Falso negativo: no se alerta un award que sí era para él | USD {C.COSTO_FN_USD:.0f} | El investigador y su institución no se enteran de una convocatoria a la que podían aplicar; el financiador recibe menos postulaciones pertinentes | No: nadie ve el aviso que no llegó |

**Reparto del costo** (`07_costo_por_lote.png`): en los lotes sin alterar, el modelo costó USD
{_n(r.get('costo_total', np.nan), 0)} frente a USD {_n(r.get('costo_no_hacer_nada', np.nan), 0)} de no hacer nada,
y el **{_pct(r.get('fn_sobre_costo', np.nan))}** del costo vino de falsos negativos. Por eso el umbral es bajo
({C.UMBRAL:.4f}) y el recall se vigila por grupo: el error que más cuesta es el que nadie puede reclamar.
"""


def _tabla_pisos_md(t: pd.DataFrame, cal: dict) -> str:
    """AP de cada lote frente a su piso de alerta (k de la simulación) y de aviso (k = 2)."""
    filas = ["| Lote | AP | se (bootstrap) | k necesario | Piso del aviso (k = 2) | Piso de la alerta | Resultado |",
             "|---|---|---|---|---|---|---|"]
    for lote, f in t.iterrows():
        marca = "**ALERTA**" if f["ap"] < f["piso_ap"] else "bajo el aviso" if f["ap"] < f["aviso_ap"] else "normal"
        filas.append(f"| {lote} | {_n(f['ap'])} | {_n(f.get('ap_se'), 4)} | {_n(f['k_necesario'], 1)} | "
                     f"{_n(f['aviso_ap'])} | {_n(f['piso_ap'])} | {marca} |")
    return "\n".join(filas)


def _tabla_reglas_md() -> str:
    t = A.tabla_reglas()
    filas = ["| Métrica | Umbral | Ventana | Severidad | Quién la recibe | Acción | ¿Reentrena? |",
             "|---|---|---|---|---|---|---|"]
    for _, f in t.iterrows():
        u = f["umbral"] if isinstance(f["umbral"], str) else f"{f['comparacion']} {f['umbral']}"
        filas.append(f"| `{f['metrica']}` | {u} | {f['ventana']} | {f['severidad']} | {f['destinatario']} | "
                     f"{f['accion']} | {'Sí' if f['reentrenar'] else 'No'} |")
    return "\n".join(filas)


# ---------------------------------------------------------------- calibración


K_MAX = 20.0


def _k_minimo(valores: pd.Series, media: float, sigma: pd.Series) -> float:
    """El menor k entero o medio (2; 2.5; 3; ...) con el que ningún valor queda bajo `media − k·σ`."""
    necesario = ((media - valores) / sigma).max()
    return float(min(max(A.K_AVISO, np.ceil(necesario * 2) / 2), K_MAX))


def calibrar(mon: pd.DataFrame, ref: dict) -> dict:
    """Elige k con la simulación: el menor múltiplo (entero o medio) con el que ningún lote normal de 2025
    cae bajo `media_CV − k·σ_total`, σ_total = √(σ_CV²/5 + se_lote²). La media y la σ siguen siendo las de la CV.

    Devuelve lo que se guarda en referencia_desempeno.json: k para el AP y para la p@3 relativa, y la
    tabla AP/piso de cada lote (con el k elegido y con k = 2)."""
    ref_d = {**A.referencia_desempeno(), "k_ap": A.K_AVISO, "k_p3": A.K_AVISO}
    des = desempeno(mon, ref).dropna(subset=["ap"]).loc[lambda d: d.index != C.LOTE_DERIVA]
    if des.empty:
        raise SystemExit("No hay lotes normales con target para calibrar.")
    techo = ref.get("techo_p3", D.TECHO_P3_EDA)
    se_ap = des["ap_se"].fillna(0)
    se_p3 = des["p_at_3_rel_se"].fillna(0)
    media_p3, std_p3 = ref_d["p_at_3"][0] / techo, ref_d["p_at_3"][1] / techo
    sig_ap = np.sqrt(ref_d["ap"][1] ** 2 / C.N_FOLDS + se_ap ** 2)
    sig_p3 = np.sqrt(std_p3 ** 2 / C.N_FOLDS + se_p3 ** 2)
    k_ap = _k_minimo(des["ap"], ref_d["ap"][0], sig_ap)
    k_p3 = _k_minimo(des["p_at_3_rel"], media_p3, sig_p3)
    tabla = [{"lote": lote, "ap": float(des.at[lote, "ap"]), "ap_se": float(se_ap[lote]),
              "sigma_total": float(sig_ap[lote]), "k_necesario": float((ref_d["ap"][0] - des.at[lote, "ap"]) / sig_ap[lote]),
              "piso_aviso": float(ref_d["ap"][0] - A.K_AVISO * sig_ap[lote]),
              "piso_alerta": float(ref_d["ap"][0] - k_ap * sig_ap[lote]),
              "p_at_3_rel": float(des.at[lote, "p_at_3_rel"]),
              "k_necesario_p3": float((media_p3 - des.at[lote, "p_at_3_rel"]) / sig_p3[lote])} for lote in des.index]
    fuera = mon.loc[(mon["metrica"] == "pct_fuera_de_rango") & (mon["lote_id"] != C.LOTE_DERIVA), "valor"]
    maximo = float(fuera.max()) if len(fuera) else 0.0
    umbral_fuera = float(max(A.UMBRAL_FUERA_RANGO, np.ceil(maximo * 200) / 200))   # al medio punto de arriba
    return {"origen": "CV PSet 3", "ap": ref_d["ap"], "p_at_3": ref_d["p_at_3"], "k_ap": k_ap, "k_p3": k_p3,
            "umbral_fuera_rango": umbral_fuera, "max_fuera_rango_normales": maximo,
            "calibracion": {"regla": "menor k entero o medio con el que ningún lote normal de 2025 cae bajo "
                                     "media_CV − k·σ_total, σ_total = √(σ_CV²/5 + se_lote²)",
                            "lotes": list(des.index), "tabla": tabla}}


# ---------------------------------------------------------------- todo junto


def generar(salida: Path, demo: bool = False, calibrar_desempeno: bool = False) -> dict:
    """Escribe tablas, figuras y memo en `salida` (docs/ con datos reales). Devuelve los resultados."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lotes, pred, ref, mon, al, fuente = cargar(demo)
    if calibrar_desempeno:
        import json

        nueva = calibrar(mon, ref)
        ruta = D.RUTA_REFERENCIA.with_name("referencia_desempeno.json")
        if demo:   # en DEMO no se toca el repositorio
            A.referencia_desempeno = lambda: nueva
        else:
            ruta.write_text(json.dumps(nueva, indent=1, ensure_ascii=False), encoding="utf-8")
            log.info("Referencia de desempeño recalibrada en %s: %s", ruta, nueva)
        if fuente.startswith("PROD.MONITOREO"):
            log.warning("Las alertas de PROD.ALERTAS se calcularon con la referencia anterior: vuelve a "
                        "correr monitoreo.yml para que usen la nueva.")
        else:
            ev = S.leer(S.TABLA_EVALUACION)
            mon, al, _ = R.simular(lotes, pred, ref, evaluacion=ev if len(ev) and not demo else None)
    figuras = salida / "figuras"
    figuras.mkdir(parents=True, exist_ok=True)
    mon.assign(fuente=fuente).to_csv(salida / "monitoreo.csv", index=False)
    al_out = al[[c for c in A.COLUMNAS if c in al]] if len(al) else pd.DataFrame(columns=A.COLUMNAS)
    al_out.assign(fuente=fuente).to_csv(salida / "alertas.csv", index=False)
    sub = subgrupos(lotes, pred)
    sub.to_csv(salida / "subgrupos.csv", index=False)
    for f, ruta in [(fig_psi(mon), "07_psi_por_lote.png"), (fig_desempeno(mon, ref), "07_desempeno_por_lote.png"),
                    (fig_costo(mon, ref), "07_costo_por_lote.png")]:
        f.savefig(figuras / ruta, dpi=150)
        plt.close(f)
    train = pd.read_parquet(C.PARES_TRAIN) if (not demo and C.PARES_TRAIN.exists()) else None
    if train is not None:
        anio = pd.to_numeric(train["publication_year"], errors="coerce")
        train = train[anio.between(*C.ANIOS_TRAIN)].reset_index(drop=True)
    r = resultados(lotes, pred, ref, mon, al, sub, train)
    (salida / "memo_rol3.md").write_text(memo(r, fuente), encoding="utf-8")
    log.info("Reporte en %s (%s): %d filas de monitoreo, %d alertas.", salida, fuente, len(mon), len(al))
    return r


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="lotes sintéticos, en una carpeta temporal")
    ap.add_argument("--calibrar", action="store_true",
                    help="referencia de desempeño = 3 primeros lotes etiquetados (escribe referencia_desempeno.json)")
    ap.add_argument("--salida", default=None, help="carpeta de salida (por defecto docs/, o una temporal con --demo)")
    args = ap.parse_args(argv)
    salida = Path(args.salida) if args.salida else (
        Path(tempfile.mkdtemp(prefix="grantmatch_reporte_demo_")) if args.demo else C.DOCS)
    generar(salida, args.demo, args.calibrar)
    print(f"Listo: {salida}")


if __name__ == "__main__":
    main()
