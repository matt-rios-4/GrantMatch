"""Rol 3. Tablero de monitoreo (Streamlit): sistema, modelo y deriva, lote por lote.

    streamlit run monitoreo/tablero/app.py        # desde proyecto_final/
    docker compose --profile app up -d tablero    # http://localhost:8501

Lee PROD.MONITOREO y PROD.ALERTAS (o docs/monitoreo.csv y docs/alertas.csv en modo local),
docs/subgrupos.csv (ética, §8.1; lo escribe `python -m monitoreo.reporte`) y docs/reentrenamientos.csv
(Tech Lead) para marcar los reentrenamientos.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import contrato as C  # noqa: E402

from monitoreo import almacen as S  # noqa: E402
from monitoreo import deriva as D  # noqa: E402

st.set_page_config(page_title="GrantMatch · Monitoreo", layout="wide")
ORDEN = C.LOTES + [C.LOTE_DERIVA]


@st.cache_data(ttl=60)
def cargar():
    mon = S.leer(C.TABLA_MONITOREO)
    al = S.leer(C.TABLA_ALERTAS)
    ruta = C.DOCS / "reentrenamientos.csv"
    re = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()
    ruta_sub = C.DOCS / "subgrupos.csv"
    sub = pd.read_csv(ruta_sub) if ruta_sub.exists() else pd.DataFrame()
    return mon, al, re, sub


mon, al, reent, sub = cargar()
st.title("GrantMatch · monitoreo del modelo en producción")
st.caption(f"Fuente: {'Snowflake ' + C.ESQUEMA_PROD if S.usar_snowflake() else 'archivos locales (docs/)'} · "
           f"modelo `{C.URI_MODELO}` · umbral {C.UMBRAL:.4f}")
if mon.empty:
    st.warning("Todavía no hay métricas: corre `python -m monitoreo.correr --lote 2025-01` (o el flujo monitoreo.yml).")
    st.stop()

mon["lote_id"] = pd.Categorical(mon["lote_id"], [lt for lt in ORDEN if lt in set(mon["lote_id"])], ordered=True)
lotes_reent = set(reent["lote_id"]) if "lote_id" in reent else set()


def serie(tipo, metricas):
    d = mon[(mon["tipo"] == tipo) & mon["metrica"].isin(metricas)]
    return d.groupby(["lote_id", "metrica"], observed=True, as_index=False).agg(valor=("valor", "last"), alerta=("alerta", "max"))


def grafico(d, titulo, banda=None, regla=None):
    base = alt.Chart(d).encode(x=alt.X("lote_id:N", sort=ORDEN, title="Lote"))
    capas = [base.mark_line(point=True).encode(y=alt.Y("valor:Q", title=titulo), color="metrica:N",
                                                tooltip=["lote_id", "metrica", alt.Tooltip("valor:Q", format=".4f")])]
    capas.append(base.transform_filter("datum.alerta").mark_point(size=160, color="red", shape="diamond")
                 .encode(y="valor:Q"))
    if banda:
        capas.append(alt.Chart(pd.DataFrame({"y": [banda[0]], "y2": [banda[1]]})).mark_rect(opacity=0.12)
                     .encode(y="y:Q", y2="y2:Q"))
    if regla is not None:
        capas.append(alt.Chart(pd.DataFrame({"y": [regla]})).mark_rule(strokeDash=[4, 4], color="red").encode(y="y:Q"))
    if lotes_reent:
        capas.append(alt.Chart(pd.DataFrame({"lote_id": sorted(lotes_reent)})).mark_rule(color="green", strokeWidth=2)
                     .encode(x=alt.X("lote_id:N", sort=ORDEN)))
    return alt.layer(*capas).properties(height=260)


# ------------------------------------------------------------------ resumen
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lotes monitoreados", int(mon["lote_id"].nunique()))
c2.metric("Alertas", int(len(al)))
c3.metric("Alertas de desempeño", int(al["metrica"].isin(["ap", "p_at_3_rel"]).sum()) if len(al) else 0)
c4.metric("Reentrenamientos", len(lotes_reent))
st.caption("Rombo rojo = alerta · línea verde = reentrenamiento · banda gris = media de la referencia ± 2·std/√5")

pest = st.tabs(["Modelo", "Deriva de datos", "Sistema", "Datos", "Ética", "Alertas"])

with pest[0]:
    from monitoreo import alertas as A  # noqa: E402
    ref_d = A.referencia_desempeno()
    techo = D.cargar_referencia().get("techo_p3", D.TECHO_P3_EDA) if D.RUTA_REFERENCIA.exists() else D.TECHO_P3_EDA
    banda = lambda media, std: (media - 2 * std / 5 ** 0.5, media + 2 * std / 5 ** 0.5)  # noqa: E731
    a, b = st.columns(2)
    a.altair_chart(grafico(serie("modelo", ["ap"]), "AP del lote", banda(*ref_d["ap"])), use_container_width=True)
    m3, s3 = ref_d["p_at_3"]
    b.altair_chart(grafico(serie("modelo", ["p_at_3_rel"]), "p@3 / techo del lote", banda(m3 / techo, s3 / techo)),
                   use_container_width=True)
    a.altair_chart(grafico(serie("modelo", ["costo_usd", "costo_no_hacer_nada_usd"]), "Costo del error (USD)"),
                   use_container_width=True)
    b.altair_chart(grafico(serie("modelo", ["tasa_alertar", "prob_media"]), "Decisiones"), use_container_width=True)
    a.altair_chart(grafico(serie("modelo", ["psi_prediccion"]), "PSI de las predicciones", regla=D.PSI_ALERTA),
                   use_container_width=True)
    b.caption("El PSI de las probabilidades (contra el primer lote) es la señal temprana: se ve el mismo día; "
              "el AP llega un lote después, cuando llega el target.")

with pest[1]:
    psi = mon[(mon["tipo"] == "deriva") & (mon["metrica"] == "psi")]
    calor = alt.Chart(psi).mark_rect().encode(
        x=alt.X("lote_id:N", sort=ORDEN, title="Lote"), y=alt.Y("feature:N", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        color=alt.Color("valor:Q", title="PSI", scale=alt.Scale(domain=[0, D.PSI_AVISO, D.PSI_ALERTA, 1],
                                                                 range=["#f7fbff", "#fdd49e", "#ef6548", "#7f0000"], clamp=True)),
        tooltip=["lote_id", "feature", alt.Tooltip("valor:Q", format=".3f")])
    st.altair_chart(calor.properties(height=34 * max(psi["feature"].nunique(), 1)), use_container_width=True)
    st.caption(f"Referencia: año {D.ANIOS_REFERENCIA[0]} de train. PSI < {D.PSI_AVISO} estable · "
               f"{D.PSI_AVISO}–{D.PSI_ALERTA} aviso · ≥ max({D.PSI_ALERTA}, ruido del lote) alerta, si KS/χ² confirma.")
    feat = st.selectbox("Feature", sorted(psi["feature"].dropna().unique()))
    st.altair_chart(grafico(psi[psi["feature"] == feat].assign(metrica="psi"), f"PSI de {feat}", regla=D.PSI_ALERTA),
                    use_container_width=True)

with pest[2]:
    a, b = st.columns(2)
    a.altair_chart(grafico(serie("sistema", ["latencia_p50_ms", "latencia_p95_ms"]), "Latencia (ms)"),
                   use_container_width=True)
    b.altair_chart(grafico(serie("sistema", ["tasa_error_4xx", "tasa_error_5xx", "tasa_respaldo"]), "Tasas"),
                   use_container_width=True)
    a.altair_chart(grafico(serie("sistema", ["volumen", "filas_fallidas"]), "Predicciones por lote"),
                   use_container_width=True)
    b.altair_chart(grafico(serie("sistema", ["duracion_lote_s"]), "Duración del lote (s)"), use_container_width=True)

with pest[3]:
    metrica = st.radio("Métrica", ["pct_faltantes", "pct_fuera_de_rango", "pct_categorias_no_vistas",
                                   "feature_no_monitoreada"], horizontal=True)
    d = mon[(mon["tipo"] == "datos") & (mon["metrica"] == metrica)].pivot_table(
        index="feature", columns="lote_id", values="valor", aggfunc="max", observed=True)
    st.dataframe(d.style.format("{:.1%}"), use_container_width=True)

with pest[4]:
    if sub.empty:
        st.info("Falta docs/subgrupos.csv: corre `python -m monitoreo.reporte`.")
    else:
        st.caption("El error lo sufre el investigador. Se juzga con el recall (el falso negativo es el error que "
                   "nadie ve), solo en grupos con ≥ 100 publicaciones y ≥ 50 positivos.")
        for nombre, d in sub.groupby("subgrupo", sort=False):
            f = d.iloc[0]
            veredicto = ("sin grupos suficientes para juzgar" if pd.isna(f["brecha_recall"]) else
                         f"brecha de recall {f['brecha_recall']:.3f} vs 2·se {f['brecha_2se']:.3f}: "
                         + ("**mayor que el ruido**" if f["brecha_significativa"] else "dentro del ruido"))
            st.markdown(f"**{nombre}** · {veredicto}")
            barras = alt.Chart(d).mark_bar().encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), title="Recall"),
                y=alt.Y("grupo:N", sort="-x", title=None),
                color=alt.condition("datum.suficiente", alt.value("#3182bd"), alt.value("#bdbdbd")),
                tooltip=["grupo", "publicaciones", "positivos", alt.Tooltip("recall:Q", format=".3f"),
                         alt.Tooltip("ap:Q", format=".3f"), alt.Tooltip("tasa_alertar:Q", format=".1%")])
            st.altair_chart(barras.properties(height=28 * len(d) + 20), use_container_width=True)
        st.caption("Gris = el grupo no tiene casos suficientes: se muestra, pero no se juzga.")

with pest[5]:
    if al.empty:
        st.success("Sin alertas.")
    else:
        st.dataframe(al.sort_values("ts", ascending=False), use_container_width=True, hide_index=True)
