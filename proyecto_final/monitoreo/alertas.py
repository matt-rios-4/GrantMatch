"""Rol 3. Evalúa las reglas de alerta y escribe en PROD.ALERTAS y en el log de Kestra.

Cada regla sigue la plantilla del enunciado (6.3): métrica, umbral, ventana, severidad, quién la
recibe y acción. La justificación de cada umbral está en notebooks/07_analisis_monitoreo.ipynb.

PROD.ALERTAS tiene las columnas del contrato (docs/ROLES.md): id_alerta, ts, lote_id, metrica,
valor, umbral, severidad, destinatario, accion. Cuando la alerta es de una feature, va en la
métrica como `psi[coseno_embeddings]`. Si se debe reentrenar no se guarda: lo decide `correr.py`
con la regla y lo pasa a Kestra.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src import contrato as C

from monitoreo import deriva as D

log = logging.getLogger("grantmatch.monitoreo")

COLUMNAS = ["id_alerta", "ts", "lote_id", "metrica", "valor", "umbral", "severidad", "destinatario", "accion"]
UMBRAL_FUERA_RANGO = 0.05   # sin calibrar; `--calibrar` lo sube al máximo visto en lotes normales (monitoreo/referencia_desempeno.json)
K_AVISO = 2.0        # multiplicador "estadístico" del aviso: 2 desviaciones; el de la alerta sale de la simulación
COOLDOWN_LOTES = 2   # tras disparar un reentrenamiento, no se vuelve a disparar en los 2 lotes siguientes:
                     # el ciclo (reentrenar, comparar, aprobación humana) y ver su efecto toma ese tiempo


@dataclass(frozen=True)
class Regla:
    nombre: str
    tipo: str                 # tipo en MONITOREO (sistema/modelo/datos/deriva)
    metrica: str
    comparacion: str          # ">" o "<"
    umbral: float | str       # número o un umbral calculado: "piso_ap", "piso_p3", "x3_historico"
    ventana: int              # lotes consecutivos que debe cumplirse
    severidad: str
    destinatario: str
    accion: str
    reentrenar: bool = False  # si dispara reentrenamiento.yml (solo desempeño; la deriva sola nunca)
    feature: str | None = None  # None = cualquier feature


REGLAS: list[Regla] = [
    # --- deriva de datos: decide el PSI, KS/chi² confirma. No reentrena por sí sola (enunciado 7.1).
    Regla("psi_feature", "deriva", "psi", ">", D.PSI_ALERTA, 1, "Alta", "Equipo de datos (Rol 1)",
          "Revisar la fuente y la ingesta del lote; cruzar con el desempeño cuando llegue el target."),
    Regla("psi_coseno", "deriva", "psi", ">", D.PSI_AVISO, 2, "Media", "Equipo de datos (Rol 1)",
          "El coseno es la feature más importante (0.150 en permutación): revisar la caché de "
          "embeddings y la cobertura de texto.", feature="coseno_embeddings"),
    # --- señal temprana: la distribución de las predicciones se ve el mismo día, el AP un lote después
    Regla("psi_prediccion", "modelo", "psi_prediccion", ">", D.PSI_ALERTA, 1, "Media", "Tech Lead (dueño del modelo)",
          "Las probabilidades cambiaron frente al primer lote en producción: revisar las features con "
          "PSI alto y anticipar el desempeño; no reentrena hasta que llegue el target."),
    # --- datos
    Regla("no_monitoreada", "datos", "feature_no_monitoreada", ">", 0.0, 1, "Alta", "Equipo de datos (Rol 1)",
          "Una feature del modelo no se pudo calcular en el monitoreo (p. ej. el coseno sin embeddings): "
          "el lote se está vigilando a ciegas en esa feature."),
    Regla("faltantes", "datos", "pct_faltantes", ">", 0.10, 1, "Media", "Equipo de datos (Rol 1)",
          "Más de 10 puntos de faltantes sobre los de train: revisar los joins de la OBT y la descarga de textos."),
    Regla("no_vistas", "datos", "pct_categorias_no_vistas", ">", 0.05, 1, "Baja", "Equipo de datos (Rol 1)",
          "Categoría nueva en OpenAlex: mapearla o aceptarla (el modelo la trata como infrecuente)."),
    Regla("fuera_rango", "datos", "pct_fuera_de_rango", ">", "sim_fuera_rango", 1, "Baja", "Equipo de datos (Rol 1)",
          "Valores fuera del rango de train: revisar unidades y la fuente. El umbral (por defecto 5 %) lo sube "
          "la simulación al máximo de los lotes normales: `authors_count` ya pasaba de 5 % sin que nada cambiara."),
    # --- deriva conceptual / desempeño (con el target, un lote después). El piso de la alerta usa el k que
    # `python -m monitoreo.reporte --calibrar` eligió con la simulación (el menor con el que ningún lote
    # normal de 2025 cae); el aviso usa k = 2 y pide 2 lotes seguidos. Solo la alerta reentrena.
    Regla("ap_bajo", "modelo", "ap", "<", "piso_ap", 1, "Alta", "Tech Lead (dueño del modelo)",
          "Disparar reentrenamiento.yml (ventana: histórico + lotes con target).", reentrenar=True),
    Regla("p3_bajo", "modelo", "p_at_3_rel", "<", "piso_p3", 1, "Alta", "Tech Lead (dueño del modelo)",
          "Disparar reentrenamiento.yml; si sigue bajo tras reentrenar, evaluar el respaldo.", reentrenar=True),
    Regla("ap_aviso", "modelo", "ap", "<", "aviso_ap", 2, "Media", "Tech Lead (dueño del modelo)",
          "Aviso: AP bajo la media de la CV en 2 lotes seguidos, sin llegar al piso de la alerta. No reentrena; "
          "vigilar el lote siguiente."),
    Regla("p3_aviso", "modelo", "p_at_3_rel", "<", "aviso_p3", 2, "Media", "Tech Lead (dueño del modelo)",
          "Aviso: p@3 relativa baja en 2 lotes seguidos, sin llegar al piso de la alerta. No reentrena."),
    # --- sistema (patrón batch: la latencia no tiene un SLA de negocio; se vigila que no empeore)
    Regla("latencia", "sistema", "latencia_p95_ms", ">", "x3_historico", 1, "Media", "Rol 2 (API)",
          "La latencia p95 triplicó la mediana de los lotes anteriores: revisar el modelo cargado y los "
          "recursos del contenedor."),
    Regla("errores", "sistema", "tasa_error_5xx", ">", 0.01, 1, "Alta", "Rol 2 (API)",
          "Más de 1 % de filas sin puntuar: revisar la carga del modelo y el log de la API."),
    Regla("respaldo", "sistema", "tasa_respaldo", ">", 0.0, 1, "Alta", "Tech Lead (dueño del modelo)",
          "El servicio está usando la regla de negocio: confirmar si fue el interruptor o una falla de carga."),
]


def referencia_desempeno() -> dict:
    """Nivel de desempeño esperado: la CV del PSet 3 (lo que pide el enunciado), más el multiplicador k.

    La media y la desviación son siempre las de la CV. `monitoreo/referencia_desempeno.json`
    (`python -m monitoreo.reporte --calibrar`) guarda solo los `k_ap` y `k_p3` que salen de la simulación:
    la σ de la CV no captura la variación entre años (el test 2025 ya quedó 0.024 bajo la CV), así que el
    múltiplo que separa "ruido normal" de "deriva" se mide, no se toma de la curva normal. Sin el archivo,
    k = 2 (el aviso).
    """
    base = {"ap": [C.CV_AP_MEDIA, C.CV_AP_STD], "p_at_3": [C.CV_P3_MEDIA, C.CV_P3_STD], "origen": "CV PSet 3",
            "k_ap": K_AVISO, "k_p3": K_AVISO}
    ruta = D.RUTA_REFERENCIA.with_name("referencia_desempeno.json")
    if ruta.exists():
        import json
        base |= {k: v for k, v in json.loads(ruta.read_text()).items() if k in {"k_ap", "k_p3", "umbral_fuera_rango"}}
    return base


def _techo_ref(referencia: dict | None) -> float:
    return float((referencia or {}).get("techo_p3", D.TECHO_P3_EDA))


def _valor(monitoreo: pd.DataFrame, lote_id: str, metrica: str) -> float:
    v = monitoreo.loc[(monitoreo["lote_id"] == lote_id) & (monitoreo["metrica"] == metrica), "valor"]
    return float(v.iloc[-1]) if len(v) and np.isfinite(v.iloc[-1]) else np.nan


def _umbral(r: Regla, fila, m: pd.DataFrame, referencia: dict | None, orden: list[str] | None) -> float:
    if r.umbral in {"piso_ap", "aviso_ap"}:
        ref_d = referencia_desempeno()
        media, std = ref_d["ap"]
        se = _valor(m, fila["lote_id"], "ap_se")
        return D.umbral_desempeno(media, std, se if np.isfinite(se) else 0.0,
                                  k=ref_d.get("k_ap", K_AVISO) if r.umbral == "piso_ap" else K_AVISO)
    if r.umbral in {"piso_p3", "aviso_p3"}:
        ref_d = referencia_desempeno()
        media, std = ref_d["p_at_3"]
        techo = _techo_ref(referencia)
        se = _valor(m, fila["lote_id"], "p_at_3_rel_se")
        return D.umbral_desempeno(media / techo, std / techo, se if np.isfinite(se) else 0.0,
                                  k=ref_d.get("k_p3", K_AVISO) if r.umbral == "piso_p3" else K_AVISO)
    if r.umbral == "sim_fuera_rango":
        return float(referencia_desempeno().get("umbral_fuera_rango", UMBRAL_FUERA_RANGO))
    if r.umbral == "x3_historico":
        previos = m[(m["metrica"] == r.metrica) & (m["lote_id"] != fila["lote_id"])]
        if orden and fila["lote_id"] in orden:
            previos = previos[previos["lote_id"].isin(orden[:orden.index(fila["lote_id"])])]
        return float(3 * previos["valor"].median()) if previos["valor"].notna().any() else np.inf
    if r.metrica == "psi":  # el ruido de muestreo del lote puede superar el umbral fijo
        nulo = m.loc[(m["lote_id"] == fila["lote_id"]) & (m["metrica"] == "psi_nulo")
                     & (m["feature"] == fila["feature"]), "valor"]
        nulo = float(nulo.iloc[-1]) if len(nulo) and np.isfinite(nulo.iloc[-1]) else 0.0
        return max(float(r.umbral), nulo)
    if r.metrica == "pct_faltantes" and referencia is not None:  # relativo: faltantes de train + 10 puntos
        info = referencia["numericas"].get(fila["feature"]) or referencia["categoricas"].get(fila["feature"], {})
        return float(info.get("faltantes", 0.0)) + float(r.umbral)
    return float(r.umbral)


def _cumple(valor: float, comparacion: str, umbral: float) -> bool:
    if not np.isfinite(valor) or not np.isfinite(umbral):
        return False
    return valor > umbral if comparacion == ">" else valor < umbral


def _aplica(r: Regla, fila) -> bool:
    return (r.tipo == fila["tipo"] and r.metrica == fila["metrica"]
            and (r.feature is None or r.feature == fila["feature"]))


def marcar(monitoreo: pd.DataFrame, referencia: dict | None = None, orden: list[str] | None = None) -> pd.DataFrame:
    """Llena `umbral` y `alerta` de cada fila de MONITOREO con la primera regla que le aplica (sin
    ventana): es lo que se guarda en PROD.MONITOREO y pinta el tablero."""
    m = monitoreo.copy()
    m["feature"] = m["feature"].where(m["feature"].notna(), None)
    m["umbral"], m["alerta"] = np.nan, False
    for i, fila in m.iterrows():
        r = next((r for r in REGLAS if _aplica(r, fila)), None)
        if r is not None:
            u = _umbral(r, fila, m, referencia, orden)
            m.at[i, "umbral"] = u if np.isfinite(u) else np.nan
            m.at[i, "alerta"] = _cumple(fila["valor"], r.comparacion, u)
    return m


def _nombre(metrica: str, feature) -> str:
    return f"{metrica}[{feature}]" if isinstance(feature, str) and feature else metrica


def evaluar(monitoreo: pd.DataFrame, lote_id: str, orden: list[str] | None = None,
            referencia: dict | None = None) -> pd.DataFrame:
    """Alertas que dispara `lote_id`, con la ventana (lotes consecutivos) de cada regla.

    Devuelve las columnas de PROD.ALERTAS más dos internas (`regla`, `reentrenar`) que no se
    guardan. Para el PSI se exige que la prueba estadística confirme; las features de un mismo
    grupo (GRUPOS_FEATURES) salen en una sola alerta.
    """
    orden = orden or sorted(monitoreo["lote_id"].unique())
    m = monitoreo.copy()
    m["feature"] = m["feature"].where(m["feature"].notna(), None)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n_feats = max(m.loc[(m["tipo"] == "deriva") & (m["metrica"] == "psi"), "feature"].nunique(), 1)
    alertas = []
    for r in REGLAS:
        filas_r = m[[_aplica(r, f) for _, f in m.iterrows()]] if len(m) else m
        for _, f in filas_r[filas_r["lote_id"] == lote_id].iterrows():
            u = _umbral(r, f, m, referencia, orden)
            if not _cumple(f["valor"], r.comparacion, u):
                continue
            if r.ventana > 1:
                if lote_id not in orden:
                    continue
                pos = orden.index(lote_id)
                previos = orden[max(0, pos - r.ventana + 1): pos + 1]
                misma = filas_r[(filas_r["feature"].fillna("") == (f["feature"] or "")) & filas_r["lote_id"].isin(previos)]
                cumplen = {g["lote_id"] for _, g in misma.iterrows()
                           if _cumple(g["valor"], r.comparacion, _umbral(r, g, m, referencia, orden))}
                if len(previos) < r.ventana or len(cumplen) < r.ventana:
                    continue
            if r.metrica == "psi":
                p = m.loc[(m["lote_id"] == lote_id) & (m["tipo"] == "deriva") & (m["metrica"] == "p_valor")
                          & (m["feature"] == f["feature"]), "valor"]
                if len(p) and not (p.iloc[0] < D.ALFA / n_feats):
                    continue
            alertas.append({"id_alerta": str(uuid.uuid4()), "ts": ts, "lote_id": lote_id,
                            "metrica": r.metrica, "feature": f["feature"], "valor": f["valor"], "umbral": u,
                            "severidad": r.severidad, "destinatario": r.destinatario, "accion": r.accion,
                            "regla": r.nombre, "reentrenar": r.reentrenar})
    df = pd.DataFrame(alertas, columns=COLUMNAS + ["feature", "regla", "reentrenar"])
    if df.empty:
        return df.drop(columns="feature")
    # una feature alerta una sola vez por PSI (gana la regla general, que va primero)
    df = df.drop_duplicates(["lote_id", "metrica", "feature"], keep="first")
    # features correlacionadas: una alerta por grupo, con el PSI máximo
    for grupo, miembros in D.GRUPOS_FEATURES.items():
        g = df[(df["metrica"] == "psi") & df["feature"].isin(miembros)]
        if len(g) > 1:
            fila = g.loc[g["valor"].idxmax()].copy()
            fila["feature"] = grupo
            fila["accion"] = f"{fila['accion']} Features del grupo: {', '.join(sorted(g['feature']))}."
            df = pd.concat([df.drop(g.index), fila.to_frame().T], ignore_index=True)
    df["metrica"] = [_nombre(a, b) for a, b in zip(df["metrica"], df["feature"])]
    return df.drop(columns="feature").reset_index(drop=True)


def debe_reentrenar(nuevas: pd.DataFrame, historial: pd.DataFrame, lote_id: str, orden: list[str]) -> bool:
    """Pedir el reentrenamiento en el primer lote en que se cumple una alerta de desempeño, no en
    cada lote mientras siga baja. Si sigue baja, se vuelve a pedir cada COOLDOWN_LOTES + 1 lotes
    (tiempo para reentrenar, comparar, que una persona apruebe y ver el efecto).

    El desempeño de un lote se evalúa cuando llega su target, un lote después, y la alerta se guarda con el
    `lote_id` del lote EVALUADO, no con el del lote que se procesa. Por eso la cuenta parte del lote evaluado
    más antiguo de las alertas nuevas (`lote_id` de `nuevas`), no de `lote_id`: k = lotes seguidos anteriores
    a ese con alerta de desempeño en el historial. Se dispara si k es múltiplo de COOLDOWN_LOTES + 1
    (k = 0 es el primer lote). Los avisos (severidad Media) no cuentan: no reentrenan.
    """
    if nuevas.empty or not nuevas["reentrenar"].astype(bool).any():
        return False
    evaluado = nuevas.loc[nuevas["reentrenar"].astype(bool), "lote_id"]
    evaluado = min(evaluado, key=lambda x: orden.index(x) if x in orden else len(orden))
    if historial.empty or evaluado not in orden:
        return True
    metricas = {r.metrica for r in REGLAS if r.reentrenar}
    con_alerta = set(historial.loc[historial["metrica"].isin(metricas) & (historial["severidad"] == "Alta"), "lote_id"])
    k = 0
    for previo in reversed(orden[:orden.index(evaluado)]):
        if previo not in con_alerta:
            break
        k += 1
    return k % (COOLDOWN_LOTES + 1) == 0


def emitir(alertas: pd.DataFrame) -> None:
    """Escribe cada alerta en el log (Kestra lo muestra en la pestaña Logs)."""
    if alertas.empty:
        log.info("Sin alertas.")
        return
    for _, a in alertas.iterrows():
        nivel = logging.ERROR if a["severidad"] == "Alta" else logging.WARNING
        log.log(nivel, "ALERTA %s %s = %.4f (umbral %.4f) en %s → %s: %s", a["severidad"], a["metrica"],
                float(a["valor"]), float(a["umbral"]), a["lote_id"], a["destinatario"], a["accion"])


def tabla_reglas() -> pd.DataFrame:
    """La plantilla del enunciado, lista para el memo."""
    ref_d = referencia_desempeno()
    texto = {"piso_ap": f"media_CV − {ref_d.get('k_ap', K_AVISO):g}·√(std_CV²/5 + se_lote²)  (k de la simulación)",
             "piso_p3": f"(p@3/techo): media_CV − {ref_d.get('k_p3', K_AVISO):g}·√(std_CV²/5 + se_lote²)  (k de la simulación)",
             "aviso_ap": "media_CV − 2·√(std_CV²/5 + se_lote²)",
             "aviso_p3": "(p@3/techo): media_CV − 2·√(std_CV²/5 + se_lote²)",
             "x3_historico": "3 × mediana de los lotes anteriores",
             "sim_fuera_rango": f"{ref_d.get('umbral_fuera_rango', UMBRAL_FUERA_RANGO):.1%} (máximo de los lotes normales, de la simulación)"}
    filas = []
    for r in REGLAS:
        d = asdict(r)
        d["umbral"] = texto.get(r.umbral, r.umbral) if isinstance(r.umbral, str) else (
            f"max({r.umbral}, PSI nulo p95)" if r.metrica == "psi" else r.umbral)
        d["ventana"] = f"{r.ventana} lote{'s' if r.ventana > 1 else ''}"
        d["metrica"] = _nombre(r.metrica, r.feature)
        filas.append(d)
    return pd.DataFrame(filas)[["metrica", "comparacion", "umbral", "ventana", "severidad", "destinatario",
                                "accion", "reentrenar"]]
