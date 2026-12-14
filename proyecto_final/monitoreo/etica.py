"""Rol 3. Ética operativa (§8.1 y §8.2): desempeño por subgrupo y quién paga cada error.

El error de GrantMatch lo sufre el INVESTIGADOR (la publicación representa su perfil), así que los
subgrupos se definen por él, no por el financiador:
- `region_investigador`: Sur o Norte Global según los países de los autores (`author_country_codes`).
  Si el modelo recomienda peor a los investigadores del Sur Global, los que más dependen de fondos
  externos reciben menos avisos útiles.
- `con_texto`: la publicación y el award tienen texto (hay coseno de embeddings). Sin abstract en
  OpenAlex el modelo solo ve metadatos: el investigador queda en desventaja sin haber hecho nada
  distinto.
- `dominio`: dominio de la publicación.
(`is_global_south` de la OBT es del financiador, no del investigador, y viene vacío en la muestra:
no se usa para juzgar a las personas afectadas.)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import contrato as C
from src import tracking

from monitoreo.metricas import costo

# Norte Global: países de ingreso alto de la OCDE, la UE y economías avanzadas de Asia (FMI). El resto,
# Sur Global. Es una clasificación gruesa y discutible; se documenta para que se pueda cambiar.
NORTE_GLOBAL = set("""AD AT AU BE CA CH CY CZ DE DK EE ES FI FR GB GR HK IE IL IS IT JP KR LI LT LU LV MC MT NL
NO NZ PT SE SG SI SK SM TW US""".split())

# Mínimos para JUZGAR un grupo (se reporta igual). Con n publicaciones, la p@3 es un promedio de n
# proporciones de 3 casos: su error estándar es ≈ √(p(1−p)/(3n)). Con p ≈ 0.36 y n = 100 da 0.028,
# o ±0.055 al 95 %: con menos de 100 publicaciones no se distingue una brecha de 5 puntos del ruido.
MIN_PUBLICACIONES = 100
MIN_POSITIVOS = 50

QUIEN_PAGA = pd.DataFrame([
    {"error": "Falso positivo (se alerta un award que no era para el investigador)",
     "costo_usd": C.COSTO_FP_USD,
     "quien_lo_asume": "El investigador: pierde unos minutos leyendo y descartando la convocatoria. "
                       "Si se repite, deja de abrir los avisos (fatiga de alertas) y GrantMatch pierde al usuario.",
     "puede_reclamar": "Sí, lo ve: puede marcar el aviso como irrelevante."},
    {"error": "Falso negativo (no se alerta un award que sí era para él)",
     "costo_usd": C.COSTO_FN_USD,
     "quien_lo_asume": "El investigador y su institución: no se enteran de una convocatoria a la que "
                       "podían aplicar. El financiador recibe menos postulaciones pertinentes.",
     "puede_reclamar": "No: nadie ve el aviso que no llegó. Por eso el FN pesa 10 veces más y se vigila por grupo."},
])


def _paises(valor) -> list[str]:
    """Países de los autores. La OBT los trae como lista JSON ('["CN", "DE"]'); se aceptan también
    listas de Python y texto separado por '|' o ',' (otras exportaciones de la misma columna)."""
    if isinstance(valor, (list, tuple, np.ndarray)):
        return [str(p).strip().upper() for p in valor if str(p).strip()]
    if not isinstance(valor, str) or not valor.strip():
        return []
    try:
        leidos = json.loads(valor)
        if isinstance(leidos, str):
            leidos = [leidos]
        return [str(p).strip().upper() for p in leidos if str(p).strip()]
    except ValueError:
        sep = "|" if "|" in valor else ","
        return [p.strip().strip('"').upper() for p in valor.split(sep) if p.strip().strip('"')]


def region_investigador(author_country_codes: pd.Series) -> pd.Series:
    """'Sur Global' si algún autor es de un país del Sur Global; 'Norte Global' si todos son del
    Norte; 'Desconocido' si la publicación no trae países."""
    def una(v):
        ps = _paises(v)
        if not ps:
            return "Desconocido"
        return "Sur Global" if any(p not in NORTE_GLOBAL for p in ps) else "Norte Global"
    return author_country_codes.map(una)


def subgrupos(pares: pd.DataFrame, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Columnas de subgrupo, alineadas con `pares`."""
    out = pd.DataFrame(index=pares.index)
    if "author_country_codes" in pares:
        out["region_investigador"] = region_investigador(pares["author_country_codes"])
    if feats is not None and "embeddings_disponibles" in feats:
        out["con_texto"] = np.where(feats["embeddings_disponibles"].to_numpy() > 0, "Con texto", "Sin texto")
    if "work_domain_name" in pares:
        out["dominio"] = pares["work_domain_name"].fillna("Desconocido").astype(str)
    return out


def por_subgrupo(pred: pd.DataFrame, grupo: pd.Series) -> pd.DataFrame:
    """Métrica técnica y de negocio, tasa de cada decisión, recall y costo, por valor del subgrupo.

    `pred` necesita probabilidad, decision, label y work_key. Un grupo con menos de
    MIN_PUBLICACIONES o MIN_POSITIVOS se reporta con `suficiente=False`: no se juzga.
    """
    filas = []
    for valor, idx in pred.groupby(grupo.reindex(pred.index)).groups.items():
        d = pred.loc[idx]
        y = d[C.TARGET].to_numpy().astype(int)
        p = d["probabilidad"].to_numpy(float)
        alertar = d["decision"].eq(C.DECISION_POSITIVA).to_numpy()
        c = costo(y, alertar)
        n_pub = d[C.GRUPO].nunique()
        filas.append({
            "grupo": valor, "pares": len(d), "publicaciones": n_pub, "positivos": int(y.sum()),
            "ap": average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan,
            "p_at_3": tracking.precision_at_k(y, p, d[C.GRUPO].to_numpy()),
            "tasa_alertar": alertar.mean(),
            "recall": (alertar & (y == 1)).sum() / max(y.sum(), 1),
            "tasa_fn": ((~alertar) & (y == 1)).sum() / max(y.sum(), 1),
            "tasa_fp": (alertar & (y == 0)).sum() / max((y == 0).sum(), 1),
            "costo_por_publicacion_usd": c["costo_usd"] / max(n_pub, 1),
            "suficiente": bool(n_pub >= MIN_PUBLICACIONES and y.sum() >= MIN_POSITIVOS),
        })
    return pd.DataFrame(filas).sort_values("pares", ascending=False).reset_index(drop=True)


def brecha(tabla: pd.DataFrame, metrica: str = "recall") -> dict:
    """Brecha de recall entre el mejor y el peor grupo suficiente, y si es mayor que el ruido.

    Se juzga con el recall porque el error que no se ve es el falso negativo. La brecha es
    "significativa" si supera 2 errores estándar de una diferencia de proporciones:
    √(r1(1−r1)/pos1 + r2(1−r2)/pos2). No hay un número mágico de puntos: depende de los casos.
    (Los positivos de una misma publicación no son independientes, así que esta es una cota optimista.)
    """
    # "Desconocido" no es una población: es la falta del dato. Se reporta, pero no se juzga una brecha contra él.
    t = tabla[tabla["suficiente"] & (tabla["grupo"] != "Desconocido")]
    if len(t) < 2:
        return {"brecha": float("nan"), "se": float("nan"), "significativa": False, "grupos": []}
    alto, bajo = t.loc[t[metrica].idxmax()], t.loc[t[metrica].idxmin()]
    se = np.sqrt(alto[metrica] * (1 - alto[metrica]) / alto["positivos"]
                 + bajo[metrica] * (1 - bajo[metrica]) / bajo["positivos"])
    b = float(alto[metrica] - bajo[metrica])
    return {"brecha": b, "se": float(se), "significativa": bool(b > 2 * se), "grupos": [alto["grupo"], bajo["grupo"]]}
