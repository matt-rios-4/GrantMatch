"""Rol 3. Deriva de datos (PSI con KS/chi-cuadrado de respaldo) y deriva conceptual (desempeño vs CV).

Referencia. Cada lote de 2025 se compara con el ÚLTIMO año de entrenamiento (2024), no con todo
2017-2024: varias features tienen tendencia en el tiempo (`anios_desde_inicio_award` crece con la
fecha de publicación; la cobertura de abstracts y de embeddings cambia por año), así que contra
todo el histórico el PSI marcaría "deriva" que es solo el paso del tiempo. Se guarda una vez como
cuantiles y frecuencias (`monitoreo/referencia.json`), no como datos:

    python -m monitoreo.deriva --construir     # desde proyecto_final/, con data/processed/pares_train.parquet

Umbrales del PSI (convención de la industria, la de la Semana 14):
- PSI < 0.10: estable. 0.10 ≤ PSI < 0.25: aviso (se registra, no se actúa). PSI ≥ 0.25: alerta.
La alerta la decide el PSI; KS (numéricas) y chi-cuadrado (categóricas y discretas) son el respaldo:
con ~12 000 pares por lote cualquier diferencia mínima da p < 0.01, así que la prueba sola alertaría
siempre. Sirve para confirmar que un PSI alto no es ruido de pocos casos (p < ALFA/k, Bonferroni).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import contrato as C
from src import pipeline as P

log = logging.getLogger("grantmatch.monitoreo")

RUTA_REFERENCIA = Path(__file__).resolve().parent / "referencia.json"
ANIOS_REFERENCIA = (2024, 2024)   # último año de train; ver docstring

FEATURES_NUM = list(P.FEATURES_NUM)
FEATURES_CAT = list(P.FEATURES_CAT)
# Features que miden casi lo mismo: un cambio en el tema mueve las cuatro a la vez. Se alertan juntas
# (una alerta por grupo, con el PSI máximo) para no mandar cuatro avisos por un solo problema.
GRUPOS_FEATURES = {"coincidencia_tema": ["mismo_topic", "mismo_subfield", "mismo_field", "mismo_domain"]}

PSI_AVISO = 0.10
PSI_ALERTA = 0.25
ALFA = 0.01
N_BINS = 10
EPS = 1e-4
# Features de la publicación (iguales en todos sus pares): se miden sobre publicaciones únicas. Con
# ~19 pares por publicación, medirlas por par infla el tamaño de muestra y hace pasar ruido por deriva.
FEATURES_PUBLICACION = ["authors_count", "work_type"]
MIN_FRECUENCIA = 0.01   # categorías con < 1 % en la referencia se juntan en OTRA (si no, un 0 % vs 0.3 % explota el PSI)
N_SIM_NULO = 400
MAX_DISCRETA = 12    # una numérica con ≤ 12 valores distintos (binarias, conteos chicos) se trata por valor
OTRA = "__otra__"    # categorías no vistas en entrenamiento
TECHO_P3_EDA = 0.69  # techo de p@3 del EDA del PSet 3, si la referencia no trae el suyo


# ---------------------------------------------------------------- features


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Las features que ve el modelo, con la misma función del pipeline (no se copian).

    El coseno se toma del lote si ya viene calculado (lo deja el Rol 1); si no, se calcula con
    src/texto. Si tampoco se puede, se devuelven las demás y `attrs["sin_coseno"] = True`: el
    monitoreo lo registra como alerta (la feature más importante no se está vigilando), no lo calla.
    """
    if "coseno_embeddings" in df.columns:
        base = P.construir_features(df, incluir_embeddings=False)
        cos = pd.to_numeric(df["coseno_embeddings"], errors="coerce").to_numpy(float)
        base.insert(len(P.FEATURES_NUM_TABULARES), "coseno_embeddings", cos)
        base.insert(len(P.FEATURES_NUM_TABULARES) + 1, "embeddings_disponibles", np.isfinite(cos).astype(float))
        base.attrs["sin_coseno"] = False
        return base
    try:
        out = P.construir_features(df, incluir_embeddings=True)
        out.attrs["sin_coseno"] = False
    except (ImportError, OSError, RuntimeError) as e:
        log.error("No se pudo calcular coseno_embeddings (%s): se monitorea sin la feature más importante.", e)
        out = P.construir_features(df, incluir_embeddings=False)
        out.attrs["sin_coseno"] = True
    return out


# ---------------------------------------------------------------- referencia


def _es_discreta(x: pd.Series) -> bool:
    return x.dropna().nunique() <= MAX_DISCRETA


def techo_p3(y, grupos, k: int = C.K) -> float:
    """p@3 de un ranking perfecto: por publicación, min(positivos, 3)/3, promediado. Depende de
    cuántos awards tiene cada publicación, que cambia de lote a lote (EDA del PSet 3: 0.69)."""
    s = pd.Series(np.asarray(y)).groupby(np.asarray(grupos)).sum()
    return float((s.clip(upper=k) / k).mean())


def construir_referencia(feats_train: pd.DataFrame, techo: float | None = None, grupos=None) -> dict:
    """Cuantiles (bins y ECDF para KS), frecuencias, rango y faltantes de cada feature.
    Con `grupos` (work_key), las features de la publicación se resumen sobre publicaciones únicas,
    igual que en `pruebas`."""
    n = len(feats_train)
    if grupos is not None:
        unicas = ~pd.Series(np.asarray(grupos)).duplicated().to_numpy()
        base = feats_train
        feats_train = {c: (base[c][unicas] if c in FEATURES_PUBLICACION else base[c]) for c in base.columns}
    ref = {"n": int(n), "anios": list(ANIOS_REFERENCIA), "techo_p3": techo or TECHO_P3_EDA,
           "numericas": {}, "categoricas": {}}
    for col in [c for c in FEATURES_NUM if c in feats_train]:
        x = pd.to_numeric(feats_train[col], errors="coerce")
        v = x.dropna()
        info = {
            "faltantes": float(x.isna().mean()),
            "rango": [float(v.quantile(0.001)), float(v.quantile(0.999))] if len(v) else [None, None],
        }
        if _es_discreta(x):
            frec = v.value_counts(normalize=True).sort_index()
            info |= {"discreta": True, "valores": [float(k) for k in frec.index], "frecuencias": frec.tolist()}
        else:
            cortes = np.unique(v.quantile(np.linspace(0, 1, N_BINS + 1)).to_numpy())
            props = np.histogram(v.clip(cortes[0], cortes[-1]), bins=cortes)[0] / len(v)
            info |= {"discreta": False, "cortes": cortes.tolist(), "proporciones": props.tolist(),
                     "cuantiles_ecdf": v.quantile(np.linspace(0, 1, 201)).tolist()}  # KS sin guardar datos
        ref["numericas"][col] = info
    for col in [c for c in FEATURES_CAT if c in feats_train]:
        x = feats_train[col].astype("object").where(feats_train[col].notna(), "__faltante__")
        frec = x.value_counts(normalize=True)
        ref["categoricas"][col] = {"faltantes": float((x == "__faltante__").mean()),
                                   "frecuencias": {str(k): float(p) for k, p in frec.items()}}
    return ref


def referencia_desde_train(pares_train: pd.DataFrame) -> dict:
    anio = pd.to_numeric(pares_train["publication_year"], errors="coerce")
    sub = pares_train[anio.between(*ANIOS_REFERENCIA)].reset_index(drop=True)
    # el techo se calcula sobre TODO el train: es contra lo que se midió la p@3 de la CV del PSet 3
    return construir_referencia(features(sub), techo_p3(pares_train[C.TARGET], pares_train[C.GRUPO]),
                                grupos=sub[C.GRUPO].to_numpy())


def guardar_referencia(ref: dict, ruta: Path = RUTA_REFERENCIA) -> None:
    ruta.write_text(json.dumps(ref, indent=1, ensure_ascii=False))


def cargar_referencia(ruta: Path = RUTA_REFERENCIA) -> dict:
    if not Path(ruta).exists():
        raise FileNotFoundError(f"Falta {ruta}: corre `python -m monitoreo.deriva --construir` con pares_train.")
    return json.loads(Path(ruta).read_text())


# ---------------------------------------------------------------- PSI


def psi_proporciones(p_ref, p_lote) -> float:
    """PSI = Σ (p_lote − p_ref) · ln(p_lote / p_ref), con EPS en los bins vacíos."""
    p = np.clip(np.asarray(p_ref, float), EPS, None)
    q = np.clip(np.asarray(p_lote, float), EPS, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def psi(referencia: pd.Series, lote: pd.Series, bins: int = N_BINS) -> float:
    """PSI entre dos muestras crudas (bins por cuantiles de la referencia; un bin por valor si es discreta)."""
    r, lt = pd.Series(referencia).dropna(), pd.Series(lote).dropna()
    if r.dtype == object or _es_discreta(r):
        cats = sorted(set(r.astype(str)) | set(lt.astype(str)))
        pr = r.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        pl = lt.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        return psi_proporciones(pr, pl)
    cortes = np.unique(r.quantile(np.linspace(0, 1, bins + 1)).to_numpy())
    pr = np.histogram(r.clip(cortes[0], cortes[-1]), bins=cortes)[0] / len(r)
    pl = np.histogram(lt.clip(cortes[0], cortes[-1]), bins=cortes)[0] / max(len(lt), 1)
    return psi_proporciones(pr, pl)


def _nivel(valor: float) -> str:
    if not np.isfinite(valor):
        return "sin_datos"
    return "alerta" if valor >= PSI_ALERTA else "aviso" if valor >= PSI_AVISO else "estable"


# ---------------------------------------------------------------- pruebas por feature


def _numerica(info: dict, x: pd.Series):
    """PSI, prueba, estadístico, p, y las proporciones de la referencia (con su bin de faltantes).

    Los faltantes son un bin propio: si el coseno pasa de 77 % a 100 % de NaN (el texto llega vacío), eso
    es deriva y debe alertar; con `dropna` la feature desaparecía justo cuando más importaba.
    """
    x = pd.to_numeric(x, errors="coerce")
    v = x.dropna()
    n = len(x)
    f_ref = float(info.get("faltantes", 0.0))
    f_lote = 1.0 - len(v) / n if n else np.nan
    if n == 0:
        return np.nan, "sin_datos", np.nan, np.nan, None
    if info["discreta"]:
        valores = np.asarray(info["valores"])  # (las discretas son binarias o conteos: pocas casillas)
        obs = np.array([(np.isclose(v, k)).sum() for k in valores], float)
        obs = np.append(obs, len(v) - obs.sum())       # valores no vistos, en un bin extra
        p_ref = np.append(np.asarray(info["frecuencias"]) * (1 - f_ref), [0.0, f_ref])
        obs = np.append(obs, n - len(v))               # faltantes
    else:
        cortes = np.asarray(info["cortes"])
        obs = np.append(np.histogram(v.clip(cortes[0], cortes[-1]), bins=cortes)[0], n - len(v)).astype(float)
        p_ref = np.append(np.asarray(info["proporciones"]) * (1 - f_ref), f_ref)
    esperado = np.clip(p_ref, EPS, None) / np.clip(p_ref, EPS, None).sum() * n
    est, p = stats.chisquare(obs, esperado)
    prueba = "chi2"
    if not info["discreta"] and len(v) > 1:
        # KS sobre los valores presentes (más potencia que 10 bins); KS no ve los faltantes, así que si su
        # proporción cambió también cuenta la prueba de proporciones (presentes vs faltantes)
        q = np.asarray(info["cuantiles_ecdf"])
        niveles = np.linspace(0, 1, len(q))
        ks = stats.kstest(v.to_numpy(), lambda t: np.interp(t, q, niveles, left=0.0, right=1.0))
        prueba, est, p = "ks", float(ks.statistic), float(ks.pvalue)
        if abs(f_lote - f_ref) > 0.01:
            esp = np.clip([f_ref, 1 - f_ref], EPS, None)
            p = min(p, float(stats.chisquare([n - len(v), len(v)], esp / esp.sum() * n).pvalue))
    return psi_proporciones(p_ref, obs / n), prueba, float(est), float(p), p_ref


def _categorica(info: dict, x: pd.Series):
    x = x.astype("object").where(x.notna(), "__faltante__").astype(str)
    frec_ref = {k: v for k, v in info["frecuencias"].items() if v >= MIN_FRECUENCIA}
    resto = 1.0 - sum(frec_ref.values())
    x = x.where(x.isin(frec_ref.keys()), OTRA)
    cats = list(frec_ref) + [OTRA]
    obs = x.value_counts().reindex(cats, fill_value=0).to_numpy(float)
    p_ref = np.array(list(frec_ref.values()) + [max(resto, 0.0)])
    esperado = np.clip(p_ref, EPS, None) / np.clip(p_ref, EPS, None).sum() * obs.sum()
    est, p = stats.chisquare(obs, esperado)
    return psi_proporciones(p_ref, obs / max(obs.sum(), 1)), "chi2", float(est), float(p), p_ref


def psi_nulo(p_ref, n: int, q: float = 0.95, semilla: int = C.SEMILLA) -> float:
    """Percentil q del PSI que da un lote de n casos SACADO de la referencia (sin deriva): el ruido
    de muestreo. Con pocos casos (p. ej. ~650 publicaciones al mes) el PSI de un lote sin cambios
    puede pasar 0.10, así que el umbral efectivo es max(0.25, este percentil)."""
    p = np.asarray(p_ref, float)
    if n <= 0 or not np.isfinite(p).all() or p.sum() <= 0:
        return float("nan")
    p = p / p.sum()
    rng = np.random.default_rng(semilla)
    sims = rng.multinomial(n, p, size=N_SIM_NULO) / n
    return float(np.quantile([psi_proporciones(p, s) for s in sims], q))


def pruebas(referencia: dict, lote: pd.DataFrame, grupos=None) -> pd.DataFrame:
    """Una fila por feature: psi, psi_nulo (percentil 95 del ruido con el n del lote), nivel,
    prueba, estadistico, p_valor, confirma y alerta.

    `lote` son las features del lote (salida de `features`) y `grupos` el work_key de cada fila:
    las features de la publicación se miden sobre publicaciones únicas. La alerta exige PSI ≥
    max(0.25, psi_nulo) y que la prueba estadística confirme (Bonferroni).
    """
    filas = []
    k = len(referencia["numericas"]) + len(referencia["categoricas"])
    unicas = None
    if grupos is not None:
        unicas = ~pd.Series(np.asarray(grupos)).duplicated().to_numpy()
    for col, info in list(referencia["numericas"].items()) + list(referencia["categoricas"].items()):
        if col not in lote:
            continue
        x = lote[col]
        if unicas is not None and col in FEATURES_PUBLICACION:
            x = x[unicas]
        if col in referencia["numericas"]:
            valor, prueba, est, p, p_ref = _numerica(info, x)
            n, tipo = len(x), "numerica"
        else:
            valor, prueba, est, p, p_ref = _categorica(info, x)
            n, tipo = len(x), "categorica"
        filas.append((col, tipo, valor, psi_nulo(p_ref, n), prueba, est, p, n))
    df = pd.DataFrame(filas, columns=["feature", "tipo", "psi", "psi_nulo", "prueba", "estadistico", "p_valor", "n"])
    df["nivel"] = df["psi"].map(_nivel)
    df["confirma"] = df["p_valor"] < ALFA / max(k, 1)
    df["alerta"] = (df["psi"] >= np.maximum(PSI_ALERTA, df["psi_nulo"].fillna(0))) & df["confirma"]
    return df


# ---------------------------------------------------------------- deriva conceptual


def error_estandar(y, puntaje, grupos, metrica: str = "ap", n_boot: int = 200, semilla: int = C.SEMILLA) -> float:
    """Error estándar de AP o p@3 de un lote por bootstrap de publicaciones (el grupo de la CV): los
    pares de una publicación no son independientes, remuestrearlos sueltos subestima el ruido."""
    from sklearn.metrics import average_precision_score

    from src import tracking

    y, puntaje, grupos = np.asarray(y), np.asarray(puntaje), np.asarray(grupos)
    ids, inversa = np.unique(grupos, return_inverse=True)
    orden = np.argsort(inversa, kind="stable")
    limites = np.searchsorted(inversa[orden], np.arange(len(ids) + 1))
    filas_de = [orden[limites[i]:limites[i + 1]] for i in range(len(ids))]
    rng = np.random.default_rng(semilla)
    vals = []
    for _ in range(n_boot):
        elegidos = rng.integers(0, len(ids), len(ids))
        filas = np.concatenate([filas_de[i] for i in elegidos])
        if metrica == "ap":
            if 0 < y[filas].sum() < len(filas):
                vals.append(average_precision_score(y[filas], puntaje[filas]))
        else:  # p@3: cada copia remuestreada es una publicación distinta
            g = np.repeat(np.arange(len(elegidos)), [len(filas_de[i]) for i in elegidos])
            vals.append(tracking.precision_at_k(y[filas], puntaje[filas], g))
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def umbral_desempeno(media: float, std_cv: float, se_lote: float = 0.0, k: float = 2.0,
                     n_folds: int = C.N_FOLDS) -> float:
    """Piso de la métrica de un lote: media_CV − k·√(std_CV²/n_folds + se_lote²).

    La pregunta es si el lote es compatible con el nivel de desempeño del modelo. Ese nivel se
    estima con la media de la CV, cuya incertidumbre es std_CV/√5 (la std entre pliegues es la
    de UN pliegue, no la de la media); el lote agrega su propio ruido de muestreo (se_lote, por
    bootstrap). Sumar la std entera de la CV más el se del lote contaría el ruido de muestreo
    dos veces y dejaría el piso demasiado bajo: la alerta llegaría tarde.
    """
    return float(media - k * np.sqrt(std_cv ** 2 / n_folds + se_lote ** 2))


def deriva_conceptual(valor: float, media: float, std_cv: float, se_lote: float = 0.0, k: float = 2.0) -> dict:
    piso = umbral_desempeno(media, std_cv, se_lote, k)
    z = (valor - media) / np.sqrt(std_cv ** 2 / C.N_FOLDS + se_lote ** 2)
    return {"valor": float(valor), "piso": piso, "z": float(z), "cae": bool(valor < piso)}


# ---------------------------------------------------------------- diagnóstico (tabla 6.2)

DIAGNOSTICO = {
    (False, False): ("Sin deriva", "Ninguna: seguir monitoreando."),
    (True, False): ("Deriva de datos sin impacto",
                    "Revisar la fuente (Rol 1) y documentar; no se reentrena (la deriva sin caída "
                    "de desempeño no dispara el reentrenamiento)."),
    (True, True): ("Deriva de datos con impacto",
                   "Reentrenar con la ventana que incluye los lotes recientes con target; si el "
                   "challenger no supera al champion, revisar las features que derivaron."),
    (False, True): ("Deriva conceptual",
                    "Reentrenar: la relación features→target cambió. Si tras reentrenar sigue bajo "
                    "la línea base de negocio, pasar al respaldo (criterio de retirada)."),
}


def diagnostico(cambian_entradas: bool, cae_desempeno: bool | None) -> tuple[str, str]:
    """Diagnóstico y acción de la tabla 6.2. Sin target todavía (cae_desempeno=None), solo se
    puede hablar de las entradas."""
    if cae_desempeno is None:
        return ("Deriva de datos (desempeño pendiente)" if cambian_entradas else "Sin deriva de datos",
                "Esperar el target del lote (llega un lote después) para decidir.")
    return DIAGNOSTICO[(bool(cambian_entradas), bool(cae_desempeno))]


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Referencia de deriva (cuantiles y frecuencias del último año de train)")
    ap.add_argument("--construir", action="store_true")
    if ap.parse_args(argv).construir:
        ref = referencia_desde_train(pd.read_parquet(C.PARES_TRAIN))
        guardar_referencia(ref)
        log.info("Referencia %s: %d pares de %s, techo p@3 %.3f", RUTA_REFERENCIA.name, ref["n"],
                 ref["anios"], ref["techo_p3"])


if __name__ == "__main__":
    main()
