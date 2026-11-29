"""Selección del modelo final (notebook 05). Dueño: Tech Lead.

Funciones sin estado para: comparar ganador y segundo pliegue a pliegue, evaluar con CV aleatoria
(a propósito con fuga entre pares de la misma publicación), elegir el umbral de decisión por costo
esperado, explicar el modelo (permutación y oclusión) y registrar las corridas finales y el registry.
"""
import hashlib
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold

from src import candidatos_avanzados as A
from src import contrato as C
from src import datos, tracking

ANIO_TEST_DEV = 2024  # con la muestra de fixtures (2017-2024) el "test" de desarrollo es el último año


# ---------------------------------------------------------------- datos


def hash_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def info_test(test: pd.DataFrame) -> dict:
    """Tabla, corte, hash, filas y publicaciones del test (del manifest; calculados si no vienen)."""
    m = datos.leer_manifest()
    if not datos.usar_muestra() and "test" in m:
        t = m["test"]
        return {"datos_test_tabla": m["tabla_origen"], "datos_test_corte": m["fecha_corte"],
                "datos_test_hash": t["sha256"], "datos_test_filas": t["filas"],
                "datos_test_positivos": t["positivos"], "datos_test_publicaciones": t["publicaciones"],
                "datos_test_anio": m["anio_test"]}
    llaves = test[C.LLAVES].astype(str).agg("|".join, axis=1).sort_values()
    return {"datos_test_tabla": m["tabla_origen"], "datos_test_corte": m["fecha_corte"],
            "datos_test_hash": hashlib.sha256("\n".join(llaves).encode()).hexdigest(),
            "datos_test_filas": len(test), "datos_test_positivos": int(test[C.TARGET].sum()),
            "datos_test_publicaciones": int(test[C.GRUPO].nunique()), "datos_test_anio": ANIO_TEST_DEV}


def verificar_hash_test() -> None:
    """Con datos reales, el parquet de test debe coincidir con el hash del manifest."""
    if datos.usar_muestra():
        return
    esperado = datos.leer_manifest()["test"]["sha256"]
    real = hash_archivo(C.PARES_TEST)
    if real != esperado:
        raise ValueError(f"pares_test.parquet ({real}) no coincide con el manifest ({esperado})")


def cargar_test() -> pd.DataFrame:
    """Test 2025 (datos reales). Con la muestra de desarrollo: el último año de las fixtures."""
    if datos.usar_muestra():
        pares = datos.cargar_pares("train")
        return pares[pares["publication_year"] == ANIO_TEST_DEV]
    return datos.cargar_pares("test")


def cargar_train() -> pd.DataFrame:
    """Train 2017-2024 (datos reales). Con la muestra de desarrollo: los años anteriores al test de desarrollo."""
    pares = datos.cargar_pares("train")
    if datos.usar_muestra():
        return pares[pares["publication_year"] < ANIO_TEST_DEV]
    return pares


# ---------------------------------------------------------------- modelos


def modelo_tuneado(nombre: str, mejores: dict):
    """Pipeline del candidato con la mejor configuración de `tuning_mejores.json`."""
    cand = A.candidatos()[nombre]
    hp = {f"modelo__{k}": (tuple(v) if isinstance(v, list) else v)
          for k, v in mejores["modelos"][nombre]["hiperparametros"].items()}
    return A.armar(clone(cand["estimador"])).set_params(**hp)


def ranking_tuneados(mejores: dict) -> pd.DataFrame:
    """Modelos tuneados ordenados por AP de CV (media); desempate por menor desviación."""
    filas = [{"modelo": m, "ap_cv_mean": v["metricas"]["cv_ap_mean"], "ap_cv_std": v["metricas"]["cv_ap_std"],
              "p3_cv_mean": v["metricas"]["cv_p_at_3_mean"], "p3_cv_std": v["metricas"]["cv_p_at_3_std"],
              "segundos_fit": v["metricas"]["segundos_entrenamiento"], "hija_run_id": v["hija_run_id"]}
             for m, v in mejores["modelos"].items()]
    return pd.DataFrame(filas).sort_values(["ap_cv_mean", "ap_cv_std"], ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- CV: pareada y aleatoria


def comparar_pareado(a, b) -> dict:
    """Diferencia a−b por pliegue (mismos pliegues) y si supera la variación entre pliegues.

    Mismo criterio que `tuning.veredicto`: la diferencia de medias supera la mayor de las dos
    desviaciones entre pliegues. Se reporta también la desviación de la diferencia pareada.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    umbral = max(a.std(ddof=1), b.std(ddof=1))
    return {
        "delta_medio": float(d.mean()), "std_delta_pareada": float(d.std(ddof=1)),
        "umbral_std_pliegues": float(umbral), "pliegues_a_gana": int((d > 0).sum()), "n_pliegues": len(d),
        "supera_variacion": bool(abs(d.mean()) > umbral),
    }


def pliegues_aleatorios(n: int, n_folds: int = C.N_FOLDS, semilla: int = C.SEMILLA) -> np.ndarray:
    """KFold(shuffle) por fila, sin agrupar: un par cae en un pliegue sin importar su publicación."""
    p = np.empty(n, dtype=int)
    for k, (_, va) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=semilla).split(np.arange(n))):
        p[va] = k
    return p


def publicaciones_partidas(grupos, pliegues) -> int:
    """Publicaciones cuyos pares quedan en más de un pliegue (fuga entre entrenamiento y validación)."""
    return int((pd.Series(np.asarray(pliegues)).groupby(np.asarray(grupos)).nunique() > 1).sum())


def cv_con_pliegues(modelo, X, y, grupos, pliegues) -> dict:
    """CV con pliegues dados, sin exigir que las publicaciones estén separadas (CV aleatoria)."""
    pliegues = np.asarray(pliegues)
    oof = np.full(len(y), np.nan)
    filas = []
    t0 = time.perf_counter()
    for k in np.unique(pliegues):
        va, tr = np.flatnonzero(pliegues == k), np.flatnonzero(pliegues != k)
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        oof[va] = tracking.puntuar(m, X.iloc[va])
        filas.append({"pliegue": int(k), **tracking.metricas(y[va], oof[va], grupos[va])})
    return {"oof": oof, "por_fold": pd.DataFrame(filas), "segundos_cv": time.perf_counter() - t0,
            "publicaciones_partidas": publicaciones_partidas(grupos, pliegues)}


# ---------------------------------------------------------------- costo y umbral


def curva_costo(y, puntaje, c_fn: float, c_fp: float) -> pd.DataFrame:
    """Costo total para cada umbral posible (se alerta si puntaje >= umbral). Incluye "no alertar nada"
    (umbral = +inf). Exacta: recorre los puntajes distintos, sin rejilla."""
    y, puntaje = np.asarray(y).astype(int), np.asarray(puntaje, float)
    orden = np.argsort(-puntaje, kind="stable")
    ys, ss = y[orden], puntaje[orden]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    ultimo = np.r_[ss[1:] != ss[:-1], True]  # último índice de cada puntaje distinto
    p = int(y.sum())
    tabla = pd.DataFrame({
        "umbral": np.r_[np.inf, ss[ultimo]], "alertas": np.r_[0, np.flatnonzero(ultimo) + 1],
        "tp": np.r_[0, tp[ultimo]], "fp": np.r_[0, fp[ultimo]],
    })
    tabla["fn"] = p - tabla["tp"]
    tabla["costo"] = c_fn * tabla["fn"] + c_fp * tabla["fp"]
    return tabla


def umbral_optimo(y, puntaje, c_fn: float, c_fp: float) -> dict:
    """Umbral que minimiza el costo esperado total sobre (y, puntaje). Con empate, el más alto."""
    t = curva_costo(y, puntaje, c_fn, c_fp)
    mejor = t.loc[t["costo"].idxmin()]
    return {"umbral": float(mejor["umbral"]), "costo": float(mejor["costo"]),
            "costo_medio_por_par": float(mejor["costo"] / len(y))}


def _mascara_top_k(puntaje, grupos, k: int, semilla: int = C.SEMILLA) -> np.ndarray:
    df = pd.DataFrame({"s": np.asarray(puntaje, float), "g": np.asarray(grupos), "d": np.random.default_rng(semilla).random(len(puntaje))})
    orden = df.sort_values(["g", "s", "d"], ascending=[True, False, True])
    rango = orden.groupby("g", sort=False).cumcount().to_numpy()
    mascara = np.zeros(len(df), bool)
    mascara[orden.index.to_numpy()[rango < k]] = True
    return mascara


def evaluar_politica(y, puntaje, grupos, c_fn: float, c_fp: float, umbral: float | None = None,
                     k: int | None = None) -> dict:
    """Costo y métricas de una política de alertas: umbral, top-k por publicación, o ambas (intersección)."""
    y = np.asarray(y).astype(int)
    alerta = np.ones(len(y), bool)
    if umbral is not None:
        alerta &= np.asarray(puntaje, float) >= umbral
    if k is not None:
        alerta &= _mascara_top_k(puntaje, grupos, k)
    tp, fp = int((alerta & (y == 1)).sum()), int((alerta & (y == 0)).sum())
    fn = int(y.sum()) - tp
    n_pub = len(pd.unique(np.asarray(grupos)))
    costo = c_fn * fn + c_fp * fp
    return {"alertas": int(alerta.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(int(y.sum()), 1),
            "alertas_por_publicacion": float(alerta.sum() / n_pub), "costo": float(costo),
            "costo_por_publicacion": float(costo / n_pub), "costo_fn": float(c_fn * fn), "costo_fp": float(c_fp * fp)}


def sensibilidad_ratio(y_oof, s_oof, y_test, s_test, g_test, ratios, c_fp: float) -> pd.DataFrame:
    """Para cada ratio c_fn/c_fp: umbral elegido en OOF y costo en test (umbral, top-3 y sin modelo)."""
    filas = []
    for r in ratios:
        c_fn = r * c_fp
        u = umbral_optimo(y_oof, s_oof, c_fn, c_fp)["umbral"]
        pol = evaluar_politica(y_test, s_test, g_test, c_fn, c_fp, umbral=u)
        top3 = evaluar_politica(y_test, s_test, g_test, c_fn, c_fp, k=C.K)
        nada = evaluar_politica(y_test, s_test, g_test, c_fn, c_fp, umbral=np.inf)
        todo = evaluar_politica(y_test, s_test, g_test, c_fn, c_fp)
        filas.append({"ratio_fn_fp": r, "umbral_oof": u, "costo_umbral": pol["costo"], "recall_umbral": pol["recall"],
                      "precision_umbral": pol["precision"], "costo_top3": top3["costo"], "costo_no_alertar": nada["costo"],
                      "costo_alertar_todo": todo["costo"]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- explicabilidad


def _partes(modelo):
    prep = modelo.named_steps["prep"]
    return prep.named_steps["features"], prep.named_steps["columnas"], modelo.named_steps["modelo"]


def _puntuar_features(modelo, F: pd.DataFrame) -> np.ndarray:
    _, columnas, est = _partes(modelo)
    Z = columnas.transform(F)
    return est.predict_proba(Z)[:, 1] if hasattr(est, "predict_proba") else np.asarray(est.decision_function(Z), float)


def importancia_permutacion(modelo, X, y, grupos, pliegues, n_repeats: int = 3, semilla: int = C.SEMILLA) -> pd.DataFrame:
    """Caída de AP y p@3 al permutar cada feature derivada en el pliegue de validación (ajustando en el resto).

    Se permuta la feature ya construida (no la columna cruda): el coseno de embeddings, p. ej., es una
    sola feature que sale de cuatro columnas de texto. Devuelve media y desviación entre pliegues.
    """
    rng = np.random.default_rng(semilla)
    pliegues = np.asarray(pliegues)
    filas = []
    for k in np.unique(pliegues):
        va, tr = np.flatnonzero(pliegues == k), np.flatnonzero(pliegues != k)
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        construir, _, _ = _partes(m)
        F = construir.transform(X.iloc[va]).reset_index(drop=True)
        base = tracking.metricas(y[va], _puntuar_features(m, F), grupos[va])
        for col in F.columns:
            caidas = []
            for _ in range(n_repeats):
                Fp = F.copy()
                Fp[col] = rng.permutation(F[col].to_numpy())
                met = tracking.metricas(y[va], _puntuar_features(m, Fp), grupos[va])
                caidas.append([base[C.METRICA_TECNICA] - met[C.METRICA_TECNICA], base[C.METRICA_NEGOCIO] - met[C.METRICA_NEGOCIO]])
            c = np.mean(caidas, axis=0)
            filas.append({"pliegue": int(k), "feature": col, "caida_ap": c[0], "caida_p3": c[1]})
    d = pd.DataFrame(filas)
    out = d.groupby("feature").agg(caida_ap_mean=("caida_ap", "mean"), caida_ap_std=("caida_ap", "std"),
                                   caida_p3_mean=("caida_p3", "mean"), caida_p3_std=("caida_p3", "std"))
    return out.sort_values("caida_ap_mean", ascending=False)


def referencia_features(modelo, X_ref: pd.DataFrame) -> pd.Series:
    """Valor de referencia por feature (mediana de las numéricas, moda de las categóricas) para la oclusión."""
    construir, _, _ = _partes(modelo)
    F = construir.transform(X_ref)
    ref = {}
    for c in F.columns:
        ref[c] = F[c].mode(dropna=True).iloc[0] if F[c].dtype == object else float(F[c].median())
    return pd.Series(ref)


def explicar_oclusion(modelo, X_filas: pd.DataFrame, referencia: pd.Series) -> pd.DataFrame:
    """Por par: puntaje y cuánto cambia al reemplazar cada feature por su valor de referencia.

    Un valor positivo en `feature` significa que esa feature SUBE el puntaje frente a un par típico.
    Es una explicación local aproximada (una feature a la vez, sin interacciones): no suma al puntaje.
    """
    construir, _, _ = _partes(modelo)
    F = construir.transform(X_filas).reset_index(drop=True)
    base = _puntuar_features(modelo, F)
    out = {"puntaje": base}
    for c in F.columns:
        Fo = F.copy()
        Fo[c] = referencia[c]
        out[c] = base - _puntuar_features(modelo, Fo)
    return pd.DataFrame(out)


def medir_inferencia(modelo, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """(puntajes, segundos por 1000 pares) puntuando X completo, incluyendo la construcción de features."""
    t0 = time.perf_counter()
    s = tracking.puntuar(modelo, X)
    return s, (time.perf_counter() - t0) / max(len(X), 1) * 1000


def ap_medio_por_publicacion(y, puntaje, grupos) -> float:
    """Promedio de la average precision calculada dentro de cada publicación (las que tienen algún positivo)."""
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(puntaje, float), "g": np.asarray(grupos)})
    aps = [average_precision_score(d["y"], d["s"]) for _, d in df.groupby("g") if d["y"].sum() > 0]
    return float(np.mean(aps))


# ---------------------------------------------------------------- registro


def registrar_final(modelo_sin_ajustar, modelo_ajustado, nombre: str, familia: str, X, y, grupos,
                    metricas: dict, params_extra: dict, tags_extra: dict | None = None,
                    json_artefactos: dict[str, dict] | None = None, figuras: dict | None = None) -> str:
    """Corrida `fase=final`: modelo ajustado en todo train, con firma/ejemplo y las métricas ya calculadas.

    `metricas` trae todo lo que va a MLflow (train, CV de referencia, test, segundos). `json_artefactos`
    y `figuras` ({ruta_en_artefactos: dict | figura de matplotlib}) se adjuntan a la misma corrida.
    """
    run_id, _ = tracking.registrar_corrida(
        modelo_sin_ajustar, nombre, familia, "final", X, y, grupos,
        params_extra=params_extra, tags_extra=tags_extra,
        evaluacion={"resultado": metricas, "final": modelo_ajustado}, pyfunc_predict_fn="predict_proba",
    )
    with mlflow.start_run(run_id=run_id):
        for ruta, d in (json_artefactos or {}).items():
            mlflow.log_dict(json.loads(json.dumps(d, default=float)), ruta)
        for ruta, fig in (figuras or {}).items():
            mlflow.log_figure(fig, ruta)
    return run_id


def promover(run_id: str, alias: str, nombre: str = C.MODELO_REGISTRADO, descripcion: str = "") -> int:
    """Registra `runs:/<run_id>/modelo` como nueva versión de `nombre` y le pone `alias`. Devuelve la versión."""
    cliente = MlflowClient()
    try:
        cliente.create_registered_model(nombre)
    except mlflow.exceptions.MlflowException:
        pass  # ya existe
    mv = cliente.create_model_version(nombre, f"runs:/{run_id}/modelo", run_id, description=descripcion)
    for _ in range(60):
        if cliente.get_model_version(nombre, mv.version).status == "READY":
            break
        time.sleep(1)
    cliente.set_registered_model_alias(nombre, alias, mv.version)
    return int(mv.version)
