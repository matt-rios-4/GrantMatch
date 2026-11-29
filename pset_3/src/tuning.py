"""Búsqueda aleatoria de hiperparámetros con corridas anidadas. Dueño: Tech Lead.

Cada configuración se evalúa con `experimentos.evaluar_cv` (misma submuestra y mismos pliegues que 03)
y queda como corrida hija de una corrida padre por modelo, con `fase=tuning`.
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

from src import candidatos_avanzados as A
from src import contrato as C
from src import experimentos as E
from src import tracking
from src.espacios import loguniform_int

MAX_ITER_MLP = 200  # el valor por defecto de sklearn: acota el costo de las 30 configuraciones


def espacio_de_tuning(modelo: str, espacio: dict) -> dict:
    """Espacio del candidato con el único ajuste de costo: en los MLP `max_iter` llega a 200."""
    espacio = dict(espacio)
    if "modelo__max_iter" in espacio and modelo.startswith("mlp"):
        espacio["modelo__max_iter"] = loguniform_int(20, MAX_ITER_MLP)
    return espacio


def muestrear(espacio: dict, n: int, semilla: int = C.SEMILLA) -> list[dict]:
    """n configuraciones; dependen solo de la semilla, no de los resultados."""
    return list(ParameterSampler(espacio, n_iter=n, random_state=semilla))


def _describir(dist) -> tuple[str, str]:
    if isinstance(dist, (list, tuple)):
        return "categórica", ", ".join(str(v) for v in dist)
    if isinstance(dist, loguniform_int):
        return "log (entera)", f"[{dist.a}, {dist.b}]"
    nombre = getattr(getattr(dist, "dist", None), "name", "")
    args = getattr(dist, "args", ())
    if nombre == "loguniform":
        return "log", f"[{args[0]:g}, {args[1]:g}]"
    if nombre == "uniform":
        return "uniforme", f"[{args[0]:g}, {args[0] + args[1]:g}]"
    if nombre == "randint":
        return "uniforme (entera)", f"[{args[0]}, {args[1] - 1}]"
    return "otra", repr(dist)


def describir_espacios(espacios: dict[str, dict]) -> pd.DataFrame:
    filas = []
    for modelo, esp in espacios.items():
        for nombre, dist in esp.items():
            escala, rango = _describir(dist)
            filas.append({"modelo": modelo, "hiperparámetro": nombre.removeprefix("modelo__"),
                          "rango": rango, "escala": escala})
    return pd.DataFrame(filas)


def veredicto(delta: float, std_tuneado: float, std_default: float) -> tuple[str, float]:
    """'mejora' solo si delta supera la mayor de las dos desviaciones entre pliegues."""
    umbral = max(std_tuneado, std_default)
    return ("mejora" if delta > umbral else "dentro del ruido"), umbral


def _resumen_modelo(d: pd.DataFrame, default: dict) -> dict:
    mejor = d.loc[d["cv_ap_mean"].idxmax()]
    fila = {"config": int(mejor["config"]), "brecha default": default["brecha_ap"], "brecha tuneado": mejor["brecha_ap"],
            "segundos default": default["segundos_entrenamiento"], "segundos tuneado": mejor["segundos_entrenamiento"]}
    for etq, clave in (("AP", "ap"), ("p@3", "p_at_3")):
        dm, ds = default[f"cv_{clave}_mean"], default[f"cv_{clave}_std"]
        tm, ts = mejor[f"cv_{clave}_mean"], mejor[f"cv_{clave}_std"]
        delta = tm - dm
        v, umbral = veredicto(delta, ts, ds)
        fila.update({
            f"{etq} default": f"{dm:.4f} ± {ds:.4f}", f"{etq} tuneado": f"{tm:.4f} ± {ts:.4f}",
            f"{etq} default_m": dm, f"{etq} default_s": ds, f"{etq} tuneado_m": tm, f"{etq} tuneado_s": ts,
            f"Δ {etq}": delta, f"umbral {etq}": umbral, f"veredicto {etq}": v,
        })
    return fila


def buscar(nombre: str, candidato: dict, espacio: dict, X, y, grupos, pliegues, default: dict,
           n_config: int = 30, semilla: int = C.SEMILLA, fase: str = "tuning", log=print):
    """Búsqueda aleatoria de `n_config` configuraciones. Devuelve (DataFrame de hijas, run_id del padre)."""
    configs = muestrear(espacio, n_config, semilla)
    filas = []
    params_padre = {
        "metodo_busqueda": "aleatoria (ParameterSampler)", "n_configuraciones": n_config, "semilla_busqueda": semilla,
        "modelo_base": nombre, "referencia_default_run_id": default.get("run_id", ""),
        "espacio": "; ".join(f"{k.removeprefix('modelo__')}={' '.join(_describir(v))}" for k, v in espacio.items())[:250],
        "datos_filas": len(X),
    }
    with tracking.corrida_padre(f"tuning-{nombre}", candidato["familia"], fase, params_padre) as padre_id:
        for i, cfg in enumerate(configs):
            t = time.perf_counter()
            pipe = A.armar(clone(candidato["estimador"])).set_params(**cfg)
            ev = E.evaluar_cv(
                f"{nombre}-cfg{i:02d}", pipe, X, y, grupos, pliegues, candidato["familia"], fase,
                params_extra={"busqueda": "aleatoria", "config_idx": i, "semilla_busqueda": semilla, "modelo_base": nombre},
                nested=True, tags_extra={"modelo_base": nombre, "config_idx": str(i)}, dir_oof=False,
            )
            r = ev["resultado"]
            filas.append({"modelo": nombre, "config": i, **{k: v for k, v in cfg.items()}, **r,
                          "segundos_total": time.perf_counter() - t, "run_id": ev["run_id"], "padre_run_id": padre_id})
            log(f"{nombre} cfg{i:02d} AP cv {r['cv_ap_mean']:.4f}±{r['cv_ap_std']:.4f} | p@3 {r['cv_p_at_3_mean']:.4f} | "
                f"brecha {r['brecha_ap']:.4f} | {time.perf_counter() - t:5.0f}s | run {ev['run_id']}")
        d = pd.DataFrame(filas)
        res = _resumen_modelo(d, default)
        mejor = d.loc[d["cv_ap_mean"].idxmax()]
        tracking.resumir_padre(
            {"mejor_cv_ap_mean": mejor["cv_ap_mean"], "mejor_cv_ap_std": mejor["cv_ap_std"],
             "mejor_cv_p_at_3_mean": mejor["cv_p_at_3_mean"], "mejor_cv_p_at_3_std": mejor["cv_p_at_3_std"],
             "mejor_train_ap": mejor["train_ap"], "mejor_brecha_ap": mejor["brecha_ap"],
             "mejor_segundos_entrenamiento": mejor["segundos_entrenamiento"],
             "default_cv_ap_mean": default["cv_ap_mean"], "default_cv_ap_std": default["cv_ap_std"],
             "default_cv_p_at_3_mean": default["cv_p_at_3_mean"],
             "mejora_ap_vs_default": res["Δ AP"], "mejora_p_at_3_vs_default": res["Δ p@3"]},
            params={f"mejor_{k.removeprefix('modelo__')}": mejor[k] for k in espacio},
            tags={"mejor_run_id": mejor["run_id"], "veredicto_ap": res["veredicto AP"], "veredicto_p_at_3": res["veredicto p@3"]},
        )
    return d, padre_id


def resumir(resultados: dict[str, pd.DataFrame], default: dict[str, dict], padres: dict[str, str]):
    """(tabla resumen por modelo, dict `mejores` para tuning_mejores.json)."""
    filas, mejores = {}, {}
    for m, d in resultados.items():
        filas[m] = _resumen_modelo(d, default[m])
        mejor = d.loc[d["cv_ap_mean"].idxmax()]
        hp = [c for c in d.columns if c.startswith("modelo__")]
        mejores[m] = {
            "padre_run_id": padres[m], "hija_run_id": mejor["run_id"], "default_run_id": default[m].get("run_id"),
            "config": int(mejor["config"]),
            "hiperparametros": {c.removeprefix("modelo__"): (v.item() if hasattr(v, "item") else v)
                                for c, v in ((c, mejor[c]) for c in hp)},
            "metricas": {k: float(mejor[k]) for k in ("cv_ap_mean", "cv_ap_std", "cv_p_at_3_mean", "cv_p_at_3_std",
                                                      "train_ap", "brecha_ap", "segundos_entrenamiento", "segundos_cv")},
            "default": {k: float(default[m][k]) for k in ("cv_ap_mean", "cv_ap_std", "cv_p_at_3_mean", "cv_p_at_3_std",
                                                          "brecha_ap", "segundos_entrenamiento")},
            "delta_ap": filas[m]["Δ AP"], "umbral_ap": filas[m]["umbral AP"], "veredicto_ap": filas[m]["veredicto AP"],
            "delta_p3": filas[m]["Δ p@3"], "umbral_p3": filas[m]["umbral p@3"], "veredicto_p3": filas[m]["veredicto p@3"],
        }
    return pd.DataFrame(filas).T, mejores
