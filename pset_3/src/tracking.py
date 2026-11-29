"""Evaluación y registro en MLflow. Dueño: Tech Lead.

Todos los modelos pasan por `registrar_corrida`, así comparten validación, métricas y lo que
pide la rúbrica: parámetros, datos (tabla, corte, hash), métricas de train y CV, tiempo, tags
(fase, familia, commit) y el pipeline con firma y ejemplo de entrada.
"""
import os
import re
import subprocess
import time
from contextlib import contextmanager

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from src import contrato as C
from src import datos


def precision_at_k(y, puntaje, grupos, k: int = C.K, semilla: int = C.SEMILLA) -> float:
    """Promedio por publicación de la fracción de pertinentes entre sus k mejores candidatos.

    Los empates se rompen al azar: con un puntaje constante (Dummy) el orden de las filas no
    debe decidir el resultado.
    """
    desempate = np.random.default_rng(semilla).random(len(y))
    df = pd.DataFrame({"y": y, "s": puntaje, "g": grupos, "d": desempate})
    df = df.sort_values(["g", "s", "d"], ascending=[True, False, True])
    top = df.groupby("g", sort=False).head(k)
    return float(top.groupby("g")["y"].mean().mean())


def puntuar(modelo, X) -> np.ndarray:
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return np.asarray(modelo.decision_function(X), dtype=float)


def metricas(y, puntaje, grupos) -> dict:
    return {
        C.METRICA_TECNICA: float(average_precision_score(y, puntaje)),
        C.METRICA_NEGOCIO: precision_at_k(y, puntaje, grupos),
    }


def validar(modelo, X, y, grupos, n_folds: int = C.N_FOLDS) -> dict:
    """GroupKFold por work_key: una publicación nunca está a la vez en train y en validación."""
    por_fold = []
    for idx_tr, idx_va in GroupKFold(n_splits=n_folds).split(X, y, grupos):
        m = clone(modelo).fit(X.iloc[idx_tr], y[idx_tr])
        por_fold.append(metricas(y[idx_va], puntuar(m, X.iloc[idx_va]), grupos[idx_va]))
    folds = pd.DataFrame(por_fold)
    res = {}
    for nombre in folds.columns:
        res[f"cv_{nombre}_mean"] = float(folds[nombre].mean())
        res[f"cv_{nombre}_std"] = float(folds[nombre].std(ddof=1))
    return res


def evaluar_modelo(modelo, X, y, grupos, pliegues=None) -> dict:
    """CV con pliegues dados (o GroupKFold por work_key), métricas por pliegue y de train.

    `pliegues` es un arreglo con el número de pliegue de cada fila; así 03, 04 y 05 comparan
    sobre exactamente las mismas particiones. Devuelve `resultado` (mismas llaves que usa
    `registrar_corrida`, más las métricas por pliegue y los segundos de CV), `oof` (puntaje fuera
    de pliegue por fila), `por_fold` (DataFrame) y `final` (modelo ajustado en todo X).
    """
    if pliegues is None:
        pliegues = np.empty(len(y), dtype=int)
        for k, (_, idx_va) in enumerate(GroupKFold(n_splits=C.N_FOLDS).split(X, y, grupos)):
            pliegues[idx_va] = k
    pliegues = np.asarray(pliegues)
    oof = np.full(len(y), np.nan)
    por_fold = []
    inicio_cv = time.perf_counter()
    for k in np.unique(pliegues):
        va = np.flatnonzero(pliegues == k)
        tr = np.flatnonzero(pliegues != k)
        if set(grupos[tr]) & set(grupos[va]):
            raise ValueError("Una publicación está a la vez en train y en validación")
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        oof[va] = puntuar(m, X.iloc[va])
        por_fold.append({"pliegue": int(k), **metricas(y[va], oof[va], grupos[va])})
    segundos_cv = time.perf_counter() - inicio_cv
    folds = pd.DataFrame(por_fold)
    resultado = {}
    for nombre in (C.METRICA_TECNICA, C.METRICA_NEGOCIO):
        resultado[f"cv_{nombre}_mean"] = float(folds[nombre].mean())
        resultado[f"cv_{nombre}_std"] = float(folds[nombre].std(ddof=1))
        for _, f in folds.iterrows():
            resultado[f"cv_{nombre}_pliegue{int(f['pliegue'])}"] = float(f[nombre])
    resultado["segundos_cv"] = segundos_cv
    inicio = time.perf_counter()
    final = clone(modelo).fit(X, y)
    resultado["segundos_entrenamiento"] = time.perf_counter() - inicio
    for k, v in metricas(y, puntuar(final, X), grupos).items():
        resultado[f"train_{k}"] = v
    for k in (C.METRICA_TECNICA, C.METRICA_NEGOCIO):
        resultado[f"brecha_{k}"] = resultado[f"train_{k}"] - resultado[f"cv_{k}_mean"]
    return {"resultado": resultado, "oof": oof, "por_fold": folds, "final": final}


def commit_git() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.RAIZ, text=True).strip()
        sucio = subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=C.RAIZ, text=True)
        return sha + ("-dirty" if sucio.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def _params_planos(modelo) -> dict:
    params = modelo.get_params(deep=True)
    return {k: str(v)[:250] for k, v in params.items() if not hasattr(v, "get_params")}


def _ejemplo_entrada(X: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Ejemplo de entrada (y por tanto firma) del modelo registrado.

    - Las columnas de texto se declaran str: MLflow no infiere el tipo de una columna toda en None.
    - Las columnas enteras se declaran float64: con firma `long` MLflow rechaza un NaN en servicio
      ("integer column with missing values"), y un campo faltante es un caso normal al puntuar.
    """
    ejemplo = X.head(n).copy()
    texto = ejemplo.select_dtypes(include="object").columns
    ejemplo[texto] = ejemplo[texto].astype("string")
    enteras = ejemplo.select_dtypes(include="integer").columns
    ejemplo[enteras] = ejemplo[enteras].astype("float64")
    return ejemplo


# Lo que el artefacto necesita para puntuar texto nuevo: el pipeline calcula el embedding MiniLM.
PAQUETES_SERVICIO = ("sentence-transformers", "transformers", "torch", "lightgbm")


def requisitos_servicio() -> list[str]:
    """`paquete==versión` de `PAQUETES_SERVICIO`, con las versiones fijadas en requirements.txt."""
    fijados = {}
    for linea in (C.RAIZ / "requirements.txt").read_text().splitlines():
        m = re.match(r"\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#]+)", linea)
        if m:
            fijados[m.group(1).lower()] = m.group(2)
    faltan = [p for p in PAQUETES_SERVICIO if p not in fijados]
    if faltan:
        raise ValueError(f"requirements.txt no fija la versión de {faltan}")
    return [f"{p}=={fijados[p]}" for p in PAQUETES_SERVICIO]


def _params_datos(manifest: dict) -> dict:
    """Procedencia de los datos: tabla, corte y los dos hashes (parquet de train y CSV de la OBT)."""
    params = {
        "datos_tabla": manifest["tabla_origen"],
        "datos_corte": manifest["fecha_corte"],
        "datos_hash": manifest["sha256"],
    }
    if manifest.get("sha256_obt_csv"):
        params["datos_hash_obt_csv"] = manifest["sha256_obt_csv"]
    return params


def configurar_mlflow(experimento: str | None = None) -> None:
    """`experimento` solo se usa para pruebas (p. ej. un experimento temporal de desarrollo)."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
    mlflow.set_experiment(experimento or C.EXPERIMENTO)


def registrar_corrida(
    modelo,
    nombre: str,
    familia: str,
    fase: str,
    X: pd.DataFrame,
    y: np.ndarray,
    grupos: np.ndarray,
    params_extra: dict | None = None,
    nested: bool = False,
    guardar_modelo: bool = True,
    extra_pip_requirements: list[str] | None = None,
    pliegues=None,
    evaluacion: dict | None = None,
    tags_extra: dict | None = None,
    pyfunc_predict_fn: str | None = None,
) -> tuple[str, dict]:
    """Valida con CV, entrena con todo train, registra la corrida y devuelve (run_id, métricas).

    Registra: semilla y parámetros del modelo, procedencia de los datos (tabla, corte, hash del
    parquet y de la OBT), métricas de train y de CV (media y desviación, y por pliegue), segundos,
    tags (fase, familia, commit) y el pipeline con firma e input_example. El modelo declara
    `extra_pip_requirements` (por defecto `requisitos_servicio()`) para poder puntuar texto nuevo.
    `pyfunc_predict_fn` (opcional) fija la función del pyfunc del modelo registrado (p. ej. "predict_proba").
    """
    if fase not in C.FASES:
        raise ValueError(f"fase debe ser una de {C.FASES}")
    if familia not in C.FAMILIAS:
        raise ValueError(f"familia debe ser una de {C.FAMILIAS}")

    # `evaluacion` (salida de evaluar_modelo) evita repetir la CV cuando el llamador ya la hizo
    evaluacion = evaluacion or evaluar_modelo(modelo, X, y, grupos, pliegues)
    resultado, final = evaluacion["resultado"], evaluacion["final"]

    manifest = datos.leer_manifest()
    with mlflow.start_run(run_name=nombre, nested=nested) as run:
        mlflow.set_tags({"fase": fase, "familia": familia, "git_commit": commit_git(), **(tags_extra or {})})
        mlflow.log_params({
            "semilla": C.SEMILLA,
            "n_folds": C.N_FOLDS,
            "esquema_cv": "GroupKFold(work_key)",
            **_params_datos(manifest),
            "datos_filas": len(X),
            "datos_positivos": int(np.sum(y)),
            "datos_publicaciones": int(pd.Series(grupos).nunique()),
            **_params_planos(modelo),
            **(params_extra or {}),
        })
        mlflow.log_metrics(resultado)
        if guardar_modelo:
            ejemplo = _ejemplo_entrada(X)
            # con pyfunc_predict_fn="predict_proba" el pyfunc devuelve las dos columnas de probabilidad y la
            # firma las declara; por defecto devuelve la clase y la firma declara el puntaje de la clase 1
            salida = final.predict_proba(ejemplo) if pyfunc_predict_fn == "predict_proba" else puntuar(final, ejemplo)
            mlflow.sklearn.log_model(
                final,
                artifact_path="modelo",
                signature=infer_signature(ejemplo, salida),
                input_example=ejemplo,
                **({"pyfunc_predict_fn": pyfunc_predict_fn} if pyfunc_predict_fn else {}),
                extra_pip_requirements=(
                    requisitos_servicio() if extra_pip_requirements is None else extra_pip_requirements
                ),
            )
        return run.info.run_id, resultado


@contextmanager
def corrida_padre(nombre: str, familia: str, fase: str, params: dict | None = None):
    """Corrida padre de una búsqueda: las hijas se registran con `registrar_corrida(nested=True)`
    mientras el bloque está abierto. Devuelve el run_id; las métricas finales van con `resumir_padre`."""
    if fase not in C.FASES:
        raise ValueError(f"fase debe ser una de {C.FASES}")
    if familia not in C.FAMILIAS:
        raise ValueError(f"familia debe ser una de {C.FAMILIAS}")
    manifest = datos.leer_manifest()
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags({"fase": fase, "familia": familia, "git_commit": commit_git(), "rol_corrida": "padre"})
        mlflow.log_params({"semilla": C.SEMILLA, "n_folds": C.N_FOLDS, **_params_datos(manifest), **(params or {})})
        yield run.info.run_id


def resumir_padre(metricas: dict, params: dict | None = None, tags: dict | None = None) -> None:
    """Registra en la corrida padre activa la mejor configuración y su mejora."""
    mlflow.log_metrics({k: float(v) for k, v in metricas.items()})
    mlflow.log_params({k: str(v)[:250] for k, v in (params or {}).items()})
    mlflow.set_tags({k: str(v) for k, v in (tags or {}).items()})


def registrar_externa(
    nombre: str,
    familia: str,
    fase: str,
    metricas_cv: dict,
    n_filas: int,
    params_extra: dict | None = None,
    metricas_extra: dict | None = None,
    artefactos: list | None = None,
    tags_extra: dict | None = None,
    nested: bool = False,
) -> str:
    """Registra un modelo que no es un estimador sklearn (p. ej. el LLM con prompting).

    No entrena ni valida: recibe las métricas ya calculadas sobre las filas evaluadas
    (`ap`, `p_at_3`) y las guarda como `cv_<m>_mean`, igual que `registrar_corrida`, con los
    mismos tags y parámetros de datos. Los `artefactos` (rutas) se suben a `artefactos/`.
    """
    if fase not in C.FASES:
        raise ValueError(f"fase debe ser una de {C.FASES}")
    if familia not in C.FAMILIAS:
        raise ValueError(f"familia debe ser una de {C.FAMILIAS}")
    manifest = datos.leer_manifest()
    with mlflow.start_run(run_name=nombre, nested=nested) as run:
        mlflow.set_tags({"fase": fase, "familia": familia, "git_commit": commit_git(), **(tags_extra or {})})
        mlflow.log_params({
            "semilla": C.SEMILLA,
            **_params_datos(manifest),
            "datos_filas": n_filas,
            **(params_extra or {}),
        })
        mlflow.log_metrics({f"cv_{k}_mean": float(v) for k, v in metricas_cv.items()})
        mlflow.log_metrics({k: float(v) for k, v in (metricas_extra or {}).items()})
        for ruta in artefactos or []:
            mlflow.log_artifact(str(ruta), artifact_path="artefactos")
        return run.info.run_id
