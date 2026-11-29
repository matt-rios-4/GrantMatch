"""Comparación de modelos por CV sobre una submuestra fija y los mismos pliegues. Dueño: Tech Lead.

03 (candidatos), 04 (tuning) y la CV de 05 usan la MISMA submuestra de publicaciones y la misma
asignación de pliegues (`data/processed/pliegues_cv.parquet`), así los números son comparables
entre fases. El ganador se reentrena en todo el train en 05. Todo registro pasa por
`tracking.registrar_corrida`.
"""
import numpy as np
import pandas as pd

from src import candidatos_avanzados as A
from src import contrato as C
from src import datos, tracking

FRAC = 0.2
MAX_PARES_POR_PUBLICACION = 500


def ruta_pliegues():
    """Con la muestra de desarrollo los pliegues van aparte: nunca pisan los de los datos reales."""
    return C.PROCESADOS / ("pliegues_cv_muestra.parquet" if datos.usar_muestra() else "pliegues_cv.parquet")


def carpeta_oof():
    return C.PROCESADOS / ("oof_muestra" if datos.usar_muestra() else "oof")


def cargar_submuestra(
    frac: float = FRAC, semilla: int = C.SEMILLA, max_pares: int | None = MAX_PARES_POR_PUBLICACION
) -> pd.DataFrame:
    """Submuestra de publicaciones del train, con el índice original de `pares_train`."""
    return datos.submuestra_publicaciones(
        datos.cargar_pares("train"), frac=frac, semilla=semilla, max_pares_por_publicacion=max_pares
    )


def asignar_pliegues(sub: pd.DataFrame, n_folds: int = C.N_FOLDS) -> pd.DataFrame:
    """GroupKFold por work_key. Devuelve índice original, llaves y número de pliegue por fila."""
    from sklearn.model_selection import GroupKFold

    pliegue = np.full(len(sub), -1, dtype=int)
    for k, (_, va) in enumerate(GroupKFold(n_splits=n_folds).split(sub, groups=sub[C.GRUPO])):
        pliegue[va] = k
    return pd.DataFrame({
        "indice": sub.index.to_numpy(),
        **{c: sub[c].to_numpy() for c in C.LLAVES},
        "pliegue": pliegue,
    })


def cargar_pliegues(sub: pd.DataFrame, ruta=None, guardar: bool = True) -> np.ndarray:
    """Pliegue de cada fila de `sub`. Se fija una vez y se reutiliza: si `ruta` existe se lee y se
    valida contra `sub` (mismas filas); si no, se calcula y se guarda."""
    ruta = ruta_pliegues() if ruta is None else ruta
    if ruta.exists():
        tabla = pd.read_parquet(ruta)
        if len(tabla) != len(sub) or not np.array_equal(tabla["indice"].to_numpy(), sub.index.to_numpy()):
            raise ValueError(f"{ruta} no corresponde a la submuestra actual: bórralo para regenerarlo")
        if not (tabla[C.LLAVES].to_numpy() == sub[C.LLAVES].to_numpy()).all():
            raise ValueError(f"{ruta} no coincide en llaves con la submuestra actual")
    else:
        tabla = asignar_pliegues(sub)
        if guardar:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            tabla.to_parquet(ruta, index=False)
    return tabla["pliegue"].to_numpy()


def cargar_experimento(ruta_pliegues=None, guardar: bool = True, **kwargs):
    """(sub, X, y, grupos, pliegues) de la submuestra fija."""
    sub = cargar_submuestra(**kwargs)
    pliegues = cargar_pliegues(sub, ruta_pliegues, guardar)
    X, y, g = datos.separar_xy(sub)
    return sub, X, y, g, pliegues


def describir_submuestra(sub: pd.DataFrame, completo: pd.DataFrame) -> pd.DataFrame:
    """Tamaño de la submuestra frente al train completo (filas, publicaciones, % positivos)."""
    def fila(d):
        return {
            "filas": len(d),
            "publicaciones": int(d[C.GRUPO].nunique()),
            "positivos": int(d[C.TARGET].sum()),
            "pct_positivos": 100 * float(d[C.TARGET].mean()),
        }
    return pd.DataFrame({"submuestra": fila(sub), "train_completo": fila(completo)}).T


def aprendizaje_tasa(estimador) -> float | None:
    """Tasa de aprendizaje del estimador (learning_rate o learning_rate_init), None si no aplica."""
    params = estimador.get_params()
    for nombre in ("learning_rate", "learning_rate_init"):
        v = params.get(nombre)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _modelo(estimador_o_pipeline):
    return estimador_o_pipeline if hasattr(estimador_o_pipeline, "steps") else A.armar(estimador_o_pipeline)


def evaluar_cv(
    nombre: str,
    estimador_o_pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    grupos: np.ndarray,
    pliegues: np.ndarray,
    familia: str,
    fase: str,
    params_extra: dict | None = None,
    registrar: bool = True,
    guardar_modelo: bool = True,
    dir_oof=None,
    nested: bool = False,
    tags_extra: dict | None = None,
) -> dict:
    """CV con los pliegues fijos, métrica de train (fit en toda la submuestra) y registro en MLflow.

    Devuelve `oof` (puntaje fuera de pliegue por fila), `por_fold`, `resultado` (todas las
    métricas, incluidos `train_*`, `cv_*_mean/std`, `brecha_*` y `segundos_entrenamiento`), `run_id`
    (None si `registrar=False`) y `modelo` (ajustado en la submuestra). Guarda el OOF en `dir_oof`.
    """
    modelo = _modelo(estimador_o_pipeline)
    evaluacion = tracking.evaluar_modelo(modelo, X, y, grupos, pliegues)
    run_id = None
    if registrar:
        tasa = aprendizaje_tasa(modelo.steps[-1][1])
        run_id, _ = tracking.registrar_corrida(
            modelo, nombre, familia, fase, X, y, grupos,
            params_extra={
                "evaluacion": "CV en submuestra fija",
                "submuestra_frac": FRAC,
                "submuestra_max_pares": MAX_PARES_POR_PUBLICACION,
                "tasa_aprendizaje": "" if tasa is None else tasa,
                **(params_extra or {}),
            },
            guardar_modelo=guardar_modelo,
            evaluacion=evaluacion,
            nested=nested,
            tags_extra=tags_extra,
        )
    if dir_oof is not False:
        carpeta = carpeta_oof() if dir_oof is None else dir_oof
        carpeta.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"indice": X.index.to_numpy(), "oof": evaluacion["oof"]}).to_parquet(
            carpeta / f"{nombre}.parquet", index=False
        )
    return {
        "run_id": run_id,
        "oof": evaluacion["oof"],
        "por_fold": evaluacion["por_fold"],
        "resultado": evaluacion["resultado"],
        "modelo": evaluacion["final"],
        "tasa_aprendizaje": aprendizaje_tasa(modelo.steps[-1][1]),
    }


def tabla_resultados(evaluaciones: dict[str, dict], familias: dict[str, str]) -> pd.DataFrame:
    """Una fila por modelo: AP train, AP CV media±std, brecha, p@3 CV media±std, tasa y segundos."""
    filas = []
    for nombre, ev in evaluaciones.items():
        r = ev["resultado"]
        filas.append({
            "modelo": nombre,
            "familia": familias[nombre],
            "ap_train": r["train_ap"],
            "ap_cv_mean": r["cv_ap_mean"],
            "ap_cv_std": r["cv_ap_std"],
            "brecha_ap": r["brecha_ap"],
            "p3_cv_mean": r["cv_p_at_3_mean"],
            "p3_cv_std": r["cv_p_at_3_std"],
            "tasa_aprendizaje": "—" if ev["tasa_aprendizaje"] is None else ev["tasa_aprendizaje"],
            "segundos": r["segundos_entrenamiento"],
            "segundos_cv": r["segundos_cv"],
            "run_id": ev["run_id"],
        })
    return pd.DataFrame(filas)
