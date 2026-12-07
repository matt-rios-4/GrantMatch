import mlflow
import pytest
from sklearn.linear_model import LogisticRegression
from scipy.stats import loguniform

from src import contrato as C
from src import experimentos as E
from src import tracking, tuning
from src.espacios import loguniform_int


def test_muestrear_es_reproducible_y_respeta_rangos():
    esp = {"modelo__C": loguniform(1e-3, 1e2), "modelo__k": loguniform_int(4, 128), "modelo__f": [1, 2, 3]}
    a, b = tuning.muestrear(esp, 30, 42), tuning.muestrear(esp, 30, 42)
    assert a == b and len(a) == 30
    assert all(1e-3 <= c["modelo__C"] <= 1e2 and 4 <= c["modelo__k"] <= 128 for c in a)


def test_veredicto_usa_el_criterio_mas_estricto():
    assert tuning.veredicto(0.01, 0.005, 0.02)[0] == "dentro del ruido"
    assert tuning.veredicto(0.03, 0.005, 0.02)[0] == "mejora"
    assert tuning.veredicto(-0.01, 0.0, 0.0)[0] == "dentro del ruido"


def test_espacio_mlp_acota_max_iter_y_describe():
    esp = tuning.espacio_de_tuning("mlp_tabular", {"modelo__max_iter": loguniform_int(20, 300), "modelo__alpha": loguniform(1e-5, 1)})
    assert esp["modelo__max_iter"].b == tuning.MAX_ITER_MLP
    t = tuning.describir_espacios({"mlp_tabular": esp})
    assert set(t["escala"]) == {"log (entera)", "log"}


def test_buscar_registra_padre_e_hijas_anidadas(tmp_path):
    sub, X, y, g, pliegues = E.cargar_experimento(ruta_pliegues=tmp_path / "p.parquet", frac=0.5, max_pares=50)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment(C.EXPERIMENTO)
    cand = {"familia": "lineal", "estimador": LogisticRegression(max_iter=200), "espacio": {"modelo__C": loguniform(1e-3, 1e2)}}
    default = {"cv_ap_mean": 0.3, "cv_ap_std": 0.01, "cv_p_at_3_mean": 0.3, "cv_p_at_3_std": 0.01,
               "brecha_ap": 0.0, "segundos_entrenamiento": 1.0, "run_id": "x"}
    d, padre = tuning.buscar("logistica", cand, cand["espacio"], X, y, g, pliegues, default, n_config=3, log=lambda *_: None)
    assert len(d) == 3 and d["run_id"].is_unique
    run = mlflow.get_run(padre)
    assert run.data.tags["fase"] == "tuning" and "mejor_cv_ap_mean" in run.data.metrics
    for rid in d["run_id"]:
        h = mlflow.get_run(rid)
        assert h.data.tags["mlflow.parentRunId"] == padre and h.data.tags["fase"] == "tuning"
        assert {"cv_ap_mean", "train_ap", "brecha_ap", "segundos_entrenamiento"} <= h.data.metrics.keys()
    resumen, mejores = tuning.resumir({"logistica": d}, {"logistica": default}, {"logistica": padre})
    assert mejores["logistica"]["hija_run_id"] == d.loc[d["cv_ap_mean"].idxmax(), "run_id"]
    assert resumen.loc["logistica", "veredicto AP"] in ("mejora", "dentro del ruido")
