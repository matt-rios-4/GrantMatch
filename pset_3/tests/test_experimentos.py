import mlflow
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src import contrato as C
from src import experimentos as E


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    ruta = tmp_path_factory.mktemp("pliegues") / "pliegues.parquet"
    return E.cargar_experimento(ruta_pliegues=ruta, frac=0.5, max_pares=50)


def test_pliegues_se_fijan_y_se_reutilizan(tmp_path):
    sub = E.cargar_submuestra(frac=0.5, max_pares=50)
    ruta = tmp_path / "p.parquet"
    a = E.cargar_pliegues(sub, ruta)
    assert ruta.exists() and set(a) == set(range(C.N_FOLDS))
    assert np.array_equal(a, E.cargar_pliegues(sub, ruta))
    with pytest.raises(ValueError):
        E.cargar_pliegues(sub.iloc[:-1], ruta)


def test_pliegues_no_parten_publicaciones(exp):
    sub, _, _, g, pliegues = exp
    assert (sub.assign(p=pliegues).groupby(C.GRUPO)["p"].nunique() == 1).all()


def test_describir_submuestra(exp):
    sub = exp[0]
    t = E.describir_submuestra(sub, E.cargar_submuestra(frac=1.0, max_pares=None))
    assert t.loc["submuestra", "filas"] == len(sub)
    assert t.loc["train_completo", "filas"] >= len(sub)


def test_evaluar_cv_devuelve_oof_metricas_y_registra(exp, tmp_path):
    _, X, y, g, pliegues = exp
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment(C.EXPERIMENTO)
    ev = E.evaluar_cv(
        "logistica", LogisticRegression(max_iter=300), X, y, g, pliegues,
        familia="lineal", fase="candidato", dir_oof=tmp_path / "oof",
    )
    assert not np.isnan(ev["oof"]).any() and len(ev["oof"]) == len(y)
    assert len(ev["por_fold"]) == C.N_FOLDS
    r = ev["resultado"]
    assert r["cv_ap_mean"] == pytest.approx(ev["por_fold"]["ap"].mean())
    assert {"train_ap", "train_p_at_3", "brecha_ap", "segundos_entrenamiento", "cv_p_at_3_std"} <= r.keys()
    run = mlflow.get_run(ev["run_id"])
    assert run.data.tags["fase"] == "candidato"
    assert run.data.metrics["cv_ap_mean"] == pytest.approx(r["cv_ap_mean"])
    assert (tmp_path / "oof" / "logistica.parquet").exists()


def test_evaluar_cv_acepta_fase_ablacion_y_dummy_sin_registrar(exp, tmp_path):
    _, X, y, g, pliegues = exp
    ev = E.evaluar_cv(
        "dummy", DummyClassifier(strategy="prior"), X, y, g, pliegues,
        familia="dummy", fase="ablacion", registrar=False, dir_oof=False,
    )
    assert ev["run_id"] is None
    assert ev["resultado"]["cv_ap_mean"] == pytest.approx(y.mean(), abs=0.05)


def test_tabla_resultados(exp):
    _, X, y, g, pliegues = exp
    ev = E.evaluar_cv("d", DummyClassifier(), X, y, g, pliegues, "dummy", "baseline", registrar=False, dir_oof=False)
    t = E.tabla_resultados({"d": ev}, {"d": "dummy"})
    assert t.loc[0, "tasa_aprendizaje"] == "—" and t.loc[0, "familia"] == "dummy"
