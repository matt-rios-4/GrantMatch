import json

import mlflow
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src import contrato as C
from src import datos, pipeline, seleccion, tracking


@pytest.fixture(scope="module")
def dev():
    train = seleccion.cargar_train()
    X, y, g = datos.separar_xy(train)
    sub = datos.submuestra_publicaciones(train, frac=0.5, max_pares_por_publicacion=40)
    Xs, ys, gs = datos.separar_xy(sub)
    pliegues = np.empty(len(ys), dtype=int)
    from sklearn.model_selection import GroupKFold
    for k, (_, va) in enumerate(GroupKFold(3).split(Xs, ys, gs)):
        pliegues[va] = k
    return Xs, ys, gs, pliegues


def test_split_de_desarrollo_no_comparte_publicaciones():
    tr, te = seleccion.cargar_train(), seleccion.cargar_test()
    assert len(te) > 0 and not (set(tr[C.GRUPO]) & set(te[C.GRUPO]))
    assert tr["publication_year"].max() < te["publication_year"].min()


def test_info_test_trae_hash_filas_y_publicaciones():
    te = seleccion.cargar_test()
    info = seleccion.info_test(te)
    assert info["datos_test_filas"] == len(te) and len(info["datos_test_hash"]) == 64
    assert info["datos_test_publicaciones"] == te[C.GRUPO].nunique()


def test_curva_costo_coincide_con_fuerza_bruta():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200), 1)  # con empates
    c_fn, c_fp = 7.0, 1.5
    t = seleccion.curva_costo(y, s, c_fn, c_fp)
    for _, f in t.iterrows():
        alerta = s >= f["umbral"]
        costo = c_fn * ((y == 1) & ~alerta).sum() + c_fp * ((y == 0) & alerta).sum()
        assert f["costo"] == pytest.approx(costo)
    mejor = seleccion.umbral_optimo(y, s, c_fn, c_fp)
    assert mejor["costo"] == pytest.approx(t["costo"].min())


def test_umbral_optimo_con_probabilidades_calibradas_se_acerca_a_cfp_sobre_suma():
    rng = np.random.default_rng(1)
    p = rng.random(60000)
    y = (rng.random(60000) < p).astype(int)
    u = seleccion.umbral_optimo(y, p, c_fn=4.0, c_fp=1.0)["umbral"]
    assert u == pytest.approx(1 / 5, abs=0.03)


def test_costo_mas_alto_de_fn_baja_el_umbral():
    rng = np.random.default_rng(2)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    u = [seleccion.umbral_optimo(y, p, r, 1.0)["umbral"] for r in (1, 5, 20)]
    assert u[0] > u[1] > u[2]


def test_politica_top_k_y_umbral():
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    s = np.array([.9, .8, .7, .1, .9, .8, .7, .1])
    g = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    top2 = seleccion.evaluar_politica(y, s, g, c_fn=10, c_fp=1, k=2)
    assert top2["alertas"] == 4 and top2["tp"] == 3 and top2["fp"] == 1 and top2["fn"] == 0
    assert top2["costo"] == 1
    ambos = seleccion.evaluar_politica(y, s, g, 10, 1, umbral=0.85, k=2)
    assert ambos["alertas"] == 2 and ambos["tp"] == 2
    assert ambos["alertas_por_publicacion"] == 1.0
    nada = seleccion.evaluar_politica(y, s, g, 10, 1, umbral=np.inf)
    assert nada["alertas"] == 0 and nada["costo"] == 30


def test_sensibilidad_devuelve_una_fila_por_ratio():
    rng = np.random.default_rng(3)
    p = rng.random(3000)
    y = (rng.random(3000) < p).astype(int)
    g = rng.integers(0, 300, 3000)
    t = seleccion.sensibilidad_ratio(y, p, y, p, g, [1, 5, 20], c_fp=2.0)
    assert list(t["ratio_fn_fp"]) == [1, 5, 20]
    assert (t["costo_umbral"] <= t[["costo_no_alertar", "costo_alertar_todo"]].min(axis=1) + 1e-9).all()


def test_comparar_pareado():
    a = [0.42, 0.43, 0.41, 0.44, 0.40]
    b = [0.41, 0.43, 0.40, 0.43, 0.40]
    r = seleccion.comparar_pareado(a, b)
    assert r["delta_medio"] == pytest.approx(0.006) and r["pliegues_a_gana"] == 3
    assert not r["supera_variacion"]
    assert seleccion.comparar_pareado(np.array(a) + 0.1, b)["supera_variacion"]


def test_cv_aleatoria_parte_publicaciones_y_la_de_grupo_no(dev):
    X, y, g, pliegues = dev
    aleat = seleccion.pliegues_aleatorios(len(y), n_folds=3)
    assert seleccion.publicaciones_partidas(g, pliegues) == 0
    assert seleccion.publicaciones_partidas(g, aleat) > 0
    assert np.array_equal(aleat, seleccion.pliegues_aleatorios(len(y), n_folds=3))
    r = seleccion.cv_con_pliegues(pipeline.modelo(LogisticRegression(max_iter=300)), X, y, g, aleat)
    assert len(r["por_fold"]) == 3 and not np.isnan(r["oof"]).any()


def test_importancia_por_permutacion_y_oclusion(dev):
    X, y, g, pliegues = dev
    modelo = pipeline.modelo(LogisticRegression(max_iter=300))
    imp = seleccion.importancia_permutacion(modelo, X, y, g, pliegues, n_repeats=2)
    assert set(imp.index) == set(pipeline.FEATURES_NUM + pipeline.FEATURES_CAT)
    assert imp["caida_ap_mean"].is_monotonic_decreasing
    ajustado = modelo.fit(X, y)
    ref = seleccion.referencia_features(ajustado, X)
    exp = seleccion.explicar_oclusion(ajustado, X.head(4), ref)
    assert len(exp) == 4 and "puntaje" in exp and set(exp.columns) - {"puntaje"} == set(imp.index)


def test_modelo_tuneado_aplica_la_configuracion_y_convierte_listas():
    mejores = json.loads((C.RAIZ / "docs" / "tuning_mejores.json").read_text())
    m = seleccion.modelo_tuneado("mlp_tabular", mejores)
    assert m.get_params()["modelo__hidden_layer_sizes"] == (128, 64)
    h = seleccion.modelo_tuneado("hist_gradient_boosting", mejores)
    assert h.get_params()["modelo__max_iter"] == mejores["modelos"]["hist_gradient_boosting"]["hiperparametros"]["max_iter"]
    r = seleccion.ranking_tuneados(mejores)
    assert r["ap_cv_mean"].is_monotonic_decreasing


def test_registrar_final_y_promover_dejan_alias_y_metricas(dev, tmp_path):
    X, y, g, _ = dev
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment(C.EXPERIMENTO)
    sin_ajustar = pipeline.modelo(LogisticRegression(max_iter=300))
    ajustado = pipeline.modelo(LogisticRegression(max_iter=300)).fit(X, y)
    s, seg = seleccion.medir_inferencia(ajustado, X)
    metricas = {"test_ap": 0.5, "test_p_at_3": 0.4, "segundos_inferencia_1000": seg}
    run_id = seleccion.registrar_final(
        sin_ajustar, ajustado, "final-prueba", "lineal", X, y, g, metricas,
        params_extra={"datos_test_hash": "x"}, tags_extra={"rol_modelo": "champion"},
        json_artefactos={"umbral.json": {"umbral": np.float64(0.3)}},
    )
    run = mlflow.get_run(run_id)
    assert run.data.tags["fase"] == "final" and run.data.metrics["test_ap"] == 0.5
    v1 = seleccion.promover(run_id, "champion", "modelo-prueba")
    v2 = seleccion.promover(run_id, "challenger", "modelo-prueba")
    cliente = mlflow.MlflowClient()
    assert (v1, v2) == (1, 2)
    assert cliente.get_model_version_by_alias("modelo-prueba", "champion").run_id == run_id
    cargado = mlflow.sklearn.load_model("models:/modelo-prueba@champion")
    assert np.array_equal(tracking.puntuar(cargado, X.head(20)), s[:20])
    pyfunc = mlflow.pyfunc.load_model("models:/modelo-prueba@champion")
    ejemplo = tracking._ejemplo_entrada(X)
    ejemplo[ejemplo.select_dtypes("string").columns] = ejemplo.select_dtypes("string").astype(object)
    assert pyfunc.predict(ejemplo).shape == (5, 2)
