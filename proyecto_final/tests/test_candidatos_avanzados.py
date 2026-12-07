import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import ParameterSampler

from src import candidatos_avanzados as A
from src import contrato as C
from src import datos, pipeline, texto, tracking
from tests.conftest import D, codificador_falso


@pytest.fixture(autouse=True)
def _sin_descargas(sin_descargas):
    """Todos los tests de este módulo usan el codificador falso y no leen la caché de Rol 1."""


@pytest.fixture(scope="module")
def xyg():
    return datos.separar_xy(datos.cargar_pares("train"))


def pares(**cols):
    base = {"work_title": None, "work_abstract": None, "award_title": None, "award_description": None}
    return pd.DataFrame({**base, **cols})


# ---------------------------------------------------------------- contrato


def test_cumple_el_contrato():
    cands = A.candidatos()
    familias = {c["familia"] for c in cands.values()}
    assert familias == {"boosting", "red_neuronal", "sota"}
    assert "hgb_embeddings" not in cands and "sota_tfidf" not in cands  # ablaciones, no candidatos
    for c in cands.values():
        assert c.keys() == {"familia", "estimador", "espacio"}
        assert hasattr(c["estimador"], "predict_proba") or hasattr(c["estimador"], "decision_function")
        assert all(k.startswith("modelo__") for k in c["espacio"])
        assert not any("class_weight" in k or "early_stopping" in k for k in c["espacio"])


def test_los_candidatos_llevan_los_defaults_salvo_lo_documentado():
    c = A.candidatos()
    hgb = c["hist_gradient_boosting"]["estimador"].get_params()
    base = HistGradientBoostingClassifier().get_params()
    assert {k for k in hgb if hgb[k] != base[k]} == {"early_stopping", "random_state"}
    from lightgbm import LGBMClassifier

    lgb, base = c["lightgbm"]["estimador"].get_params(), LGBMClassifier().get_params()
    assert {k for k in lgb if k not in base or lgb[k] != base[k]} == {"subsample_freq", "random_state", "n_jobs", "verbose"}
    for nombre in ("mlp_tabular", "mlp_embeddings"):
        p = c[nombre]["estimador"].get_params()
        assert p["max_iter"] == 200 and p["hidden_layer_sizes"] == (100,) and p["batch_size"] == "auto"


def test_ablaciones_estan_fuera_del_conteo_de_familias():
    ab = A.ablaciones()
    assert set(ab) == {"ablacion_hgb_sin_coseno", "control_sota_tfidf"}
    assert not set(ab) & set(A.candidatos())
    for v in ab.values():
        assert v["familia"] in C.FAMILIAS and v.keys() == {"familia", "estimador", "espacio"}


def test_lightgbm_se_importa_perezoso_y_avisa_si_falta_libomp(monkeypatch):
    import builtins

    original = builtins.__import__

    def sin_lightgbm(nombre, *a, **k):
        if nombre == "lightgbm":
            raise OSError("Library not loaded: libomp.dylib")
        return original(nombre, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sin_lightgbm)
    with pytest.raises(RuntimeError, match="brew install libomp"):
        A.candidatos()


def test_armar_es_pipeline_modelo_para_los_tabulares():
    from sklearn.linear_model import LogisticRegression

    a, b = A.armar(LogisticRegression()), pipeline.modelo(LogisticRegression())
    assert [n for n, _ in a.steps] == [n for n, _ in b.steps]


@pytest.mark.parametrize("nombre", [n for n, c in {**A.candidatos(), **A.ablaciones()}.items() if c["espacio"]])
def test_espacio_da_30_configuraciones_validas(nombre):
    c = {**A.candidatos(), **A.ablaciones()}[nombre]
    modelo = A.armar(c["estimador"])
    configs = list(ParameterSampler(c["espacio"], n_iter=30, random_state=C.SEMILLA))
    for params in configs:
        clone(modelo).set_params(**params)  # falla si un hiperparámetro no existe
    assert len({str(sorted(p.items())) for p in configs}) == 30


def test_loguniform_int_cubre_ordenes_de_magnitud_parejo():
    x = A.loguniform_int(5, 500).rvs(size=20_000, random_state=0)
    assert x.min() >= 5 and x.max() <= 500 and np.issubdtype(x.dtype, np.integer)
    # escala log: ~la mitad cae bajo la media geométrica (50), no bajo la aritmética (250)
    assert 0.4 < (x < 50).mean() < 0.6


def test_rangos_acotados_en_escala_uniforme():
    e = A.candidatos()["lightgbm"]["espacio"]
    for clave, (lo, hi) in {"subsample": (0.5, 1.0), "colsample_bytree": (0.3, 1.0)}.items():
        x = e[f"modelo__{clave}"].rvs(size=20_000, random_state=0)
        assert x.min() >= lo and x.max() <= hi
        assert abs(x.mean() - (lo + hi) / 2) < 0.01  # uniforme: media aritmética, no geométrica
    x = A._espacio_hgb()["modelo__max_features"].rvs(size=20_000, random_state=0)
    assert x.min() >= 0.3 and x.max() <= 1.0 and abs(x.mean() - 0.65) < 0.01


def test_sin_early_stopping_interno():
    for c in {**A.candidatos(), **A.ablaciones()}.values():
        assert not c["estimador"].get_params().get("early_stopping", False)


# ---------------------------------------------------------------- modelos sobre la muestra


CLARAMENTE_MEJORES_QUE_EL_AZAR = {"hist_gradient_boosting", "lightgbm", "ablacion_hgb_sin_coseno"}


@pytest.mark.parametrize("nombre", list({**A.candidatos(), **A.ablaciones()}))
def test_cada_candidato_entrena_valida_y_se_registra(xyg, nombre, tmp_path):
    import mlflow

    X, y, g = xyg
    c = {**A.candidatos(), **A.ablaciones()}[nombre]
    modelo = A.armar(c["estimador"])
    if "mlp" in nombre:  # en el test basta con que corra: pocas épocas
        modelo.set_params(modelo__max_iter=5)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment(C.EXPERIMENTO)
    run_id, res = tracking.registrar_corrida(modelo, nombre, c["familia"], "candidato", X, y, g)
    assert 0 <= res["cv_ap_mean"] <= 1
    if nombre in CLARAMENTE_MEJORES_QUE_EL_AZAR:
        assert res["cv_ap_mean"] > y.mean() + 0.1
    cargado = mlflow.sklearn.load_model(f"runs:/{run_id}/modelo")
    assert cargado.predict_proba(X.head(3)).shape == (3, 2)


# ---------------------------------------------------------------- SOTA


def test_sota_ordena_por_significado_y_calibrar_no_cambia_el_orden():
    X = pares(
        work_key=["w1", "w1", "w2", "w2"], award_key=["a1", "a2", "a1", "a2"],
        work_title=["quantum spin chains"] * 2 + ["malaria vaccine trial"] * 2,
        award_title=["spin chains quantum magnetism", "vaccine for malaria"] * 2,
    )
    y = np.array([1, 0, 0, 1])
    m = A.armar(A.RankingSimilitud("embeddings")).fit(X, y)
    sim = m.named_steps["modelo"].similitud_.transform(X)[:, 0]
    assert sim[0] > sim[1] and sim[3] > sim[2]
    p = m.predict_proba(X)[:, 1]
    assert np.argsort(p).tolist() == np.argsort(sim).tolist()


def test_usa_la_cache_del_rol1_con_su_formato_y_calcula_lo_que_no_esta(monkeypatch, tmp_path):
    llamados = []

    def contar(textos):
        llamados.extend(textos)
        return codificador_falso(textos)

    monkeypatch.setattr(texto, "codificar", contar)
    vec = codificador_falso(["alpha beta"])[0]
    # formato real de Rol 1: llave + e000..e{D-1}
    columnas = {f"e{i:03d}": [float(vec[i])] for i in range(D)}
    pd.DataFrame({"work_key": ["w1"], **columnas}).to_parquet(tmp_path / "w.parquet", index=False)
    pd.DataFrame({"award_key": ["a1"], **columnas}).to_parquet(tmp_path / "a.parquet", index=False)
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "w.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "a.parquet")
    X = pares(work_key=["w1", "w_nuevo"], award_key=["a1", "a1"],
              work_title=["ignorado: viene de la caché", "gamma delta"], award_title=["x", "x"])
    cos = texto.coseno_par(X)
    assert llamados == ["gamma delta"]  # solo la publicación nueva se codifica
    assert cos[0] == pytest.approx(1.0, abs=1e-6)
    assert cos[1] == pytest.approx(float(codificador_falso(["gamma delta"])[0] @ vec), abs=1e-6)


def test_par_sin_texto_se_imputa_y_se_marca():
    X = pares(work_key=["w1", "w2", "w3"], award_key=["a1", "a2", "a3"],
              work_title=["neutron stars", "dark matter halos", None],
              award_title=["neutron star physics", "galaxy surveys", "anything"])
    t = A.SimilitudPar("embeddings").fit(X)
    Z = t.transform(X)
    assert Z[2, 1] == 1.0 and Z[:2, 1].tolist() == [0.0, 0.0]
    assert Z[2, 0] == pytest.approx(t.media_)  # no 0: la media de train
    assert t.cobertura_ == pytest.approx(2 / 3)


def test_modelo_guardado_no_trae_las_tablas_y_sirve_pares_nuevos(xyg):
    X, y, _ = xyg
    m = A.armar(A.candidatos()["hist_gradient_boosting"]["estimador"]).fit(X, y)
    assert len(pickle.dumps(m)) < 2_000_000
    nuevo = X.head(2).copy()
    nuevo["work_key"] = ["nunca_visto_1", "nunca_visto_2"]
    nuevo["work_title"] = ["graphene superconductivity", "coral reef bleaching"]
    assert np.isfinite(m.predict_proba(nuevo)).all()


def test_tfidf_y_la_media_de_imputacion_salen_solo_de_train():
    train = pares(
        work_key=list("abcd"), award_key=list("wxyz"),
        work_title=["neutron stars", "neutron stars", "dark matter", None],
        award_title=["neutron star physics", "dark matter halos", "neutron stars", "dark matter"],
    )
    valid = pares(
        work_key=["e"], award_key=["v"], work_title=["zebrafish genome neutron"],
        award_title=["zebrafish genome neutron"],
    )
    tf = A.SimilitudPar("tfidf").fit(train)
    assert "zebrafish" not in tf.tfidf_.vocabulary_ and "neutron" in tf.tfidf_.vocabulary_
    sim_train = tf._similitud(train)
    assert tf.media_ == pytest.approx(np.nanmean(sim_train))  # la media no ve la validación
    tf.transform(valid)
    assert tf.media_ == pytest.approx(np.nanmean(sim_train))  # y transform no la modifica
    em = A.SimilitudPar("embeddings").fit(train)
    assert em.media_ == pytest.approx(np.nanmean(texto.coseno_par(train)))
    assert em.cobertura_ == pytest.approx(3 / 4)


def test_mlp_embeddings_recibe_la_interaccion_completa(xyg):
    X, _, _ = xyg
    Z = A.InteraccionEmbeddings().fit_transform(X.head(5))
    assert Z.shape == (5, 2 * D + 1)
    sin_texto = X.head(2).assign(work_title=None, work_abstract=None)
    Z = A.InteraccionEmbeddings().fit_transform(sin_texto)
    assert (Z[:, -1] == 1).all() and (Z[:, :-1] == 0).all()


def test_sota_avisa_si_lo_envuelven_con_el_preprocesador(xyg):
    X, y, _ = xyg
    with pytest.raises(ValueError, match="armar"):
        pipeline.modelo(A.RankingSimilitud("tfidf")).fit(X, y)


def test_desglose_por_texto_y_tipo_de_negativo():
    X = pares(work_key=list("aabb"), award_key=list("wxyz"),
              work_title=["t", "t", None, None], award_title=["u", "u", "u", "u"],
              tipo_negativo=[None, "azar", None, "dificil"])
    y = np.array([1, 0, 1, 0])
    tabla = A.desglose(X, y, np.array([.9, .1, .6, .4]), X["work_key"].to_numpy())
    assert {"todos", "con_texto", "sin_texto", "neg_azar", "neg_dificil"} <= set(tabla.index)
