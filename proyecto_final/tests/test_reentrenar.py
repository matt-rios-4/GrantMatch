"""Reentrenamiento: ventana, hiperparámetros del champion, regla de promoción, decisión y rollback.

MLflow sqlite en tmp_path, la muestra de fixtures como histórico y lotes sintéticos (2024 de la muestra
etiquetado como "2025-xx") en un almacén local: sin servidor, sin Snowflake y sin data/.
"""
import zlib

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier

from src import contrato as C
from src import datos, lotes as L, pipeline, reentrenar, seleccion, tracking
from src.produccion import AlmacenLocal

HIPERPARAMETROS = dict(max_iter=7, learning_rate=0.123, max_leaf_nodes=9, min_samples_leaf=33, random_state=42)
LOTES_SINTETICOS = ["2025-01", "2025-02", "2025-03", "2025-04"]


def _con_target(almacen, lote_id):
    lote = almacen.leer_lote(lote_id)
    almacen.guardar_evaluacion(lote_id, lote[[*C.LLAVES, C.TARGET]])


@pytest.fixture
def entorno(tmp_path, monkeypatch, sin_descargas):
    """MLflow desechable con un champion (v1) y lotes 2025-01..04 en un almacén local."""
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(C.EXPERIMENTO, artifact_location=str(tmp_path / "artefactos"))

    historico = seleccion.cargar_train()
    X, y, g = datos.separar_xy(historico)
    estimador = HistGradientBoostingClassifier(**HIPERPARAMETROS)
    modelo = pipeline.modelo(estimador)
    tracking.configurar_mlflow()
    run_id, _ = tracking.registrar_corrida(
        modelo, "champion_de_prueba", "boosting", "final", X, y, g,
        evaluacion={"resultado": {"cv_ap_mean": 0.4}, "final": modelo.fit(X, y)}, pyfunc_predict_fn="predict_proba",
    )
    seleccion.promover(run_id, C.ALIAS_CHAMPION)

    pares = datos.cargar_pares("train")
    pares = pares[pares["publication_year"] == seleccion.ANIO_TEST_DEV]
    cubeta = pares["work_key"].astype(str).map(lambda w: zlib.crc32(w.encode())) % len(LOTES_SINTETICOS)
    almacen = AlmacenLocal(tmp_path / "produccion")
    almacen.guardar_lotes(pd.concat(
        [L._con_fechas(pares[(cubeta == i).to_numpy()], lote_id, False) for i, lote_id in enumerate(LOTES_SINTETICOS)],
        ignore_index=True,
    ))
    for lote_id in ("2025-01", "2025-02", "2025-03"):
        _con_target(almacen, lote_id)
    return {"almacen": almacen, "historico": historico, "cliente": MlflowClient(), "champion_run": run_id}


def _alias(cliente, alias):
    try:
        return int(cliente.get_model_version_by_alias(C.MODELO_REGISTRADO, alias).version)
    except mlflow.exceptions.MlflowException:
        return None


# ---------------------------------------------------------------- ventana


def test_ventana_no_incluye_lotes_sin_target_ni_el_reservado(entorno):
    almacen = entorno["almacen"]
    # 2025-04 no tiene target; 2025-03 es el más reciente con target: se reserva
    assert reentrenar.ventana(almacen, "2025-05") == (["2025-01", "2025-02"], "2025-03")
    # al disparar en 2025-03 el target de 2025-03 aún no llega (retraso de un lote): reserva 2025-02
    assert reentrenar.ventana(almacen, "2025-03") == (["2025-01"], "2025-02")


def test_ventana_ignora_lotes_con_target_posterior_al_disparo(entorno):
    assert reentrenar.ventana(entorno["almacen"], "2025-02") == ([], "2025-01")


def test_ventana_sin_lotes_con_target_falla(entorno):
    with pytest.raises(ValueError, match="ningún lote con target"):
        reentrenar.ventana(entorno["almacen"], "2025-01")


def test_ventana_del_lote_deriva_excluye_su_origen(tmp_path):
    almacen = AlmacenLocal(tmp_path)
    for lote_id in L.ORDEN_LOTES:
        almacen.guardar_evaluacion(lote_id, pd.DataFrame({"x": [1]}))
    entrenamiento, reservado = reentrenar.ventana(almacen, C.LOTE_DERIVA)
    assert reservado == "2025-12"  # el target de 2025-13D llega un lote después del disparo
    assert entrenamiento == C.LOTES[:-1]


# ---------------------------------------------------------------- entrenar


def test_entrenar_registra_challenger_con_hiperparametros_del_champion(entorno):
    cliente = entorno["cliente"]
    res = reentrenar.entrenar("caída de p@3 en 2 lotes", "2025-05", entorno["almacen"], entorno["historico"])
    run = cliente.get_run(res["run_id"])

    assert run.data.tags["fase"] == "reentrenamiento"
    assert run.data.tags["motivo"] == "caída de p@3 en 2 lotes"
    assert run.data.tags["lote_disparo"] == "2025-05"
    assert run.data.tags["lote_evaluacion"] == "2025-03"
    assert run.data.tags["lotes_entrenamiento"] == "2025-01,2025-02"
    assert run.data.tags["champion_version"] == "1"
    assert "train_ap" in run.data.metrics and "train_p_at_3" in run.data.metrics

    champion = cliente.get_run(entorno["champion_run"]).data.params
    for k, v in champion.items():
        if k.startswith("modelo__"):
            assert run.data.params[k] == v, k
    assert run.data.params["modelo__max_iter"] == str(HIPERPARAMETROS["max_iter"])

    assert _alias(cliente, C.ALIAS_CHALLENGER) == res["version"] == 2
    assert _alias(cliente, C.ALIAS_CHAMPION) == 1  # entrenar nunca mueve el champion
    nuevo = mlflow.sklearn.load_model(f"models:/{C.MODELO_REGISTRADO}@{C.ALIAS_CHALLENGER}")
    assert nuevo.named_steps["modelo"].get_params() == HistGradientBoostingClassifier(**HIPERPARAMETROS).get_params()


def test_entrenar_usa_historico_mas_lotes_con_target(entorno):
    almacen, historico = entorno["almacen"], entorno["historico"]
    res = reentrenar.entrenar("calendario", "2025-05", almacen, historico)
    esperadas = len(historico) + len(almacen.leer_lote("2025-01")) + len(almacen.leer_lote("2025-02"))
    assert res["filas"] == esperadas
    assert entorno["cliente"].get_run(res["run_id"]).data.params["datos_filas"] == str(esperadas)


# ---------------------------------------------------------------- regla de promoción


M = {C.METRICA_TECNICA: 0.5, C.METRICA_NEGOCIO: 0.4}


def _challenger(delta_p3, delta_ap):
    return {C.METRICA_TECNICA: 0.5 + delta_ap, C.METRICA_NEGOCIO: 0.4 + delta_p3}


@pytest.mark.parametrize("delta_p3, delta_ap, esperado", [
    (C.CV_P3_STD * 1.01, 0.0, "promover"),
    (C.CV_P3_STD * 0.99, 0.0, "mantener"),            # mejora menor a una desviación
    (0.0, 0.0, "mantener"),
    (-0.05, 0.05, "mantener"),                         # AP sube pero el negocio empeora
    (C.CV_P3_STD * 2, -C.CV_AP_STD * 0.99, "promover"),  # AP cae, dentro de la tolerancia
    (C.CV_P3_STD * 2, -C.CV_AP_STD * 1.01, "mantener"),  # AP cae más de una desviación
    (C.CV_P3_STD * 2, 0.1, "promover"),
])
def test_regla_de_promocion_en_casos_frontera(delta_p3, delta_ap, esperado):
    assert reentrenar.regla_promocion(M, _challenger(delta_p3, delta_ap))["decision"] == esperado


def test_regla_exige_superar_estrictamente_una_desviacion_de_p3():
    champion = {C.METRICA_TECNICA: 0.0, C.METRICA_NEGOCIO: 0.0}
    justo = {C.METRICA_TECNICA: 0.0, C.METRICA_NEGOCIO: C.CV_P3_STD}
    assert reentrenar.regla_promocion(champion, justo)["decision"] == "mantener"
    caida_exacta = {C.METRICA_TECNICA: C.CV_AP_STD, C.METRICA_NEGOCIO: 0.0}
    sin_ap = {C.METRICA_TECNICA: 0.0, C.METRICA_NEGOCIO: 1.0}
    assert reentrenar.regla_promocion(caida_exacta, sin_ap)["decision"] == "promover"  # caer exactamente la tolerancia


# ---------------------------------------------------------------- comparar, decidir y rollback


def test_comparar_deja_la_decision_en_la_corrida_del_challenger(entorno):
    cliente = entorno["cliente"]
    res = reentrenar.entrenar("calendario", "2025-05", entorno["almacen"], entorno["historico"])
    r = reentrenar.comparar("2025-03", entorno["almacen"])

    assert r["decision_regla"] in ("promover", "mantener")
    assert r["umbral_decision"] == C.UMBRAL
    run = cliente.get_run(res["run_id"])
    assert run.data.tags["decision_regla"] == r["decision_regla"]
    for k in ("eval_champion_ap", "eval_challenger_p_at_3", "eval_champion_costo", "eval_delta_p_at_3"):
        assert k in run.data.metrics
    assert run.data.metrics["eval_champion_costo"] == pytest.approx(r["champion"]["costo"])
    assert "comparacion.json" in [a.path for a in cliente.list_artifacts(res["run_id"])]


def test_comparar_rechaza_un_lote_que_el_challenger_vio_o_sin_target(entorno):
    reentrenar.entrenar("calendario", "2025-05", entorno["almacen"], entorno["historico"])
    with pytest.raises(ValueError, match="se entrenó con 2025-01"):
        reentrenar.comparar("2025-01", entorno["almacen"])
    with pytest.raises(ValueError, match="no tiene target"):
        reentrenar.comparar("2025-04", entorno["almacen"])


def test_aprobar_mueve_el_champion_y_guarda_el_anterior(entorno):
    cliente = entorno["cliente"]
    res = reentrenar.entrenar("calendario", "2025-05", entorno["almacen"], entorno["historico"])
    out = reentrenar.decidir(True, "mejora el negocio en el lote reservado")

    assert out["decision"] == "aprobado" and out["champion_anterior"] == 1
    assert _alias(cliente, C.ALIAS_CHAMPION) == res["version"]
    assert _alias(cliente, C.ALIAS_CHALLENGER) is None
    assert cliente.get_registered_model(C.MODELO_REGISTRADO).tags[reentrenar.TAG_CHAMPION_ANTERIOR] == "1"
    tags = cliente.get_run(res["run_id"]).data.tags
    assert tags["decision_humana"] == "aprobado" and tags["motivo_decision"].startswith("mejora")


def test_rechazar_deja_el_champion_intacto_y_registra_el_motivo(entorno):
    cliente = entorno["cliente"]
    res = reentrenar.entrenar("calendario", "2025-05", entorno["almacen"], entorno["historico"])
    out = reentrenar.decidir(False, "no supera una desviación de la CV")
    assert out["champion_anterior"] is None and out["champion_version"] == 1

    assert _alias(cliente, C.ALIAS_CHAMPION) == 1
    assert _alias(cliente, C.ALIAS_CHALLENGER) is None
    assert reentrenar.TAG_CHAMPION_ANTERIOR not in cliente.get_registered_model(C.MODELO_REGISTRADO).tags
    tags = cliente.get_run(res["run_id"]).data.tags
    assert tags["decision_humana"] == "rechazado"
    assert tags["motivo_decision"] == "no supera una desviación de la CV"
    version = cliente.get_model_version(C.MODELO_REGISTRADO, str(res["version"]))
    assert version.tags["decision_humana"] == "rechazado"


def test_decidir_exige_motivo_y_un_challenger(entorno):
    with pytest.raises(RuntimeError, match="challenger"):
        reentrenar.decidir(True, "sin candidato")
    with pytest.raises(ValueError, match="motivo"):
        reentrenar.decidir(True, "  ")


def test_rollback_vuelve_a_la_version_anterior_sin_reentrenar(entorno):
    cliente = entorno["cliente"]
    res = reentrenar.entrenar("calendario", "2025-05", entorno["almacen"], entorno["historico"])
    reentrenar.decidir(True, "ok")
    assert _alias(cliente, C.ALIAS_CHAMPION) == res["version"]
    versiones_antes = len(cliente.search_model_versions(f"name='{C.MODELO_REGISTRADO}'"))

    out = reentrenar.rollback()

    assert out["a"] == 1 and out["desde"] == res["version"]
    assert _alias(cliente, C.ALIAS_CHAMPION) == 1
    assert len(cliente.search_model_versions(f"name='{C.MODELO_REGISTRADO}'")) == versiones_antes
    tags = cliente.get_registered_model(C.MODELO_REGISTRADO).tags
    assert tags[reentrenar.TAG_CHAMPION_ANTERIOR] == str(res["version"])
    assert '"a": 1' in tags["ultimo_rollback"]
    # y se puede volver a la versión nueva indicándola
    assert reentrenar.rollback(a_version=res["version"])["a"] == res["version"]


def test_rollback_sin_anterior_o_a_la_misma_version_falla(entorno):
    with pytest.raises(RuntimeError, match="champion_anterior"):
        reentrenar.rollback()
    with pytest.raises(ValueError, match="ya es el champion"):
        reentrenar.rollback(a_version=1)


def test_exporte_deja_los_reentrenamientos_y_excluye_las_pruebas(entorno, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(C.RAIZ / "scripts"))
    sys.modules.pop("exportar_corridas", None)
    import exportar_corridas

    reentrenar.entrenar("real", "2025-05", entorno["almacen"], entorno["historico"])
    monkeypatch.setenv("GRANTMATCH_PRUEBA", "1")
    reentrenar.entrenar("de prueba", "2025-05", entorno["almacen"], entorno["historico"])

    corridas = exportar_corridas.sin_pruebas(mlflow.search_runs(experiment_names=[C.EXPERIMENTO]))
    reent = exportar_corridas.a_columnas(corridas[corridas["tags.fase"] == "reentrenamiento"])
    assert list(reent["tags.motivo"]) == ["real"]
    assert {"tags.lote_disparo", "tags.champion_version", "metrics.train_p_at_3"} <= set(reent.columns)
    assert "reentrenamiento" in set(corridas["tags.fase"])  # corridas.csv también las incluye
