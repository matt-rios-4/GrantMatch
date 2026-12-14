"""Integración con el artefacto real y el grupo provisional de desarrollo."""
import hashlib
import json
import sys
import uuid
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
import sklearn
import yaml
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier

from api.esquemas import EJEMPLO
from api.main import crear_app
from api.preparar_minilm import REVISION
from src import contrato as C
from src import prediccion as servicio
from src import datos, texto, tracking


@pytest.fixture
def champion(monkeypatch):
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    return servicio.cargar_modelo(C.MODELO_FIXTURE)


def test_artefacto_y_versiones(champion):
    modelo, info = champion
    meta = yaml.safe_load((C.MODELO_FIXTURE / "MLmodel").read_text())
    assert sys.version_info[:2] == (3, 11)
    assert meta["flavors"]["sklearn"]["sklearn_version"] == sklearn.__version__
    assert meta["mlflow_version"] == mlflow.__version__
    assert isinstance(modelo[-1], HistGradientBoostingClassifier)
    assert info == servicio.InfoModelo(C.MODELO_REGISTRADO, "1", C.ALIAS_CHAMPION, C.RUN_ID_PSET3, False)


def test_alias_se_resuelve_una_vez_y_conserva_run_original(monkeypatch):
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    class Cliente:
        def get_model_version_by_alias(self, nombre, alias):
            assert (nombre, alias) == (C.MODELO_REGISTRADO, C.ALIAS_CHAMPION)
            return SimpleNamespace(version="7", run_id="local")

        def get_run(self, run_id):
            assert run_id == "local"
            return SimpleNamespace(data=SimpleNamespace(tags={"run_id_original": C.RUN_ID_PSET3}))

    monkeypatch.setattr(mlflow, "MlflowClient", Cliente)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: uri)
    ruta, info = servicio.cargar_modelo()
    assert ruta == f"models:/{C.MODELO_REGISTRADO}/7"
    assert (info.version, info.run_id, info.respaldo) == ("7", C.RUN_ID_PSET3, False)


def test_referencia_provisional_y_paridad_batch_api(champion, monkeypatch, tmp_path):
    from sentence_transformers import SentenceTransformer

    codificador = SentenceTransformer(C.MODELO_EMBEDDINGS, revision=REVISION, device="cpu",
                                      local_files_only=True)
    monkeypatch.setattr(texto, "_codificador", lambda: codificador)
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "works.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "awards.parquet")
    # Grupo completo sorteado con SEMILLA entre los de hasta 10 pares con algún título de award.
    # Oráculo: predict_proba directo del HGB exportado con MiniLM auténtico (revisión fijada).
    desarrollo = pd.read_parquet(C.MUESTRA)
    grupos = desarrollo.groupby(C.GRUPO).award_title.agg(["size", "count"])
    grupo = np.random.default_rng(C.SEMILLA).choice(grupos.index[(grupos["size"] <= 10) & (grupos["count"] > 0)])
    assert grupo == "W2771919558"
    df = desarrollo[desarrollo[C.GRUPO] == grupo].sort_values(C.LLAVES)
    original = df.copy(deep=True)
    salida = servicio.predecir(df, *champion)
    assert salida.index.equals(df.index)
    np.testing.assert_allclose(salida.probabilidad, [
         0.27400491147377204, 0.41658696784245614, 0.08513902828983248,
         0.08513902828983248, 0.08513902828983248,
    ], atol=1e-9, rtol=0)  # tolera diferencias de coma flotante, detecta cambios de hoja.
    pd.testing.assert_frame_equal(salida, servicio.predecir(df, *champion))
    pd.testing.assert_frame_equal(df, original)
    assert np.isfinite(salida.probabilidad).all() and salida.probabilidad.between(0, 1).all()
    columnas = [c["name"] for c in servicio.firma_entrada()]
    filas = json.loads(df[columnas].to_json(orient="records", double_precision=15))
    with TestClient(crear_app(C.MODELO_FIXTURE)) as cli:
        assert cli.get("/modelo").json()["umbral"] == C.UMBRAL
        respuesta = cli.post("/predecir", json={"pares": filas})
        assert respuesta.status_code == 200, respuesta.text
    cuerpo = respuesta.json()
    assert all(uuid.UUID(r.pop("id_prediccion")).version == 4 and r.pop("ts") for r in cuerpo)
    assert cuerpo == df[C.LLAVES].join(salida).to_dict("records")


def test_dataframe_vacio_y_error_de_entrada(champion):
    resultado = servicio.predecir(pd.DataFrame(), *champion)
    assert resultado.empty
    assert list(resultado) == ["probabilidad", "decision", "modelo_version", "modelo_run_id", "respaldo"]
    with pytest.raises(servicio.EntradaInvalida, match="work_key"):
        servicio.predecir(pd.DataFrame([{"award_key": EJEMPLO["award_key"]}]), *champion)


def test_alias_y_version_explicita(monkeypatch):
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    llamadas = []

    class Cliente:
        def get_model_version(self, nombre, version):
            llamadas.append((nombre, version))
            return SimpleNamespace(version=version, run_id="local")

        def get_run(self, run_id):
            return SimpleNamespace(data=SimpleNamespace(tags={}))

    monkeypatch.setattr(mlflow, "MlflowClient", Cliente)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: uri)
    ruta, info = servicio.cargar_principal(f"models:/{C.MODELO_REGISTRADO}/2")
    assert llamadas == [(C.MODELO_REGISTRADO, "2")] and ruta == f"models:/{C.MODELO_REGISTRADO}/2"
    assert (info.nombre, info.version, info.alias, info.run_id) == (C.MODELO_REGISTRADO, "2", "", "local")
    assert servicio.cargar_modelo(f"models:/{C.MODELO_REGISTRADO}/2")[1].version == "2"


def test_muestra_fija_reproduce_la_metrica_del_modelo_registrado(champion, monkeypatch, tmp_path):
    """La muestra es un subconjunto: reproduce la métrica calculada con el modelo registrado (muestra_test.json),
    no el AP del test completo (champion.json), que verifica `scripts/exportar_champion.py --verificar`."""
    from sentence_transformers import SentenceTransformer

    codificador = SentenceTransformer(C.MODELO_EMBEDDINGS, revision=REVISION, device="cpu", local_files_only=True)
    monkeypatch.setattr(texto, "_codificador", lambda: codificador)
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "works.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "awards.parquet")
    esperado = json.loads(C.MUESTRA_FIXTURE.with_suffix(".json").read_text())
    assert hashlib.sha256(C.MUESTRA_FIXTURE.read_bytes()).hexdigest() == esperado["sha256"]
    muestra = pd.read_parquet(C.MUESTRA_FIXTURE)
    assert (len(muestra), muestra[C.GRUPO].nunique()) == (esperado["filas"], esperado["publicaciones"])
    X, y, g = datos.separar_xy(muestra)
    obtenido = tracking.metricas(y, tracking.puntuar(champion[0], X), g)
    # Inferencia determinista con sklearn y MiniLM fijados; 1e-6 cubre diferencias de BLAS entre macOS y el CI.
    assert obtenido[C.METRICA_TECNICA] == pytest.approx(esperado["muestra"]["ap"], abs=1e-6)
    assert obtenido[C.METRICA_NEGOCIO] == pytest.approx(esperado["muestra"]["p_at_3"], abs=1e-6)
