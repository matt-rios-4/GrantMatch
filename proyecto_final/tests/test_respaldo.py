from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import mlflow
import pandas as pd
import pytest

from api.esquemas import EJEMPLO
from api.main import crear_app
from src import contrato as C
from src import prediccion as servicio


def test_fallo_registry_usa_regla_sin_filtrar_secretos(monkeypatch, caplog):
    def fallo(*args):
        raise RuntimeError("detalle-privado-de-prueba")

    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    monkeypatch.setattr(mlflow.MlflowClient, "get_model_version_by_alias", fallo)
    modelo, info = servicio.cargar_modelo()
    pred = servicio.predecir(pd.DataFrame([EJEMPLO]), modelo, info)
    assert info.nombre == C.FAMILIA_RESPALDO and info.run_id is None
    assert pred.respaldo.all() and pred.modelo_run_id.isna().all()
    assert "fallo de carga" in caplog.text
    assert "detalle-privado-de-prueba" not in caplog.text


@pytest.fixture
def administrativo(monkeypatch, sin_descargas):
    monkeypatch.setenv("GRANTMATCH_TOKEN_ADMIN", "solo-prueba-local")
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    with TestClient(crear_app(C.MODELO_FIXTURE)) as cli:
        yield cli


def cabecera():
    return {"Authorization": "Bearer solo-prueba-local"}


def test_entorno_obliga_respaldo(monkeypatch):
    monkeypatch.setenv(C.VAR_RESPALDO, "1")
    monkeypatch.setenv("GRANTMATCH_TOKEN_ADMIN", "solo-prueba-local")
    monkeypatch.setattr(servicio, "cargar_principal", lambda *_: pytest.fail("Se consultó el registry"))
    with TestClient(crear_app()) as cli:
        assert cli.get("/salud").json()["respaldo"]
        assert cli.post("/respaldo", headers=cabecera(), json={"activo": False}).status_code == 409


@pytest.mark.parametrize("token,configurado,estado", [
    (None, True, 401), ("incorrecto", True, 401), ("incorrecto", False, 503)
])
def test_proteccion_administrativa(administrativo, monkeypatch, token, configurado, estado):
    if not configurado:
        monkeypatch.delenv("GRANTMATCH_TOKEN_ADMIN")
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    res = administrativo.post("/respaldo", json={"activo": True}, headers=headers)
    assert res.status_code == estado
    assert "solo-prueba-local" not in res.text and "incorrecto" not in res.text
    assert not administrativo.get("/modelo").json()["respaldo"]


def test_activar_fallo_y_recuperar_champion(administrativo, monkeypatch):
    def cambiar(activo):
        return administrativo.post("/respaldo", json={"activo": activo}, headers=cabecera())

    regla = cambiar(True)
    assert regla.status_code == 200 and regla.json()["respaldo"]
    with monkeypatch.context() as mp:
        def fallo(*_):
            raise servicio.ErrorCarga("detalle-privado-de-prueba")

        mp.setattr(servicio, "cargar_principal", fallo)
        res = cambiar(False)
        assert res.status_code == 503 and "detalle-privado-de-prueba" not in res.text
        assert administrativo.get("/modelo").json() == regla.json()
        assert administrativo.post("/predecir", json={"pares": [EJEMPLO]}).json()[0]["respaldo"]
    principal = cambiar(False)
    assert principal.status_code == 200 and principal.json()["run_id"] == C.RUN_ID_PSET3
    assert not administrativo.get("/salud").json()["respaldo"]


def test_lecturas_durante_cambio_son_coherentes(administrativo):
    def operar(i):
        if i % 2 == 0:
            return administrativo.post("/respaldo", headers=cabecera(), json={"activo": i % 4 == 0})
        return administrativo.get("/modelo")

    with ThreadPoolExecutor(max_workers=4) as pool:
        respuestas = list(pool.map(operar, range(8)))
    for respuesta in respuestas:
        assert respuesta.status_code == 200
        meta = respuesta.json()
        assert (meta["run_id"] is None) == meta["respaldo"]
        assert (meta["umbral"] is None) == meta["respaldo"]


def test_salud_si_ambas_cargas_fallan(monkeypatch):
    def fallo(*_):
        raise servicio.ErrorCarga("privado")

    monkeypatch.setattr(servicio, "cargar_modelo", fallo)
    monkeypatch.setattr(servicio, "cargar_respaldo", fallo)
    with TestClient(crear_app()) as cli:
        assert cli.get("/salud").status_code == 503
        assert cli.get("/modelo").status_code == 503
        assert cli.post("/predecir", json={"pares": [EJEMPLO]}).status_code == 503


def test_salud_refleja_fallo_de_inferencia_y_recuperacion(administrativo, monkeypatch):
    with monkeypatch.context() as mp:
        def fallo(*_):
            raise servicio.ErrorInferencia("detalle-privado-de-prueba")

        mp.setattr(servicio, "predecir", fallo)
        res = administrativo.post("/predecir", json={"pares": [EJEMPLO]})
        assert res.status_code == 500 and "privado" not in res.text
        assert administrativo.get("/salud").status_code == 503
    assert administrativo.post("/predecir", json={"pares": [EJEMPLO]}).status_code == 200
    assert administrativo.get("/salud").status_code == 200
