"""Id y registro de predicciones, métricas de sistema y recarga del modelo."""
import json
import uuid
from types import SimpleNamespace

import mlflow
import pytest
from fastapi.testclient import TestClient

from api import registro
from api.esquemas import EJEMPLO
from api.main import crear_app
from src import contrato as C
from src import prediccion as servicio

URI = f"models:/{C.MODELO_REGISTRADO}@{C.ALIAS_CHAMPION}"


@pytest.fixture
def cliente(monkeypatch, tmp_path, sin_descargas):
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    monkeypatch.setenv(registro.VAR_DIR, str(tmp_path / "registro"))
    monkeypatch.setenv("GRANTMATCH_TOKEN_ADMIN", "solo-prueba-local")
    with TestClient(crear_app(C.MODELO_FIXTURE)) as cli:
        yield cli


def leer(tmp_path, subdir):
    return [json.loads(linea) for f in sorted((tmp_path / "registro" / subdir).glob("*.jsonl"))
            for linea in f.read_text().splitlines()]


def test_id_ts_y_registro_de_predicciones(cliente, tmp_path):
    par2 = dict(EJEMPLO, award_key="otro-award")
    res = cliente.post("/predecir", json={"pares": [EJEMPLO, par2]})
    assert res.status_code == 200
    cuerpo = res.json()
    assert len({p["id_prediccion"] for p in cuerpo}) == 2
    assert all(uuid.UUID(p["id_prediccion"]).version == 4 and p["ts"].endswith("+00:00") for p in cuerpo)
    filas = leer(tmp_path, "predicciones")
    assert [f["id_prediccion"] for f in filas] == [p["id_prediccion"] for p in cuerpo]
    f = filas[0]
    assert f["fuente"] == "api" and f["lote_id"] is None and f["latencia_ms"] > 0
    assert (f["work_key"], f["award_key"]) == (EJEMPLO["work_key"], EJEMPLO["award_key"])
    assert f["probabilidad"] == cuerpo[0]["probabilidad"] and f["decision"] == cuerpo[0]["decision"]
    assert f["modelo_version"] == "1" and f["modelo_run_id"] == C.RUN_ID_PSET3 and f["respaldo"] is False
    assert not set(C.COLUMNAS_TEXTO) & f["entradas"].keys() and "work_key" in f["entradas"]
    assert [p.name for p in (tmp_path / "registro" / "predicciones").iterdir()] == [f"{f['ts'][:10]}.jsonl"]


def test_registro_que_falla_no_rompe_la_respuesta(cliente, tmp_path, monkeypatch, caplog):
    bloqueo = tmp_path / "archivo"
    bloqueo.write_text("no es un directorio")
    monkeypatch.setenv(registro.VAR_DIR, str(bloqueo))
    res = cliente.post("/predecir", json={"pares": [EJEMPLO]})
    assert res.status_code == 200 and res.json()[0]["id_prediccion"]
    assert "No se pudo escribir el registro" in caplog.text


def test_middleware_cuenta_422_y_resume(cliente, tmp_path):
    assert cliente.post("/predecir", json={"pares": []}).status_code == 422
    assert cliente.get("/salud").status_code == 200
    assert cliente.post("/predecir", json={"pares": [EJEMPLO]}).status_code == 200
    solicitudes = leer(tmp_path, "solicitudes")
    assert [(s["ruta"], s["metodo"], s["codigo"]) for s in solicitudes] == [
        ("/predecir", "POST", 422), ("/salud", "GET", 200), ("/predecir", "POST", 200)]
    assert all(s["latencia_ms"] >= 0 and s["ts"] for s in solicitudes)
    m = cliente.get("/metricas").json()
    assert m["por_codigo"] == {"200": 2, "422": 1} and m["solicitudes"] == 3
    assert 0 <= m["latencia_ms"]["p50"] <= m["latencia_ms"]["p95"]


def test_middleware_registra_5xx(cliente, tmp_path, monkeypatch):
    def fallo(*_):
        raise servicio.ErrorInferencia("privado")

    monkeypatch.setattr(servicio, "predecir", fallo)
    assert cliente.post("/predecir", json={"pares": [EJEMPLO]}).status_code == 500
    assert leer(tmp_path, "solicitudes")[-1]["codigo"] == 500
    assert cliente.get("/metricas").json()["por_codigo"]["500"] == 1


@pytest.fixture
def registry(monkeypatch, sin_descargas, tmp_path):
    """Cliente MLflow falso: el alias apunta a la versión de `estado['version']`."""
    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    monkeypatch.setenv(registro.VAR_DIR, str(tmp_path / "registro"))
    monkeypatch.setenv("GRANTMATCH_TOKEN_ADMIN", "solo-prueba-local")
    modelo, _ = servicio.cargar_modelo(C.MODELO_FIXTURE)
    estado = {"version": "1", "falla": False}

    class Cliente:
        def get_model_version_by_alias(self, nombre, alias):
            if estado["falla"]:
                raise RuntimeError("detalle-privado-de-prueba")
            return SimpleNamespace(version=estado["version"], run_id=f"run{estado['version']}")

        def get_run(self, run_id):
            return SimpleNamespace(data=SimpleNamespace(tags={}))

    monkeypatch.setattr(mlflow, "MlflowClient", Cliente)
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: modelo)
    return estado


def test_recargar_cambia_la_version_y_conserva_si_falla(registry):
    auth = {"Authorization": "Bearer solo-prueba-local"}
    with TestClient(crear_app(URI)) as cli:
        assert cli.get("/modelo").json()["version"] == "1"
        assert cli.post("/recargar").status_code == 401
        registry["version"] = "2"  # rollback/promoción: mover el alias en el registry
        res = cli.post("/recargar", headers=auth)
        assert res.status_code == 200 and res.json()["version"] == "2"
        assert cli.get("/modelo").json()["run_id"] == "run2"
        assert cli.post("/predecir", json={"pares": [EJEMPLO]}).json()[0]["modelo_version"] == "2"
        registry.update(version="3", falla=True)
        res = cli.post("/recargar", headers=auth)
        assert res.status_code == 503 and "privado" not in res.text
        assert cli.get("/modelo").json()["version"] == "2"
        assert cli.get("/salud").status_code == 200
