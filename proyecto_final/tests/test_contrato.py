import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.models import Model

from api.esquemas import EJEMPLO, Par
from api.main import crear_app

from src import contrato as C  # noqa: E402
from src import datos, pipeline  # noqa: E402


@pytest.fixture(scope="module")
def pares():
    return datos.cargar_pares("train")


def test_muestra_cumple_el_contrato(pares):
    for col in C.LLAVES + [C.TARGET, "publication_year"] + C.COLUMNAS_TEXTO:
        assert col in pares.columns
    assert set(pares[C.TARGET].unique()) == {0, 1}
    assert not pares.duplicated(C.LLAVES).any()
    assert pares["publication_year"].between(*C.ANIOS_TRAIN).all()


def test_cada_publicacion_tiene_positivos_y_negativos(pares):
    por_work = pares.groupby(C.GRUPO)[C.TARGET].agg(["sum", "count"])
    assert (por_work["sum"] >= 1).all()
    assert (por_work["count"] > por_work["sum"]).all()


def test_manifest_trae_lo_que_registra_mlflow():
    m = datos.leer_manifest()
    assert {"tabla_origen", "fecha_corte", "sha256"} <= m.keys()


def test_features_no_usan_el_target(pares):
    X, _, _ = datos.separar_xy(pares)
    feats = pipeline.construir_features(X)
    assert list(feats.columns) == pipeline.FEATURES_NUM + pipeline.FEATURES_CAT
    assert C.TARGET not in feats.columns


def test_pais_funder_en_autores():
    fila = pd.DataFrame({
        "author_country_codes": ['["CN", "US"]', '["CN"]', None],
        "funder_country_code": ["US", "US", "US"],
    })
    base = {c: None for c in ["publication_year", "award_start_year"]}
    for nivel in pipeline.NIVELES_TEMA:
        base[f"award_{nivel}"] = base[f"work_{nivel}"] = None
    for c in ["duration_days", "institutions_count", "authors_count", "funding_type", "work_type"]:
        base[c] = None
    fila = fila.assign(**base).astype({"publication_year": float, "award_start_year": float})
    assert pipeline.construir_features(fila)["pais_funder_en_autores"].tolist() == [1.0, 0.0, 0.0]



@pytest.fixture
def cliente_regla(monkeypatch):
    monkeypatch.setenv(C.VAR_RESPALDO, "1")
    with TestClient(crear_app()) as cliente:
        yield cliente


def test_contrato_http_y_valores_obt(cliente_regla):
    assert cliente_regla.get("/salud").json() == {"estado": "disponible", "respaldo": True}
    meta = cliente_regla.get("/modelo").json()
    assert meta == {"nombre": C.FAMILIA_RESPALDO, "version": C.FAMILIA_RESPALDO,
                    "alias": "respaldo", "run_id": None, "respaldo": True, "umbral": None}
    fila = dict(EJEMPLO)
    del fila["award_start_year"]  # opcional, junto a campos obligatorios con valor nulo
    resp = cliente_regla.post("/predecir", json={"pares": [fila]})
    assert resp.status_code == 200, resp.text
    assert resp.json()[0]["work_key"] == fila["work_key"]
    assert resp.json()[0]["modelo_run_id"] is None


@pytest.mark.parametrize("campo,valor", [
    ("has_abstract", "false"), ("authors_count", "8"), ("linked_authors_count", -1),
    ("publication_date", "2025-02-30"), ("author_country_codes", "EC"),
    (C.TARGET, 1), ("work_key", None),
])
def test_http_invalido_localiza_campo(cliente_regla, campo, valor):
    respuesta = cliente_regla.post("/predecir", json={"pares": [dict(EJEMPLO, **{campo: valor})]})
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["loc"] == ["body", "pares", 0, campo]


@pytest.mark.parametrize("cuerpo,ubicacion", [
    ({}, ["body", "pares"]), ({"pares": []}, ["body", "pares"]),
    ({"pares": [{k: v for k, v in EJEMPLO.items() if k != "award_title"}]},
     ["body", "pares", 0, "award_title"]),
])
def test_http_vacio_o_falta_columna(cliente_regla, cuerpo, ubicacion):
    respuesta = cliente_regla.post("/predecir", json=cuerpo)
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["loc"] == ubicacion


def test_firma_exportada_coincide_con_openapi(cliente_regla):
    firma = Model.load(str(C.MODELO_FIXTURE)).signature.inputs.to_dict()
    esquema = cliente_regla.get("/openapi.json").json()["components"]["schemas"]["Par"]
    assert len(firma) == 56
    assert list(Par.model_fields) == [col["name"] for col in firma]
    assert set(esquema["required"]) == {col["name"] for col in firma if col["required"]}
    for col in firma:
        prop = esquema["properties"][col["name"]]
        opciones = prop.get("anyOf", [prop])
        assert {"double": "number", "string": "string", "boolean": "boolean"}[col["type"]] in {
            item["type"] for item in opciones
        }


def test_ejemplo_servido_por_swagger_es_una_solicitud_valida(cliente_regla):
    esquema = cliente_regla.get("/openapi.json").json()
    contenido = esquema["paths"]["/predecir"]["post"]["requestBody"]["content"]
    cuerpo = contenido["application/json"]["example"]
    assert esquema["components"]["schemas"]["Solicitud"]["examples"] == [cuerpo]
    assert cuerpo == {"pares": [EJEMPLO]}
    assert cliente_regla.post("/predecir", json=cuerpo).status_code == 200
