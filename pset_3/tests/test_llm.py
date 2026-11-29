import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

os.environ["GRANTMATCH_MUESTRA"] = "1"

from src import contrato as C  # noqa: E402
from src import llm  # noqa: E402


class ErrorHTTP(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


class ClienteFalso:
    """Simula messages.create: puntaje determinista por título de candidato; registra las llamadas."""

    def __init__(self, fallas=(), respuesta_mala=0, entrada=1000):
        self.entrada = entrada
        self.llamadas = []
        self.fallas = list(fallas)
        self.respuesta_mala = respuesta_mala
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.llamadas.append(kw)
        if self.fallas:
            raise ErrorHTTP(self.fallas.pop(0))
        entrada = json.loads(kw["messages"][0]["content"])
        if self.respuesta_mala > 0:
            self.respuesta_mala -= 1
            texto = json.dumps({"puntajes": [{"id": "c1", "puntaje": 5}]})
        else:
            items = [{"id": c["id"], "puntaje": 90 if "financiado" in c.get("titulo", "") else 10}
                     for c in entrada["candidatos"]]
            texto = json.dumps({"puntajes": items})
        uso = SimpleNamespace(input_tokens=self.entrada, output_tokens=100, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=texto)], usage=uso, stop_reason="end_turn")


def hacer_pares(n_works=6, pos=1, neg=4, anio=2020):
    filas = []
    for w in range(n_works):
        for j in range(pos + neg):
            es_pos = j < pos
            filas.append({
                "work_key": f"W{w}", "award_key": f"G{w}_{j}", "label": int(es_pos),
                "work_title": f"Titulo {w}", "work_abstract": f"Abstract {w}", "publication_year": float(anio),
                "work_type": "article", "work_topic_name": "Topic", "work_field_name": "Medicine",
                "author_country_codes": '["US"]',
                "award_title": "proyecto financiado" if es_pos else f"otro {j}",
                "award_description": None, "funder_name": "NIH", "funder_country_code": "US",
                "funder_scheme": None, "funding_type": "grant", "award_topic_name": "Topic",
                "award_start_year": 2019.0,
                "tipo_negativo": "LEAKTIPO_" + ("azar" if j % 2 else "dificil"),
                "cited_by_count": 987654, "funded_outputs_count": 424242, "amount_usd": 5550123.0,
                "fwci": 7.31,
            })
    return pd.DataFrame(filas)


def test_seleccion_determinista_y_prefijo_estable():
    pares = hacer_pares(n_works=30)
    a = llm.seleccionar_publicaciones(pares, 10, semilla=1)
    b = llm.seleccionar_publicaciones(pares, 10, semilla=1)
    assert a.equals(b)
    c = llm.seleccionar_publicaciones(pares, 15, semilla=1)
    assert set(pares.loc[a, "work_key"]) <= set(pares.loc[c, "work_key"])
    assert not set(pares.loc[a, "work_key"]) == set(pares.loc[llm.seleccionar_publicaciones(pares, 10, semilla=2), "work_key"])


def test_seleccion_cap_estratificado_mantiene_proporcion():
    pares = hacer_pares(n_works=3, pos=10, neg=40)
    idx = llm.seleccionar_publicaciones(pares, 3, max_candidatos=15)
    for _, g in pares.loc[idx].groupby("work_key"):
        assert len(g) == 15 and g["label"].sum() == 3
        assert g["tipo_negativo"].value_counts().min() >= 5  # negativos repartidos entre tipos


def test_seleccion_completa_si_cabe_y_rechaza_test():
    pares = hacer_pares(n_works=4, pos=2, neg=8)
    assert len(llm.seleccionar_publicaciones(pares, 4, max_candidatos=15)) == len(pares)
    with pytest.raises(ValueError):
        llm.seleccionar_publicaciones(hacer_pares(anio=2025), 2)


def test_seleccion_con_muestra_real():
    pares = pd.read_parquet(C.MUESTRA)
    idx = llm.seleccionar_publicaciones(pares, 20, max_candidatos=15)
    assert idx.is_unique and pares.loc[idx].groupby("work_key").size().max() <= 15
    assert pares.loc[idx, "work_key"].nunique() == 20


def test_prompt_no_filtra_label_ni_posteriores():
    pares = hacer_pares(n_works=1)
    usuario, ids = llm.construir_prompt(pares)
    todo = usuario + llm.SYSTEM_PROMPT
    for prohibido in ("LEAKTIPO", "tipo_negativo", "label", "987654", "424242", "5550123", "funded_outputs", "cited_by", "amount"):
        assert prohibido not in todo
    assert sorted(ids) == [f"c{i}" for i in range(1, 6)]
    assert set(ids.values()) == set(pares["award_key"])


def test_orden_barajado_depende_de_la_semilla_y_no_de_la_posicion_del_positivo():
    pares = hacer_pares(n_works=1)
    _, ids1 = llm.construir_prompt(pares, semilla=1)
    _, ids1b = llm.construir_prompt(pares, semilla=1)
    assert ids1 == ids1b
    posiciones = {list(llm.construir_prompt(pares, semilla=s)[1].values()).index("G0_0") for s in range(20)}
    assert len(posiciones) > 1


def test_puntuar_alinea_indice_y_cachea(tmp_path):
    pares = hacer_pares(n_works=4).sample(frac=1, random_state=0)  # índice desordenado
    cliente = ClienteFalso()
    s = llm.puntuar_pares(pares, cliente=cliente, dir_cache=tmp_path)
    assert s.index.equals(pares.index) and s.notna().all()
    assert (s[pares["label"] == 1] == 90).all() and (s[pares["label"] == 0] == 10).all()
    assert len(cliente.llamadas) == 4
    # segunda vez: sin cliente ni llave, todo sale de la caché
    os.environ.pop("ANTHROPIC_API_KEY", None)
    s2 = llm.puntuar_pares(pares, dir_cache=tmp_path)
    pd.testing.assert_series_equal(s, s2)
    assert len(cliente.llamadas) == 4
    assert len(list(tmp_path.glob("*.jsonl"))) == 4


def test_sin_llave_ni_cache_error_claro(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(llm.SinLlaveError, match="ANTHROPIC_API_KEY"):
        llm.puntuar_pares(hacer_pares(n_works=1), dir_cache=tmp_path)


def test_presupuesto_estimado_aborta_antes_de_llamar(tmp_path):
    cliente = ClienteFalso()
    with pytest.raises(llm.PresupuestoExcedido):
        llm.puntuar_pares(hacer_pares(n_works=5), cliente=cliente, dir_cache=tmp_path, presupuesto_usd=1e-9)
    assert cliente.llamadas == []


def test_presupuesto_real_corta_las_llamadas_restantes(tmp_path):
    cliente = ClienteFalso(entrada=100_000)  # cada llamada cuesta US$0,01 reales (más que la estimación)
    with pytest.raises(llm.PresupuestoExcedido):
        llm.puntuar_pares(hacer_pares(n_works=6), cliente=cliente, dir_cache=tmp_path, hilos=1, presupuesto_usd=0.02)
    assert 1 <= len(cliente.llamadas) < 6


def test_reintentos_con_backoff_ante_429_y_5xx(tmp_path):
    cliente = ClienteFalso(fallas=[429, 529, 500])
    esperas = []
    s = llm.puntuar_pares(hacer_pares(n_works=1), cliente=cliente, dir_cache=tmp_path, dormir=esperas.append)
    assert s.notna().all() and len(esperas) == 3 and esperas[0] < esperas[2]
    with pytest.raises(RuntimeError):  # 400 no se reintenta
        llm.puntuar_pares(hacer_pares(n_works=2), cliente=ClienteFalso(fallas=[400, 400]), dir_cache=tmp_path / "b", dormir=esperas.append)


def test_respuesta_incompleta_se_reintenta_y_luego_falla(tmp_path):
    s = llm.puntuar_pares(hacer_pares(n_works=1), cliente=ClienteFalso(respuesta_mala=2), dir_cache=tmp_path)
    assert s.notna().all()
    with pytest.raises(RuntimeError):
        llm.puntuar_pares(hacer_pares(n_works=1), cliente=ClienteFalso(respuesta_mala=5), dir_cache=tmp_path / "x")


def test_evaluar_devuelve_metricas_tokens_y_costo(tmp_path):
    pares = hacer_pares(n_works=5)
    res = llm.evaluar(pares, dir_cache=tmp_path, cliente=ClienteFalso())
    assert res["ap"] == pytest.approx(1.0) and res["p_at_3"] == pytest.approx(1 / 3)
    assert res["tokens_entrada"] == 5000 and res["tokens_salida"] == 500
    assert res["costo_usd"] == pytest.approx((5000 * 0.10 + 500 * 0.50) / 1e6)
    assert res["costo_nuevo_usd"] == res["costo_usd"] and res["llamadas_cache"] == 0
    de_cache = llm.evaluar(pares, dir_cache=tmp_path)
    assert de_cache["costo_nuevo_usd"] == 0 and de_cache["llamadas_cache"] == 5
    assert de_cache["costo_usd"] == pytest.approx(res["costo_usd"])


def test_llamada_usa_salida_estructurada_y_cache_en_system(tmp_path):
    cliente = ClienteFalso()
    llm.puntuar_pares(hacer_pares(n_works=1), cliente=cliente, dir_cache=tmp_path)
    kw = cliente.llamadas[0]
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kw and "thinking" not in kw


def test_registrar_en_mlflow(tmp_path):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/m.db")
    mlflow.set_experiment("test-llm")
    res = llm.evaluar(hacer_pares(n_works=3), dir_cache=tmp_path / "c", cliente=ClienteFalso())
    run = mlflow.get_run(llm.registrar(res, max_candidatos=15))
    assert run.data.tags["familia"] == "sota" and run.data.tags["fase"] == "candidato"
    assert run.data.metrics["cv_ap_mean"] == pytest.approx(1.0) and "costo_usd" in run.data.metrics
    assert any(a.path.endswith("llm_respuestas.jsonl") for a in mlflow.MlflowClient().list_artifacts(run.info.run_id, "artefactos"))
