"""Pruebas de la simulación (Rol 1): src/lotes.py y src/produccion.py. Sin Snowflake ni MLflow."""
import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from src import contrato as C
from src import lotes as L
from src import produccion as P
from src.pipeline import construir_features


def pares_2025(n_por_mes: int = 12) -> pd.DataFrame:
    """La muestra de fixtures reetiquetada como publicaciones de 2025, con filas en los 12 meses."""
    muestra = pd.read_parquet(C.MUESTRA)
    df = muestra.drop_duplicates(C.LLAVES).head(12 * n_por_mes).reset_index(drop=True)
    meses = np.arange(len(df)) % 12 + 1
    df["publication_date"] = [f"{C.ANIO_TEST}-{m:02d}-15" for m in meses]
    df["publication_year"] = float(C.ANIO_TEST)
    return df


@pytest.fixture(scope="module")
def lotes():
    return L.construir(pares_2025())


class Info:
    nombre, version, alias, run_id, respaldo = "falso", "1", "champion", "abc", False


def predecir_falso(df, modelo, info):
    assert C.TARGET not in df.columns, "el modelo no puede ver el target"
    assert not set(L.COLUMNAS_LOTE) & set(df.columns)
    p = np.linspace(0, 1, len(df))
    return pd.DataFrame({
        "probabilidad": p,
        "decision": np.where(p >= C.UMBRAL, C.DECISION_POSITIVA, C.DECISION_NEGATIVA),
        "modelo_version": info.version, "modelo_run_id": info.run_id, "respaldo": info.respaldo,
    }, index=df.index)


def test_trece_lotes_mensuales_con_el_target_un_lote_despues(lotes):
    assert list(lotes["lote_id"].unique()) == [*C.LOTES, C.LOTE_DERIVA]
    mes = lotes[~lotes["es_deriva"]]
    assert (mes["lote_id"] == mes["publication_date"].str[:7]).all()
    por_lote = lotes.drop_duplicates("lote_id").set_index("lote_id")
    assert str(por_lote.loc["2025-01", "fecha_lote"]) == "2025-01-01"
    assert str(por_lote.loc["2025-01", "fecha_target_disponible"]) == "2025-02-01"
    assert str(por_lote.loc[C.LOTE_DERIVA, "fecha_lote"]) == "2026-01-01"


def test_los_lotes_mensuales_son_el_test_sin_cambios():
    pares = pares_2025()
    mes = L.armar_lotes(pares)
    juntos = mes.drop(columns=L.COLUMNAS_LOTE).sort_values(C.LLAVES).reset_index(drop=True)
    pd.testing.assert_frame_equal(juntos, pares.sort_values(C.LLAVES).reset_index(drop=True))


def test_rechaza_publicaciones_de_otro_anio():
    pares = pares_2025()
    pares.loc[0, "publication_date"] = "2024-12-31"
    with pytest.raises(ValueError, match="2025"):
        L.armar_lotes(pares)


def test_la_deriva_solo_altera_lo_documentado(lotes):
    original = lotes[lotes["lote_id"] == "2025-12"].reset_index(drop=True)
    deriva = lotes[lotes["lote_id"] == C.LOTE_DERIVA].reset_index(drop=True)
    alteradas = {"award_title", "award_description", "has_description",
                 *(f"award_{n}" for n in L.NIVELES_TOPIC), *L.COLUMNAS_LOTE}
    intactas = [c for c in original.columns if c not in alteradas]
    pd.testing.assert_frame_equal(original[intactas], deriva[intactas])
    assert deriva["award_title"].isna().all() and deriva["award_description"].isna().all()
    assert deriva["es_deriva"].all() and not original["es_deriva"].any()


def test_la_deriva_mueve_las_dos_features(sin_descargas, lotes):
    sin_alterar = lotes[~lotes["es_deriva"]]
    deriva = lotes[lotes["es_deriva"]]
    antes = construir_features(sin_alterar)
    despues = construir_features(deriva)
    assert despues["coseno_embeddings"].isna().all()
    assert despues["mismo_topic"].mean() > antes["mismo_topic"].mean() + 0.1


def test_la_deriva_es_reproducible(lotes):
    ultimo = lotes[lotes["lote_id"] == "2025-12"]
    pd.testing.assert_frame_equal(L.inducir_deriva(ultimo, 7), L.inducir_deriva(ultimo, 7))


def test_un_paso_predice_y_no_adelanta_el_target(tmp_path, lotes):
    almacen = P.AlmacenLocal(tmp_path)
    almacen.guardar_lotes(lotes)

    P.procesar_lote(almacen, "2025-01", predecir_falso, None, Info())
    assert almacen.lotes_puntuados() == ["2025-01"]
    assert almacen.lotes_evaluados() == []  # su target llega con el lote siguiente

    P.procesar_lote(almacen, "2025-02", predecir_falso, None, Info())
    assert almacen.lotes_evaluados() == ["2025-01"]

    pred = almacen.leer_predicciones("2025-01")
    assert list(pred.columns) == P.COLUMNAS_PREDICCIONES
    assert pred["id_prediccion"].is_unique
    entradas = json.loads(pred["entradas"].iloc[0])
    assert C.TARGET not in entradas and "work_abstract" not in entradas and "funder_country_code" in entradas


def test_repetir_un_lote_no_duplica(tmp_path, lotes):
    almacen = P.AlmacenLocal(tmp_path)
    almacen.guardar_lotes(lotes)
    n = P.puntuar_lote(almacen, "2025-03", predecir_falso, None, Info(), bloque=5)
    ids = set(almacen.leer_predicciones("2025-03")["id_prediccion"])
    assert n == len(ids)
    assert P.puntuar_lote(almacen, "2025-03", predecir_falso, None, Info()) == 0
    assert set(almacen.leer_predicciones("2025-03")["id_prediccion"]) == ids
    assert P.puntuar_lote(almacen, "2025-03", predecir_falso, None, Info(), forzar=True) == n


def test_el_cierre_entrega_todos_los_targets_y_exporta(tmp_path, lotes):
    almacen = P.AlmacenLocal(tmp_path)
    almacen.guardar_lotes(lotes)
    for lote_id in L.ORDEN_LOTES:
        P.procesar_lote(almacen, lote_id, predecir_falso, None, Info())
    assert C.LOTE_DERIVA not in almacen.lotes_evaluados()
    assert P.unir_targets(almacen, P.fecha_de_cierre()) == [C.LOTE_DERIVA]
    assert sorted(almacen.lotes_evaluados()) == sorted(L.ORDEN_LOTES)

    csv = tmp_path / "predicciones.csv"
    assert P.exportar_predicciones(almacen, csv) == len(lotes)
    exportado = pd.read_csv(csv)
    assert "entradas" not in exportado and set(exportado["lote_id"]) == set(L.ORDEN_LOTES)


def test_los_flows_son_yaml_valido_y_recorren_los_lotes_del_contrato():
    """Un flow con YAML roto hace fallar kestra-deploy en `docker compose up`."""
    flows = {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in (C.RAIZ / "kestra").glob("*.yml")}
    assert all(f["namespace"] == "grantmatch" and f["tasks"] for f in flows.values())
    assert flows["produccion_lotes.yml"]["inputs"][0]["values"] == L.ORDEN_LOTES
    assert flows["produccion_simulacion.yml"]["tasks"][0]["values"] == L.ORDEN_LOTES


def test_el_sql_declara_las_columnas_de_los_lotes_y_predicciones(lotes):
    sql = (C.RAIZ / "sql" / "produccion.sql").read_text(encoding="utf-8")

    def columnas(tabla):
        cuerpo = re.search(rf"CREATE TABLE IF NOT EXISTS {re.escape(tabla)} \((.*?)\n\);", sql, re.S).group(1)
        return [linea.split()[0] for linea in cuerpo.splitlines() if re.match(r"\s+[a-z_]+\s", linea)]

    assert set(columnas(C.TABLA_LOTES)) == set(lotes.columns)
    assert columnas(C.TABLA_PREDICCIONES) == P.COLUMNAS_PREDICCIONES
    assert columnas(P.TABLA_EVALUACION) == P.COLUMNAS_EVALUACION


def test_respaldo_no_es_silencioso_y_exigir_modelo_falla_si_nadie_lo_pidio(monkeypatch, caplog):
    class Respaldo(Info):
        respaldo = True

    monkeypatch.delenv(C.VAR_RESPALDO, raising=False)
    P.verificar_modelo(Info, exigir=True)  # el modelo real no avisa
    with caplog.at_level("WARNING"):
        P.verificar_modelo(Respaldo, exigir=False)
    assert "RESPALDO" in caplog.text
    with pytest.raises(SystemExit, match="exigir-modelo"):
        P.verificar_modelo(Respaldo, exigir=True)
    monkeypatch.setenv(C.VAR_RESPALDO, "1")  # pedido con el interruptor: pasa
    P.verificar_modelo(Respaldo, exigir=True)
