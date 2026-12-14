"""Rol 3. Pruebas del monitoreo con datos escritos a mano, lotes sintéticos y la muestra real del
repositorio (tests/fixtures). No leen data/ ni Snowflake."""
import numpy as np
import pandas as pd
import pytest

from src import contrato as C
from src import pipeline as P

from monitoreo import alertas as A
from monitoreo import almacen as S
from monitoreo import correr as R
from monitoreo import deriva as D
from monitoreo import etica as E
from monitoreo import metricas as M


def _feats(n, semilla, desplazar_coseno=0.0, topic=0.05):
    rng = np.random.default_rng(semilla)
    df = pd.DataFrame({c: rng.binomial(1, 0.3, n).astype(float) for c in P.FEATURES_REGLA})
    tema = rng.binomial(1, topic, n).astype(float)
    for c in ["mismo_topic", "mismo_subfield", "mismo_field", "mismo_domain"]:
        df[c] = tema                                        # correlacionadas, como en los datos reales
    df["anios_desde_inicio_award"] = rng.normal(2, 1.5, n).round()
    df["duration_days"] = rng.lognormal(7, 0.5, n)
    df["institutions_count"] = rng.poisson(3, n).astype(float)
    df["authors_count"] = rng.poisson(6, n).astype(float)
    cos = rng.normal(0.30 + desplazar_coseno, 0.10, n)
    cos[rng.random(n) < 0.77] = np.nan                     # ~23 % con texto, como en el EDA
    df["coseno_embeddings"] = cos
    df["embeddings_disponibles"] = np.isfinite(cos).astype(float)
    df["funding_type"] = rng.choice(["grant", "fellowship", "contract"], n, p=[0.8, 0.15, 0.05])
    df["work_type"] = rng.choice(["article", "review"], n, p=[0.9, 0.1])
    return df


@pytest.fixture(scope="module")
def ref():
    return D.construir_referencia(_feats(20_000, 0))


@pytest.fixture(scope="module")
def muestra():
    d = pd.read_parquet(C.MUESTRA)
    d["coseno_embeddings"] = np.nan                         # la muestra no trae texto
    return d


# ---------------------------------------------------------------- PSI


def test_psi_cero_si_iguales_y_crece_con_el_desplazamiento():
    r = pd.Series(np.random.default_rng(1).normal(0, 1, 5000))
    assert D.psi(r, r) == pytest.approx(0, abs=1e-9)
    assert 0 < D.psi(r, r + 0.1) < D.PSI_AVISO < D.PSI_ALERTA < D.psi(r, r + 1.0)


def test_psi_a_mano():
    # 50/50 → 80/20: 0.3·ln(0.8/0.5) + (−0.3)·ln(0.2/0.5) = 0.4159
    assert D.psi_proporciones([0.5, 0.5], [0.8, 0.2]) == pytest.approx(0.4159, abs=1e-3)


def test_psi_nulo_crece_cuando_el_lote_es_chico():
    p = [0.1] * 10
    assert D.psi_nulo(p, 200) > D.psi_nulo(p, 10_000)
    assert D.psi_nulo(p, 200) > 0.03                       # 200 casos: el ruido solo ya es visible


# ---------------------------------------------------------------- deriva de datos


def test_lote_sin_alterar_no_alerta(ref):
    t = D.pruebas(ref, _feats(12_000, 7))
    assert not t["alerta"].any() and (t["psi"] < D.PSI_AVISO).all()


def test_mitades_de_la_muestra_real_no_alertan(muestra):
    """Datos reales sin deriva: dos mitades de publicaciones de la muestra. Con features de la
    publicación medidas por par, `work_type` y `authors_count` daban PSI 0.15–0.24 por puro ruido."""
    f = D.features(muestra)
    mitad = (muestra[C.GRUPO].rank(method="dense") % 2).to_numpy()
    r = D.construir_referencia(f[mitad == 0].reset_index(drop=True), grupos=muestra[C.GRUPO][mitad == 0].to_numpy())
    t = D.pruebas(r, f[mitad == 1].reset_index(drop=True), muestra[C.GRUPO][mitad == 1].to_numpy())
    assert not t["alerta"].any(), t[t["alerta"]]
    n_pub = muestra[C.GRUPO][mitad == 1].nunique()
    assert (t.set_index("feature").loc[D.FEATURES_PUBLICACION, "n"] == n_pub).all()   # una fila por publicación


def test_referencia_del_ultimo_anio_evita_falsa_deriva_por_tendencia(muestra):
    """`anios_desde_inicio_award` crece con el tiempo: contra 2017-2019 el lote de 2024 'deriva'
    (PSI > 0.25; sin contar los faltantes, ~2: en esta muestra el 82 % de la feature falta y ese bin lo diluye);
    contra 2023, no. Por eso la referencia es el último año de train."""
    f = D.features(muestra)
    anio = muestra["publication_year"]
    lote = f[anio == 2024].reset_index(drop=True)
    vieja = D.pruebas(D.construir_referencia(f[anio.between(2017, 2019)].reset_index(drop=True)), lote)
    reciente = D.pruebas(D.construir_referencia(f[anio == 2023].reset_index(drop=True)), lote)
    psi = lambda t: t.set_index("feature").loc["anios_desde_inicio_award", "psi"]  # noqa: E731
    assert psi(vieja) > D.PSI_ALERTA > psi(reciente)


def test_lote_con_deriva_alerta_en_las_features_alteradas(ref):
    t = D.pruebas(ref, _feats(12_000, 8, desplazar_coseno=-0.15, topic=0.40)).set_index("feature")
    assert t.loc["coseno_embeddings", "alerta"] and t.loc["coseno_embeddings", "prueba"] == "ks"
    assert t.loc["mismo_topic", "alerta"] and t.loc["mismo_topic", "prueba"] == "chi2"
    otras = t.drop(["coseno_embeddings", "embeddings_disponibles"] + D.GRUPOS_FEATURES["coincidencia_tema"])
    assert not otras["alerta"].any()


def test_categoria_no_vista_y_feature_no_monitoreada(ref):
    f = _feats(2000, 3)
    f.loc[:199, "funding_type"] = "categoria_nueva"
    sin_cos = f.drop(columns=["coseno_embeddings"])
    datos = {(m, c): v for m, c, v in M.datos(sin_cos, ref)}
    assert datos[("pct_categorias_no_vistas", "funding_type")] == pytest.approx(0.10)
    assert datos[("feature_no_monitoreada", "coseno_embeddings")] == 1.0


# ---------------------------------------------------------------- deriva conceptual


def test_piso_usa_la_incertidumbre_de_la_media_de_la_cv():
    assert D.umbral_desempeno(0.42, 0.007, 0.0) == pytest.approx(0.42 - 2 * 0.007 / np.sqrt(5))
    assert D.umbral_desempeno(0.42, 0.007, 0.010) < D.umbral_desempeno(0.42, 0.007, 0.0)
    assert D.deriva_conceptual(0.38, 0.42, 0.007, 0.01)["cae"]


def test_techo_y_p3_relativa():
    y = np.array([1, 0, 0, 0, 1, 1, 1, 1])
    g = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    assert D.techo_p3(y, g) == pytest.approx((1 / 3 + 3 / 3) / 2)
    pred = pd.DataFrame({C.GRUPO: g, "probabilidad": [.9, .1, .1, .1, .9, .8, .7, .1],
                         "decision": [C.DECISION_POSITIVA] * 8})
    d = M.desempeno(pred, y, se_boot=False)
    assert d["p_at_3"] == pytest.approx(d["techo_p3"]) and d["p_at_3_rel"] == pytest.approx(1.0)


def test_tabla_de_diagnostico():
    assert D.diagnostico(True, False)[0] == "Deriva de datos sin impacto"
    assert D.diagnostico(True, True)[0] == "Deriva de datos con impacto"
    assert D.diagnostico(False, True)[0] == "Deriva conceptual"
    assert "Esperar" in D.diagnostico(True, None)[1]


# ---------------------------------------------------------------- sistema y costo


def test_metricas_de_sistema_a_mano():
    pred = pd.DataFrame({"latencia_ms": [10, 20, 30, 40, 1000], "http_status": [200, 200, 422, 200, 500],
                         "probabilidad": [.1, .2, np.nan, .3, np.nan], "respaldo": [False] * 5})
    s = M.sistema(pred)
    assert s["latencia_p50_ms"] == 30 and s["volumen"] == 5 and s["duracion_lote_s"] == pytest.approx(1.1)
    assert s["tasa_error_4xx"] == pytest.approx(0.2) and s["tasa_error_5xx"] == pytest.approx(0.2)


def test_costo_con_los_supuestos_del_pset3():
    assert M.costo([1, 1, 0, 0], [True, False, True, False])["costo_usd"] == C.COSTO_FN_USD + C.COSTO_FP_USD


# ---------------------------------------------------------------- alertas


def _fila(lote, metrica, valor, tipo="modelo", feature=None):
    return {"lote_id": lote, "ts": "", "tipo": tipo, "metrica": metrica, "feature": feature,
            "valor": valor, "umbral": np.nan, "alerta": False}


def _hist(valores_ap):
    return pd.DataFrame([f for lote, ap in valores_ap.items()
                         for f in (_fila(lote, "ap", ap), _fila(lote, "ap_se", 0.0))])


def _con_k(monkeypatch, k_ap):
    monkeypatch.setattr(A, "referencia_desempeno", lambda: {
        "ap": [C.CV_AP_MEDIA, C.CV_AP_STD], "p_at_3": [C.CV_P3_MEDIA, C.CV_P3_STD], "origen": "CV", "k_ap": k_ap})


def test_alerta_con_k_de_la_simulacion_y_aviso_con_2_lotes(monkeypatch):
    _con_k(monkeypatch, 3.0)   # piso de la alerta 0.4179 - 3*0.0032 = 0.408; del aviso (k=2), 0.411
    orden = ["a", "b", "c"]
    caida = A.evaluar(_hist({"a": 0.42, "b": 0.30, "c": 0.42}), "b", orden)   # una caída fuerte alerta de inmediato
    assert caida.iloc[0]["severidad"] == "Alta" and caida.iloc[0]["reentrenar"]
    assert A.evaluar(_hist({"a": 0.42, "b": 0.41, "c": 0.42}), "b", orden).empty      # un lote entre los pisos: nada
    aviso = A.evaluar(_hist({"a": 0.42, "b": 0.41, "c": 0.41}), "c", orden)           # dos seguidos: aviso, no reentrena
    assert list(aviso["severidad"]) == ["Media"] and not aviso["reentrenar"].any()


def test_alertas_tienen_las_columnas_del_contrato():
    al = A.evaluar(_hist({"a": 0.30, "b": 0.30}), "b", ["a", "b"])
    assert list(al.columns[:len(A.COLUMNAS)]) == A.COLUMNAS
    assert set(al.columns) - set(A.COLUMNAS) == {"regla", "reentrenar"}   # internas: no se guardan


def test_no_reentrena_en_cada_lote_mientras_siga_bajo():
    # el AP de un lote se evalúa al procesar el SIGUIENTE: la alerta se guarda con el lote evaluado
    orden = ["a", "b", "c", "d", "e"]
    vals = {x: 0.30 for x in orden}
    hist_al = pd.DataFrame(columns=A.COLUMNAS)
    disparos = []
    for previo, lote in zip(orden, orden[1:]):
        nuevas = A.evaluar(_hist(vals), previo, orden)
        assert set(nuevas["lote_id"]) == {previo}
        disparos.append(A.debe_reentrenar(nuevas, hist_al, lote, orden))
        hist_al = pd.concat([hist_al, nuevas[A.COLUMNAS]], ignore_index=True) if len(hist_al) else nuevas[A.COLUMNAS]
    assert disparos == [True, False, False, True]   # al procesar b (evalúa a); c y d esperan; e vuelve a pedirlo


def test_los_avisos_no_cuentan_para_el_cooldown():
    orden = ["a", "b", "c"]
    aviso = pd.DataFrame([{"id_alerta": "x", "ts": "t", "lote_id": "a", "metrica": "ap", "valor": 0.4, "umbral": 0.41,
                           "severidad": "Media", "destinatario": "d", "accion": "a"}])
    nuevas = pd.DataFrame([{"lote_id": "b", "reentrenar": True}])
    assert A.debe_reentrenar(nuevas, aviso, "c", orden)


def test_features_correlacionadas_dan_una_sola_alerta():
    filas = []
    for c in D.GRUPOS_FEATURES["coincidencia_tema"]:
        filas += [_fila("x", "psi", 0.9, "deriva", c), _fila("x", "p_valor", 0.0, "deriva", c),
                  _fila("x", "psi_nulo", 0.01, "deriva", c)]
    al = A.evaluar(pd.DataFrame(filas), "x", ["x"])
    assert al["metrica"].tolist() == ["psi[coincidencia_tema]"]


def test_psi_bajo_el_ruido_del_lote_no_alerta():
    filas = [_fila("x", "psi", 0.30, "deriva", "work_type"), _fila("x", "p_valor", 0.0, "deriva", "work_type"),
             _fila("x", "psi_nulo", 0.35, "deriva", "work_type")]
    assert A.evaluar(pd.DataFrame(filas), "x", ["x"]).empty


def test_latencia_relativa_al_historial():
    orden = ["a", "b", "c"]
    m = pd.DataFrame([_fila("a", "latencia_p95_ms", 10, "sistema"), _fila("b", "latencia_p95_ms", 12, "sistema"),
                      _fila("c", "latencia_p95_ms", 50, "sistema")])
    assert A.evaluar(m, "b", orden).empty
    assert A.evaluar(m, "c", orden)["metrica"].tolist() == ["latencia_p95_ms"]


def test_tabla_de_reglas_sigue_la_plantilla():
    t = A.tabla_reglas()
    assert {"metrica", "umbral", "ventana", "severidad", "destinatario", "accion"} <= set(t.columns)
    assert not t[t["metrica"].str.startswith("psi")]["reentrenar"].any()   # la deriva sola no reentrena


# ---------------------------------------------------------------- ética


def test_region_del_investigador():
    r = E.region_investigador(pd.Series(['["US", "DE"]', '["US", "BR"]', None, "[]"]))
    assert r.tolist() == ["Norte Global", "Sur Global", "Desconocido", "Desconocido"]


def test_por_subgrupo_y_brecha():
    rng = np.random.default_rng(0)
    n = 6000
    pred = pd.DataFrame({"work_key": rng.integers(0, 1200, n), C.TARGET: rng.binomial(1, 0.2, n)})
    grupo = pd.Series(np.where(pred["work_key"] < 20, "chico", np.where(pred["work_key"] < 600, "A", "B")))
    # el grupo B pierde más positivos (recall más bajo)
    sube = np.where(grupo == "B", 0.05, 0.4)
    pred["probabilidad"] = np.clip(pred[C.TARGET] * sube + rng.random(n) * 0.1, 0, 1)
    pred["decision"] = np.where(pred["probabilidad"] >= C.UMBRAL, C.DECISION_POSITIVA, C.DECISION_NEGATIVA)
    t = E.por_subgrupo(pred, grupo).set_index("grupo")
    assert not t.loc["chico", "suficiente"] and t.loc["A", "suficiente"]
    b = E.brecha(t.reset_index())
    assert b["significativa"] and set(b["grupos"]) == {"A", "B"}


# ---------------------------------------------------------------- de punta a punta


def _lote_crudo(lote_id, n, semilla, deriva=False):
    f = _feats(n, semilla, -0.15 if deriva else 0.0, 0.40 if deriva else 0.05)
    rng = np.random.default_rng(semilla)
    crudo = pd.DataFrame({
        "lote_id": lote_id, "work_key": rng.integers(0, n // 5, n).astype(str),
        "award_key": [f"a{lote_id}{i}" for i in range(n)], C.TARGET: rng.binomial(1, 0.2, n),
        "publication_year": 2025, "award_start_year": 2025 - f["anios_desde_inicio_award"],
        "duration_days": f["duration_days"], "institutions_count": f["institutions_count"],
        "authors_count": f["authors_count"], "funding_type": f["funding_type"], "work_type": f["work_type"],
        "author_country_codes": np.where(rng.random(n) < 0.3, '["BR"]', '["US"]'),
        "funder_country_code": np.where(f["pais_funder_en_autores"] > 0, "US", "CN"),
        "coseno_embeddings": f["coseno_embeddings"],
    })
    for nivel in P.NIVELES_TEMA:
        crudo[f"work_{nivel}"] = "Física"
        crudo[f"award_{nivel}"] = np.where(f["mismo_topic"] > 0, "Física", "Otro")
    return crudo


def _simulacion(orden):
    lotes = pd.concat([_lote_crudo(lt, 3000, i, deriva=(lt == C.LOTE_DERIVA)) for i, lt in enumerate(orden, 1)],
                      ignore_index=True)
    lotes["fecha_target_disponible"] = [R.fecha_de_lote(x) + pd.DateOffset(months=C.RETRASO_TARGET_LOTES)
                                        for x in lotes["lote_id"]]
    train = _lote_crudo("train", 20_000, 0)
    ref = D.construir_referencia(D.features(train), grupos=train[C.GRUPO].to_numpy())
    rng = np.random.default_rng(0)
    pred = lotes[["lote_id", "work_key", "award_key"]].copy()
    pred.insert(0, "id_prediccion", [f"p{i}" for i in range(len(pred))])
    pred["probabilidad"] = np.clip(lotes[C.TARGET] * 0.35 + rng.random(len(lotes)) * 0.5, 0, 1)
    pred["decision"] = np.where(pred["probabilidad"] >= C.UMBRAL, C.DECISION_POSITIVA, C.DECISION_NEGATIVA)
    pred["latencia_ms"], pred["respaldo"] = rng.gamma(2, 1, len(pred)), False
    return lotes, pred, ref


@pytest.fixture
def nivel_sintetico(monkeypatch):
    """Las predicciones sintéticas no tienen el nivel del champion: la referencia de desempeño se
    calibra con ellas (lo mismo que haría referencia_desempeno.json con los primeros lotes)."""
    monkeypatch.setattr(A, "referencia_desempeno",
                        lambda: {"ap": [0.89, 0.01], "p_at_3": [0.62 * D.TECHO_P3_EDA, 0.02 * D.TECHO_P3_EDA],
                                 "origen": "sintética"})


def test_simular_no_escribe_y_solo_alerta_el_lote_con_deriva(tmp_path, monkeypatch, nivel_sintetico):
    monkeypatch.setitem(S.ARCHIVO, C.TABLA_MONITOREO, tmp_path / "no_debe_existir.csv")
    orden = ["2025-01", "2025-02", "2025-03", C.LOTE_DERIVA]
    lotes, pred, ref = _simulacion(orden)
    mon, al, res = R.simular(lotes, pred, ref, orden)
    assert not (tmp_path / "no_debe_existir.csv").exists()
    assert set(al["lote_id"]) == {C.LOTE_DERIVA}            # los lotes normales, sin falsas alarmas
    assert "psi[coincidencia_tema]" in set(al["metrica"]) and "psi[coseno_embeddings]" in set(al["metrica"])
    assert res[-1]["lotes_evaluados"] == ["2025-03", C.LOTE_DERIVA]


def test_correr_de_punta_a_punta_en_modo_local(tmp_path, monkeypatch, nivel_sintetico):
    monkeypatch.setenv("GRANTMATCH_MONITOREO_LOCAL", "1")
    monkeypatch.setitem(S.POR_LOTE, S.TABLA_EVALUACION, tmp_path / "evaluacion")   # sin tocar data/ real
    monkeypatch.setitem(S.ARCHIVO, S.TABLA_EVALUACION, tmp_path / "evaluacion.parquet")
    for tabla, nombre in [(C.TABLA_LOTES, "lotes.parquet"), (C.TABLA_PREDICCIONES, "pred.parquet"),
                          (C.TABLA_MONITOREO, "monitoreo.csv"), (C.TABLA_ALERTAS, "alertas.csv")]:
        monkeypatch.setitem(S.ARCHIVO, tabla, tmp_path / nombre)
    for tabla, carpeta in [(C.TABLA_LOTES, "lotes"), (C.TABLA_PREDICCIONES, "predicciones")]:
        monkeypatch.setitem(S.POR_LOTE, tabla, tmp_path / carpeta)   # formato del Rol 1
    orden = ["2025-01", "2025-02", C.LOTE_DERIVA]
    lotes, pred, ref = _simulacion(orden)
    monkeypatch.setattr(D, "cargar_referencia", lambda *a: ref)
    monkeypatch.setattr(R, "ORDEN", orden)
    monkeypatch.setattr(R, "LOTE_REFERENCIA_PRED", "2025-01")
    S.escribir(lotes, C.TABLA_LOTES)
    S.escribir(pred, C.TABLA_PREDICCIONES)
    assert R.correr("2025-01")["alertas"] == 0
    assert R.correr("2025-02")["lotes_evaluados"] == ["2025-01"]
    r3 = R.correr(C.LOTE_DERIVA, cierre=True)
    assert r3["diagnostico"].startswith("Deriva de datos") and r3["coseno_monitoreado"]
    al = S.leer(C.TABLA_ALERTAS)
    assert list(al.columns) == A.COLUMNAS                   # lo que se guarda es el contrato
    R.correr("2025-02")                                     # re-ejecutar no duplica
    mon = S.leer(C.TABLA_MONITOREO)
    assert not mon.duplicated(["lote_id", "tipo", "metrica", "feature"]).any()


# ---------------------------------------------------------------- reporte y arreglos


def test_recall_usa_la_decision_que_recibio_el_investigador():
    # con el respaldo activo la decisión no sale del umbral: el recall debe seguir a la decisión
    pred = pd.DataFrame({C.GRUPO: ["w1", "w1", "w2", "w2"], "probabilidad": [0.9, 0.9, 0.01, 0.01],
                         "decision": [C.DECISION_NEGATIVA, C.DECISION_NEGATIVA, C.DECISION_POSITIVA,
                                      C.DECISION_NEGATIVA]})
    d = M.desempeno(pred, [1, 0, 1, 0], se_boot=False)
    assert d["recall"] == 0.5
    assert d["costo_usd"] == C.COSTO_FN_USD  # el positivo de w1 no se alertó


def test_paises_en_los_formatos_de_la_columna():
    assert E._paises('[\n  "CN",\n  "DE"\n]') == ["CN", "DE"]
    assert E._paises("us|br") == ["US", "BR"]
    assert E._paises("US, EC") == ["US", "EC"]
    assert E._paises(["gb"]) == ["GB"]
    assert E._paises(None) == [] and E._paises("") == []


def test_desconocido_no_se_juzga_como_grupo():
    t = pd.DataFrame({"grupo": ["Norte Global", "Desconocido"], "recall": [0.95, 0.40],
                      "positivos": [500, 500], "suficiente": [True, True]})
    assert not E.brecha(t)["significativa"] and E.brecha(t)["grupos"] == []


def test_flow_de_kestra_es_valido_para_kestra_1_3():
    import yaml

    flow = yaml.safe_load((C.RAIZ / "kestra" / "monitoreo.yml").read_text(encoding="utf-8"))
    retry = flow["tasks"][0]["retry"]
    assert retry["maxAttempts"] >= 1 and "maxAttempt" not in retry
    assert all(i["type"] != "BOOLEAN" for i in flow["inputs"])          # Kestra 1.x: BOOL
    (trigger,) = flow["triggers"]                                       # corre solo tras cada lote del Rol 1
    assert trigger["type"] == "io.kestra.plugin.core.trigger.Flow"
    assert trigger["preconditions"]["flows"] == [{"namespace": "grantmatch", "flowId": "produccion_lotes",
                                                  "states": ["SUCCESS"]}]
    assert "trigger.outputs.lote_id" in trigger["inputs"]["lote_id"]


def test_reporte_genera_toda_la_evidencia_y_el_memo_sin_huecos(tmp_path, nivel_sintetico):
    from monitoreo import reporte as Rp

    r = Rp.generar(tmp_path, demo=True)
    for archivo in ["monitoreo.csv", "alertas.csv", "subgrupos.csv", "memo_rol3.md",
                    "figuras/07_psi_por_lote.png", "figuras/07_desempeno_por_lote.png", "figuras/07_costo_por_lote.png"]:
        assert (tmp_path / archivo).stat().st_size > 0, archivo
    texto = (tmp_path / "memo_rol3.md").read_text(encoding="utf-8")
    assert "⟨" not in texto and "TODO" not in texto
    assert r["alertas_deriva_normales"] == 0 and r["falsas_alarmas_desempeno"] == 0
    assert any(a.startswith("psi[") for a in r["alertas_deriva"])           # el lote alterado sí alerta
    assert r["diagnostico_deriva"] == "Deriva de datos sin impacto"
    assert set(pd.read_csv(tmp_path / "alertas.csv").columns) >= set(A.COLUMNAS)


def test_lee_las_tablas_del_rol1_un_parquet_por_lote(tmp_path, monkeypatch):
    # src/produccion.AlmacenLocal (Rol 1) guarda data/produccion/<tabla>/<lote_id>.parquet
    monkeypatch.setenv("GRANTMATCH_MONITOREO_LOCAL", "1")
    monkeypatch.setitem(S.POR_LOTE, C.TABLA_LOTES, tmp_path / "lotes")
    (tmp_path / "lotes").mkdir()
    for lote in ["2025-01", "2025-02", C.LOTE_DERIVA]:
        pd.DataFrame({"lote_id": [lote] * 2, "work_key": ["w1", "w2"]}).to_parquet(tmp_path / "lotes" / f"{lote}.parquet")
    assert len(S.leer(C.TABLA_LOTES)) == 6
    assert set(S.leer(C.TABLA_LOTES, ["2025-02", C.LOTE_DERIVA])["lote_id"]) == {"2025-02", C.LOTE_DERIVA}
    S.escribir(pd.DataFrame({"lote_id": ["2025-02"], "work_key": ["w9"]}), C.TABLA_LOTES)   # reemplaza el lote
    assert list(S.leer(C.TABLA_LOTES, ["2025-02"])["work_key"]) == ["w9"]


def test_calibrar_elige_el_menor_k_sin_falsas_alarmas(tmp_path, nivel_sintetico):
    from monitoreo import reporte as Rp

    orden = ["2025-01", "2025-02", "2025-03", "2025-04", C.LOTE_DERIVA]
    lotes, pred, ref = _simulacion(orden)
    mon, _, _ = R.simular(lotes, pred, ref, orden)
    nueva = Rp.calibrar(mon, ref)
    des = Rp.desempeno(mon, ref).drop(index=C.LOTE_DERIVA)
    k = nueva["k_ap"]
    sigma = np.sqrt(C.CV_AP_STD ** 2 / C.N_FOLDS + des["ap_se"] ** 2)
    media = nueva["ap"][0]
    assert k % 0.5 == 0 and k >= A.K_AVISO
    assert (des["ap"] >= media - k * sigma).all()                       # ningún lote normal cae
    if k > A.K_AVISO:
        assert (des["ap"] < media - (k - 0.5) * sigma).any()            # y es el menor entero/medio
    assert nueva["ap"] == A.referencia_desempeno()["ap"]              # la media y σ no se recalibran: siguen siendo la referencia
    assert len(nueva["calibracion"]["tabla"]) == 4
    # en DEMO no escribe nada en el repositorio
    ruta = D.RUTA_REFERENCIA.with_name("referencia_desempeno.json")
    antes = ruta.read_bytes() if ruta.exists() else None
    r = Rp.generar(tmp_path, demo=True, calibrar_desempeno=True)
    assert (ruta.read_bytes() if ruta.exists() else None) == antes
    assert "Falsas alarmas y cómo se calibró el umbral" in (tmp_path / "memo_rol3.md").read_text(encoding="utf-8")
    assert r["falsas_alarmas_desempeno"] == 0


def test_unir_target_rechaza_un_label_del_futuro():
    lote = pd.DataFrame({"lote_id": "x", "work_key": ["w"], "award_key": ["a"], C.TARGET: [1],
                         "fecha_target_disponible": [pd.Timestamp("2025-03-01")]})
    pred = pd.DataFrame({"id_prediccion": ["p"], "lote_id": "x", "work_key": ["w"], "award_key": ["a"]})
    assert R.unir_target(pred, lote, None, pd.Timestamp("2025-02-01")).empty
    assert len(R.unir_target(pred, lote, None, pd.Timestamp("2025-03-01"))) == 1
    ev = pd.DataFrame({"id_prediccion": ["p"], C.TARGET: [0], "fecha_target_disponible": [pd.Timestamp("2025-03-01")]})
    assert R.unir_target(pred, lote, ev, pd.Timestamp("2025-03-01"))[C.TARGET].iloc[0] == 0   # manda PROD.EVALUACION
    cierre = R.reloj(C.LOTE_DERIVA, cierre=True)
    assert cierre == R.fecha_de_lote(C.LOTE_DERIVA) + pd.DateOffset(months=C.RETRASO_TARGET_LOTES)


def test_psi_de_faltantes_es_un_bin_propio():
    r = D.construir_referencia(_feats(5_000, 0))
    info = r["numericas"]["coseno_embeddings"]
    f = _feats(2_000, 1)
    f["coseno_embeddings"] = np.nan                       # el texto llega vacío en el 100 % de los pares
    t = D.pruebas(r, f).set_index("feature").loc["coseno_embeddings"]
    assert info["faltantes"] > 0.7 and t["psi"] > D.PSI_ALERTA and t["alerta"]
    sin_cambio = D.pruebas(r, _feats(2_000, 2)).set_index("feature").loc["coseno_embeddings"]
    assert not sin_cambio["alerta"]


def test_conclusion_de_subgrupos_dice_la_direccion_y_el_grupo_sin_dato():
    from monitoreo import reporte as Rp

    sub = pd.DataFrame({
        "subgrupo": ["region_investigador"] * 3,
        "grupo": ["Sur Global", "Norte Global", "Desconocido"],
        "publicaciones": [4000, 3000, 300], "positivos": [14000, 13000, 1200],
        "recall": [0.95, 0.87, 0.39], "tasa_fp": [0.61, 0.50, 0.24],
        "suficiente": [True, True, True], "brecha_recall": [0.08] * 3, "brecha_2se": [0.007] * 3,
        "brecha_significativa": [True] * 3})
    texto = Rp.conclusion_subgrupos(sub)
    assert "el recall más bajo es el de **Norte Global**" in texto      # la dirección real, no la supuesta
    assert "Sur Global recibe más avisos que no le sirven" in texto      # lo que paga a cambio
    assert "Sin dato de región del investigador" in texto and "39.0 %" in texto
