import numpy as np
import pandas as pd
import pytest

from src import contrato as C
from src import datos, texto
from tests.conftest import D, codificador_falso


def receta_original_rol1(titulo, cuerpo):
    """Copia literal de la receta que usó Rol 1 para calcular la caché real de embeddings."""
    titulo = titulo.fillna("").astype(str).str.strip()
    cuerpo = cuerpo.fillna("").astype(str).str.strip()
    junto = (titulo + ". " + cuerpo).where((titulo != "") & (cuerpo != ""), titulo + cuerpo)
    return junto.str.slice(0, 2000)


CASOS_TITULO = ["Un título", "Termina en punto.", "  espacios  ", None, "", "Solo título", None, "Largo"]
CASOS_CUERPO = ["cuerpo", "otro cuerpo", " con espacios ", None, "solo cuerpo", None, "", "x" * 5000]


def test_receta_coincide_con_la_de_rol1_incluso_en_los_bordes():
    t, c = pd.Series(CASOS_TITULO), pd.Series(CASOS_CUERPO)
    esperado = receta_original_rol1(t, c)
    assert texto.texto_completo(t, c).tolist() == esperado.tolist()
    assert datos._texto_completo(t, c).tolist() == esperado.tolist()
    assert esperado[1] == "Termina en punto.. otro cuerpo"  # sin strip('. '): así quedó la caché
    assert len(esperado[7]) == texto.MAX_CARACTERES_TEXTO == datos.MAX_CARACTERES_TEXTO


def test_texto_work_y_award_usan_las_columnas_del_par():
    df = pd.DataFrame({
        "work_title": ["w"], "work_abstract": ["abs"], "award_title": ["a"], "award_description": [None],
    })
    assert texto.texto_work(df).tolist() == ["w. abs"]
    assert texto.texto_award(df).tolist() == ["a"]
    assert texto.texto_work(df.drop(columns=["work_abstract"])).tolist() == ["w"]
    assert texto.texto_work(df[["award_title"]]).tolist() == [""]  # sin columnas: sin texto


def test_datos_embebe_exactamente_el_texto_de_la_ruta_de_prediccion(monkeypatch):
    pares = pd.DataFrame({
        "work_key": ["w1", "w1", "w2"], "award_key": ["a1", "a2", "a1"],
        "work_title": ["T1", "T1", "T2"], "work_abstract": ["abs 1", "abs 1", None],
        "award_title": ["A1", "A2", "A1"], "award_description": ["d1", None, "d1"],
    })
    vistos = {}
    monkeypatch.setattr(datos, "_embeber", lambda textos, ruta, llave: vistos.update({llave: textos}))
    datos.construir_embeddings(pares)
    w = pares.drop_duplicates("work_key").set_index("work_key")
    a = pares.drop_duplicates("award_key").set_index("award_key")
    assert vistos["work_key"].to_dict() == texto.texto_work(w).to_dict() == {"w1": "T1. abs 1", "w2": "T2"}
    assert vistos["award_key"].to_dict() == texto.texto_award(a).to_dict()


def test_cache_calculada_por_rol1_da_el_mismo_coseno_que_el_texto(
    sin_descargas, minilm_falso, monkeypatch, tmp_path
):
    """Caché con el código real de datos (`_embeber`, formato work_key + e000...) vs. calcular del texto."""
    pares = pd.DataFrame({
        "work_key": ["w1", "w1", "w2", "w3"], "award_key": ["a1", "a2", "a1", "a2"],
        "work_title": ["quantum spin chains", "quantum spin chains", "malaria vaccine", None],
        "work_abstract": ["magnetism", "magnetism", None, None],
        "award_title": ["spin chains", "vaccine trial", "spin chains", "vaccine trial"],
        "award_description": [None, "malaria", None, None],
    })
    sin_cache = texto.coseno_par(pares)
    monkeypatch.setattr(texto, "DIM_EMBEDDING", D)
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "emb_works.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "emb_awards.parquet")
    monkeypatch.setattr(texto, "codificar", lambda t: pytest.fail("no debía codificar: todo está en caché"))
    datos.construir_embeddings(pares)
    cols = pd.read_parquet(C.EMB_WORKS).columns
    assert cols[0] == "work_key" and cols[1] == "e000" and len(cols) == D + 1
    con_cache = texto.coseno_par(pares)
    assert np.isnan(sin_cache[3]) and np.isnan(con_cache[3])  # w3 sin texto
    np.testing.assert_allclose(con_cache, sin_cache, atol=1e-6, equal_nan=True)


def test_la_cache_solo_se_usa_si_el_par_tiene_texto(sin_descargas, monkeypatch, tmp_path):
    vec = codificador_falso(["alpha"])[0]
    pd.DataFrame({"work_key": ["w1"], **{f"e{i:03d}": [vec[i]] for i in range(D)}}).to_parquet(tmp_path / "w.parquet")
    pd.DataFrame({"award_key": ["a1"], **{f"e{i:03d}": [vec[i]] for i in range(D)}}).to_parquet(tmp_path / "a.parquet")
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "w.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "a.parquet")
    X = pd.DataFrame({"work_key": ["w1", "w1"], "award_key": ["a1", "a1"],
                      "work_title": ["alpha", None], "award_title": ["alpha", "alpha"]})
    cos = texto.coseno_par(X)
    assert cos[0] == pytest.approx(1.0, abs=1e-6) and np.isnan(cos[1])
