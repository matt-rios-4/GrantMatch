import re
import sys
import types
import zlib

import numpy as np
import pytest

from src import contrato as C
from src import texto

D = 32


def codificador_falso(textos):
    """Bolsa de palabras con hashing, normalizada: textos con palabras comunes se parecen.
    Reemplaza a all-MiniLM-L6-v2 en los tests para no descargar el modelo."""
    M = np.zeros((len(textos), D), dtype=np.float32)
    for i, t in enumerate(textos):
        for w in re.findall(r"\w+", t.lower()):
            M[i, zlib.crc32(w.encode()) % D] += 1
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)


@pytest.fixture(scope="session", autouse=True)
def datos_de_muestra():
    """Los tests corren sobre la muestra; el pipeline no lee esta variable (solo `datos`)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GRANTMATCH_MUESTRA", "1")
        yield


@pytest.fixture
def sin_descargas(monkeypatch, tmp_path):
    """Codificador falso de dimensión D y sin caché del Rol 1: todo sale del texto."""
    monkeypatch.setattr(texto, "codificar", codificador_falso)
    monkeypatch.setattr(texto, "DIM_EMBEDDING", D)
    monkeypatch.setattr(C, "EMB_WORKS", tmp_path / "no_hay_works.parquet")
    monkeypatch.setattr(C, "EMB_AWARDS", tmp_path / "no_hay_awards.parquet")
    texto._leer_cache.cache_clear()
    yield
    texto._leer_cache.cache_clear()


@pytest.fixture
def minilm_falso(monkeypatch):
    """Reemplaza SentenceTransformer, que importa `datos._embeber` al calcular la caché."""
    class Falso:
        def __init__(self, *a, **k):
            pass

        def encode(self, textos, **k):
            return codificador_falso(textos)

    modulo = types.ModuleType("sentence_transformers")
    modulo.SentenceTransformer = Falso
    monkeypatch.setitem(sys.modules, "sentence_transformers", modulo)
