"""Genera la muestra fija de test para reproducir la métrica del champion en CI.

    python scripts/generar_muestra_test.py [--publicaciones 300]

Toma publicaciones completas (todas las filas de cada work_key) de `pares_test.parquet`, con
`contrato.SEMILLA`, y guarda `tests/fixtures/muestra_test.parquet` y `muestra_test.json` (n filas,
n publicaciones, sha256 y AP / p@3 del modelo de `tests/fixtures/modelo/` sobre la muestra, junto
con lo registrado en MLflow para el test completo). Los embeddings salen siempre del texto.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402
from src import datos, texto, tracking  # noqa: E402

MAX_BYTES = 5_000_000
JSON = C.MUESTRA_FIXTURE.with_suffix(".json")


def puntuar_muestra(modelo, muestra: pd.DataFrame) -> dict:
    """Misma ruta que en CI: sin caché de embeddings, vectores calculados del texto con MiniLM fijado."""
    from api.preparar_minilm import REVISION
    from sentence_transformers import SentenceTransformer

    codificador = SentenceTransformer(C.MODELO_EMBEDDINGS, revision=REVISION, device="cpu", local_files_only=True)
    texto._codificador.cache_clear()
    original = (texto._codificador, C.EMB_WORKS, C.EMB_AWARDS)
    texto._codificador = lambda: codificador
    C.EMB_WORKS = C.EMB_AWARDS = C.PROCESADOS / "_sin_cache.parquet"
    try:
        X, y, g = datos.separar_xy(muestra)
        return tracking.metricas(y, tracking.puntuar(modelo, X), g)
    finally:
        texto._codificador, C.EMB_WORKS, C.EMB_AWARDS = original


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publicaciones", type=int, default=300)
    args = ap.parse_args()

    test = pd.read_parquet(C.PARES_TEST)
    works = np.sort(test[C.GRUPO].unique())
    elegidas = np.random.default_rng(C.SEMILLA).choice(works, size=min(args.publicaciones, len(works)), replace=False)
    muestra = (test[test[C.GRUPO].isin(elegidas)].sort_values(C.LLAVES).reset_index(drop=True))
    C.MUESTRA_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    muestra.to_parquet(C.MUESTRA_FIXTURE, index=False, compression="zstd")
    peso = C.MUESTRA_FIXTURE.stat().st_size
    if peso >= MAX_BYTES:
        print(f"La muestra pesa {peso} bytes (>= 5 MB): reduce --publicaciones", file=sys.stderr)
        return 1

    muestra = pd.read_parquet(C.MUESTRA_FIXTURE)
    modelo = mlflow.sklearn.load_model(str(C.MODELO_FIXTURE))
    m = puntuar_muestra(modelo, muestra)
    champion = json.loads((C.FIXTURES / "champion.json").read_text(encoding="utf-8"))
    salida = {
        "filas": len(muestra),
        "publicaciones": int(muestra[C.GRUPO].nunique()),
        "positivos": int(muestra[C.TARGET].sum()),
        "semilla": C.SEMILLA,
        "sha256": hashlib.sha256(C.MUESTRA_FIXTURE.read_bytes()).hexdigest(),
        "muestra": {"ap": m[C.METRICA_TECNICA], "p_at_3": m[C.METRICA_NEGOCIO]},
        "mlflow_test_completo": {"ap": champion["test_ap"], "p_at_3": champion["test_p_at_3"],
                                 "filas": len(test), "version": champion["version"], "run_id": champion["run_id"]},
    }
    JSON.write_text(json.dumps(salida, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(salida, indent=2), f"\nparquet: {peso / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
