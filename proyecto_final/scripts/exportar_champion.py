"""Exporta el champion del registry a `tests/fixtures/modelo/` con `mlflow.sklearn.save_model` (Tech Lead).

    python scripts/exportar_champion.py [--verificar]

Copia el pipeline completo con su firma y su ejemplo de entrada, y deja `tests/fixtures/champion.json`
con la versión, el run_id original y las métricas registradas. Esa copia la usan el CI (sin MLflow) y
`scripts/registrar_champion.py`, que la registra como `@champion` en un MLflow local vacío.
Con `--verificar` puntúa el test 2025 con la copia y exige el mismo AP y p@3 registrados.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import mlflow
from mlflow.models import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402

METADATOS = C.FIXTURES / "champion.json"
TOLERANCIA = 1e-9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verificar", action="store_true")
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
    cliente = mlflow.MlflowClient()
    version = cliente.get_model_version_by_alias(C.MODELO_REGISTRADO, C.ALIAS_CHAMPION)
    uri = f"models:/{C.MODELO_REGISTRADO}/{version.version}"
    corrida = mlflow.get_run(version.run_id)

    local = mlflow.artifacts.download_artifacts(uri)
    original = Model.load(local)
    modelo = mlflow.sklearn.load_model(local)
    requisitos = (Path(local) / "requirements.txt").read_text().split()
    ejemplo = original.load_input_example(local)

    if C.MODELO_FIXTURE.exists():
        shutil.rmtree(C.MODELO_FIXTURE)
    mlflow.sklearn.save_model(
        modelo, C.MODELO_FIXTURE,
        signature=original.signature, input_example=ejemplo,
        pip_requirements=requisitos, pyfunc_predict_fn="predict_proba",
    )

    m = corrida.data.metrics
    meta = {
        "modelo_registrado": C.MODELO_REGISTRADO,
        "alias": C.ALIAS_CHAMPION,
        "version": int(version.version),
        "run_id": version.run_id,
        "umbral": C.UMBRAL,
        "test_ap": m["test_ap"],
        "test_p_at_3": m["test_p_at_3"],
        "cv_ap_mean": m.get("cv_ap_mean"),
        "cv_ap_std": m.get("cv_ap_std"),
        "datos_hash": corrida.data.params.get("datos_hash"),
        "datos_hash_obt_csv": corrida.data.params.get("datos_hash_obt_csv"),
        "params": {k: v for k, v in corrida.data.params.items() if k.startswith("modelo__")},
    }
    METADATOS.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"champion v{version.version} ({version.run_id}) -> {C.MODELO_FIXTURE.relative_to(C.RAIZ)}")

    if not args.verificar:
        return 0
    from src import datos, seleccion, tracking

    copia = mlflow.sklearn.load_model(str(C.MODELO_FIXTURE))
    X, y, g = datos.separar_xy(seleccion.cargar_test())
    rep = tracking.metricas(y, tracking.puntuar(copia, X), g)
    deltas = {"test_ap": abs(rep[C.METRICA_TECNICA] - m["test_ap"]),
              "test_p_at_3": abs(rep[C.METRICA_NEGOCIO] - m["test_p_at_3"])}
    print(json.dumps({"reproducidas": rep, "deltas": deltas}, indent=2, default=float))
    return 0 if max(deltas.values()) < TOLERANCIA else 1


if __name__ == "__main__":
    sys.exit(main())
