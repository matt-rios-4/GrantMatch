"""Registra la copia del champion (`tests/fixtures/modelo/`) como `grantmatch-modelo@champion` en un MLflow local.

    docker compose up -d mlflow
    python scripts/registrar_champion.py

Para quien no tiene el registry del Tech Lead: deja un MLflow equivalente para la API, la simulación y el
monitoreo. La corrida nueva lleva `fase=final`, las métricas registradas en el PSet 3 y el tag
`run_id_original` (el run_id del registry real, que es el que se reporta). No toca nada si el alias ya existe.
"""
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402


def main() -> int:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
    cliente = mlflow.MlflowClient()
    try:
        v = cliente.get_model_version_by_alias(C.MODELO_REGISTRADO, C.ALIAS_CHAMPION)
        print(f"{C.MODELO_REGISTRADO}@{C.ALIAS_CHAMPION} ya existe (versión {v.version}, run {v.run_id}): no se toca")
        return 0
    except MlflowException:
        pass

    meta = json.loads((C.FIXTURES / "champion.json").read_text())
    modelo = mlflow.sklearn.load_model(str(C.MODELO_FIXTURE))
    original = Model.load(str(C.MODELO_FIXTURE))
    ejemplo = original.load_input_example(str(C.MODELO_FIXTURE))
    requisitos = (C.MODELO_FIXTURE / "requirements.txt").read_text().split()

    mlflow.set_experiment(C.EXPERIMENTO)
    with mlflow.start_run(run_name="champion_importado") as run:
        mlflow.set_tags({"fase": "final", "run_id_original": meta["run_id"],
                         "version_original": str(meta["version"]), "origen": "tests/fixtures/modelo"})
        mlflow.log_params({**meta["params"], "datos_hash": meta["datos_hash"],
                           "datos_hash_obt_csv": meta["datos_hash_obt_csv"], "umbral": meta["umbral"]})
        mlflow.log_metrics({k: meta[k] for k in ("test_ap", "test_p_at_3", "cv_ap_mean", "cv_ap_std") if meta.get(k) is not None})
        mlflow.sklearn.log_model(modelo, "modelo", signature=original.signature, input_example=ejemplo,
                                 pip_requirements=requisitos, pyfunc_predict_fn="predict_proba")
    version = mlflow.register_model(f"runs:/{run.info.run_id}/modelo", C.MODELO_REGISTRADO)
    cliente.set_registered_model_alias(C.MODELO_REGISTRADO, C.ALIAS_CHAMPION, version.version)
    print(f"{C.MODELO_REGISTRADO} versión {version.version} -> @{C.ALIAS_CHAMPION} "
          f"(run local {run.info.run_id}, original {meta['run_id']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
