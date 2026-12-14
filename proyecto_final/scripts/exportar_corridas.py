"""Exporta las corridas del experimento a docs/corridas.csv y docs/reentrenamientos.csv (entregables de la rúbrica).

    python scripts/exportar_corridas.py

- `corridas.csv`: TODAS las corridas del experimento, incluidas las de reentrenamiento.
- `reentrenamientos.csv`: solo las de `tags.fase = 'reentrenamiento'`, con motivo, lotes, versiones y la
  comparación contra el champion (métricas `eval_*` y tags `decision_regla` / `decision_humana`).
Se excluyen las corridas con el tag `prueba` (ensayos y desarrollo: `GRANTMATCH_PRUEBA=1` al reentrenar):
exporta contra el MLflow real del equipo (MLFLOW_TRACKING_URI), no contra uno desechable.
"""
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402
from src import tracking  # noqa: E402

COLUMNAS_BASE = ["run_id", "tags.mlflow.runName", "tags.fase", "tags.familia", "tags.git_commit",
                 "tags.mlflow.parentRunId", "start_time", "status"]
TAGS_REENTRENAMIENTO = ["tags.motivo", "tags.lote_disparo", "tags.lote_evaluacion", "tags.lotes_entrenamiento",
                        "tags.champion_version", "tags.version_modelo", "tags.decision_regla",
                        "tags.decision_humana", "tags.motivo_decision", "tags.fecha_decision"]


def sin_pruebas(corridas: pd.DataFrame) -> pd.DataFrame:
    if "tags.prueba" in corridas:
        corridas = corridas[corridas["tags.prueba"].isna()]
    return corridas


def a_columnas(corridas: pd.DataFrame) -> pd.DataFrame:
    columnas = (
        COLUMNAS_BASE
        + [c for c in TAGS_REENTRENAMIENTO if c in corridas]
        + sorted(c for c in corridas.columns if c.startswith("metrics."))
        + sorted(c for c in corridas.columns if c.startswith("params."))
    )
    return corridas.reindex(columns=columnas)


def main() -> None:
    tracking.configurar_mlflow()
    corridas = sin_pruebas(mlflow.search_runs(experiment_names=[C.EXPERIMENTO], order_by=["start_time ASC"]))
    destino = C.RAIZ / "docs" / "corridas.csv"
    a_columnas(corridas).to_csv(destino, index=False)
    print(f"{len(corridas)} corridas -> {destino}")

    reentrenamientos = corridas[corridas["tags.fase"] == "reentrenamiento"]
    destino = C.RAIZ / "docs" / "reentrenamientos.csv"
    a_columnas(reentrenamientos).to_csv(destino, index=False)
    print(f"{len(reentrenamientos)} reentrenamientos -> {destino}")


if __name__ == "__main__":
    main()
