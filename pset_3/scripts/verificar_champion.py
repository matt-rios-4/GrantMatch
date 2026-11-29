"""Reproduce, en un proceso nuevo, las métricas de test del modelo `@champion` del registry.

    python scripts/verificar_champion.py [--alias champion] [--modelo grantmatch-modelo]

Carga `models:/<modelo>@<alias>`, puntúa el test y compara AP y p@3 con lo registrado en la corrida
del modelo (`test_ap`, `test_p_at_3`). Falla (código 1) si difieren en más de 1e-9.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402
from src import datos, seleccion, tracking  # noqa: E402

TOLERANCIA = 1e-9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--modelo", default=C.MODELO_REGISTRADO)
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050"))
    version = mlflow.MlflowClient().get_model_version_by_alias(args.modelo, args.alias)
    registradas = mlflow.get_run(version.run_id).data.metrics

    modelo = mlflow.sklearn.load_model(f"models:/{args.modelo}@{args.alias}")
    test = seleccion.cargar_test()
    X, y, g = datos.separar_xy(test)
    reproducidas = tracking.metricas(y, tracking.puntuar(modelo, X), g)

    salida = {"modelo": args.modelo, "alias": args.alias, "version": int(version.version), "run_id": version.run_id,
              "filas_test": len(test), "comparacion": {}}
    ok = True
    for nombre, clave in ((C.METRICA_TECNICA, "test_ap"), (C.METRICA_NEGOCIO, "test_p_at_3")):
        delta = abs(reproducidas[nombre] - registradas[clave])
        salida["comparacion"][clave] = {"registrada": registradas[clave], "reproducida": reproducidas[nombre], "delta": delta}
        ok &= delta < TOLERANCIA
    salida["reproduce_exacto"] = bool(ok)
    print(json.dumps(salida, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
