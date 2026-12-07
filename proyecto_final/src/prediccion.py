"""Rol 2. Único lugar donde se carga el modelo y se aplica el umbral: lo usan la API y el flujo batch."""
from dataclasses import dataclass

import pandas as pd

from src import contrato


@dataclass
class InfoModelo:
    nombre: str
    version: str | None
    alias: str
    run_id: str | None
    respaldo: bool  # True = se usa la regla de negocio del PSet 3


def cargar_modelo(uri: str = contrato.URI_MODELO):
    """Carga el modelo por alias. Si falla o VAR_RESPALDO=1, devuelve la línea base con info.respaldo=True."""
    raise NotImplementedError("Rol 2")


def predecir(df: pd.DataFrame, modelo, info: InfoModelo) -> pd.DataFrame:
    """Columnas crudas del pipeline -> probabilidad, decision, modelo_version, modelo_run_id, respaldo."""
    raise NotImplementedError("Rol 2")
