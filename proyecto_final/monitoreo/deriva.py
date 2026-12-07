"""Rol 3. Deriva de datos (PSI con KS/chi-cuadrado de respaldo) y deriva conceptual (AP del lote vs CV)."""
import pandas as pd


def psi(referencia: pd.Series, lote: pd.Series, bins: int = 10) -> float:
    raise NotImplementedError("Rol 3")


def pruebas(referencia: pd.DataFrame, lote: pd.DataFrame) -> pd.DataFrame:
    """Una fila por feature: psi, estadistico y p_valor (KS si numérica, chi-cuadrado si categórica)."""
    raise NotImplementedError("Rol 3")
