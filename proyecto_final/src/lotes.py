"""Rol 1. Lotes de la simulación de producción (ver contrato.LOTES y contrato.LOTE_DERIVA)."""
import pandas as pd


def armar_lotes(pares_test: pd.DataFrame) -> pd.DataFrame:
    """Agrega lote_id (mes de publicación 2025), fecha_lote y fecha_target_disponible (un lote después)."""
    raise NotImplementedError("Rol 1")


def inducir_deriva(lote: pd.DataFrame, semilla: int) -> pd.DataFrame:
    """Copia alterada del último lote, con es_deriva=True. Documentar exactamente qué se alteró."""
    raise NotImplementedError("Rol 1")
