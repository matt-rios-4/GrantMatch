"""Rol 3. Insumos de desarrollo: lotes y predicciones sin esperar a Snowflake.

El contrato dice que los Roles 2 y 3 arrancan con `pares_test.parquet` partido por mes. Este módulo
escribe esos lotes en `data/produccion/lotes/` y `predicciones/` (un parquet por lote, el formato de
`src/produccion.AlmacenLocal` del Rol 1) usando
las funciones de los otros roles: `src/lotes.py` (Rol 1, también el lote con deriva) y
`src/prediccion.py` (Rol 2). No inventa una deriva propia: el lote 2025-13D es el que documenta el
Rol 1, para que haya una sola definición.

    python -m monitoreo.insumos            # lotes + predicciones en data/produccion/
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone

import pandas as pd

from src import contrato as C

from monitoreo import almacen as S

log = logging.getLogger("grantmatch.monitoreo")
TAMANO_TROZO = 500   # se puntúa por trozos y se mide cada uno: la latencia por fila varía de verdad


def armar_lotes(pares_test: pd.DataFrame) -> pd.DataFrame:
    from src import lotes as L

    lotes = L.armar_lotes(pares_test)
    ultimo = lotes[lotes["lote_id"] == C.LOTES[-1]]
    return pd.concat([lotes, L.inducir_deriva(ultimo, C.SEMILLA)], ignore_index=True)


def puntuar(lotes: pd.DataFrame) -> pd.DataFrame:
    """Predicciones con el formato de PROD.PREDICCIONES. La latencia de cada fila es el tiempo de
    su trozo de TAMANO_TROZO filas dividido entre sus filas."""
    from src import prediccion as Pr

    modelo, info = Pr.cargar_modelo()
    partes = []
    for lote_id, df in lotes.groupby("lote_id", sort=False):
        for inicio in range(0, len(df), TAMANO_TROZO):
            trozo = df.iloc[inicio:inicio + TAMANO_TROZO]
            t0 = time.perf_counter()
            r = Pr.predecir(trozo, modelo, info)
            ms = (time.perf_counter() - t0) * 1000 / max(len(trozo), 1)
            partes.append(r.assign(
                id_prediccion=[str(uuid.uuid4()) for _ in range(len(trozo))],
                ts=datetime.now(timezone.utc).isoformat(timespec="seconds"), lote_id=lote_id,
                work_key=trozo["work_key"].to_numpy(), award_key=trozo["award_key"].to_numpy(),
                latencia_ms=ms))
    return pd.concat(partes, ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        lotes = armar_lotes(pd.read_parquet(C.PARES_TEST))
        pred = puntuar(lotes)
    except NotImplementedError as e:
        raise SystemExit(f"Falta una pieza de otro rol ({e}): src/lotes.py (Rol 1) o src/prediccion.py (Rol 2).")
    S.escribir(lotes, C.TABLA_LOTES)
    S.escribir(pred, C.TABLA_PREDICCIONES)
    log.info("\n%s", lotes.groupby("lote_id").agg(pares=("work_key", "size"), positivos=(C.TARGET, "sum")))


if __name__ == "__main__":
    main()
