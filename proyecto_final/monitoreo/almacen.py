"""Rol 3. Lectura y escritura del monitoreo: Snowflake (PROD.*) o archivos locales.

Con las variables SNOWFLAKE_* del .env se usa Snowflake (lo que pide el enunciado). Sin ellas, o con
GRANTMATCH_MONITOREO_LOCAL=1, se usan archivos: así el monitoreo se desarrolla y se prueba sin la
cuenta, y en CI no hace falta Snowflake.

Archivos locales (los produce el Rol 1 o `insumos.lotes_desde_pares_test` mientras tanto):
- data/produccion/lotes.parquet        ↔ PROD.LOTES
- data/produccion/predicciones.parquet ↔ PROD.PREDICCIONES
- docs/monitoreo.csv                   ↔ PROD.MONITOREO
- docs/alertas.csv                     ↔ PROD.ALERTAS
"""
from __future__ import annotations

import os

import pandas as pd

from src import contrato as C

PRODUCCION = C.DATA / "produccion"
ARCHIVO = {
    C.TABLA_LOTES: PRODUCCION / "lotes.parquet",
    C.TABLA_PREDICCIONES: PRODUCCION / "predicciones.parquet",
    C.TABLA_MONITOREO: C.DOCS / "monitoreo.csv",
    C.TABLA_ALERTAS: C.DOCS / "alertas.csv",
}


def usar_snowflake() -> bool:
    return os.getenv("GRANTMATCH_MONITOREO_LOCAL") != "1" and bool(os.getenv("SNOWFLAKE_ACCOUNT"))


def _conexion():
    import snowflake.connector  # import perezoso: no hace falta en modo local ni en CI

    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"), database=os.getenv("SNOWFLAKE_DATABASE"),
        schema=C.ESQUEMA_PROD,
    )


def leer(tabla: str, lote_ids: list[str] | None = None) -> pd.DataFrame:
    if usar_snowflake():
        sql = f"select * from {tabla}"
        params = None
        if lote_ids:
            sql += " where lote_id in (" + ",".join(["%s"] * len(lote_ids)) + ")"
            params = lote_ids
        with _conexion() as con:
            df = pd.read_sql(sql, con, params=params)
        df.columns = [c.lower() for c in df.columns]
        return df
    ruta = ARCHIVO[tabla]
    if not ruta.exists():
        return pd.DataFrame()
    df = pd.read_parquet(ruta) if ruta.suffix == ".parquet" else pd.read_csv(ruta)
    return df[df["lote_id"].isin(lote_ids)] if lote_ids and "lote_id" in df else df


def escribir(df: pd.DataFrame, tabla: str, reemplazar: list[tuple[str, list[str] | None]] | None = None) -> None:
    """Agrega filas. `reemplazar` = [(lote_id, metricas o None)]: antes de escribir borra las filas de
    ese lote (solo esas métricas, si se dan). Re-ejecutar el monitoreo de un lote no duplica
    (idempotente, igual que la ingesta del PSet 2)."""
    reemplazar = reemplazar or []
    if usar_snowflake():
        from snowflake.connector.pandas_tools import write_pandas

        with _conexion() as con:
            cur = con.cursor()
            for lote, metricas in reemplazar:
                if metricas:
                    marcas = ",".join(["%s"] * len(metricas))
                    cur.execute(f"delete from {tabla} where lote_id = %s and metrica in ({marcas})", (lote, *metricas))
                else:
                    cur.execute(f"delete from {tabla} where lote_id = %s", (lote,))
            if not df.empty:
                write_pandas(con, df.rename(columns=str.upper), tabla.split(".")[-1],
                             schema=C.ESQUEMA_PROD, quote_identifiers=False)
        return
    ruta = ARCHIVO[tabla]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    previo = leer(tabla)
    if not previo.empty:
        for lote, metricas in reemplazar:
            borrar = previo["lote_id"] == lote
            if metricas:
                borrar &= previo["metrica"].isin(metricas)
            previo = previo[~borrar]
    todo = pd.concat([previo, df], ignore_index=True) if not previo.empty else df
    if ruta.suffix == ".parquet":
        todo.to_parquet(ruta, index=False)
    else:
        todo.to_csv(ruta, index=False)
