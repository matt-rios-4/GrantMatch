"""Rol 3. Lectura y escritura del monitoreo: Snowflake (PROD.*) o archivos locales.

Con las variables SNOWFLAKE_* del .env se usa Snowflake (lo que pide el enunciado). Sin ellas, o con
GRANTMATCH_MONITOREO_LOCAL=1, se usan archivos: así el monitoreo se desarrolla y se prueba sin la
cuenta, y en CI no hace falta Snowflake.

Archivos locales, con el mismo formato que `src/produccion.AlmacenLocal` del Rol 1 (un parquet por lote):
- data/produccion/lotes/<lote_id>.parquet        ↔ PROD.LOTES
- data/produccion/predicciones/<lote_id>.parquet ↔ PROD.PREDICCIONES
- data/produccion/evaluacion/<lote_id>.parquet   ↔ PROD.EVALUACION (label y fecha_target_disponible)
- docs/monitoreo.csv                             ↔ PROD.MONITOREO
- docs/alertas.csv                               ↔ PROD.ALERTAS
(También se leen `data/produccion/lotes.parquet` y `predicciones.parquet` de un solo archivo, si existen.)
"""
from __future__ import annotations

import os

import pandas as pd

from src import contrato as C

PRODUCCION = C.DATA / "produccion"
TABLA_EVALUACION = f"{C.ESQUEMA_PROD}.EVALUACION"   # la escribe el Rol 1 (src/produccion.py) cuando llega el target
ARCHIVO = {
    TABLA_EVALUACION: PRODUCCION / "evaluacion.parquet",
    C.TABLA_LOTES: PRODUCCION / "lotes.parquet",
    C.TABLA_PREDICCIONES: PRODUCCION / "predicciones.parquet",
    C.TABLA_MONITOREO: C.DOCS / "monitoreo.csv",
    C.TABLA_ALERTAS: C.DOCS / "alertas.csv",
}
# Las tablas que escribe el Rol 1 van en una carpeta con un parquet por lote (src/produccion.py).
POR_LOTE = {
    C.TABLA_LOTES: PRODUCCION / "lotes",
    C.TABLA_PREDICCIONES: PRODUCCION / "predicciones",
    TABLA_EVALUACION: PRODUCCION / "evaluacion",
}


def _leer_por_lote(carpeta, lote_ids):
    archivos = sorted(carpeta.glob("*.parquet"))
    if lote_ids:
        archivos = [a for a in archivos if a.stem in set(lote_ids)]
    partes = [pd.read_parquet(a) for a in archivos]
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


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


ORDEN_PARES = " order by lote_id, work_key, award_key"


def consulta(tabla: str, lote_ids: list[str] | None = None) -> tuple[str, list[str] | None]:
    """SQL de lectura. Las tablas por par llevan ORDER BY: Snowflake no garantiza orden y el monitoreo alinea
    LOTES con PREDICCIONES por posición (publicaciones únicas del PSI), igual que src/produccion.py."""
    sql, params = f"select * from {tabla}", None
    if lote_ids:
        sql += " where lote_id in (" + ",".join(["%s"] * len(lote_ids)) + ")"
        params = lote_ids
    if tabla in POR_LOTE:
        sql += ORDEN_PARES
    return sql, params


def leer(tabla: str, lote_ids: list[str] | None = None) -> pd.DataFrame:
    if usar_snowflake():
        sql, params = consulta(tabla, lote_ids)
        with _conexion() as con:
            df = pd.read_sql(sql, con, params=params)
        df.columns = [c.lower() for c in df.columns]
        return df
    carpeta = POR_LOTE.get(tabla)
    if carpeta is not None and carpeta.is_dir():
        return _leer_por_lote(carpeta, lote_ids)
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
    if tabla in POR_LOTE:   # mismo formato que el Rol 1: un archivo por lote, se reemplaza entero
        carpeta = POR_LOTE[tabla]
        carpeta.mkdir(parents=True, exist_ok=True)
        for lote_id, grupo in df.groupby("lote_id", sort=False):
            grupo.to_parquet(carpeta / f"{lote_id}.parquet", index=False)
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
