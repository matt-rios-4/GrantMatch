"""Rol 1. Flujo batch de producción: lee un lote, predice, guarda y une el target cuando llega.

    python -m src.produccion puntuar --lote 2025-01        # predice el lote y une los targets que ya llegaron
    python -m src.produccion unir --hasta 2026-02-01       # cierre: targets disponibles a esa fecha
    python -m src.produccion simular                       # los 13 lotes en orden y el cierre
    (puntuar y simular aceptan --exigir-modelo: falla si el modelo cae al respaldo sin GRANTMATCH_RESPALDO=1)
    python -m src.produccion exportar                      # docs/predicciones.csv

`--destino snowflake|local` (por defecto snowflake si hay SNOWFLAKE_ACCOUNT). El destino local guarda en
data/produccion/ las mismas tablas, para trabajar sin cuenta.

La decisión (umbral) NO se calcula aquí: sale de `src.prediccion.predecir`, la misma función de la API.

El reloj de la simulación es la fecha del lote que se procesa: el target de un lote se une a sus
predicciones (tabla PROD.EVALUACION) solo cuando el reloj alcanza `fecha_target_disponible`.
"""
import argparse
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import contrato as C
from src import lotes as L

DIRECTORIO_LOCAL = C.DATA / "produccion"
TABLA_EVALUACION = f"{C.ESQUEMA_PROD}.EVALUACION"
PREDICCIONES_CSV = C.DOCS / "predicciones.csv"
COLUMNAS_PREDICCIONES = [
    "id_prediccion", "ts", "lote_id", "work_key", "award_key", "entradas", "probabilidad", "decision",
    "modelo_version", "modelo_run_id", "respaldo", "latencia_ms",
]
COLUMNAS_EVALUACION = [
    "id_prediccion", "lote_id", "work_key", "award_key", "label", "fecha_target_disponible", "ts_union",
]
TAMANO_BLOQUE = 5000
log = logging.getLogger("grantmatch.produccion")


def _ahora() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ------------------------------------------------------------------ almacenes
class AlmacenLocal:
    """Las tablas PROD como parquet en disco (desarrollo y pruebas)."""

    def __init__(self, directorio: Path | None = None):
        self.dir = Path(directorio or DIRECTORIO_LOCAL)

    def _ruta(self, tabla: str, lote_id: str) -> Path:
        return self.dir / tabla / f"{lote_id}.parquet"

    def _escribir(self, df: pd.DataFrame, tabla: str, lote_id: str) -> None:
        ruta = self._ruta(tabla, lote_id)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(ruta, index=False)

    def guardar_lotes(self, lotes: pd.DataFrame) -> None:
        for lote_id, grupo in lotes.groupby("lote_id", sort=False):
            self._escribir(grupo, "lotes", lote_id)

    def leer_lote(self, lote_id: str) -> pd.DataFrame:
        ruta = self._ruta("lotes", lote_id)
        if not ruta.exists():
            raise FileNotFoundError(f"No existe el lote {lote_id}: corre `python -m src.lotes`")
        return pd.read_parquet(ruta)

    def lotes_puntuados(self) -> list[str]:
        return sorted((p.stem for p in (self.dir / "predicciones").glob("*.parquet")), key=L.ORDEN_LOTES.index)

    def lotes_evaluados(self) -> list[str]:
        return [p.stem for p in (self.dir / "evaluacion").glob("*.parquet")]

    def guardar_predicciones(self, lote_id: str, pred: pd.DataFrame) -> None:
        self._escribir(pred, "predicciones", lote_id)
        self._ruta("evaluacion", lote_id).unlink(missing_ok=True)  # re-puntuar invalida la unión anterior

    def leer_predicciones(self, lote_id: str) -> pd.DataFrame:
        return pd.read_parquet(self._ruta("predicciones", lote_id))

    def guardar_evaluacion(self, lote_id: str, ev: pd.DataFrame) -> None:
        self._escribir(ev, "evaluacion", lote_id)


def conectar():
    """Conexión a Snowflake con las variables del .env (password o llave RSA)."""
    import snowflake.connector

    parametros = {
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
        "user": os.environ["SNOWFLAKE_USER"],
        "role": os.getenv("SNOWFLAKE_ROLE") or "PSET2_ROLE",
        "warehouse": os.getenv("SNOWFLAKE_WAREHOUSE") or "PSET2_WH",
        "database": os.getenv("SNOWFLAKE_DATABASE") or "PSET2_DB",
    }
    llave = os.getenv("SNOWFLAKE_PRIVATE_KEY_FILE")
    if llave:
        parametros["private_key_file"] = llave
    else:
        parametros["password"] = os.environ["SNOWFLAKE_PASSWORD"]
    return snowflake.connector.connect(**parametros)


class AlmacenSnowflake:
    """Las tablas del esquema PROD (crearlas antes con sql/produccion.sql)."""

    def __init__(self, conexion=None):
        self.conexion = conexion or conectar()

    def _consultar(self, sql: str, params=None) -> pd.DataFrame:
        with self.conexion.cursor() as cur:
            cur.execute(sql, params)
            filas = cur.fetchall()
            columnas = [d[0].lower() for d in cur.description]
        return pd.DataFrame(filas, columns=columnas)

    def _cargar_temporal(self, df: pd.DataFrame, tabla: str) -> str:
        """Sube `df` a una tabla temporal con el esquema de `tabla`; `entradas` viaja como texto JSON."""
        from snowflake.connector.pandas_tools import write_pandas

        temporal = "TMP_" + uuid.uuid4().hex.upper()
        with self.conexion.cursor() as cur:
            cur.execute(f"CREATE TEMPORARY TABLE {C.ESQUEMA_PROD}.{temporal} LIKE {tabla}")
            if "entradas" in df:
                cur.execute(f"ALTER TABLE {C.ESQUEMA_PROD}.{temporal} DROP COLUMN ENTRADAS")
                cur.execute(f"ALTER TABLE {C.ESQUEMA_PROD}.{temporal} ADD COLUMN ENTRADAS VARCHAR")
        datos = df.copy()
        for col in ("fecha_lote", "fecha_target_disponible", "ts", "ts_union"):
            if col in datos:
                datos[col] = datos[col].astype(str)  # evita la conversión de zonas horarias de write_pandas
        datos.columns = [c.upper() for c in datos.columns]
        write_pandas(self.conexion, datos, temporal, schema=C.ESQUEMA_PROD)
        return f"{C.ESQUEMA_PROD}.{temporal}"

    def _reemplazar(self, df: pd.DataFrame, tabla: str, lotes: list[str], tambien_borrar: tuple = ()) -> None:
        """Borra las filas de esos lotes e inserta las nuevas en una sola transacción (re-ejecutar no duplica)."""
        temporal = self._cargar_temporal(df, tabla)
        columnas = [c.upper() for c in df.columns]
        origen = ["PARSE_JSON(ENTRADAS)" if c == "ENTRADAS" else c for c in columnas]
        marcas = ", ".join(["%s"] * len(lotes))
        with self.conexion.cursor() as cur:
            cur.execute("BEGIN")
            try:
                for t in (tabla, *tambien_borrar):
                    cur.execute(f"DELETE FROM {t} WHERE LOTE_ID IN ({marcas})", lotes)
                cur.execute(f"INSERT INTO {tabla} ({', '.join(columnas)}) SELECT {', '.join(origen)} FROM {temporal}")
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def guardar_lotes(self, lotes: pd.DataFrame) -> None:
        self._reemplazar(lotes, C.TABLA_LOTES, list(lotes["lote_id"].unique()))

    def leer_lote(self, lote_id: str) -> pd.DataFrame:
        df = self._consultar(
            f"SELECT * FROM {C.TABLA_LOTES} WHERE LOTE_ID = %s ORDER BY WORK_KEY, AWARD_KEY", (lote_id,)
        )
        if df.empty:
            raise FileNotFoundError(f"{C.TABLA_LOTES} no tiene el lote {lote_id}: corre `python -m src.lotes --snowflake`")
        return df

    def lotes_puntuados(self) -> list[str]:
        ids = self._consultar(f"SELECT DISTINCT LOTE_ID FROM {C.TABLA_PREDICCIONES}")["lote_id"]
        return sorted((i for i in ids if i in L.ORDEN_LOTES), key=L.ORDEN_LOTES.index)

    def lotes_evaluados(self) -> list[str]:
        return list(self._consultar(f"SELECT DISTINCT LOTE_ID FROM {TABLA_EVALUACION}")["lote_id"])

    def guardar_predicciones(self, lote_id: str, pred: pd.DataFrame) -> None:
        self._reemplazar(pred, C.TABLA_PREDICCIONES, [lote_id], tambien_borrar=(TABLA_EVALUACION,))

    def leer_predicciones(self, lote_id: str) -> pd.DataFrame:
        return self._consultar(
            f"SELECT * FROM {C.TABLA_PREDICCIONES} WHERE LOTE_ID = %s ORDER BY WORK_KEY, AWARD_KEY", (lote_id,)
        )

    def guardar_evaluacion(self, lote_id: str, ev: pd.DataFrame) -> None:
        self._reemplazar(ev, TABLA_EVALUACION, [lote_id])


# ------------------------------------------------------------------ flujo
def _entradas_json(X: pd.DataFrame) -> list[str]:
    """Entradas crudas del par como JSON. Los textos largos no se repiten: están en PROD.LOTES."""
    sin_texto = X.drop(columns=[c for c in C.COLUMNAS_TEXTO if c in X])
    return sin_texto.to_json(orient="records", lines=True, date_format="iso", force_ascii=False).splitlines()


def puntuar_lote(almacen, lote_id: str, predecir, modelo, info, *, forzar: bool = False,
                 bloque: int = TAMANO_BLOQUE) -> int:
    """Predice un lote y guarda sus predicciones. Un lote ya puntuado se salta salvo `forzar`.

    `latencia_ms` es el tiempo del bloque dividido para sus filas: en batch no hay solicitud por par.
    Devuelve el número de predicciones escritas.
    """
    if not forzar and lote_id in almacen.lotes_puntuados():
        print(f"{lote_id}: ya tiene predicciones, no se repite (--forzar para re-puntuar)")
        return 0
    lote = almacen.leer_lote(lote_id).reset_index(drop=True)
    X = lote.drop(columns=[C.TARGET, *L.COLUMNAS_LOTE], errors="ignore")  # el modelo nunca ve el target

    partes = []
    for i in range(0, len(X), bloque):
        trozo = X.iloc[i:i + bloque]
        inicio = time.perf_counter()
        salida = predecir(trozo, modelo, info)
        latencia = (time.perf_counter() - inicio) * 1000 / len(trozo)
        if len(salida) != len(trozo):
            raise ValueError("predecir() debe devolver una fila por cada fila de entrada, en el mismo orden")
        parte = pd.DataFrame({
            "id_prediccion": [str(uuid.uuid4()) for _ in range(len(trozo))],
            "ts": _ahora(),
            "lote_id": lote_id,
            "work_key": trozo["work_key"].to_numpy(),
            "award_key": trozo["award_key"].to_numpy(),
            "entradas": _entradas_json(trozo),
            "latencia_ms": latencia,
        })
        for col in ("probabilidad", "decision", "modelo_version", "modelo_run_id", "respaldo"):
            parte[col] = salida[col].to_numpy()
        partes.append(parte[COLUMNAS_PREDICCIONES])

    pred = pd.concat(partes, ignore_index=True)
    pred["modelo_version"] = pred["modelo_version"].astype("string")
    pred["modelo_run_id"] = pred["modelo_run_id"].astype("string")
    almacen.guardar_predicciones(lote_id, pred)
    print(f"{lote_id}: {len(pred)} predicciones guardadas")
    return len(pred)


def unir_targets(almacen, hasta, *, retraso_lotes: int = C.RETRASO_TARGET_LOTES) -> list[str]:
    """Une el label a las predicciones de los lotes cuyo target ya llegó en la fecha `hasta`."""
    hasta = pd.Timestamp(hasta)
    evaluados = set(almacen.lotes_evaluados())
    unidos = []
    for lote_id in almacen.lotes_puntuados():
        disponible = L.fecha_de_lote(lote_id) + pd.DateOffset(months=retraso_lotes)
        if lote_id in evaluados or disponible > hasta:
            continue
        pred = almacen.leer_predicciones(lote_id)
        target = almacen.leer_lote(lote_id)[[*C.LLAVES, C.TARGET]]
        ev = pred[["id_prediccion", "lote_id", *C.LLAVES]].merge(target, on=C.LLAVES, how="left", validate="1:1")
        if ev[C.TARGET].isna().any():
            raise ValueError(f"{lote_id}: hay predicciones sin target en el lote")
        ev["fecha_target_disponible"] = disponible.date()
        ev["ts_union"] = _ahora()
        almacen.guardar_evaluacion(lote_id, ev[COLUMNAS_EVALUACION])
        unidos.append(lote_id)
        print(f"{lote_id}: target disponible, {len(ev)} predicciones evaluables")
    return unidos


def verificar_modelo(info, exigir: bool = False) -> None:
    """El respaldo nunca pasa en silencio: WARNING siempre y, con `exigir`, error si nadie lo pidió.

    Pedirlo es poner GRANTMATCH_RESPALDO=1 (el interruptor). Si `cargar_modelo` cayó solo al respaldo
    porque el registry falló, una simulación con `exigir` se detiene en vez de puntuar 13 lotes con la regla.
    """
    if not info.respaldo:
        return
    pedido = os.getenv(C.VAR_RESPALDO) == "1"
    log.warning("Se puntúa con el RESPALDO (regla de negocio), no con el modelo del registry (%s)",
                "pedido con GRANTMATCH_RESPALDO=1" if pedido else "caída automática por fallo de carga")
    if exigir and not pedido:
        raise SystemExit("--exigir-modelo: cargar_modelo cayó al respaldo sin que GRANTMATCH_RESPALDO=1 lo pidiera; "
                         "revisa el registry de MLflow y GRANTMATCH_MODELO_URI")


def fecha_de_cierre() -> pd.Timestamp:
    """Fecha en la que ya llegó el target del último lote."""
    return L.fecha_de_lote(L.ORDEN_LOTES[-1]) + pd.DateOffset(months=C.RETRASO_TARGET_LOTES)


def procesar_lote(almacen, lote_id: str, predecir, modelo, info, *, forzar: bool = False) -> None:
    """Un paso de la simulación: predecir el lote y recibir los targets que llegan en su fecha."""
    puntuar_lote(almacen, lote_id, predecir, modelo, info, forzar=forzar)
    unir_targets(almacen, L.fecha_de_lote(lote_id))


def exportar_predicciones(almacen, ruta: Path = PREDICCIONES_CSV) -> int:
    """PREDICCIONES a CSV, sin `entradas` (pesan demasiado para git; se reconstruyen desde PROD.LOTES
    con lote_id, work_key y award_key)."""
    partes = [almacen.leer_predicciones(i) for i in almacen.lotes_puntuados()]
    if not partes:
        raise SystemExit("No hay predicciones que exportar")
    df = pd.concat(partes, ignore_index=True)[[c for c in COLUMNAS_PREDICCIONES if c != "entradas"]]
    df["probabilidad"] = df["probabilidad"].astype(float).round(8)
    df["latencia_ms"] = df["latencia_ms"].astype(float).round(4)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)
    return len(df)


# ------------------------------------------------------------------ CLI
def _almacen(destino: str | None):
    destino = destino or ("snowflake" if os.getenv("SNOWFLAKE_ACCOUNT") else "local")
    print(f"destino: {destino}")
    return AlmacenSnowflake() if destino == "snowflake" else AlmacenLocal()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--destino", choices=["snowflake", "local"])
    sub = parser.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("puntuar", parents=[comun])
    p.add_argument("--lote", required=True, choices=L.ORDEN_LOTES)
    p.add_argument("--forzar", action="store_true")
    p.add_argument("--exigir-modelo", action="store_true", help="falla si el modelo cae al respaldo sin pedirlo")
    p = sub.add_parser("simular", parents=[comun])
    p.add_argument("--forzar", action="store_true")
    p.add_argument("--exigir-modelo", action="store_true", help="falla si el modelo cae al respaldo sin pedirlo")
    p = sub.add_parser("unir", parents=[comun])
    p.add_argument("--hasta", help="fecha del reloj (por defecto, el cierre de la simulación)")
    sub.add_parser("exportar", parents=[comun])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    almacen = _almacen(args.destino)
    if args.orden == "unir":
        unir_targets(almacen, args.hasta or fecha_de_cierre())
    elif args.orden == "exportar":
        print(f"{exportar_predicciones(almacen)} filas en {PREDICCIONES_CSV}")
    else:
        from src import prediccion

        modelo, info = prediccion.cargar_modelo()
        print(f"modelo: {info.nombre} v{info.version} (respaldo={info.respaldo})")
        verificar_modelo(info, args.exigir_modelo)
        if args.orden == "puntuar":
            procesar_lote(almacen, args.lote, prediccion.predecir, modelo, info, forzar=args.forzar)
        else:
            for lote_id in L.ORDEN_LOTES:
                procesar_lote(almacen, lote_id, prediccion.predecir, modelo, info, forzar=args.forzar)
            unir_targets(almacen, fecha_de_cierre())


if __name__ == "__main__":
    main()
