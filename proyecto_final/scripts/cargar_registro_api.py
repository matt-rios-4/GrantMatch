"""Carga los JSONL de predicciones de la API a PROD.PREDICCIONES (idempotente por id_prediccion).

    python scripts/cargar_registro_api.py [--dir data/api/predicciones] [--dia 2025-06-30]

Usa las variables SNOWFLAKE_* del .env. Cada archivo pasa por una tabla temporal y un MERGE, de modo
que volver a correrlo (o cargar el mismo día dos veces) no duplica filas. La columna `fuente` del
JSONL no se carga: PROD.PREDICCIONES no la tiene en el contrato.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import contrato as C  # noqa: E402

COLUMNAS = ["id_prediccion", "ts", "lote_id", "work_key", "award_key", "entradas", "probabilidad",
            "decision", "modelo_version", "modelo_run_id", "respaldo", "latencia_ms"]
LOTE = 1000
STAGING = "PREDICCIONES_API_STG"


def leer(ruta: Path) -> list[tuple]:
    filas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            r = json.loads(linea)
            r["entradas"] = json.dumps(r["entradas"], ensure_ascii=False)
            r["ts"] = r["ts"].replace("+00:00", "").replace("Z", "")  # TIMESTAMP_NTZ en UTC
            filas.append(tuple(r.get(c) for c in COLUMNAS))
    return filas


def conectar():
    import snowflake.connector

    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        database=os.environ["SNOWFLAKE_DATABASE"], role=os.getenv("SNOWFLAKE_ROLE") or None,
    )


def cargar_archivo(cur, ruta: Path) -> int:
    filas = leer(ruta)
    if not filas:
        return 0
    cur.execute(f"CREATE OR REPLACE TEMPORARY TABLE {STAGING} (id_prediccion VARCHAR, ts TIMESTAMP_NTZ, "
                "lote_id VARCHAR, work_key VARCHAR, award_key VARCHAR, entradas VARCHAR, probabilidad FLOAT, "
                "decision VARCHAR, modelo_version VARCHAR, modelo_run_id VARCHAR, respaldo BOOLEAN, latencia_ms FLOAT)")
    marcas = ", ".join(["%s"] * len(COLUMNAS))
    for i in range(0, len(filas), LOTE):
        cur.executemany(f"INSERT INTO {STAGING} ({', '.join(COLUMNAS)}) VALUES ({marcas})", filas[i:i + LOTE])
    origen = ", ".join("PARSE_JSON(entradas) AS entradas" if c == "entradas" else c for c in COLUMNAS)
    cur.execute(
        f"MERGE INTO {C.TABLA_PREDICCIONES} t USING (SELECT {origen} FROM {STAGING}) s "
        "ON t.id_prediccion = s.id_prediccion WHEN NOT MATCHED THEN INSERT "
        f"({', '.join(COLUMNAS)}) VALUES ({', '.join('s.' + c for c in COLUMNAS)})"
    )
    return len(filas)


def main(argv=None, conexion=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path(os.getenv("GRANTMATCH_REGISTRO_DIR") or C.DATA / "api") / "predicciones")
    ap.add_argument("--dia", help="solo el archivo de ese día (AAAA-MM-DD)")
    args = ap.parse_args(argv)
    archivos = sorted(args.dir.glob(f"{args.dia or '*'}.jsonl"))
    if not archivos:
        print(f"Sin archivos en {args.dir}")
        return 0
    con = conexion or conectar()
    try:
        cur = con.cursor()
        for ruta in archivos:
            print(f"{ruta.name}: {cargar_archivo(cur, ruta)} predicciones")
        con.commit()
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
