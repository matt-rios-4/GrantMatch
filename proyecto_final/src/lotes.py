"""Rol 1. Lotes de la simulación de producción (ver contrato.LOTES y contrato.LOTE_DERIVA).

    python -m src.lotes                  # arma los 13 lotes desde pares_test.parquet (data/produccion/)
    python -m src.lotes --snowflake      # además los carga en PROD.LOTES

Cada lote es un mes de publicaciones de 2025 con todos sus pares (work, award). El `label` viaja en el
lote, pero solo se une con las predicciones cuando llega `fecha_target_disponible` (ver src/produccion.py).

El lote con deriva (2025-13D) es una copia de 2025-12 con dos alteraciones, pensadas sobre las features
de mayor importancia por permutación del champion (docs/importancia_permutacion.csv):

1. **Texto del award perdido** (`coseno_embeddings`, la feature más importante): `award_title` y
   `award_description` quedan vacíos en todas las filas, como si la fuente dejara de entregarlos. El
   coseno pasa a faltante en el 100 % de los pares. Se borra el texto en vez de cambiarlo porque el
   pipeline cachea embeddings por llave: un texto editado con la misma llave no cambiaría el coseno.
2. **Topic del award heredado de la publicación** (`mismo_topic`): en el 30 % de los pares, elegidos al
   azar y sin mirar el label, el topic del award (llave, nombre, subfield, field y domain) se reemplaza por
   el de la publicación, como un enriquecimiento mal hecho aguas arriba. La señal deja de informar.

Ni las llaves ni el `label` cambian.
"""
import argparse

import numpy as np
import pandas as pd

from src import contrato as C

COLUMNAS_LOTE = ["lote_id", "fecha_lote", "fecha_target_disponible", "es_deriva"]
ORDEN_LOTES = [*C.LOTES, C.LOTE_DERIVA]
FRACCION_TOPIC_HEREDADO = 0.30
NIVELES_TOPIC = ["topic_key", "topic_name", "subfield_name", "field_name", "domain_name"]


def fecha_de_lote(lote_id: str) -> pd.Timestamp:
    """Primer día del mes del lote. El lote con deriva va después de diciembre (enero del año siguiente)."""
    return pd.Timestamp(C.ANIO_TEST, 1, 1) + pd.DateOffset(months=ORDEN_LOTES.index(lote_id))


def _con_fechas(df: pd.DataFrame, lote_id: str, es_deriva: bool) -> pd.DataFrame:
    fecha = fecha_de_lote(lote_id)
    disponible = fecha + pd.DateOffset(months=C.RETRASO_TARGET_LOTES)
    nuevas = pd.DataFrame(
        {"lote_id": lote_id, "fecha_lote": fecha.date(), "fecha_target_disponible": disponible.date(),
         "es_deriva": es_deriva},
        index=df.index,
    )
    return pd.concat([nuevas, df.drop(columns=COLUMNAS_LOTE, errors="ignore")], axis=1)


def armar_lotes(pares_test: pd.DataFrame) -> pd.DataFrame:
    """Agrega lote_id (mes de publicación 2025), fecha_lote y fecha_target_disponible (un lote después)."""
    fechas = pd.to_datetime(pares_test["publication_date"], errors="coerce")
    fuera = fechas.isna() | (fechas.dt.year != C.ANIO_TEST)
    if fuera.any():
        raise ValueError(f"{int(fuera.sum())} pares no tienen fecha de publicación de {C.ANIO_TEST}")
    ids = fechas.dt.strftime("%Y-%m")
    partes = [_con_fechas(grupo, lote_id, False) for lote_id, grupo in pares_test.groupby(ids, sort=True)]
    return pd.concat(partes, ignore_index=True)


def inducir_deriva(lote: pd.DataFrame, semilla: int = C.SEMILLA) -> pd.DataFrame:
    """Copia alterada del último lote, con es_deriva=True (qué se altera: ver el docstring del módulo)."""
    d = lote.copy().reset_index(drop=True)

    d["award_title"] = None
    d["award_description"] = None
    if "has_description" in d:
        d["has_description"] = False

    rng = np.random.default_rng(semilla)
    topic = d["work_topic_key"].astype("string")
    conocido = (topic.notna() & ~topic.isin(["", "UNKNOWN", "-1"])).to_numpy(dtype=bool)
    heredan = (rng.random(len(d)) < FRACCION_TOPIC_HEREDADO) & conocido
    for nivel in NIVELES_TOPIC:
        d.loc[heredan, f"award_{nivel}"] = d.loc[heredan, f"work_{nivel}"]

    return _con_fechas(d, C.LOTE_DERIVA, True)


def construir(pares_test: pd.DataFrame, semilla: int = C.SEMILLA) -> pd.DataFrame:
    """Los lotes mensuales más el lote con deriva."""
    lotes = armar_lotes(pares_test)
    ultimo = lotes[lotes["lote_id"] == C.LOTES[-1]]
    if ultimo.empty:
        raise ValueError(f"No hay pares en {C.LOTES[-1]}: no se puede armar {C.LOTE_DERIVA}")
    return pd.concat([lotes, inducir_deriva(ultimo, semilla)], ignore_index=True)


def resumen(lotes: pd.DataFrame) -> pd.DataFrame:
    return lotes.groupby("lote_id").agg(
        pares=("label", "size"),
        publicaciones=("work_key", "nunique"),
        tasa_positivos=("label", "mean"),
        fecha_lote=("fecha_lote", "first"),
        fecha_target_disponible=("fecha_target_disponible", "first"),
        es_deriva=("es_deriva", "first"),
    )


def main(argv=None) -> None:
    from src import produccion  # import tardío: produccion importa este módulo

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snowflake", action="store_true", help=f"cargar también en {C.TABLA_LOTES}")
    args = parser.parse_args(argv)

    if not C.PARES_TEST.exists():
        raise SystemExit(f"Falta {C.PARES_TEST}: descárgalo del Drive del equipo o corre `python -m src.datos`.")
    lotes = construir(pd.read_parquet(C.PARES_TEST))
    produccion.AlmacenLocal().guardar_lotes(lotes)
    if args.snowflake:
        produccion.AlmacenSnowflake().guardar_lotes(lotes)
    print(resumen(lotes).to_string())


if __name__ == "__main__":
    main()
