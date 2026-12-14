"""Demo: filas por capa en Snowflake (Bronze → Silver → Gold → OBT). Credenciales del .env."""
import os

import snowflake.connector

TABLAS = [
    ("Bronze", "BRONZE.RAW_OPENALEX_AWARDS"), ("Bronze", "BRONZE.RAW_OPENALEX_WORKS"),
    ("Silver", "SILVER.SLV_WORKS"), ("Silver", "SILVER.SLV_WORK_AWARDS"),
    ("Gold", "GOLD.DIM_WORK"), ("Gold", "GOLD.FACT_AWARD_WORKS"),
    ("OBT", "OBT.OBT_AWARD_WORK"),
]
con = snowflake.connector.connect(**{k: os.environ[f"SNOWFLAKE_{k.upper()}"] for k in
                                     ("account", "user", "password", "role", "warehouse", "database")})
cur = con.cursor()
for capa, tabla in TABLAS:
    n, ult = cur.execute(f"select count(*), max(_loaded_at) from {tabla}").fetchone() if capa == "Bronze" \
        else (*cur.execute(f"select count(*) from {tabla}").fetchone(), "")
    print(f"{capa:<7} {tabla:<32} {n:>12,}  {str(ult or '')[:19]}".replace(",", " "))
