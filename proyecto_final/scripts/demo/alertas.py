"""Demo: alertas de un lote en PROD.ALERTAS."""
import os
import sys

import snowflake.connector

lote = sys.argv[1] if len(sys.argv) > 1 else "2025-13D"
con = snowflake.connector.connect(**{k: os.environ[f"SNOWFLAKE_{k.upper()}"] for k in
                                     ("account", "user", "password", "role", "warehouse", "database")})
filas = con.cursor().execute(
    "select severidad, metrica, round(valor, 3), round(umbral, 3) from PROD.ALERTAS "
    "where lote_id = %s order by severidad, metrica", (lote,)).fetchall()
print(f"Alertas del lote {lote}: {len(filas)}")
for sev, met, val, umb in filas:
    print(f"  {sev:<6} {met:<34} valor {val:>7}  umbral {umb:>7}")
