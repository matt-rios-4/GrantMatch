"""Carga del registro JSONL a Snowflake con un conector falso."""
import importlib.util
import json

from src import contrato as C

ruta = C.RAIZ / "scripts" / "cargar_registro_api.py"
espec = importlib.util.spec_from_file_location("cargar_registro_api", ruta)
cargar = importlib.util.module_from_spec(espec)
espec.loader.exec_module(cargar)


class Cursor:
    def __init__(self):
        self.sql, self.filas = [], []

    def execute(self, sql, *a):
        self.sql.append(sql)

    def executemany(self, sql, filas):
        self.sql.append(sql)
        self.filas += filas


class Conexion:
    def __init__(self):
        self.cur, self.cerrada, self.confirmada = Cursor(), False, False

    def cursor(self):
        return self.cur

    def commit(self):
        self.confirmada = True

    def close(self):
        self.cerrada = True


def test_carga_idempotente_con_merge(tmp_path):
    carpeta = tmp_path / "predicciones"
    carpeta.mkdir()
    fila = {c: None for c in cargar.COLUMNAS} | {
        "id_prediccion": "a", "ts": "2025-06-30T10:00:00+00:00", "entradas": {"x": 1}, "probabilidad": 0.5,
        "decision": "alertar", "respaldo": False, "fuente": "api"}
    (carpeta / "2025-06-30.jsonl").write_text(json.dumps(fila) + "\n\n")
    con = Conexion()
    assert cargar.main(["--dir", str(carpeta)], conexion=con) == 0
    assert con.confirmada and con.cerrada
    assert len(con.cur.filas) == 1 and con.cur.filas[0][1] == "2025-06-30T10:00:00"
    assert json.loads(con.cur.filas[0][5]) == {"x": 1}
    merge = next(s for s in con.cur.sql if s.startswith("MERGE"))
    assert "WHEN NOT MATCHED" in merge and "PARSE_JSON(entradas)" in merge and C.TABLA_PREDICCIONES in merge
    assert "fuente" not in merge


def test_sin_archivos_no_conecta(tmp_path):
    assert cargar.main(["--dir", str(tmp_path)], conexion=None) == 0
