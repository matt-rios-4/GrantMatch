"""Registro append-only de la API: predicciones (para PROD.PREDICCIONES) y solicitudes (para monitoreo).

Un JSONL por día UTC. Escribir nunca debe tumbar la respuesta: los fallos solo se registran en el log.
"""
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from src import contrato as C

log = logging.getLogger(__name__)
VAR_DIR = "GRANTMATCH_REGISTRO_DIR"
FUENTE = "api"
_cerrojo = Lock()


def base() -> Path:
    return Path(os.getenv(VAR_DIR) or C.DATA / "api")


def ahora() -> datetime:
    return datetime.now(timezone.utc)


def _anexar(subdir: str, ts: datetime, filas: list[dict]) -> None:
    try:
        carpeta = base() / subdir
        texto = "".join(json.dumps(f, ensure_ascii=False, default=str, allow_nan=False) + "\n" for f in filas)
        with _cerrojo:
            carpeta.mkdir(parents=True, exist_ok=True)
            with open(carpeta / f"{ts:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
                f.write(texto)
    except Exception as exc:
        log.error("No se pudo escribir el registro de %s: %s", subdir, type(exc).__name__)


def registrar_predicciones(ts: datetime, filas: list[dict]) -> None:
    _anexar("predicciones", ts, [dict(f, fuente=FUENTE) for f in filas])


def registrar_solicitud(ts: datetime, ruta: str, metodo: str, codigo: int, latencia_ms: float) -> None:
    _anexar("solicitudes", ts, [{"ts": ts.isoformat(), "ruta": ruta, "metodo": metodo,
                                  "codigo": codigo, "latencia_ms": round(latencia_ms, 3)}])
