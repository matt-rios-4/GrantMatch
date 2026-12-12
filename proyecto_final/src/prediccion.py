"""Servicio compartido de predicción para el flujo batch y FastAPI."""
import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import contrato, pipeline
from src.candidatos_clasicos import ReglaNegocio

log = logging.getLogger(__name__)


@dataclass
class InfoModelo:
    nombre: str
    version: str | None
    alias: str
    run_id: str | None
    respaldo: bool


class EntradaInvalida(ValueError):
    """El lote incumple el contrato de columnas crudas."""


class ErrorCarga(RuntimeError):
    """No se pudo preparar el modelo solicitado."""


class ErrorInferencia(RuntimeError):
    """El modelo no pudo producir una salida válida."""


@lru_cache(maxsize=1)
def firma_entrada():
    metadata = yaml.safe_load((contrato.MODELO_FIXTURE / "MLmodel").read_text(encoding="utf-8"))
    return json.loads(metadata["signature"]["inputs"])


def cargar_respaldo(motivo):
    # fit de esta regla fija solo inicializa classes_ y n_features_in_.
    regla = ReglaNegocio().fit(np.zeros((2, len(pipeline.FEATURES_REGLA))), [0, 1])
    log.warning("Respaldo activo (%s)", motivo)
    return pipeline.modelo(regla), InfoModelo(
        contrato.FAMILIA_RESPALDO, contrato.FAMILIA_RESPALDO, "respaldo", None, True
    )


def cargar_principal(uri=contrato.URI_MODELO):
    """Acepta models:/nombre@alias o models:/nombre/<version>; carga siempre la versión inmutable que se reporta."""
    try:
        import mlflow.sklearn
        from mlflow import MlflowClient

        uri = str(uri)
        if not uri.startswith("models:/"):
            if Path(uri).resolve() != contrato.MODELO_FIXTURE.resolve():
                raise ValueError("URI de modelo no admitida")
            meta = json.loads((contrato.FIXTURES / "champion.json").read_text(encoding="utf-8"))
            info = InfoModelo(meta["modelo_registrado"], str(meta["version"]), meta["alias"], meta["run_id"], False)
            ruta = str(contrato.MODELO_FIXTURE)
        else:
            nombre, arroba, alias = uri.removeprefix("models:/").partition("@")
            cliente = MlflowClient()
            if arroba:
                version = cliente.get_model_version_by_alias(nombre, alias)
            else:  # models:/nombre/<version>: versión explícita, sin alias
                nombre, _, numero = nombre.rpartition("/")
                version = cliente.get_model_version(nombre, numero)
            tags = cliente.get_run(version.run_id).data.tags
            info = InfoModelo(nombre, str(version.version), alias, tags.get("run_id_original") or version.run_id, False)
            ruta = f"models:/{nombre}/{version.version}"
        return mlflow.sklearn.load_model(ruta), info
    except Exception:
        raise ErrorCarga("No se pudo cargar el modelo principal") from None


def cargar_modelo(uri=contrato.URI_MODELO):
    if os.getenv(contrato.VAR_RESPALDO) == "1":
        return cargar_respaldo("variable de entorno")
    try:
        return cargar_principal(uri)
    except ErrorCarga:
        if not str(uri).startswith("models:/"):
            raise
        return cargar_respaldo("fallo de carga del registry")


def predecir(df: pd.DataFrame, modelo, info: InfoModelo) -> pd.DataFrame:
    """Una fila por par, con el índice de entrada. Los metadatos batch y label se excluyen."""
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise EntradaInvalida("Se requiere un DataFrame con columnas únicas")
    firma = firma_entrada()
    if len(df):
        faltan = [c["name"] for c in firma if c["required"] and c["name"] not in df]
        if faltan:
            raise EntradaInvalida("Faltan columnas: " + ", ".join(faltan))
    X = df.reindex(columns=[c["name"] for c in firma]).copy()
    probs = np.empty(0, dtype=float)
    positivas = np.empty(0, dtype=bool)
    if len(X):
        try:
            clases = np.asarray(modelo.classes_)
            indice, = np.flatnonzero(clases == 1)
            salida = np.asarray(modelo.predict_proba(X), dtype=float)
            if salida.shape != (len(X), len(clases)):
                raise ValueError("Dimensiones incompatibles")
            probs = salida[:, indice]
            if not (np.isfinite(probs) & (probs >= 0) & (probs <= 1)).all():
                raise ValueError("Probabilidad inválida")
            if info.respaldo:
                etiquetas = np.asarray(modelo.predict(X))
                if etiquetas.shape != (len(X),) or not np.isin(etiquetas, [0, 1]).all():
                    raise ValueError("Decisión inválida")
                positivas = etiquetas == 1
            else:
                positivas = probs >= contrato.UMBRAL
        except Exception:
            raise ErrorInferencia("El modelo no produjo predicciones válidas") from None
    return pd.DataFrame({
        "probabilidad": probs,
        "decision": np.where(positivas, contrato.DECISION_POSITIVA, contrato.DECISION_NEGATIVA),
        "modelo_version": info.version,
        "modelo_run_id": info.run_id,
        "respaldo": info.respaldo,
    }, index=df.index)
