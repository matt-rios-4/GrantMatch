"""Contrato HTTP derivado de la firma MLflow versionada junto al champion."""
import json
from datetime import date
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model

from src import contrato
from src.prediccion import firma_entrada


def fecha_obt(valor: str) -> str:
    if date.fromisoformat(valor).isoformat() != valor:
        raise ValueError("Se espera una fecha AAAA-MM-DD")
    return valor


def paises_obt(valor: str) -> str:
    paises = json.loads(valor)
    if not isinstance(paises, list) or not all(isinstance(p, str) for p in paises):
        raise ValueError("Se espera una lista JSON de códigos de país")
    return valor


def tipo_campo(columna):
    nombre = columna["name"]
    if nombre in contrato.LLAVES:
        return Annotated[str, Field(min_length=1)]
    if nombre in {"award_start_date", "publication_date"}:
        return Annotated[str, AfterValidator(fecha_obt)] | None
    if nombre == "author_country_codes":
        return Annotated[str, AfterValidator(paises_obt)] | None
    if nombre == "linked_authors_count":
        # Spark calcula el tamaño de la lista y usa 0 cuando falta.
        return Annotated[float, Field(ge=0)] | None
    tipo = {"string": str, "boolean": bool, "double": float}[columna["type"]]
    if tipo is str or tipo is float or not columna["required"]:
        return tipo | None
    return tipo


class Esquema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Par = create_model("Par", __base__=Esquema, **{
    c["name"]: (tipo_campo(c), ... if c["required"] else None) for c in firma_entrada()
})

_ejemplo = json.loads(
    (contrato.MODELO_FIXTURE / "input_example.json").read_text(encoding="utf-8"),
    parse_constant=lambda _: None,
)
EJEMPLO = dict(zip(_ejemplo["columns"], _ejemplo["data"][0], strict=True))


class Solicitud(Esquema):
    """Uno o más pares, en el orden en que se devolverán las predicciones."""
    pares: list[Par] = Field(min_length=1)
    model_config = ConfigDict(json_schema_extra={"examples": [{"pares": [EJEMPLO]}]})


class Prediccion(Esquema):
    id_prediccion: str
    ts: str
    work_key: str
    award_key: str
    probabilidad: float
    decision: str
    modelo_version: str | None
    modelo_run_id: str | None
    respaldo: bool


class Interruptor(Esquema):
    activo: bool


class Modelo(Esquema):
    nombre: str
    version: str | None
    alias: str
    run_id: str | None
    respaldo: bool
    umbral: float | None = Field(description="Umbral HGB. En respaldo la regla emite la decisión binaria.")


class Metricas(Esquema):
    solicitudes: int
    por_codigo: dict[str, int]
    latencia_ms: dict[str, float | None]
