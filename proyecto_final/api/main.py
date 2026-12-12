"""API de GrantMatch. Cada proceso conserva su propio estado de inferencia."""
import logging
import os
import secrets
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from threading import Lock
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api import registro
from api.esquemas import EJEMPLO, Interruptor, Metricas, Modelo, Prediccion, Solicitud
from src import contrato as C
from src import prediccion as servicio

log = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


def autorizar(credencial: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
    esperado = os.getenv("GRANTMATCH_TOKEN_ADMIN")
    if not esperado:
        raise HTTPException(503, "Administración deshabilitada")
    if not credencial or not secrets.compare_digest(credencial.credentials.encode(), esperado.encode()):
        raise HTTPException(401, "Autorización requerida", headers={"WWW-Authenticate": "Bearer"})


def verificar(candidato):
    # Prueba también el camino textual de MiniLM al activar el champion.
    fila = dict(EJEMPLO, work_key="__salud_work__", award_key="__salud_award__",
                award_title="GrantMatch", work_title="GrantMatch")
    servicio.predecir(pd.DataFrame([fila]), *candidato)
    return candidato


def metadatos(info):
    return Modelo(**asdict(info), umbral=None if info.respaldo else C.UMBRAL)


def crear_app(uri=C.URI_MODELO):
    cambios = Lock()
    resumen = Counter()
    latencias = deque(maxlen=10_000)
    estado = Lock()
    actual = None
    disponible = False

    def instalar(candidato):
        nonlocal actual, disponible
        listo = verificar(candidato)
        with estado:
            actual, disponible = listo, True

    @asynccontextmanager
    async def ciclo(app):
        try:
            instalar(servicio.cargar_modelo(uri))
        except Exception:
            try:
                instalar(servicio.cargar_respaldo("fallo en comprobación inicial"))
            except Exception:
                log.error("No se pudo preparar el servicio de predicción")
        yield

    app = FastAPI(title="GrantMatch", version="1.0", lifespan=ciclo)

    @app.middleware("http")
    async def medir(request: Request, call_next):
        inicio, ts, codigo = time.perf_counter(), registro.ahora(), 500
        try:
            respuesta = await call_next(request)
            codigo = respuesta.status_code
            return respuesta
        finally:
            ms = (time.perf_counter() - inicio) * 1000
            ruta = getattr(request.scope.get("route"), "path", request.url.path)
            resumen[codigo] += 1
            latencias.append(ms)
            registro.registrar_solicitud(ts, ruta, request.method, codigo, ms)

    @app.exception_handler(RequestValidationError)
    async def validacion(_, exc):
        # El detalle conserva la ubicación, incluso si el valor recibido es NaN o infinito.
        errores = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errores})

    @app.get("/salud")
    def salud():
        with estado:
            if not disponible:
                raise HTTPException(503, "Predicción no disponible")
            return {"estado": "disponible", "respaldo": actual[1].respaldo}

    @app.get("/modelo", response_model=Modelo)
    def modelo():
        with estado:
            if actual is None:
                raise HTTPException(503, "Modelo no disponible")
            return metadatos(actual[1])

    @app.get("/metricas", response_model=Metricas)
    def metricas():
        """Resumen del proceso desde que arrancó (últimas 10 000 latencias); el histórico está en los JSONL."""
        lat = list(latencias)
        p50, p95 = np.percentile(lat, [50, 95]).round(3).tolist() if lat else (None, None)
        return {"solicitudes": sum(resumen.values()), "por_codigo": {str(k): v for k, v in sorted(resumen.items())},
                "latencia_ms": {"p50": p50, "p95": p95}}

    @app.post("/predecir", response_model=list[Prediccion])
    def predecir(solicitud: Solicitud):
        nonlocal disponible
        inicio, ts = time.perf_counter(), registro.ahora()
        with estado:
            activo = actual
        if activo is None:
            raise HTTPException(503, "Modelo no disponible")
        df = pd.DataFrame([par.model_dump() for par in solicitud.pares])
        try:
            salida = servicio.predecir(df, *activo)
        except servicio.EntradaInvalida as exc:
            raise HTTPException(422, str(exc)) from None
        except servicio.ErrorInferencia:
            with estado:
                if activo is actual:
                    disponible = False
            log.error("Falló la inferencia del modelo activo")
            raise HTTPException(500, "Error interno de inferencia") from None
        with estado:
            if activo is actual:
                disponible = True
        latencia = (time.perf_counter() - inicio) * 1000 / len(df)
        salida.insert(0, "id_prediccion", [str(uuid.uuid4()) for _ in range(len(df))])
        salida.insert(1, "ts", ts.isoformat())
        resultado = df[C.LLAVES].join(salida).to_dict("records")
        try:
            descartar = C.COLUMNAS_TEXTO
            registro.registrar_predicciones(ts, [
                {"id_prediccion": r["id_prediccion"], "ts": r["ts"], "lote_id": None,
                 "work_key": r["work_key"], "award_key": r["award_key"],
                 "entradas": {k: v for k, v in e.items() if k not in descartar},
                 "probabilidad": r["probabilidad"], "decision": r["decision"],
                 "modelo_version": r["modelo_version"], "modelo_run_id": r["modelo_run_id"],
                 "respaldo": r["respaldo"], "latencia_ms": round(latencia, 3)}
                for r, e in zip(resultado, (par.model_dump() for par in solicitud.pares), strict=True)
            ])
        except Exception:
            log.error("No se pudo armar el registro de predicciones")
        return resultado

    @app.post("/respaldo", response_model=Modelo, dependencies=[Depends(autorizar)])
    def respaldo(solicitud: Interruptor):
        """Cambia este proceso. Para el batch configura GRANTMATCH_RESPALDO al lanzar el lote."""
        with cambios:
            if not solicitud.activo and os.getenv(C.VAR_RESPALDO) == "1":
                raise HTTPException(409, "El entorno fuerza el respaldo en este proceso")
            try:
                candidato = (servicio.cargar_respaldo("interruptor administrativo") if solicitud.activo
                             else servicio.cargar_principal(uri))
                instalar(candidato)
            except Exception:
                raise HTTPException(503, "No se pudo activar el modelo solicitado") from None
            return metadatos(candidato[1])

    @app.post("/recargar", response_model=Modelo, dependencies=[Depends(autorizar)])
    def recargar():
        """Vuelve a resolver el alias del registry e instala la versión nueva sin reconstruir la imagen."""
        with cambios:
            if os.getenv(C.VAR_RESPALDO) == "1":
                raise HTTPException(409, "El entorno fuerza el respaldo en este proceso")
            try:
                candidato = servicio.cargar_principal(uri)
                instalar(candidato)
            except Exception:
                log.error("Falló la recarga; se conserva el modelo actual")
                raise HTTPException(503, "No se pudo recargar el modelo") from None
            return metadatos(candidato[1])

    generar_openapi = app.openapi

    def openapi():
        # FastAPI elimina null al serializar OpenAPI. Restaurar el ejemplo al final
        # conserva las columnas de presencia obligatoria cuyo valor real es nulo.
        esquema = generar_openapi()
        ejemplo = {"pares": [EJEMPLO]}
        esquema["components"]["schemas"]["Solicitud"]["examples"] = [ejemplo]
        contenido = esquema["paths"]["/predecir"]["post"]["requestBody"]["content"]
        contenido["application/json"]["example"] = ejemplo
        return esquema

    app.openapi = openapi
    return app


app = crear_app()
