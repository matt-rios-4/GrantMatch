"""SOTA con prompting (Claude). Dueño: Tech Lead; solo él tiene ANTHROPIC_API_KEY.

Para cada publicación se le pasan a Claude el work (título, abstract, año, tema, países de los
autores) y la lista de sus candidatos (título, descripción, financiador, país, esquema, tema,
año de inicio) en una sola llamada (listwise); devuelve un puntaje 0-100 por candidato como
salida estructurada (JSON schema). El prompt no lleva el label, `tipo_negativo` ni nada
posterior a la publicación (citas, montos, `funded_outputs_count`).

Modelo por defecto: `claude-haiku-5-5` (US$0,10 / 0,50 por MTok). La tarea es de comparación
textual corta con salida de unos pocos tokens por candidato, así que el modelo más barato rinde
para zero-shot; Sonnet 5.5 (US$2 / 10) cuesta ~20x y queda como parámetro si Haiku se queda
corto. Esfuerzo `low`: es clasificación, no razonamiento largo. Sin `temperature` (los modelos
5.x la rechazan) ni `thinking` explícito (se omite para que valga en cualquier modelo). El system
prompt es fijo y lleva `cache_control`; si es más corto que el mínimo cacheable del modelo, la API
simplemente no lo cachea.

Las respuestas se cachean en `data/processed/llm/<work_key>.jsonl` (llave = hash de modelo +
esfuerzo + system prompt + prompt de usuario con el orden barajado), así que volver a correr
no llama a la API y el resto del equipo reproduce las métricas sin la llave. Título, abstract y
descripción se recortan a `max_chars_texto` (parte de la llave) para acotar el costo; es un
parámetro explícito, no un truncado oculto.
"""
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd

from src import contrato as C
from src import tracking

MODELO = "claude-haiku-5-5"
DIR_CACHE = C.PROCESADOS / "llm"
# USD por millón de tokens (entrada, salida); lectura de caché 0,1x y escritura 1,25x la entrada
PRECIOS = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
MULT_CACHE_LECTURA = 0.1
MULT_CACHE_ESCRITURA = 1.25
MAX_TOKENS = 8000

SYSTEM_PROMPT = """You are an expert in research funding. You receive one scientific publication and a list of candidate grants (awards). For each candidate, estimate how likely it is that this grant funded this publication.

Evidence to weigh: topical overlap between the publication and the grant (title, abstract, description, research topic); whether the funder and its country are plausible for the authors' countries; whether the grant period is compatible with the publication year; and how specific the match is (a generic topic overlap is weak evidence, a distinctive shared subject is strong).

Score every candidate from 0 (certainly did not fund it) to 100 (certainly funded it). Use the whole range and differentiate between candidates: do not give the same score to everything. Many candidates can be unrelated; do not assume any fixed number of true funders. Missing fields are unknown, not negative evidence.

Return every candidate id exactly once, using only the ids provided."""

ESQUEMA = {
    "type": "object",
    "properties": {
        "puntajes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "puntaje": {"type": "integer"}},
                "required": ["id", "puntaje"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["puntajes"],
    "additionalProperties": False,
}


class SinLlaveError(RuntimeError):
    """No hay ANTHROPIC_API_KEY y faltan respuestas en caché."""


class PresupuestoExcedido(RuntimeError):
    """El gasto estimado o real supera el presupuesto configurado."""


class RespuestaInvalida(RuntimeError):
    """La respuesta del modelo no se pudo parsear o no cubre todos los candidatos."""


@dataclass
class Estadisticas:
    llamadas: int = 0
    llamadas_cache: int = 0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    tokens_cache_lectura: int = 0
    tokens_cache_escritura: int = 0
    costo_usd: float = 0.0          # de todas las respuestas usadas (incluye las de caché)
    costo_nuevo_usd: float = 0.0    # solo lo gastado en esta ejecución
    segundos_api: float = 0.0       # suma de latencias de las llamadas usadas
    segundos: float = 0.0           # reloj de pared de esta ejecución
    registros: list = field(default_factory=list, repr=False)

    def sumar(self, registro: dict, modelo: str, desde_cache: bool) -> None:
        uso = registro["uso"]
        costo = _costo(uso, modelo)
        self.llamadas += 1
        self.llamadas_cache += int(desde_cache)
        self.tokens_entrada += uso["entrada"]
        self.tokens_salida += uso["salida"]
        self.tokens_cache_lectura += uso["cache_lectura"]
        self.tokens_cache_escritura += uso["cache_escritura"]
        self.costo_usd += costo
        self.costo_nuevo_usd += 0.0 if desde_cache else costo
        self.segundos_api += registro["segundos"]
        self.registros.append(registro)


def _costo(uso: dict, modelo: str) -> float:
    p_in, p_out = PRECIOS[modelo]
    return (
        uso["entrada"] * p_in
        + uso["salida"] * p_out
        + uso["cache_lectura"] * p_in * MULT_CACHE_LECTURA
        + uso["cache_escritura"] * p_in * MULT_CACHE_ESCRITURA
    ) / 1e6


def hash_prompt() -> str:
    """Identifica la versión del system prompt + schema (se registra en MLflow)."""
    return hashlib.sha256((SYSTEM_PROMPT + json.dumps(ESQUEMA, sort_keys=True)).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- selección


def _rng(*partes) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, partes)).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def _recortar(sub: pd.DataFrame, max_candidatos: int, semilla: int) -> pd.Index:
    """Recorte estratificado: conserva la proporción positivo/negativo (al menos 1 de cada uno)
    y, si existe `tipo_negativo`, reparte los negativos entre sus tipos."""
    pos = sub.index[sub[C.TARGET] == 1]
    neg = sub.index[sub[C.TARGET] == 0]
    rng = _rng(semilla, "recorte", sub[C.GRUPO].iloc[0])
    k_pos = int(np.clip(round(max_candidatos * len(pos) / len(sub)), 1, min(len(pos), max_candidatos - 1)))
    k_neg = min(len(neg), max_candidatos - k_pos)
    elegidos_pos = list(rng.permutation(pos)[:k_pos])
    if "tipo_negativo" in sub:
        grupos = [list(rng.permutation(g.index)) for _, g in sub.loc[neg].groupby("tipo_negativo", sort=True)]
        elegidos_neg = []
        while len(elegidos_neg) < k_neg:
            for g in grupos:
                if g and len(elegidos_neg) < k_neg:
                    elegidos_neg.append(g.pop())
    else:
        elegidos_neg = list(rng.permutation(neg)[:k_neg])
    return pd.Index(elegidos_pos + elegidos_neg)


def seleccionar_publicaciones(
    pares: pd.DataFrame, n: int, semilla: int = C.SEMILLA, max_candidatos: int = 15
) -> pd.Index:
    """Submuestra determinista de `n` publicaciones del período de entrenamiento.

    Devuelve las etiquetas de índice exactas de `pares` (las mismas filas para el LLM y para los
    predictores out-of-fold de los demás modelos). Las publicaciones se ordenan por un hash de
    (semilla, work_key), así que subir `n` conserva las ya elegidas. Una publicación con más de
    `max_candidatos` filas se recorta de forma estratificada (misma proporción positivo/negativo);
    si cabe, va completa. Solo entran publicaciones con al menos un positivo y un negativo.
    Falla si `pares` trae años fuera de 2017-2024: el test (2025) no se toca aquí.
    """
    if not pares.index.is_unique:
        raise ValueError("El índice de `pares` debe ser único")
    if "publication_year" in pares:
        anios = pares["publication_year"].dropna()
        if ((anios < C.ANIOS_TRAIN[0]) | (anios > C.ANIOS_TRAIN[1])).any():
            raise ValueError(f"Solo publicaciones {C.ANIOS_TRAIN[0]}-{C.ANIOS_TRAIN[1]}; el test no se usa aquí")
    por_work = pares.groupby(C.GRUPO)[C.TARGET].agg(["sum", "count"])
    elegibles = por_work.index[(por_work["sum"] > 0) & (por_work["sum"] < por_work["count"])]
    if n > len(elegibles):
        raise ValueError(f"Piden {n} publicaciones y solo hay {len(elegibles)} elegibles")
    orden = sorted(elegibles, key=lambda w: hashlib.sha256(f"{semilla}|{w}".encode()).hexdigest())
    sub = pares[pares[C.GRUPO].isin(set(orden[:n]))]
    mantener = []
    for _, g in sub.groupby(C.GRUPO, sort=False):
        mantener.extend(g.index if len(g) <= max_candidatos else _recortar(g, max_candidatos, semilla))
    return pares.index[pares.index.isin(mantener)]


# --------------------------------------------------------------------------- prompt


def _v(x):
    """None si el valor falta (None, NaN, vacío, 'unknown')."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if isinstance(x, str) and x.strip().lower() in ("", "unknown", "tema desconocido", "nan", "none"):
        return None
    return x


def _txt(x, max_chars: int):
    x = _v(x)
    if x is None:
        return None
    x = " ".join(str(x).split())
    return x if len(x) <= max_chars else x[: max_chars - 1] + "…"


def _anio(x):
    x = _v(x)
    return None if x is None else int(x)


def _paises(x):
    x = _v(x)
    if x is None:
        return None
    try:
        lista = json.loads(x) if isinstance(x, str) else list(x)
    except (json.JSONDecodeError, TypeError):
        return None
    return sorted({str(p) for p in lista}) or None


def _limpio(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def construir_prompt(grupo: pd.DataFrame, semilla: int = C.SEMILLA, max_chars_texto: int = 1200):
    """(texto de usuario, {id_candidato: award_key}) para una publicación, con orden barajado."""
    f = grupo.iloc[0]
    publicacion = _limpio({
        "titulo": _txt(f.get("work_title"), max_chars_texto),
        "abstract": _txt(f.get("work_abstract"), max_chars_texto),
        "anio": _anio(f.get("publication_year")),
        "tipo": _v(f.get("work_type")),
        "tema": _v(f.get("work_topic_name")),
        "campo": _v(f.get("work_field_name")),
        "paises_autores": _paises(f.get("author_country_codes")),
    })
    orden = _rng(semilla, "orden", f[C.GRUPO]).permutation(len(grupo))
    candidatos, ids = [], {}
    for pos, i in enumerate(orden, start=1):
        c = grupo.iloc[i]
        ids[f"c{pos}"] = c["award_key"]
        candidatos.append(_limpio({
            "id": f"c{pos}",
            "titulo": _txt(c.get("award_title"), max_chars_texto),
            "descripcion": _txt(c.get("award_description"), max_chars_texto),
            "financiador": _v(c.get("funder_name")),
            "pais_financiador": _v(c.get("funder_country_code")),
            "esquema": _v(c.get("funder_scheme")),
            "tipo_financiamiento": _v(c.get("funding_type")),
            "tema": _v(c.get("award_topic_name")),
            "anio_inicio": _anio(c.get("award_start_year")),
        }))
    texto = json.dumps({"publicacion": publicacion, "candidatos": candidatos}, ensure_ascii=False)
    return texto, ids


# --------------------------------------------------------------------------- caché


class _Cache:
    def __init__(self, directorio: Path):
        self.dir = Path(directorio)
        self.lock = threading.Lock()

    def ruta(self, work_key: str) -> Path:
        return self.dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", str(work_key)) + ".jsonl")

    def buscar(self, work_key: str, llave: str):
        ruta = self.ruta(work_key)
        if not ruta.exists():
            return None
        with self.lock:
            lineas = ruta.read_text().splitlines()
        for linea in lineas:
            if linea.strip():
                reg = json.loads(linea)
                if reg["llave"] == llave:
                    return reg
        return None

    def guardar(self, registro: dict) -> None:
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.ruta(registro["work_key"]), "a") as fh:
                fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


def _llave(modelo: str, esfuerzo: str, usuario: str) -> str:
    base = json.dumps(
        {"modelo": modelo, "esfuerzo": esfuerzo, "system": SYSTEM_PROMPT, "esquema": ESQUEMA, "usuario": usuario},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(base.encode()).hexdigest()


# --------------------------------------------------------------------------- llamadas


def _estimar_tokens(texto: str) -> int:
    return math.ceil(len(texto) / 3.2)  # conservador para JSON con inglés/español


def _reintentable(exc: Exception) -> bool:
    if isinstance(exc, anthropic.APIConnectionError):  # incluye timeouts
        return True
    estado = getattr(exc, "status_code", None)
    return estado in (408, 409, 429) or (isinstance(estado, int) and estado >= 500)  # 5xx incl. 529


def _espera(exc: Exception, intento: int) -> float:
    cabeceras = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return min(float(cabeceras.get("retry-after")), 120.0)
    except (TypeError, ValueError):
        return min(2.0 * 2 ** intento, 60.0) * (1 + np.random.random() * 0.25)


def _parsear(respuesta, ids: dict) -> dict:
    if respuesta.stop_reason in ("max_tokens", "refusal"):
        raise RespuestaInvalida(f"stop_reason={respuesta.stop_reason}")
    texto = next((b.text for b in respuesta.content if b.type == "text"), None)
    if texto is None:
        raise RespuestaInvalida("sin bloque de texto")
    try:
        items = json.loads(texto)["puntajes"]
        puntajes = {it["id"]: float(np.clip(it["puntaje"], 0, 100)) for it in items}
    except (ValueError, KeyError, TypeError) as e:
        raise RespuestaInvalida(f"JSON inválido: {e}") from e
    if set(puntajes) != set(ids) or len(items) != len(ids):
        raise RespuestaInvalida("la respuesta no cubre exactamente los candidatos")
    return {ids[i]: s for i, s in puntajes.items()}


def _llamar(cliente, modelo, esfuerzo, usuario, ids, max_reintentos, dormir):
    """Una llamada con backoff ante 429/5xx/conexión y hasta 2 repeticiones por respuesta inválida."""
    invalidas = 0
    intento = 0
    uso = {"entrada": 0, "salida": 0, "cache_lectura": 0, "cache_escritura": 0}
    while True:
        t0 = time.perf_counter()
        try:
            r = cliente.messages.create(
                model=modelo,
                max_tokens=MAX_TOKENS,
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": usuario}],
                output_config={"effort": esfuerzo, "format": {"type": "json_schema", "schema": ESQUEMA}},
            )
        except Exception as e:  # noqa: BLE001
            if _reintentable(e) and intento < max_reintentos:
                dormir(_espera(e, intento))
                intento += 1
                continue
            raise
        segundos = time.perf_counter() - t0
        for k, a in (("entrada", "input_tokens"), ("salida", "output_tokens"),
                     ("cache_lectura", "cache_read_input_tokens"), ("cache_escritura", "cache_creation_input_tokens")):
            uso[k] += int(getattr(r.usage, a, 0) or 0)
        try:
            return _parsear(r, ids), uso, segundos
        except RespuestaInvalida:
            invalidas += 1
            if invalidas > 2:
                raise


def _obtener_cliente(cliente):
    if cliente is not None:
        return cliente
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SinLlaveError(
            "Hay publicaciones sin respuesta en caché y no hay ANTHROPIC_API_KEY. "
            "Define la llave en proyecto_final/.env o copia data/processed/llm/ del Tech Lead."
        )
    return anthropic.Anthropic(max_retries=0, timeout=120.0)


def puntuar_pares(
    pares: pd.DataFrame,
    modelo: str = MODELO,
    semilla: int = C.SEMILLA,
    *,
    cliente=None,
    dir_cache=None,
    hilos: int = 4,
    presupuesto_usd: float = 1.0,
    esfuerzo: str = "low",
    max_chars_texto: int = 1200,
    max_por_llamada: int = 40,
    max_reintentos: int = 6,
    dormir=time.sleep,
    estadisticas: Estadisticas | None = None,
) -> pd.Series:
    """Puntaje 0-100 (`llm_puntaje`) por fila de `pares`, alineado a su índice.

    Una llamada por `work_key`, con candidatos en orden barajado por semilla. Usa la caché si la
    respuesta ya existe (sin llave basta con la caché). Antes de llamar estima el gasto de lo que
    falta y aborta con `PresupuestoExcedido` si supera `presupuesto_usd`; durante la ejecución
    corta si el gasto real lo supera. Usa `seleccionar_publicaciones` para acotar los candidatos.
    """
    if modelo not in PRECIOS:
        raise ValueError(f"Sin precios para {modelo!r}: agrégalo a llm.PRECIOS")
    if not pares.index.is_unique:
        raise ValueError("El índice de `pares` debe ser único")
    stats = estadisticas if estadisticas is not None else Estadisticas()
    inicio = time.perf_counter()
    cache = _Cache(dir_cache if dir_cache is not None else DIR_CACHE)

    trabajos = []
    for wk, g in pares.groupby(C.GRUPO, sort=False):
        if g["award_key"].duplicated().any():
            raise ValueError(f"award_key repetido en la publicación {wk}")
        if len(g) > max_por_llamada:
            raise ValueError(
                f"La publicación {wk} tiene {len(g)} candidatos (> {max_por_llamada}): "
                "usa seleccionar_publicaciones(max_candidatos=...)"
            )
        usuario, ids = construir_prompt(g, semilla, max_chars_texto)
        trabajos.append((wk, g, usuario, ids, _llave(modelo, esfuerzo, usuario)))

    cacheados = {t[0]: cache.buscar(t[0], t[4]) for t in trabajos}
    pendientes = [t for t in trabajos if cacheados[t[0]] is None]
    if pendientes:
        cliente = _obtener_cliente(cliente)  # lanza SinLlaveError antes de gastar nada
        p_in, p_out = PRECIOS[modelo]
        estimado = sum(
            (_estimar_tokens(SYSTEM_PROMPT + t[2]) * p_in + (30 + 14 * len(t[1]) + 1000) * p_out) / 1e6
            for t in pendientes
        )
        if estimado > presupuesto_usd:
            raise PresupuestoExcedido(
                f"Gasto estimado US${estimado:.2f} para {len(pendientes)} llamadas > presupuesto US${presupuesto_usd:.2f}"
            )

    gasto = {"total": 0.0}
    lock = threading.Lock()

    def resolver(t):
        wk, _, usuario, ids, llave = t
        with lock:
            if gasto["total"] > presupuesto_usd:
                raise PresupuestoExcedido(f"Gasto real US${gasto['total']:.2f} > presupuesto US${presupuesto_usd:.2f}")
        puntajes, uso, seg = _llamar(cliente, modelo, esfuerzo, usuario, ids, max_reintentos, dormir)
        registro = {
            "llave": llave, "work_key": wk, "modelo": modelo, "esfuerzo": esfuerzo,
            "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "segundos": seg, "uso": uso, "puntajes": puntajes,
        }
        cache.guardar(registro)
        with lock:
            gasto["total"] += _costo(uso, modelo)
        return registro

    nuevos, errores = {}, []
    if pendientes:
        with ThreadPoolExecutor(max_workers=hilos) as pool:
            futuros = {t[0]: pool.submit(resolver, t) for t in pendientes}
        for wk, fut in futuros.items():
            try:
                nuevos[wk] = fut.result()
            except Exception as e:  # noqa: BLE001
                errores.append(e)
    if errores:  # lo ya cobrado quedó en caché; se cuenta aunque falle el resto
        for reg in nuevos.values():
            stats.sumar(reg, modelo, desde_cache=False)
        stats.segundos += time.perf_counter() - inicio
        presupuesto = [e for e in errores if isinstance(e, PresupuestoExcedido)]
        if presupuesto:
            raise presupuesto[0]
        raise RuntimeError(f"{len(errores)} publicaciones fallaron (las demás quedaron en caché): {errores[0]}") from errores[0]

    salida = pd.Series(np.nan, index=pares.index, name="llm_puntaje", dtype=float)
    for wk, g, _, _, _ in trabajos:
        reg = cacheados[wk] or nuevos[wk]
        stats.sumar(reg, modelo, desde_cache=cacheados[wk] is not None)
        salida.loc[g.index] = g["award_key"].map(reg["puntajes"]).to_numpy(dtype=float)
    stats.segundos += time.perf_counter() - inicio
    return salida


# --------------------------------------------------------------------------- evaluación y MLflow


def evaluar(pares: pd.DataFrame, idx=None, **kwargs) -> dict:
    """Puntúa las filas `idx` (todas si es None) y devuelve ap, p_at_3, tokens, costo y segundos.

    `kwargs` van a `puntuar_pares`. `costo_usd` cubre todas las respuestas usadas (reproducible
    desde la caché); `costo_nuevo_usd`, solo lo gastado en esta corrida. Incluye `puntajes`.
    """
    sub = pares if idx is None else pares.loc[idx]
    stats = Estadisticas()
    puntajes = puntuar_pares(sub, estadisticas=stats, **kwargs)
    m = tracking.metricas(sub[C.TARGET].to_numpy(), puntajes.to_numpy(), sub[C.GRUPO].to_numpy())
    return {
        **m,
        "modelo": kwargs.get("modelo", MODELO),
        "esfuerzo": kwargs.get("esfuerzo", "low"),
        "n_publicaciones": int(sub[C.GRUPO].nunique()),
        "n_pares": len(sub),
        "llamadas": stats.llamadas,
        "llamadas_cache": stats.llamadas_cache,
        "tokens_entrada": stats.tokens_entrada,
        "tokens_salida": stats.tokens_salida,
        "tokens_cache_lectura": stats.tokens_cache_lectura,
        "tokens_cache_escritura": stats.tokens_cache_escritura,
        "costo_usd": stats.costo_usd,
        "costo_nuevo_usd": stats.costo_nuevo_usd,
        "segundos_api": stats.segundos_api,
        "segundos": stats.segundos,
        "puntajes": puntajes,
        "registros": stats.registros,
    }


def registrar(resultado: dict, nombre: str | None = None, fase: str = "candidato", max_candidatos: int | None = None) -> str:
    """Registra la evaluación en MLflow (experimento activo) vía `tracking.registrar_externa`.

    Métricas como `cv_ap_mean` / `cv_p_at_3_mean` (zero-shot sobre una submuestra del CV, sin
    desviación), tokens/costo/segundos, tags fase y familia=sota, y el jsonl con las respuestas
    usadas como artefacto.
    """
    modelo = resultado["modelo"]
    with tempfile.TemporaryDirectory() as tmp:
        jsonl = Path(tmp) / "llm_respuestas.jsonl"
        jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in resultado["registros"]))
        return tracking.registrar_externa(
            nombre=nombre or f"llm-{modelo}",
            familia="sota",
            fase=fase,
            metricas_cv={C.METRICA_TECNICA: resultado["ap"], C.METRICA_NEGOCIO: resultado["p_at_3"]},
            n_filas=resultado["n_pares"],
            params_extra={
                "modelo_llm": modelo,
                "esfuerzo": resultado["esfuerzo"],
                "hash_prompt": hash_prompt(),
                "n_publicaciones": resultado["n_publicaciones"],
                "max_candidatos": max_candidatos if max_candidatos is not None else "",
                "esquema_eval": "zero-shot sobre submuestra de CV (sin entrenamiento)",
            },
            metricas_extra={
                k: resultado[k]
                for k in ("tokens_entrada", "tokens_salida", "tokens_cache_lectura", "costo_usd", "segundos_api", "segundos", "llamadas")
            },
            artefactos=[jsonl],
            tags_extra={"evaluacion": "zero_shot_submuestra"},
        )
