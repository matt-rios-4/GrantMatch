"""Reentrenamiento, regla de promoción, decisión humana y rollback del modelo. Dueño: Tech Lead.

    python -m src.reentrenar entrenar --motivo "<texto>" --lote-disparo 2025-13D [--almacen local|snowflake]
    python -m src.reentrenar comparar --lote 2025-12
    python -m src.reentrenar decidir (--aprobar | --rechazar) --motivo "<texto>"
    python -m src.reentrenar rollback [--a-version N]

Ventana de entrenamiento: TODO el histórico (pares_train 2017-2024) más los lotes de 2025 cuyo target ya
llegó cuando se dispara (según el almacén y `RETRASO_TARGET_LOTES`, nunca un lote sin target), menos el lote
etiquetado más reciente, que se reserva para comparar. Se usa todo el histórico porque los lotes de 2025
aportan ~8 % de los pares y el modelo no mostró deriva conceptual fuerte (AP por lote dentro de la CV): una
ventana móvil tiraría ~92 % de los datos para atender un cambio que el monitoreo no vio. El lote reservado
garantiza que ni el champion ni el challenger lo vieron. Si el reservado es el lote con deriva (copia de
2025-12), su lote de origen también queda fuera, para que el challenger no vea los mismos pares y labels.

Sin tuning: el challenger clona la configuración del champion (preparación `pipeline.modelo` y los
hiperparámetros `modelo__*` del champion en el registry) y solo cambia el conjunto de entrenamiento.

Regla de promoción (REGLA_PROMOCION), ambos en el MISMO lote etiquetado: el challenger reemplaza al
champion si su precision@3 supera a la del champion por más de una desviación estándar de la CV
(`CV_P3_STD`) y su AP no cae más de una desviación estándar de la CV (`CV_AP_STD`). El costo
(`COSTO_FP_USD`/`COSTO_FN_USD`) se reporta con el umbral del champion para los dos (`contrato.UMBRAL`): el
umbral de decisión se eligió sobre los OOF del champion y no se reajusta con un lote.

El modelo NUNCA se promueve solo: la regla recomienda y una persona decide (`decidir`). El champion es el
alias `champion` del registry; mover el alias (aprobar o `rollback`) no reconstruye la imagen: la API lo
toma con `POST /recargar`.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.base import clone

from src import contrato as C
from src import datos, pipeline, seleccion, tracking
from src import lotes as L

REGLA_PROMOCION = {
    "p_at_3_mejora_minima": C.CV_P3_STD,  # el challenger debe superar al champion por MÁS de esto
    "ap_caida_maxima": C.CV_AP_STD,       # y su AP no puede caer más de esto
}
UMBRAL_COMPARACION = C.UMBRAL  # umbral del champion, también para el challenger
ORIGEN_DERIVA = {C.LOTE_DERIVA: C.LOTES[-1]}
TAG_CHAMPION_ANTERIOR = "champion_anterior"


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _almacen(destino: str | None):
    destino = destino or ("snowflake" if os.getenv("SNOWFLAKE_ACCOUNT") else "local")
    print(f"almacén: {destino}")
    from src import produccion

    return produccion.AlmacenSnowflake() if destino == "snowflake" else produccion.AlmacenLocal()


def _version(cliente: MlflowClient, alias: str):
    try:
        return cliente.get_model_version_by_alias(C.MODELO_REGISTRADO, alias)
    except MlflowException:
        return None


def _cargar(version):
    return mlflow.sklearn.load_model(f"models:/{C.MODELO_REGISTRADO}/{version.version}")


# ---------------------------------------------------------------- ventana


def ventana(almacen, lote_disparo: str) -> tuple[list[str], str]:
    """(lotes de entrenamiento, lote reservado para evaluar) cuando se dispara en `lote_disparo`.

    Solo cuentan los lotes con target unido en el almacén Y disponible al reloj del disparo (la fecha del
    lote que lo dispara): el target de un lote llega `RETRASO_TARGET_LOTES` lotes después.
    """
    if lote_disparo not in L.ORDEN_LOTES:
        raise ValueError(f"lote_disparo debe ser uno de {L.ORDEN_LOTES}")
    reloj = L.fecha_de_lote(lote_disparo)
    evaluados = set(almacen.lotes_evaluados())
    con_target = [
        i for i in L.ORDEN_LOTES
        if i in evaluados and L.fecha_de_lote(i) + pd.DateOffset(months=C.RETRASO_TARGET_LOTES) <= reloj
    ]
    if not con_target:
        raise ValueError(f"Al disparo en {lote_disparo} no hay ningún lote con target para evaluar")
    reservado = con_target[-1]
    excluidos = {reservado, ORIGEN_DERIVA.get(reservado)}
    return [i for i in con_target if i not in excluidos], reservado


def armar_entrenamiento(almacen, lotes: list[str], historico: pd.DataFrame) -> pd.DataFrame:
    partes = [historico]
    for lote_id in lotes:
        lote = almacen.leer_lote(lote_id).drop(columns=L.COLUMNAS_LOTE, errors="ignore")
        partes.append(lote.reindex(columns=historico.columns))
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------- entrenar


def entrenar(motivo: str, lote_disparo: str, almacen, historico: pd.DataFrame | None = None) -> dict:
    """Reentrena, registra la corrida `fase=reentrenamiento` y deja la versión nueva con alias `challenger`."""
    tracking.configurar_mlflow()
    cliente = MlflowClient()
    champion = _version(cliente, C.ALIAS_CHAMPION)
    if champion is None:
        raise RuntimeError(f"No hay {C.MODELO_REGISTRADO}@{C.ALIAS_CHAMPION}: nada que reentrenar")
    lotes_train, lote_eval = ventana(almacen, lote_disparo)
    print(f"ventana: histórico + {lotes_train}; reservado para evaluar: {lote_eval}")

    base = _cargar(champion)
    estimador = clone(base.named_steps["modelo"])  # hiperparámetros del champion, sin ajustar
    familia = cliente.get_run(champion.run_id).data.tags.get("familia", "boosting")

    historico = seleccion.cargar_train() if historico is None else historico
    entrenamiento = armar_entrenamiento(almacen, lotes_train, historico)
    X, y, grupos = datos.separar_xy(entrenamiento)
    nuevo = pipeline.modelo(estimador)
    inicio = time.perf_counter()
    final = clone(nuevo).fit(X, y)
    segundos = time.perf_counter() - inicio
    resultado = {f"train_{k}": v for k, v in tracking.metricas(y, tracking.puntuar(final, X), grupos).items()}
    resultado |= {"segundos_entrenamiento": segundos, "lotes_entrenamiento_n": float(len(lotes_train)),
                  "filas_historico": float(len(historico)), "filas_lotes": float(len(entrenamiento) - len(historico))}

    tags = {
        "motivo": motivo, "lote_disparo": lote_disparo, "lote_evaluacion": lote_eval,
        "lotes_entrenamiento": ",".join(lotes_train) or "(ninguno)",
        "champion_version": str(champion.version),
    }
    if os.getenv("GRANTMATCH_PRUEBA") == "1":
        tags["prueba"] = "1"  # los exportes (corridas.csv) excluyen las corridas de prueba
    run_id, _ = tracking.registrar_corrida(
        nuevo, f"reentrenamiento_{lote_disparo}", familia, "reentrenamiento", X, y, grupos,
        params_extra={"ventana": "historico+lotes_con_target", "lotes_entrenamiento": tags["lotes_entrenamiento"]},
        evaluacion={"resultado": resultado, "final": final}, tags_extra=tags, pyfunc_predict_fn="predict_proba",
    )
    version = seleccion.promover(run_id, C.ALIAS_CHALLENGER, descripcion=f"Reentrenamiento: {motivo}")
    for k, v in tags.items():
        cliente.set_model_version_tag(C.MODELO_REGISTRADO, str(version), k, v)
    cliente.set_tag(run_id, "version_modelo", str(version))
    return {"run_id": run_id, "version": version, "champion_version": int(champion.version),
            "lote_evaluacion": lote_eval, "lotes_entrenamiento": lotes_train, "filas": len(X), "motivo": motivo}


# ---------------------------------------------------------------- comparar


def regla_promocion(champion: dict, challenger: dict) -> dict:
    """Aplica REGLA_PROMOCION a las métricas (`ap`, `p_at_3`) de los dos modelos en el mismo lote."""
    mejora_p3 = challenger[C.METRICA_NEGOCIO] - champion[C.METRICA_NEGOCIO]
    caida_ap = champion[C.METRICA_TECNICA] - challenger[C.METRICA_TECNICA]
    cumple_p3 = mejora_p3 > REGLA_PROMOCION["p_at_3_mejora_minima"]
    cumple_ap = caida_ap <= REGLA_PROMOCION["ap_caida_maxima"]
    razones = [
        f"mejora de p@3 del challenger: {mejora_p3:+.4f} ({'cumple' if cumple_p3 else 'NO cumple'}: se exige > "
        f"{REGLA_PROMOCION['p_at_3_mejora_minima']:.4f})",
        f"variación de AP del challenger: {-caida_ap:+.4f} ({'cumple' if cumple_ap else 'NO cumple'}: no puede caer más de "
        f"{REGLA_PROMOCION['ap_caida_maxima']:.4f})",
    ]
    return {"decision": "promover" if cumple_p3 and cumple_ap else "mantener", "mejora_p_at_3": mejora_p3,
            "caida_ap": caida_ap, "cumple_p_at_3": cumple_p3, "cumple_ap": cumple_ap, "razones": razones}


def _evaluar(modelo, X, y, grupos) -> dict:
    puntaje = tracking.puntuar(modelo, X)
    m = tracking.metricas(y, puntaje, grupos)
    politica = seleccion.evaluar_politica(y, puntaje, grupos, C.COSTO_FN_USD, C.COSTO_FP_USD, umbral=UMBRAL_COMPARACION)
    return {**m, "costo": politica["costo"], "costo_por_publicacion": politica["costo_por_publicacion"],
            "alertas": politica["alertas"], "precision": politica["precision"], "recall": politica["recall"]}


def comparar(lote_eval: str, almacen, registrar: bool = True) -> dict:
    """Evalúa @champion y @challenger sobre el mismo lote etiquetado y aplica la regla de promoción."""
    tracking.configurar_mlflow()
    cliente = MlflowClient()
    champion, challenger = _version(cliente, C.ALIAS_CHAMPION), _version(cliente, C.ALIAS_CHALLENGER)
    if champion is None or challenger is None:
        raise RuntimeError("Se necesitan los alias champion y challenger en el registry")
    run = cliente.get_run(challenger.run_id)
    if lote_eval in run.data.tags.get("lotes_entrenamiento", "").split(","):
        raise ValueError(f"El challenger se entrenó con {lote_eval}: no sirve para compararlo")
    if lote_eval not in almacen.lotes_evaluados():
        raise ValueError(f"El lote {lote_eval} no tiene target unido: no se puede evaluar")

    lote = almacen.leer_lote(lote_eval).reset_index(drop=True)
    y, grupos = lote[C.TARGET].astype(int).to_numpy(), lote[C.GRUPO].to_numpy()
    X = lote.drop(columns=[C.TARGET, *L.COLUMNAS_LOTE], errors="ignore")
    ev = {"champion": _evaluar(_cargar(champion), X, y, grupos), "challenger": _evaluar(_cargar(challenger), X, y, grupos)}
    regla = regla_promocion(ev["champion"], ev["challenger"])
    resultado = {
        "lote": lote_eval, "pares": len(lote), "publicaciones": int(pd.Series(grupos).nunique()),
        "umbral_decision": UMBRAL_COMPARACION, "umbral_nota": "umbral del champion para ambos modelos",
        "champion_version": int(champion.version), "challenger_version": int(challenger.version),
        "challenger_run_id": challenger.run_id, "champion": ev["champion"], "challenger": ev["challenger"],
        "regla": {**REGLA_PROMOCION, **regla}, "decision_regla": regla["decision"],
        "razones": " | ".join(regla["razones"]),
        "resumen": "; ".join(
            f"{n} v{v}: AP {ev[n]['ap']:.4f}, p@3 {ev[n]['p_at_3']:.4f}, costo USD {ev[n]['costo']:,.0f}"
            for n, v in (("champion", int(champion.version)), ("challenger", int(challenger.version)))),
        **{f"{n}_{k}": ev[n][k] for n in ev for k in (C.METRICA_TECNICA, C.METRICA_NEGOCIO, "costo")},
    }
    if registrar:
        for nombre, m in ev.items():
            for k in (C.METRICA_TECNICA, C.METRICA_NEGOCIO, "costo"):
                cliente.log_metric(challenger.run_id, f"eval_{nombre}_{k}", float(m[k]))
        cliente.log_metric(challenger.run_id, "eval_delta_p_at_3", float(regla["mejora_p_at_3"]))
        cliente.log_metric(challenger.run_id, "eval_delta_ap", -float(regla["caida_ap"]))
        cliente.log_metric(challenger.run_id, "eval_delta_costo", float(ev["challenger"]["costo"] - ev["champion"]["costo"]))
        cliente.set_tag(challenger.run_id, "decision_regla", regla["decision"])
        cliente.set_tag(challenger.run_id, "lote_comparacion", lote_eval)
        cliente.log_dict(challenger.run_id, json.loads(json.dumps(resultado, default=float)), "comparacion.json")
        cliente.set_model_version_tag(C.MODELO_REGISTRADO, str(challenger.version), "decision_regla", regla["decision"])
    return resultado


def imprimir_comparacion(r: dict) -> None:
    print(f"Lote {r['lote']}: {r['pares']} pares, {r['publicaciones']} publicaciones; umbral {r['umbral_decision']:.4f} "
          f"({r['umbral_nota']})")
    print(f"{'modelo':<26}{'AP':>9}{'p@3':>9}{'costo USD':>12}")
    for nombre in ("champion", "challenger"):
        m, v = r[nombre], r[f"{nombre}_version"]
        print(f"{nombre + ' v' + str(v):<26}{m['ap']:>9.4f}{m['p_at_3']:>9.4f}{m['costo']:>12,.0f}")
    print("Regla de promoción: " + "; ".join(r["regla"]["razones"]))
    print(f"RECOMENDACIÓN DE LA REGLA: {r['decision_regla'].upper()} (la decide una persona)")


# ---------------------------------------------------------------- decidir y rollback


def decidir(aprobar: bool, motivo: str) -> dict:
    """Aprobar mueve `champion` al challenger y guarda la versión anterior en el tag `champion_anterior` del
    modelo registrado. Rechazar deja el champion intacto. En ambos casos se quita el alias `challenger`
    (el candidato ya está resuelto; la versión queda en el registry con sus tags `decision_humana` y
    `motivo_decision`, y en su corrida) para que el siguiente ciclo no compare contra un candidato viejo."""
    if not motivo.strip():
        raise ValueError("La decisión necesita un motivo")
    tracking.configurar_mlflow()
    cliente = MlflowClient()
    champion, challenger = _version(cliente, C.ALIAS_CHAMPION), _version(cliente, C.ALIAS_CHALLENGER)
    if challenger is None:
        raise RuntimeError("No hay un challenger pendiente")
    decision = "aprobado" if aprobar else "rechazado"
    tags = {"decision_humana": decision, "motivo_decision": motivo, "fecha_decision": _ahora()}
    for k, v in tags.items():
        cliente.set_tag(challenger.run_id, k, v)
        cliente.set_model_version_tag(C.MODELO_REGISTRADO, str(challenger.version), k, v)
    if aprobar:
        if champion is not None:
            cliente.set_registered_model_tag(C.MODELO_REGISTRADO, TAG_CHAMPION_ANTERIOR, str(champion.version))
        cliente.set_registered_model_alias(C.MODELO_REGISTRADO, C.ALIAS_CHAMPION, challenger.version)
    cliente.delete_registered_model_alias(C.MODELO_REGISTRADO, C.ALIAS_CHALLENGER)
    actual = _version(cliente, C.ALIAS_CHAMPION)
    return {"decision": decision, "motivo": motivo, "version_challenger": int(challenger.version),
            "champion_version": int(actual.version),
            "champion_anterior": int(champion.version) if aprobar and champion is not None else None}


def rollback(a_version: int | None = None) -> dict:
    """Mueve `champion` a la versión anterior (tag `champion_anterior`) o a `a_version`, sin reentrenar ni
    reconstruir la imagen. Deja en el modelo registrado el tag `ultimo_rollback` (fecha, desde, a) y en
    `champion_anterior` la versión que se retiró (para deshacer el rollback con otro rollback)."""
    tracking.configurar_mlflow()
    cliente = MlflowClient()
    actual = _version(cliente, C.ALIAS_CHAMPION)
    if actual is None:
        raise RuntimeError("No hay champion")
    if a_version is None:
        previo = cliente.get_registered_model(C.MODELO_REGISTRADO).tags.get(TAG_CHAMPION_ANTERIOR)
        if previo is None:
            raise RuntimeError(f"No hay tag {TAG_CHAMPION_ANTERIOR}: indica --a-version")
        a_version = int(previo)
    if str(a_version) == str(actual.version):
        raise ValueError(f"La versión {a_version} ya es el champion")
    destino = cliente.get_model_version(C.MODELO_REGISTRADO, str(a_version))  # falla si no existe
    if destino.status != "READY":
        raise RuntimeError(f"La versión {a_version} no está READY ({destino.status})")
    cliente.set_registered_model_alias(C.MODELO_REGISTRADO, C.ALIAS_CHAMPION, destino.version)
    cliente.set_registered_model_tag(C.MODELO_REGISTRADO, TAG_CHAMPION_ANTERIOR, str(actual.version))
    cliente.set_registered_model_tag(
        C.MODELO_REGISTRADO, "ultimo_rollback",
        json.dumps({"fecha": _ahora(), "desde": int(actual.version), "a": int(destino.version)}))
    return {"desde": int(actual.version), "a": int(destino.version), "run_id": destino.run_id,
            "verificar": f"POST /recargar y GET /modelo: debe devolver version {destino.version}"}


# ---------------------------------------------------------------- CLI


def _salida(resultado: dict, kestra: bool) -> None:
    print(json.dumps(resultado, default=str, ensure_ascii=False))
    if kestra:  # Kestra lee estas variables como outputs.<tarea>.vars.<clave>
        planos = {k: (",".join(v) if isinstance(v, list) else v) for k, v in resultado.items()
                  if isinstance(v, (str, int, float, bool, list)) or v is None}
        print("::" + json.dumps({"outputs": planos}, default=str, ensure_ascii=False) + "::")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comun = argparse.ArgumentParser(add_help=False)
    comun.add_argument("--kestra", action="store_true", help="imprime también los outputs para Kestra")
    almacen_arg = argparse.ArgumentParser(add_help=False)
    almacen_arg.add_argument("--almacen", choices=["local", "snowflake"])
    sub = parser.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("entrenar", parents=[comun, almacen_arg])
    p.add_argument("--motivo", required=True)
    p.add_argument("--lote-disparo", required=True, choices=L.ORDEN_LOTES)
    p = sub.add_parser("comparar", parents=[comun, almacen_arg])
    p.add_argument("--lote", required=True, choices=L.ORDEN_LOTES)
    p.add_argument("--sin-registrar", action="store_true", help="solo imprime, sin escribir en la corrida")
    p = sub.add_parser("decidir", parents=[comun])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--aprobar", action="store_true")
    g.add_argument("--rechazar", action="store_true")
    p.add_argument("--motivo", required=True)
    p = sub.add_parser("rollback", parents=[comun])
    p.add_argument("--a-version", type=int)
    args = parser.parse_args(argv)

    if args.orden == "entrenar":
        resultado = entrenar(args.motivo, args.lote_disparo, _almacen(args.almacen))
    elif args.orden == "comparar":
        resultado = comparar(args.lote, _almacen(args.almacen), registrar=not args.sin_registrar)
        imprimir_comparacion(resultado)
    elif args.orden == "decidir":
        resultado = decidir(args.aprobar, args.motivo)
    else:
        resultado = rollback(args.a_version)
        print(resultado["verificar"])
    _salida(resultado, args.kestra)


if __name__ == "__main__":
    main()
