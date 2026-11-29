"""Tablas del memo, generadas desde docs/*.csv y docs/*.json (sin cifras escritas a mano)."""
import json, re
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parent.parent

def fm(x):
    return f"{int(x):,}".replace(",", "\u00a0")

def es(c):
    c = str(c)
    return c if c.startswith("`") else re.sub(r"(?<=\d)\.(?=\d)", ",", c)

def md(df):
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    df = df.map(es)
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)

def candidatos():
    d = pd.read_csv(D / "resultados_candidatos.csv")
    orden = {"baseline": 0, "candidato": 1, "ablacion": 2}
    d["o"] = d["fase"].map(orden)
    d = d.sort_values(["o"], kind="stable")
    r = pd.DataFrame({
        "Modelo": d["modelo"].map(lambda s: f"`{s}`"),
        "Familia / fase": d["familia"] + " / " + d["fase"],
        "AP train": d["AP train"].map(lambda x: f"{x:.4f}"),
        "AP CV (media ± std)": d["AP CV (media ± std)"],
        "Brecha": d["brecha AP (train - CV)"].map(lambda x: f"{x:+.3f}"),
        "p@3 CV": d["p@3 CV (media ± std)"],
        "LR": d["learning rate"],
        "s fit": d["segundos (fit en la submuestra)"].map(lambda x: f"{x:.1f}"),
        "s CV": d["segundos (CV de 5 pliegues)"].map(lambda x: f"{x:.0f}"),
        "Diagnóstico": d["diagnostico"],
    })
    return md(r)

def tuning():
    j = json.load(open(D / "tuning_mejores.json"))["modelos"]
    t = pd.read_csv(D / "resultados_tuning.csv")
    filas = []
    for m, v in j.items():
        g = t[t.modelo == m]
        df, me = v["default"], v["metricas"]
        filas.append({
            "Modelo": f"`{m}`", "Configs": len(g),
            "AP default": f"{df['cv_ap_mean']:.4f} ± {df['cv_ap_std']:.4f}",
            "AP mejor": f"{me['cv_ap_mean']:.4f} ± {me['cv_ap_std']:.4f}",
            "Δ AP": f"{v['delta_ap']:+.4f}", "Umbral (máx std)": f"{v['umbral_ap']:.4f}",
            "Veredicto AP": f"**{v['veredicto_ap']}**" if v['veredicto_ap']=="mejora" else v['veredicto_ap'],
            "Δ p@3": f"{v['delta_p3']:+.4f}",
            "AP mediana / mín. de las 30": f"{g.cv_ap_mean.median():.4f} / {g.cv_ap_mean.min():.4f}",
            "Brecha def. → tun.": f"{df['brecha_ap']:.3f} → {me['brecha_ap']:.3f}",
            "s fit def. → tun.": f"{df['segundos_entrenamiento']:.1f} → {me['segundos_entrenamiento']:.1f}",
            "Run padre": f"`{v['padre_run_id'][:8]}`",
        })
    return md(pd.DataFrame(filas))

def mejores_hp():
    j = json.load(open(D / "tuning_mejores.json"))["modelos"]
    filas = []
    for m, v in j.items():
        hp = ", ".join(f"{k}={(round(x,5) if isinstance(x,float) else x)}" for k, x in v["hiperparametros"].items())
        filas.append({"Modelo": f"`{m}`", "Config. ganadora": v["config"], "Hiperparámetros": hp})
    return md(pd.DataFrame(filas))

def espacios():
    d = pd.read_csv(D / "espacios_tuning.csv")
    d["modelo"] = d["modelo"].map(lambda s: f"`{s}`")
    return md(d.rename(columns={"modelo": "Modelo", "hiperparámetro": "Hiperparámetro", "rango": "Rango", "escala": "Escala"}))

def espacios_compacto():
    d = pd.read_csv(D / "espacios_tuning.csv")
    filas = []
    for m, g in d.groupby("modelo", sort=False):
        txt = "; ".join(f"{r['hiperparámetro']} {r['rango']} ({r['escala']})" for _, r in g.iterrows())
        filas.append({"Modelo": f"`{m}`", "Espacio (30 configuraciones por muestreo aleatorio, semilla 42)": txt})
    return md(pd.DataFrame(filas))

def pliegues():
    d = pd.read_csv(D / "comparacion_ganador_segundo_pliegues.csv")
    f = lambda x: f"{x:.4f}"
    r = pd.DataFrame({"Métrica": d["métrica"], "Modelo": d["modelo"].map(lambda s: f"`{s}`"),
                      "Media ± std": [f"{a:.4f} ± {b:.4f}" for a, b in zip(d["media"], d["std"])]})
    for i in range(5):
        r[f"P{i}"] = d[f"pliegue {i}"].map(f)
    return md(r)

def politicas():
    d = pd.read_csv(D / "politicas_test.csv")
    d = d[d.modelo == "hist_gradient_boosting"]
    r = pd.DataFrame({
        "Política (HGB, test 2025)": d["política"],
        "Alertas/pub.": d["alertas/publicación"].map(lambda x: f"{x:.1f}"),
        "Precisión": d["precisión"].map(lambda x: f"{x:.3f}"),
        "Recall": d["recall"].map(lambda x: f"{x:.3f}"),
        "FN": d["FN"].map(lambda x: fm(x)), "FP": d["FP"].map(lambda x: fm(x)),
        "Costo test (USD)": d["costo test (USD)"].map(lambda x: fm(x)),
        "USD/pub.": d["costo/publicación (USD)"].map(lambda x: f"{x:.1f}"),
    })
    return md(r)

def sensibilidad():
    d = pd.read_csv(D / "sensibilidad_costos.csv")
    d = d[d.modelo == "hist_gradient_boosting"]
    r = pd.DataFrame({"FN:FP": d["ratio_fn_fp"].map(lambda x: f"{x:g}:1"),
                      "Umbral": d["umbral_oof"].map(lambda x: f"{x:.3f}"),
                      "Recall": d["recall_umbral"].map(lambda x: f"{x:.2f}"),
                      "Precisión": d["precision_umbral"].map(lambda x: f"{x:.2f}"),
                      "Costo umbral": d["costo_umbral"].map(lambda x: fm(x)),
                      "Costo top-3": d["costo_top3"].map(lambda x: fm(x)),
                      "Sin alertas": d["costo_no_alertar"].map(lambda x: fm(x)),
                      "Alertar todo": d["costo_alertar_todo"].map(lambda x: fm(x))})
    return md(r)

def llm():
    d = pd.read_csv(D / "llm_vs_modelos_mismas_filas.csv")
    r = pd.DataFrame({"Modelo": d["modelo"].map(lambda s: f"`{s}`"), "Familia": d["familia"],
                      "AP": d["ap"].map(lambda x: f"{x:.4f}"), "p@3": d["p_at_3"].map(lambda x: f"{x:.4f}"),
                      "Costo (USD, 300 pub.)": d["costo_usd"].map(lambda x: f"{x:.3f}")})
    return md(r)

def permutacion():
    d = pd.read_csv(D / "importancia_permutacion.csv")
    out = []
    for m in ["hist_gradient_boosting", "lightgbm"]:
        g = d[d.modelo == m].head(4)
        out.append(f"`{m}`: " + ", ".join(f"{a} ({b:.3f})" for a, b in zip(g.feature, g.caida_ap_mean)))
    return "; ".join(out)

TABLAS = {"TABLA_CANDIDATOS": candidatos, "TABLA_TUNING": tuning, "TABLA_MEJORES_HP": mejores_hp,
          "TABLA_ESPACIOS": espacios, "TABLA_ESPACIOS_COMPACTO": espacios_compacto,
          "TABLA_PLIEGUES": pliegues, "TABLA_POLITICAS": politicas, "TABLA_SENSIBILIDAD": sensibilidad,
          "TABLA_LLM": llm, "TEXTO_PERMUTACION": permutacion}
