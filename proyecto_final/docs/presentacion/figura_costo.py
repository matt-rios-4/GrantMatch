"""Figura oscura del costo por lote (misma serie que docs/figuras/09_costo_por_lote.png)."""
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
d = {}
for r in csv.DictReader(open(src)):
    d.setdefault(r["politica"], {})[r["lote_id"]] = float(r["costo_usd"])
lotes = sorted(d["modelo"])
x = range(len(lotes))
fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=220)
bg = "#0A1520"; fig.patch.set_facecolor(bg); ax.set_facecolor("#122232")
for k, c, lab, ls in [("nada", "#7D8FA1", "No hacer nada", "--"), ("regla", "#FF9E45", "Regla actual", "-"), ("modelo", "#00E5D0", "Con el modelo", "-")]:
    ax.plot(x, [d[k][l] / 1000 for l in lotes], ls, color=c, lw=2.2 if k == "modelo" else 1.8, marker="o", ms=4, label=lab)
ax.axvline(12, color="#FF5C57", lw=1, ls=":")
ax.text(11.85, 78, "lote con datos\nalterados a propósito", color="#FF5C57", fontsize=8, ha="right", va="top")
ax.set_xticks(list(x)); ax.set_xticklabels([l.replace("2025-", "") for l in lotes], color="#E6EDF3", fontsize=8)
ax.tick_params(colors="#E6EDF3", labelsize=8)
ax.set_ylabel("costo del error (miles de USD)", color="#E6EDF3", fontsize=9)
ax.set_xlabel("lote mensual de 2025 (simulado)", color="#E6EDF3", fontsize=9)
ax.set_ylim(0, 100); ax.grid(color="#1E3448", lw=0.6)
for s in ax.spines.values(): s.set_color("#1E3448")
leg = ax.legend(loc="upper right", fontsize=8, facecolor="#0A1520", edgecolor="#1E3448", labelcolor="#E6EDF3", bbox_to_anchor=(0.80, 1.0))
fig.tight_layout(); fig.savefig(out, facecolor=bg)
