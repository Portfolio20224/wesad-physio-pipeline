"""Coverage vs accuracy of the PPG chain, from validate.py's output.

    python scripts/plot_tradeoff.py [outputs/validation/validation.csv]

One point per configuration (median over subjects): how often the chain
outputs a value (coverage) against its HR and RMSSD error vs the ECG.
The slope-sqi* configurations form the trade-off curve set by the
beat-quality threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, ACCENT, OTHER = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"

path = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/validation/validation.csv")
df = pd.read_csv(path)
med = df.groupby("config")[["coverage", "hr_mae", "rmssd_mae", "hr_mae_stress"]].median()
n = df["subject"].nunique()
curve = med[med.index.str.fullmatch(r"slope(-sqi[\d.]+)?")].sort_values("coverage", ascending=False)
med = med.drop([c for c in med.index if c.endswith("-noacc")])
others = med.drop(curve.index)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
for ax, col, title in zip(axes, ["hr_mae", "rmssd_mae"], ["Erreur FC vs ECG (bpm)", "Erreur RMSSD vs ECG (ms)"]):
    ax.plot(curve["coverage"] * 100, curve[col], color=ACCENT, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
    for i, (name, r) in enumerate(curve.iterrows()):
        lab = "sans indice" if name == "slope" else "≥ " + name.split("sqi")[1]
        off = (0, 9) if i % 2 == 0 else (0, -15)
        ax.annotate(lab, (r["coverage"] * 100, r[col]), textcoords="offset points", xytext=off, ha="center", fontsize=8, color=INK2)
    ax.scatter(others["coverage"] * 100, others[col], color=OTHER, s=40, zorder=3, edgecolors="white", linewidths=1.5)
    for name, r in others.iterrows():
        ax.annotate(name, (r["coverage"] * 100, r[col]), textcoords="offset points", xytext=(-8, 4), ha="right", fontsize=8, color=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel("Couverture : fenêtres où la chaîne sort une valeur (%)", color=INK2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
fig.text(0.01, 0.01, f"Médianes sur {n} sujets. Bleu : détecteur de pente, étiqueté par son seuil de qualité des battements. Orange : autres détecteurs, sans indice de qualité.",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
out = path.parent / "tradeoff.png"
fig.savefig(out)
print(out)
