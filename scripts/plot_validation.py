"""HR from the wrist PPG vs HR from the chest ECG, for one subject.

    python scripts/plot_validation.py S2 [--configs prominence,elgendi]

Reads outputs/validation/windows_SX.csv (written by validate.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
BAND = {1: ("baseline", "#f2f2f2"), 2: ("stress", "#fde3d6"), 3: ("amusement", "#d9f3ec"), 4: ("méditation", "#e6e0fb")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("subject")
    p.add_argument("--dir", default="outputs/validation")
    p.add_argument("--configs", default=None, help="default: every config in the file (max 3)")
    args = p.parse_args()
    df = pd.read_csv(Path(args.dir) / f"windows_{args.subject}.csv")
    configs = args.configs.split(",") if args.configs else [c[3:] for c in df.columns if c.startswith("hr_") and c != "hr_ecg"]
    configs = configs[:3]
    t = df["t_ms"] / 60000

    fig, axes = plt.subplots(len(configs) + 1, 1, figsize=(12, 2.4 * (len(configs) + 1)), dpi=150,
                             gridspec_kw={"height_ratios": [1.4] * len(configs) + [1.2]})
    for ax, cfg, color in zip(axes, configs, SERIES):
        lab = df["label"].to_numpy()
        change = np.flatnonzero(np.diff(lab)) + 1
        for a, b in zip(np.r_[0, change], np.r_[change, len(lab)]):
            if lab[a] in BAND:
                ax.axvspan(t.iloc[a], t.iloc[b - 1], color=BAND[lab[a]][1], lw=0, zorder=0)
        ax.plot(t, df["hr_ecg"], color=INK, lw=1.2, label="ECG (référence)", zorder=2)
        ax.plot(t, df[f"hr_{cfg}"], color=color, lw=1.6, label=f"PPG · {cfg}", zorder=3)
        err = np.nanmean(np.abs(df[f"hr_{cfg}"] - df["hr_ecg"]))
        cov = np.mean(np.isfinite(df[f"hr_{cfg}"]))
        ax.set_title(f"{args.subject} · FC (bpm) · {cfg} · erreur moyenne {err:.1f} bpm, couverture {cov:.0%}", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, labelcolor=INK)
    ax = axes[-1]
    for cfg, color in zip(configs, SERIES):
        e = (df[f"hr_{cfg}"] - df["hr_ecg"]).dropna()
        ax.hist(e.clip(-40, 40), bins=np.arange(-40, 41, 2), color=color, alpha=0.55, label=cfg)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title("Erreur FC PPG − ECG (bpm, bornée à ±40)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=8)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
    for a in axes[:-1]:
        a.set_xlabel("temps (min)", color=INK2, fontsize=8)
    fig.tight_layout()
    out = Path(args.dir) / f"validation_{args.subject}.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
