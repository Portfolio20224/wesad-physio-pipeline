"""Two 16:9 figures for the demo video: the wrist HR collapsing during stress (S2).

    python validate.py --subject S2 --configs prominence,slope-sqi0.6
    python scripts/plot_video_s2.py [--dir outputs/validation] [--start 28 --end 58]

video_1_probleme.png : ECG vs initial chain.
video_2_correction.png : the same + the final chain (gaps = frozen).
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
ECG, BAD, GOOD, BAND = "#191919", "#d9534f", "#257de0", "#fde3d6"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs/validation")
    p.add_argument("--subject", default="S2")
    p.add_argument("--start", type=float, default=28.0)
    p.add_argument("--end", type=float, default=58.0)
    args = p.parse_args()
    d = pd.read_csv(Path(args.dir) / f"windows_{args.subject}.csv")
    d["t"] = d["t_ms"] / 60000
    d = d[(d["t"] >= args.start) & (d["t"] <= args.end)]
    stress = d.loc[d["label"] == 2, "t"]
    s0, s1 = stress.min(), stress.max()
    in_s = d["t"].between(s0, s1)
    low = d.loc[in_s, "hr_prominence"].idxmin()
    t_low, hr_low, ecg_low = d.loc[low, "t"], d.loc[low, "hr_prominence"], d.loc[low, "hr_ecg"]
    ecg_med = d.loc[in_s, "hr_ecg"].median()
    final = d["hr_slope-sqi0.6"]
    frozen_share = final[in_s].isna().mean()

    for step in (1, 2):
        fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
        ax.axvspan(s0, s1, color=BAND, lw=0, zorder=0)
        ax.text((s0 + s1) / 2, 107, "tâche de stress (TSST)", ha="center", fontsize=20, color=INK2)
        ax.plot(d["t"], d["hr_ecg"], color=ECG, lw=3, label="ECG du thorax (référence)", zorder=3)
        ax.plot(d["t"], d["hr_prominence"], color=BAD, lw=3, alpha=0.9 if step == 1 else 0.35, label="poignet, chaîne initiale", zorder=2)
        if step == 1:
            ax.annotate(f"poignet : {hr_low:.0f} bpm\nECG : {ecg_low:.0f} bpm", xy=(t_low, hr_low), xytext=(t_low + 3.5, 52),
                        fontsize=20, color=INK, arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5))
            title = f"Pendant le stress, le pouls du poignet s'effondre ; l'ECG, lui, reste autour de {ecg_med:.0f} bpm"
        else:
            ax.plot(d["t"], final, color=GOOD, lw=4, label="poignet, chaîne finale", zorder=4)
            msg = "pendant tout le stress" if frozen_share > 0.99 else f"{frozen_share:.0%} du stress"
            ax.text((s0 + s1) / 2, 96, f"chaîne finale : gelée {msg},\nau lieu d'une valeur fausse",
                    ha="center", fontsize=20, color=GOOD)
            title = "La chaîne finale suit l'ECG, et se tait quand le pouls est illisible"
        ax.set_title(title, loc="left", fontsize=24, color=INK, pad=20)
        ax.set_ylim(45, 112)
        ax.set_xlim(args.start, args.end)
        ax.set_xlabel("temps de session (min)", fontsize=18, color=INK2)
        ax.set_ylabel("fréquence cardiaque (bpm)", fontsize=18, color=INK2)
        ax.tick_params(labelsize=16, colors=INK2)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.legend(frameon=False, fontsize=18, loc="upper left", labelcolor=INK)
        fig.text(0.01, 0.01, f"WESAD, participant {args.subject} · FC par fenêtres de 60 s", fontsize=14, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        out = Path(args.dir) / f"video_{step}_{'probleme' if step == 1 else 'correction'}.png"
        fig.savefig(out)
        print(out)


if __name__ == "__main__":
    main()
