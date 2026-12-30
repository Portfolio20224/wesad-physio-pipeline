"""Control figure of one processed session.

    python scripts/plot_session.py outputs/sessions/S2 [--zoom 600]

Top: 20 s of filtered BVP with the detected beats (valid / rejected).
Below: HR, RMSSD and arousal over the session, protocol conditions as bands,
frozen windows hatched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiopipe.analysis import condition_segments  # noqa: E402
from physiopipe.filtering import filter_ppg  # noqa: E402

INK, INK2, GRID, ACCENT, MUTED = "#191919", "#666666", "#e6e6e6", "#257de0", "#b3b3b3"
BAND = {"baseline": "#f2f2f2", "stress": "#fde3d6", "amusement": "#d9f3ec", "meditation": "#e6e0fb"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("session")
    p.add_argument("--zoom", type=float, default=None, help="start (s) of the 20 s BVP excerpt; default: first frozen window")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    folder = Path(args.session)

    bvp = pd.read_csv(folder / "BVP.csv")
    beats = pd.read_csv(folder / "beats.csv")
    ind = pd.read_csv(folder / "indicators.csv")
    events = pd.read_csv(folder / "events.csv")
    segs = condition_segments(events, int(ind["t_ms"].max()))
    t_ind = ind["t_ms"] / 60000.0

    frozen_t = ind.loc[ind["frozen"] == 1, "t_ms"]
    z0 = args.zoom if args.zoom is not None else (frozen_t.iloc[0] / 1000 - 12 if len(frozen_t) else 120.0)
    z0 = max(z0, 0.0)

    fig = plt.figure(figsize=(12, 8.5), dpi=150)
    gs = fig.add_gridspec(4, 1, height_ratios=[1.1, 1, 1, 1], hspace=0.45)
    ax0 = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[i]) for i in (1, 2, 3)]
    for a in axes[1:]:
        a.sharex(axes[0])

    # --- BVP excerpt ---------------------------------------------------------
    y = filter_ppg(bvp["bvp"].to_numpy(), 64.0, 0.5, 8.0)
    tb = bvp["t_ms"].to_numpy() / 1000.0
    m = (tb >= z0) & (tb < z0 + 20)
    ax0.plot(tb[m], y[m], color=INK2, lw=0.8)
    bm = beats[(beats["t_ms"] / 1000 >= z0) & (beats["t_ms"] / 1000 < z0 + 20)]
    yb = np.interp(bm["t_ms"] / 1000, tb, y)
    ok = bm["valid"] == 1
    ax0.scatter(bm.loc[ok, "t_ms"] / 1000, yb[ok.to_numpy()], s=28, color=ACCENT, zorder=3, edgecolors="white", linewidths=1.5, label="battement valide (pente max.)")
    ax0.scatter(bm.loc[~ok, "t_ms"] / 1000, yb[~ok.to_numpy()], s=28, color=INK, marker="x", zorder=3, linewidths=1.2, label="rejeté (artefact)")
    ax0.set_title(f"{folder.name} · BVP filtré (0,5–8 Hz), {z0:.0f}–{z0 + 20:.0f} s", color=INK, fontsize=10, loc="left", pad=8)
    ax0.set_xlabel("temps (s)", color=INK2, fontsize=8)
    ax0.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, labelcolor=INK)
    style(ax0)

    # --- Indicators over the session ----------------------------------------
    panels = [("hr_bpm", "FC (bpm)"), ("rmssd_ms", "RMSSD (ms)"), ("arousal", "Indice d'arousal (0–1)")]
    for ax, (col, title) in zip(axes, panels):
        for _, s in segs.iterrows():
            key = s["condition"].split("_")[0]
            ax.axvspan(s["start_ms"] / 60000, s["end_ms"] / 60000, color=BAND.get(key, "#f2f2f2"), lw=0, zorder=0)
        ax.plot(t_ind, ind[col], color=ACCENT, lw=2, zorder=2)
        for t in frozen_t:
            ax.axvspan((t - 2500) / 60000, (t + 2500) / 60000, facecolor="none", edgecolor=INK2, hatch="////", lw=0, zorder=1)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style(ax)
    axes[2].axhline(0.5, color=INK2, lw=0.8, ls=":")
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("temps (min)", color=INK2, fontsize=8)
    ymax = axes[0].get_ylim()[1]
    for _, s in segs.iterrows():
        axes[0].text((s["start_ms"] + s["end_ms"]) / 120000, ymax, s["condition"].replace("_", " "), ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.text(0.01, 0.005, "Bandes : conditions du protocole. Hachures : FC et RMSSD gelées (qualité du PPG insuffisante) ; l'arousal y repose alors sur la température seule.", color=INK2, fontsize=8)

    out = Path(args.out) if args.out else folder / "session.png"
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
