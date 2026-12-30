"""Evaluation on all processed subjects: indicators per condition vs SAM.

Run after ``python pipeline.py --subject all``::

    python evaluate.py --data-root data/WESAD

Two normalisations are compared, because they answer different questions:
- ``calibration``: z-scores against the first minutes of the session (what a
  live session can do) - the values already in indicators.csv;
- ``protocol``: z-scores against the WESAD baseline segment (offline upper
  bound, uses the protocol labels).

Three variants of the index are reported for each normalisation:
- ``all``: every window (the index may rest on temperature alone while the
  pulse is frozen);
- ``pulse``: only windows where the pulse gives a live HR;
- ``temp``: the skin-temperature term alone.

Writes ``outputs/results/``: condition_means.csv, results.json, conditions.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe import baseline, indices  # noqa: E402
from physiopipe.analysis import condition_means, condition_segments, windows_in_segments  # noqa: E402
from physiopipe.io.wesad import parse_quest  # noqa: E402

RAW = ["hr_bpm", "rmssd_ms", "temp_slope_c_per_min"]
Z = [f"{c}_z" for c in RAW]


def subject_table(folder: Path, quest_path: Path | None, window_ms: int) -> pd.DataFrame:
    ind = pd.read_csv(folder / "indicators.csv")
    events = pd.read_csv(folder / "events.csv")
    segs = condition_segments(events, int(ind["t_ms"].max()))
    cond = windows_in_segments(ind, segs, window_ms)

    # Protocol-mode normalisation: windows fully inside the baseline segment.
    prot = baseline.normalize_baseline(ind[["t_ms", *RAW]], RAW, mode="protocol", baseline_mask=(cond == "baseline").to_numpy())
    prot["arousal"] = indices.arousal_index(prot)
    ind_p = ind.copy()
    ind_p[Z + ["arousal"]] = prot[Z + ["arousal"]]

    # Variants by signal:
    #   all   - every live window (the index may rest on temperature alone
    #           while the pulse is frozen);
    #   pulse - only windows where the pulse gives a live HR;
    #   temp  - index from the skin-temperature term alone.
    pulse = ind["hr_bpm"].notna().to_numpy()
    cond_pulse = cond.where(pulse)
    temp_w = {"temp_slope_c_per_min_z": -1.0}
    ind_t, ind_pt = ind.copy(), ind_p.copy()
    ind_t["arousal"] = indices.arousal_index(ind, temp_w)
    ind_pt["arousal"] = indices.arousal_index(prot, temp_w)
    parts = [
        condition_means(ind, cond, RAW + Z + ["arousal"]).assign(norm="calibration", signal="all"),
        condition_means(ind_p, cond, Z + ["arousal"]).assign(norm="protocol", signal="all"),
        condition_means(ind, cond_pulse, Z + ["arousal"]).assign(norm="calibration", signal="pulse"),
        condition_means(ind_p, cond_pulse, Z + ["arousal"]).assign(norm="protocol", signal="pulse"),
        condition_means(ind_t, cond, ["arousal"]).assign(norm="calibration", signal="temp"),
        condition_means(ind_pt, cond, ["arousal"]).assign(norm="protocol", signal="temp"),
    ]
    # Coverage of the pulse per condition (share of windows with a live HR).
    cov = pd.DataFrame({"condition": cond, "pulse": pulse}).dropna(subset=["condition"]).groupby("condition")["pulse"].mean()
    out = pd.concat(parts, ignore_index=True).assign(subject=folder.name)
    out["pulse_coverage"] = out["condition"].map(cov)

    if quest_path is not None and quest_path.exists():
        sam = parse_quest(quest_path)["sam"].rename(columns={"valence": "sam_valence", "arousal": "sam_arousal"})
        out = out.merge(sam, on="condition", how="left")
    return out


def plot_conditions(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, accent = "#191919", "#666666", "#e6e6e6", "#257de0"
    order = ["baseline", "stress", "amusement", "meditation"]
    d = df[(df["norm"] == "protocol") & (df["signal"] == "all")].copy()
    d["cond4"] = d["condition"].str.replace(r"_\d$", "", regex=True)
    d = d.groupby(["subject", "cond4"])[["hr_bpm_z", "rmssd_ms_z", "arousal"]].mean().reset_index()
    panels = [("hr_bpm_z", "FC (z vs baseline)"), ("rmssd_ms_z", "RMSSD (z vs baseline)"), ("arousal", "Indice d'arousal")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
    x = np.arange(len(order))
    for ax, (col, title) in zip(axes, panels):
        wide = d.pivot(index="subject", columns="cond4", values=col).reindex(columns=order)
        for _, row in wide.iterrows():
            ax.plot(x, row.to_numpy(), color=ink2, alpha=0.25, lw=1, zorder=1)
            ax.scatter(x, row.to_numpy(), s=14, color=ink2, alpha=0.5, zorder=2, linewidths=0)
        med = wide.median()
        ax.scatter(x, med.to_numpy(), s=70, color=accent, zorder=3, edgecolors="white", linewidths=2)
        ax.set_xticks(x, order, color=ink)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=9)
        if col == "arousal":
            ax.axhline(0.5, color=ink2, lw=0.8, ls=":")
    fig.text(0.01, 0.01, f"Gris : un sujet (n = {d['subject'].nunique()}). Bleu : médiane. Normalisation : segment baseline WESAD.",
             color=ink2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", default="outputs/sessions")
    p.add_argument("--data-root", default="data/WESAD", help="for SX_quest.csv (SAM)")
    p.add_argument("--window", type=float, default=60.0)
    p.add_argument("--out", default="outputs/results")
    args = p.parse_args()

    folders = sorted(f for f in Path(args.sessions).iterdir() if (f / "indicators.csv").exists())
    if not folders:
        sys.exit("no indicators.csv found: run pipeline.py first")
    tables = [subject_table(f, Path(args.data_root) / f.name / f"{f.name}_quest.csv", int(args.window * 1000)) for f in folders]
    df = pd.concat(tables, ignore_index=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "condition_means.csv", index=False, float_format="%.4g")

    results = {}
    for norm in ("calibration", "protocol"):
        for sig in ("all", "pulse", "temp"):
            d = df[(df["norm"] == norm) & (df["signal"] == sig)].rename(columns={"arousal": "index_mean"})
            results[f"{norm}/{sig}"] = indices.evaluate_against_sam(d)
    cov = df[(df["norm"] == "calibration") & (df["signal"] == "all")].groupby("condition")["pulse_coverage"].median()
    results["pulse_coverage_median"] = cov.round(3).to_dict()
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot_conditions(df, out / "conditions.png")

    print(f"{len(folders)} subjects -> {out}")
    print("pulse coverage per condition (median over subjects): " + ", ".join(f"{k} {v:.0%}" for k, v in results["pulse_coverage_median"].items()))
    for norm, r in results.items():
        if norm == "pulse_coverage_median":
            continue
        b = r.get("baseline_vs_stress", {})
        line = f"[{norm:18s}] stress > baseline for {b.get('n_stress_higher', '?')}/{b.get('n_subjects', '?')} subjects, p = {b.get('p_value', float('nan')):.3g}"
        if "sam_arousal" in r:
            a = r["sam_arousal"]
            line += f" | SAM arousal: rho pooled {a['spearman_pooled']:.2f}, within {a['spearman_within']:.2f}"
        if "sam_valence" in r:
            line += f" | SAM valence: rho within {r['sam_valence']['spearman_within']:.2f}"
        print(line)


if __name__ == "__main__":
    main()
