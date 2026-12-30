"""Validate the wrist-PPG chain against the chest ECG, subject by subject.

    python validate.py --subject all
    python validate.py --subject S2,S10 --configs prominence,elgendi,elgendi-inv

For every subject and every chain configuration:

Beat level (whole session)
    sensitivity  share of ECG beats found by the PPG detector
    precision    share of PPG peaks that are real beats
    valid_prec   precision of the beats kept by the artifact mask
    lag_s        estimated pulse transit time (R wave -> PPG peak)

Window level (60 s windows, same grid as the pipeline)
    coverage     share of windows where the PPG chain outputs a live HR
    hr_mae       mean |HR_ppg - HR_ecg| on those windows (bpm)
    hr_within5   share of those windows with an error below 5 bpm
    rmssd_mae    mean |RMSSD_ppg - RMSSD_ecg| (ms)
    + HR error during baseline and during stress separately.

The ECG itself gives the ceiling for the condition test: how many subjects
show a higher HR in stress than in baseline (``ecg_stress_up``).

Writes outputs/validation/validation.csv and windows_<subject>.csv.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe import artifacts, hrv, peaks  # noqa: E402
from physiopipe.chain import ChainConfig, ppg_beats  # noqa: E402
from physiopipe.realtime import StreamingProcessor  # noqa: E402
from physiopipe.io.wesad import SUBJECTS, load_subject, session_from_dict  # noqa: E402
from physiopipe.reference import detect_r_peaks, match_beats  # noqa: E402
from physiopipe.synthetic import generate_session  # noqa: E402

PRESETS = {
    "prominence": ChainConfig(peak_method="prominence", sqi_threshold=None),
    "prominence-inv": ChainConfig(peak_method="prominence", invert=True, sqi_threshold=None),
    "elgendi": ChainConfig(peak_method="elgendi", sqi_threshold=None),
    "elgendi-inv": ChainConfig(peak_method="elgendi", invert=True, sqi_threshold=None),
    "slope": ChainConfig(peak_method="slope", sqi_threshold=None),
    **{f"slope-sqi{q:g}": ChainConfig(peak_method="slope", sqi_threshold=q) for q in (0.4, 0.5, 0.6, 0.7, 0.8)},
    "slope-sqi0.6-noacc": ChainConfig(peak_method="slope", sqi_threshold=0.6, use_acc=False),
}


def ecg_windows(session, window_s: float, step_s: float, t_end_s: float) -> tuple[np.ndarray, pd.DataFrame]:
    ecg = session.streams["ECG"]
    r = detect_r_peaks(ecg.values[:, 0], ecg.fs)
    t_ibi, ibi = peaks.ibi_from_peaks(r)
    w = hrv.compute_hrv(t_ibi, ibi, valid=artifacts.ibi_artifact_mask(ibi), window_s=window_s, step_s=step_s, t_end_s=t_end_s)
    return r, w


def validate_subject(session, configs: dict[str, ChainConfig], out_dir: Path, realtime: bool = False) -> list[dict]:
    bvp = session.streams["BVP"]
    cfg0 = next(iter(configs.values()))
    r, ref = ecg_windows(session, cfg0.window_s, cfg0.step_s, bvp.duration_s)
    labels = session.label_at(ref["t_ms"].to_numpy()) if session.labels is not None else np.zeros(len(ref), int)

    hr_b = np.nanmedian(ref["hr_bpm"][labels == 1]) if np.any(labels == 1) else np.nan
    hr_s = np.nanmedian(ref["hr_bpm"][labels == 2]) if np.any(labels == 2) else np.nan

    rows, win_tables = [], [ref[["t_ms", "hr_bpm", "rmssd_ms"]].rename(columns={"hr_bpm": "hr_ecg", "rmssd_ms": "rmssd_ecg"}).assign(label=labels)]
    for name, cfg in configs.items():
        peak_t, t_ibi, ibi, valid = ppg_beats(session, cfg)
        m_all = match_beats(r, peak_t)
        m_valid = match_beats(r, t_ibi[valid])

        w = hrv.compute_hrv(t_ibi, ibi, valid=valid, window_s=cfg.window_s, step_s=cfg.step_s, t_end_s=bvp.duration_s)
        live = (w["recent_valid_ratio"] >= 0.5).to_numpy() & np.isfinite(w["hr_bpm"].to_numpy())
        both = live & np.isfinite(ref["hr_bpm"].to_numpy())
        err = (w["hr_bpm"] - ref["hr_bpm"]).to_numpy()
        rerr = (w["rmssd_ms"] - ref["rmssd_ms"]).to_numpy()
        ok_r = both & np.isfinite(rerr)

        def mae(mask):
            return float(np.mean(np.abs(err[mask]))) if mask.any() else np.nan

        rows.append(
            {
                "subject": session.subject,
                "config": name,
                "n_ecg_beats": m_all["n_ref"],
                "sensitivity": m_all["sensitivity"],
                "precision": m_all["precision"],
                "valid_prec": m_valid["precision"],
                "valid_share": float(valid.mean()) if valid.size else np.nan,
                "lag_s": m_all["lag_s"],
                "lag_range_s": m_all["lag_range_s"],
                "coverage": float(both.sum() / max(np.isfinite(ref["hr_bpm"]).sum(), 1)),
                "hr_mae": mae(both),
                "hr_within5": float(np.mean(np.abs(err[both]) < 5)) if both.any() else np.nan,
                "hr_mae_baseline": mae(both & (labels == 1)),
                "hr_mae_stress": mae(both & (labels == 2)),
                "rmssd_mae": float(np.mean(np.abs(rerr[ok_r]))) if ok_r.any() else np.nan,
                "rmssd_ecg_median": float(np.nanmedian(ref["rmssd_ms"])),
                "ecg_hr_baseline": hr_b,
                "ecg_hr_stress": hr_s,
                "ecg_stress_up": bool(hr_s > hr_b) if np.isfinite(hr_b) and np.isfinite(hr_s) else None,
            }
        )
        win_tables.append(
            pd.DataFrame({f"hr_{name}": np.where(live, w["hr_bpm"], np.nan), f"rmssd_{name}": np.where(live, w["rmssd_ms"], np.nan)})
        )
    if realtime:
        rows.append(realtime_row(session, ref, labels, out_dir))
    pd.concat(win_tables, axis=1).to_csv(out_dir / f"windows_{session.subject}.csv", index=False, float_format="%.5g")
    return rows


def realtime_row(session, ref: pd.DataFrame, labels: np.ndarray, out_dir: Path) -> dict:
    """Window metrics of the real-time processor (default config) vs ECG."""
    from realtime_sim import replay

    cfg = ChainConfig()
    sp = StreamingProcessor(cfg)
    rows = []
    for t_end, blocks in replay(session, 250, 0):
        rows += sp.process_block(t_end, blocks)
    rt = pd.DataFrame(rows)
    m = ref[["t_ms", "hr_bpm", "rmssd_ms"]].merge(rt[["t_ms", "hr_bpm", "rmssd_ms", "recent_valid_ratio"]], on="t_ms", how="left", suffixes=("_ecg", ""))
    live = ((m["recent_valid_ratio"] >= 0.5) & m["hr_bpm"].notna()).to_numpy()
    both = live & m["hr_bpm_ecg"].notna().to_numpy()
    err = (m["hr_bpm"] - m["hr_bpm_ecg"]).to_numpy()
    rerr = (m["rmssd_ms"] - m["rmssd_ms_ecg"]).to_numpy()
    lab = labels[: len(m)]

    def mae(mask):
        return float(np.mean(np.abs(err[mask]))) if mask.any() else np.nan

    ok_r = both & np.isfinite(rerr)
    return {
        "subject": session.subject,
        "config": f"{cfg.name}-realtime",
        "coverage": float(both.sum() / max(m["hr_bpm_ecg"].notna().sum(), 1)),
        "hr_mae": mae(both),
        "hr_within5": float(np.mean(np.abs(err[both]) < 5)) if both.any() else np.nan,
        "hr_mae_baseline": mae(both & (lab == 1)),
        "hr_mae_stress": mae(both & (lab == 2)),
        "rmssd_mae": float(np.mean(np.abs(rerr[ok_r]))) if ok_r.any() else np.nan,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/WESAD")
    p.add_argument("--subject", default="all", help="SX, S2,S3,... or all")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--configs", default="prominence,elgendi-inv,slope,slope-sqi0.4,slope-sqi0.5,slope-sqi0.6,slope-sqi0.7,slope-sqi0.8,slope-sqi0.6-noacc",
                   help=f"among {', '.join(PRESETS)}")
    p.add_argument("--out", default="outputs/validation")
    p.add_argument("--realtime", action="store_true", help="also evaluate the real-time processor (default config)")
    args = p.parse_args()

    configs = {c: PRESETS[c] for c in args.configs.split(",")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        sessions = [lambda: session_from_dict(generate_session()[0], ecg=True)]
    else:
        root = Path(args.data_root)
        names = [s for s in SUBJECTS if (root / s).exists()] if args.subject == "all" else args.subject.split(",")
        sessions = [lambda s=s: load_subject(root, s, ecg=True) for s in names]

    rows = []
    for make in sessions:
        t0 = time.perf_counter()
        sess = make()
        new = validate_subject(sess, configs, out, realtime=args.realtime)
        rows += new
        best = max([r for r in new if "sensitivity" in r], key=lambda r: (r["hr_within5"] if r["hr_within5"] == r["hr_within5"] else -1))
        print(f"[{sess.subject}] best {best['config']}: sens {best['sensitivity']:.2f}, prec {best['precision']:.2f}, "
              f"HR MAE {best['hr_mae']:.1f} bpm, coverage {best['coverage']:.2f} ({time.perf_counter() - t0:.0f} s)")
        del sess

    df = pd.DataFrame(rows)
    df.to_csv(out / "validation.csv", index=False, float_format="%.4g")
    cols = ["sensitivity", "precision", "valid_prec", "coverage", "hr_mae", "hr_within5", "hr_mae_baseline", "hr_mae_stress", "rmssd_mae", "lag_range_s"]
    print("\nMedian over subjects:")
    print(df.groupby("config")[cols].median().round(3).to_string())
    ups = df.drop_duplicates("subject")["ecg_stress_up"].dropna()
    print(f"\nECG ceiling: HR stress > baseline for {int(ups.sum())}/{len(ups)} subjects. "
          f"ECG RMSSD median: {df.drop_duplicates('subject')['rmssd_ecg_median'].median():.0f} ms")
    print(f"-> {out / 'validation.csv'}")


if __name__ == "__main__":
    main()
