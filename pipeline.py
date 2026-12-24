"""Offline processing chain, end to end.

Examples
--------
    python pipeline.py --synthetic                 # no data needed
    python pipeline.py --subject S2                # one WESAD subject
    python pipeline.py --subject all               # the 15 subjects

Output: ``outputs/sessions/<subject>/`` in the session format described in
docs/session_format.md (one CSV per sensor, events.csv, indicators.csv).

Steps not implemented yet are reported and skipped, so the chain always
runs as far as it can.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe import artifacts, baseline, filtering, hrv, indices, peaks, temperature  # noqa: E402
from physiopipe.io.wesad import SUBJECTS, Session, load_subject, session_from_dict  # noqa: E402
from physiopipe.recording import write_indicators, write_session  # noqa: E402
from physiopipe.synthetic import generate_session  # noqa: E402


def process_session(session: Session, window_s: float, step_s: float) -> pd.DataFrame:
    """Run every processing step on one session and return the indicator table."""
    bvp = session.streams["BVP"]
    acc = session.streams["ACC"]
    temp = session.streams["TEMP"]

    x = filtering.filter_ppg(bvp.values[:, 0], bvp.fs)
    peak_t = peaks.detect_peaks(x, bvp.fs)
    t_ibi, ibi = peaks.ibi_from_peaks(peak_t)
    valid = artifacts.artifact_mask(ibi, t_ibi, acc=acc.values, acc_fs=acc.fs)

    feats = hrv.compute_hrv(t_ibi, ibi, valid=valid, window_s=window_s, step_s=step_s, t_end_s=bvp.duration_s)
    tfeats = temperature.compute_temp_features(temp.t_ms / 1000.0, temp.values[:, 0], window_s, step_s)
    feats = feats.merge(tfeats, on="t_ms", how="left")

    feats = artifacts.freeze(feats, ["hr_bpm", "rmssd_ms", "hf_ms2"], valid=feats["valid_ratio"].to_numpy() > 0.8)
    feats = baseline.normalize_baseline(feats, ["hr_bpm", "rmssd_ms", "temp_slope_c_per_min"], mode="calibration")
    feats["arousal"] = indices.arousal_index(feats)
    if session.labels is not None:
        feats["label"] = session.label_at(feats["t_ms"].to_numpy())
    return feats


def run_one(session: Session, out_root: Path, window_s: float, step_s: float) -> None:
    t0 = time.perf_counter()
    folder = write_session(session, out_root)
    print(f"[{session.subject}] raw streams + events -> {folder}")
    try:
        feats = process_session(session, window_s, step_s)
    except NotImplementedError as exc:
        print(f"[{session.subject}] stopped at a step not implemented yet: {exc}")
        return
    path = write_indicators(feats, folder)
    print(f"[{session.subject}] {len(feats)} windows -> {path} ({time.perf_counter() - t0:.1f} s)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/WESAD", help="folder containing S2/, S3/, ...")
    p.add_argument("--subject", default="S2", help="SX or 'all'")
    p.add_argument("--synthetic", action="store_true", help="use a generated session instead of WESAD")
    p.add_argument("--out", default="outputs/sessions")
    p.add_argument("--window", type=float, default=60.0, help="window length (s)")
    p.add_argument("--step", type=float, default=5.0, help="window step (s)")
    args = p.parse_args()

    out = Path(args.out)
    if args.synthetic:
        data, _ = generate_session()
        run_one(session_from_dict(data), out, args.window, args.step)
        return

    subjects = SUBJECTS if args.subject == "all" else [args.subject]
    for s in subjects:
        run_one(load_subject(args.data_root, s), out, args.window, args.step)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
