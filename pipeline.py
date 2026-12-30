"""Offline processing chain, end to end.

Examples
--------
    python pipeline.py --synthetic                 # no data needed
    python pipeline.py --subject S2                # one WESAD subject
    python pipeline.py --subject all               # the 15 subjects

Output: ``outputs/sessions/<subject>/`` in the session format described in
docs/session_format.md (one CSV per sensor, events.csv, indicators.csv).

Also writes beats.csv (t_ms, ibi_ms, valid) for checking the detection.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe.chain import ChainConfig, process_session  # noqa: E402,F401
from physiopipe.io.wesad import SUBJECTS, Session, load_subject, session_from_dict  # noqa: E402
from physiopipe.recording import write_indicators, write_session  # noqa: E402
from physiopipe.synthetic import generate_session  # noqa: E402


def run_one(session: Session, out_root: Path, args) -> None:
    t0 = time.perf_counter()
    folder = write_session(session, out_root)
    try:
        cfg = ChainConfig(
            peak_method=args.peak_method,
            invert=args.invert,
            use_acc=not args.no_acc,
            acc_threshold_g=args.acc_threshold,
            sqi_threshold=args.sqi if args.sqi >= 0 else None,
            window_s=args.window,
            step_s=args.step,
            calibration_s=args.calib,
            calibration_start_s=args.calib_start,
        )
        feats, beats = process_session(session, cfg)
    except NotImplementedError as exc:
        print(f"[{session.subject}] stopped at a step not implemented yet: {exc}")
        return
    beats.to_csv(folder / "beats.csv", index=False, float_format="%.6g")
    write_indicators(feats, folder)
    q = feats["valid_ratio"].mean()
    fr = feats["frozen"].mean()
    print(
        f"[{session.subject}] {len(beats)} beats ({(1 - beats['valid'].mean()) * 100:.1f} % rejected), "
        f"{len(feats)} windows, mean quality {q:.2f}, frozen {fr * 100:.1f} % -> {folder} "
        f"({time.perf_counter() - t0:.1f} s)"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/WESAD", help="folder containing S2/, S3/, ...")
    p.add_argument("--subject", default="S2", help="SX, S2,S3,... or 'all' (every subject found in --data-root)")
    p.add_argument("--synthetic", action="store_true", help="use a generated session instead of WESAD")
    p.add_argument("--out", default="outputs/sessions")
    p.add_argument("--window", type=float, default=60.0, help="window length (s)")
    p.add_argument("--step", type=float, default=5.0, help="window step (s)")
    p.add_argument("--calib", type=float, default=120.0, help="calibration length (s)")
    p.add_argument("--calib-start", type=float, default=0.0, help="calibration start (s)")
    p.add_argument("--peak-method", default="slope", choices=["slope", "prominence", "elgendi"])
    p.add_argument("--sqi", type=float, default=0.6, help="beat-shape quality threshold (0-1); negative = off")
    p.add_argument("--invert", action="store_true", help="flip the BVP sign before peak detection")
    p.add_argument("--no-acc", action="store_true", help="no accelerometer criterion in the artifact mask")
    p.add_argument("--acc-threshold", type=float, default=0.1, help="wrist motion threshold (g, moving std)")
    args = p.parse_args()

    out = Path(args.out)
    if args.synthetic:
        data, _ = generate_session()
        run_one(session_from_dict(data), out, args)
        return

    if args.subject == "all":
        root = Path(args.data_root)
        def found(f: Path) -> bool:
            return (f / f"{f.name}.pkl").exists() or (f / f"{f.name}.npz").exists()

        subjects = [s for s in SUBJECTS if found(root / s)] or sorted(f.name for f in root.iterdir() if found(f))
    else:
        subjects = args.subject.split(",")
    for s in subjects:
        run_one(load_subject(args.data_root, s), out, args)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
