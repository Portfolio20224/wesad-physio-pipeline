"""Light export of WESAD subjects: what the PPG chain and its ECG validation need.

    python scripts/export_subset.py --subject S2,S10 --out data/export

Writes data/export/SX/SX.npz (wrist BVP/ACC/TEMP/EDA, chest ECG in float32,
labels in int8, compressed: ~15-25 MB instead of ~1 GB) and copies
SX_quest.csv. The export loads like the original:

    python validate.py --data-root data/export --subject S2

WESAD is for scientific, non-commercial use: do not publish these files.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiopipe.io.wesad import load_pkl  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/WESAD")
    p.add_argument("--subject", required=True, help="S2 or S2,S10,...")
    p.add_argument("--out", default="data/export")
    args = p.parse_args()

    for s in args.subject.split(","):
        src = Path(args.data_root) / s
        d = load_pkl(src / f"{s}.pkl")
        w, c = d["signal"]["wrist"], d["signal"]["chest"]
        dst = Path(args.out) / s
        dst.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dst / f"{s}.npz",
            subject=np.array(s),
            BVP=np.asarray(w["BVP"], dtype=np.float32),
            ACC=np.asarray(w["ACC"], dtype=np.float32),
            TEMP=np.asarray(w["TEMP"], dtype=np.float32),
            EDA=np.asarray(w["EDA"], dtype=np.float32),
            ECG=np.asarray(c["ECG"], dtype=np.float32),
            label=np.asarray(d["label"]).astype(np.int8),
        )
        q = src / f"{s}_quest.csv"
        if q.exists():
            shutil.copy(q, dst / q.name)
        print(f"{dst / (s + '.npz')}: {(dst / (s + '.npz')).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
