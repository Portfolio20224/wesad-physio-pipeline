"""Check that the WESAD folder is complete and readable.

    python scripts/check_data.py --data-root data/WESAD
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from physiopipe.io.wesad import SUBJECTS, load_subject  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/WESAD")
    p.add_argument("--load", action="store_true", help="also load each pkl (slower)")
    args = p.parse_args()
    root = Path(args.data_root)

    missing = []
    for s in SUBJECTS:
        folder = root / s
        files = [folder / f"{s}.pkl", folder / f"{s}_quest.csv", folder / f"{s}_readme.txt"]
        absent = [f.name for f in files if not f.exists()]
        if absent:
            missing.append((s, absent))
            print(f"{s}: MISSING {', '.join(absent)}")
            continue
        line = f"{s}: ok ({files[0].stat().st_size / 1e6:.0f} MB)"
        if args.load:
            sess = load_subject(root, s)
            bvp = sess.streams["BVP"]
            line += f", BVP {bvp.duration_s / 60:.1f} min, {len(sess.events)} segments"
        print(line)

    print(f"\n{len(SUBJECTS) - len(missing)}/{len(SUBJECTS)} subjects complete (S1 and S12 do not exist in WESAD).")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
