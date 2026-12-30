"""Write synthetic WESAD-like subjects in data/example/ (shippable, unlike WESAD).

Each subject has SYNx/SYNx.pkl (same layout as WESAD) and SYNx_quest.csv
(protocol times + SAM), with a WESAD-like protocol compressed to 1/4 of its
duration and one motion artifact.

    python scripts/make_example_data.py --n 6
    python pipeline.py --data-root data/example --subject all
    python evaluate.py --data-root data/example
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physiopipe.synthetic import generate_cohort  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", default=str(ROOT / "data" / "example"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    subjects = generate_cohort(args.out, n=args.n, seed=args.seed)
    print(f"{len(subjects)} synthetic subjects in {args.out}: {', '.join(subjects)}")
