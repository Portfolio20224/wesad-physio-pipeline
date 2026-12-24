"""Write a synthetic WESAD-like subject in data/example/ (shippable, unlike WESAD).

    python scripts/make_example_data.py
    python pipeline.py --data-root data/example --subject SYN1
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physiopipe.synthetic import generate_session, save_as_wesad  # noqa: E402

if __name__ == "__main__":
    data, truth = generate_session(subject="SYN1")
    path = save_as_wesad(data, ROOT / "data" / "example")
    print(f"{path} ({len(truth.peak_times_s)} beats, artifacts at {truth.artifact_intervals_s} s)")
