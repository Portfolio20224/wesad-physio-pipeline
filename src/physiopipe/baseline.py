"""Per-participant baseline normalisation (plan: 18 Dec).

Two modes, because they answer two different questions:
- ``"protocol"``: statistics over the WESAD baseline segment (label 1).
  Fine for offline analysis, but uses information unknown in real time.
- ``"calibration"``: statistics over the first ``calibration_s`` seconds of
  the session, as a live session would do. This is the mode used by
  ``realtime_sim.py``.

Output: z-scores ``<col>_z = (x - mean_baseline) / std_baseline``. Use a
robust variant (median / MAD) if baseline windows contain artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_baseline(
    indicators: pd.DataFrame,
    columns: list[str],
    mode: str = "calibration",
    baseline_mask: np.ndarray | None = None,
    calibration_s: float = 120.0,
    robust: bool = True,
) -> pd.DataFrame:
    """Add ``<col>_z`` columns to ``indicators`` (which has ``t_ms``)."""
    raise NotImplementedError("normalize_baseline: plan 18 Dec")
