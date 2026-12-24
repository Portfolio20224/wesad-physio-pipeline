"""Windowed HR, RMSSD and HF power (plan: 16-17 Dec).

TODO
- Sliding window (default 60 s, step 5 s), indexed by window END time so
  the same code works causally in real time.
- HR = 60000 / mean(valid IBI). RMSSD = sqrt(mean(diff(IBI)^2)) using only
  pairs of successive valid beats.
- HF (0.15-0.4 Hz): resample the IBI series at 4 Hz, Welch or Lomb-Scargle,
  integrate the band. Fragile on 60 s windows: use a longer window (120 s+)
  for HF and say so.
- Return NaN with ``n_beats`` when a window has too few valid beats.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HRV_COLUMNS = ["t_ms", "hr_bpm", "rmssd_ms", "hf_ms2", "n_beats", "valid_ratio"]


def compute_hrv(
    t_ibi_s: np.ndarray,
    ibi_ms: np.ndarray,
    valid: np.ndarray | None = None,
    window_s: float = 60.0,
    step_s: float = 5.0,
    hf_window_s: float = 120.0,
    t_end_s: float | None = None,
) -> pd.DataFrame:
    """Windowed HR / RMSSD / HF.

    Returns
    -------
    DataFrame with columns :data:`HRV_COLUMNS`; ``t_ms`` is the window end.
    """
    raise NotImplementedError("compute_hrv: plan 16-17 Dec")
