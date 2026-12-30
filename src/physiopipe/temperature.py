"""Windowed skin temperature features: mean and slope.

- Same window grid as :func:`physiopipe.hrv.compute_hrv` (window end times).
- Slope by least squares, in degC/min. The E4 TEMP is quantised (~0.02 degC):
  over 60 s the slope resolution is a few hundredths of a degree per minute,
  enough for the slow trends expected here.
- Peripheral vasoconstriction under stress usually makes wrist temperature
  drop: a negative slope is the expected sign.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hrv import window_ends

TEMP_COLUMNS = ["t_ms", "temp_mean_c", "temp_slope_c_per_min"]


def temp_window(t_s: np.ndarray, temp_c: np.ndarray, t_end_s: float, window_s: float = 60.0, min_samples: int = 8) -> tuple[float, float]:
    """(mean degC, slope degC/min) over the window ending at ``t_end_s``."""
    a, b = np.searchsorted(t_s, [t_end_s - window_s, t_end_s], side="left")
    tt, yy = t_s[a:b], temp_c[a:b]
    ok = np.isfinite(yy)
    if ok.sum() < min_samples:
        return np.nan, np.nan
    return float(yy[ok].mean()), float(np.polyfit(tt[ok], yy[ok], 1)[0] * 60.0)


def compute_temp_features(
    t_s: np.ndarray, temp_c: np.ndarray, window_s: float = 60.0, step_s: float = 5.0, min_samples: int = 8
) -> pd.DataFrame:
    t = np.asarray(t_s, dtype=float)
    y = np.asarray(temp_c, dtype=float).ravel()
    duration = t[-1] + (t[1] - t[0]) if t.size > 1 else 0.0
    rows = [(int(round(e * 1000)), *temp_window(t, y, e, window_s, min_samples)) for e in window_ends(duration, window_s, step_s)]
    return pd.DataFrame(rows, columns=TEMP_COLUMNS)
