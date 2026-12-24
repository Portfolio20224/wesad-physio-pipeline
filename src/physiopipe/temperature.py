"""Windowed skin temperature features (plan: 16-17 Dec).

TODO
- Mean temperature and slope (degC/min, least-squares fit) per window,
  same window end times as :func:`physiopipe.hrv.compute_hrv`.
- The E4 TEMP is quantised (~0.02 degC): the slope needs windows of
  several tens of seconds to be meaningful.
- Peripheral vasoconstriction under stress usually makes wrist temperature
  drop: that is the expected sign of the slope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TEMP_COLUMNS = ["t_ms", "temp_mean_c", "temp_slope_c_per_min"]


def compute_temp_features(
    t_s: np.ndarray, temp_c: np.ndarray, window_s: float = 60.0, step_s: float = 5.0
) -> pd.DataFrame:
    raise NotImplementedError("compute_temp_features: plan 16-17 Dec")
