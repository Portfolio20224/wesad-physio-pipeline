"""Per-participant baseline normalisation of the indicator stream.

Each indicator is turned into a z-score using statistics computed on a
reference period specific to the participant, so that absolute values
(which vary widely across subjects, e.g. resting HR) become comparable
across participants and conditions.

Two modes, because they answer two different questions
------------------------------------------------------
- ``"protocol"``: statistics over the rows selected by ``baseline_mask``
  (WESAD: label 1). Fine for offline analysis, but uses information that
  a live session does not have.
- ``"calibration"``: statistics over the windows ending in the first
  ``calibration_s`` seconds after ``calibration_start_s``, as a live
  session would do. This is the default and the mode used in real time.

Normalisation formula
---------------------
``<col>_z = (x - centre) / scale``

- With ``robust=True`` (default), ``centre`` is the median and ``scale``
  is ``1.4826 * MAD`` (insensitive to a few bad windows).
- ``scale`` is floored by :data:`MIN_SCALE` (per indicator) so that a very
  stable calibration does not blow the z-scores up (typical for the
  temperature slope). These floors are a first guess, to be checked on
  the WESAD baselines.
- At least 3 finite reference values are required; otherwise the stats are
  NaN and the z-scores become NaN.

Output
------
- A copy of ``indicators`` with ``<col>_z`` columns added.
- The baseline statistics actually used are stored in
  ``out.attrs["baseline"]`` as ``{"mode": ..., "<col>": {"centre",
  "scale", "n_windows"}, ...}``, for traceability / auditing.

Pipeline
--------
1. ``baseline_stats``      : robust or classical (centre, scale).
2. ``normalize_baseline``  : select reference rows (protocol or
                             calibration), compute stats, write z-scores
                             and store metadata in ``attrs``.

Conventions
-----------
- ``indicators`` must contain a ``t_ms`` column (milliseconds).
- ``calibration_s`` and ``calibration_start_s`` are in seconds.
- ``mode="protocol"`` requires ``baseline_mask`` (one bool per row of
  ``indicators``); a missing mask raises ``ValueError``.
- An unknown ``mode`` raises ``ValueError``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SCALE: dict[str, float] = {
    "hr_bpm": 2.0,
    "rmssd_ms": 5.0,
    "hf_ms2": 100.0,
    "temp_mean_c": 0.1,
    "temp_slope_c_per_min": 0.1,
}


def baseline_stats(x: np.ndarray, robust: bool = True) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.nan, np.nan
    if robust:
        c = float(np.median(x))
        return c, float(1.4826 * np.median(np.abs(x - c)))
    return float(x.mean()), float(x.std(ddof=1))


def normalize_baseline(
    indicators: pd.DataFrame,
    columns: list[str],
    mode: str = "calibration",
    baseline_mask: np.ndarray | None = None,
    calibration_s: float = 120.0,
    calibration_start_s: float = 0.0,
    robust: bool = True,
) -> pd.DataFrame:
    """Add ``<col>_z`` columns to ``indicators`` (which has ``t_ms``).

    The baseline statistics used are stored in ``out.attrs["baseline"]``.
    """
    out = indicators.copy()
    if mode == "protocol":
        if baseline_mask is None:
            raise ValueError("mode='protocol' needs baseline_mask")
        ref = np.asarray(baseline_mask, dtype=bool)
    elif mode == "calibration":
        t = out["t_ms"].to_numpy() / 1000.0
        # First window fully inside the calibration period up to its end.
        ref = (t >= calibration_start_s) & (t <= calibration_start_s + calibration_s)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    stats = {}
    for col in columns:
        c, s = baseline_stats(out.loc[ref, col].to_numpy(), robust)
        s = max(s, MIN_SCALE.get(col, 1e-9)) if np.isfinite(s) else np.nan
        out[f"{col}_z"] = (out[col] - c) / s
        stats[col] = {"centre": c, "scale": s, "n_windows": int(ref.sum())}
    out.attrs["baseline"] = {"mode": mode, **stats}
    return out
