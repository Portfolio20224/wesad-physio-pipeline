"""Windowed HR, RMSSD and HF power from the IBI stream.

Computes per-window heart-rate variability features from inter-beat
intervals (IBI), with a design that is identical in offline and real-time
modes.

Key design points
-----------------
- Windows are indexed by their END time (``t_ms``), so each value depends
  only on the past and the same code serves the real-time mode.
- HR = 60000 / mean(valid IBI).
- RMSSD = sqrt(mean(diff(IBI)^2)), using only pairs of successive beats
  that are both valid (a difference across a rejected beat is meaningless).
- HF (0.15-0.4 Hz, ms^2): valid IBIs interpolated on a 4 Hz grid, linear
  detrend, Welch PSD, band integration. It needs a longer window
  (``hf_window_s``, default 120 s) than HR/RMSSD to resolve the band, and
  stays the least reliable of the three on short wrist recordings.
- ``valid_ratio``: share of valid beats in the window; ``recent_valid_ratio``:
  same over the last ``recent_s`` seconds, used to freeze quickly when an
  artifact starts.
- A window is only computed if it has at least ``min_beats`` valid beats
  and ``valid_ratio >= min_valid_ratio``; otherwise the corresponding
  features are NaN. HF additionally requires at least 80% valid beats over
  ``hf_window_s`` and ``t_end_s >= hf_window_s``.

Architecture
------------
- ``window_ends``  : shared window grid (ends at window_s, window_s+step_s,
                    ... <= duration).
- ``hf_power``     : Welch PSD + band integration on a resampled IBI series.
- ``_prepare``     : one-time precomputation of successive differences and
                    the both-beats-valid mask.
- ``_window``      : single-window computation, shared by offline and
                    real-time so both produce exactly the same values.
- ``hrv_window``   : one window -> dict (real-time entry point).
- ``compute_hrv``  : all windows -> DataFrame (offline entry point).

Output columns
--------------
:data:`HRV_COLUMNS` = ``["t_ms", "hr_bpm", "rmssd_ms", "hf_ms2",
"n_beats", "valid_ratio", "recent_valid_ratio"]``.

Conventions
-----------
- Times in seconds in the function signatures (``*_s``); ``t_ms`` in the
  output DataFrame is milliseconds (window END time).
- ``valid`` is a boolean mask, one entry per IBI; ``None`` means all valid.
- ``min_beats`` and ``min_valid_ratio`` gate the computation: below the
  thresholds, HR/RMSSD/HF are NaN while the ratios are still reported.
- ``hf_power`` returns NaN if fewer than 10 points or a grid smaller than
  64 samples; this is the floor below which Welch is not meaningful.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

HRV_COLUMNS = ["t_ms", "hr_bpm", "rmssd_ms", "hf_ms2", "n_beats", "valid_ratio", "recent_valid_ratio"]


def window_ends(duration_s: float, window_s: float, step_s: float) -> np.ndarray:
    """Shared window grid: ends at window_s, window_s + step_s, ... <= duration_s."""
    if duration_s < window_s:
        return np.empty(0)
    return np.arange(window_s, duration_s + 1e-9, step_s)


def hf_power(t_s: np.ndarray, ibi_ms: np.ndarray, band: tuple[float, float] = (0.15, 0.4), fs_resample: float = 4.0) -> float:
    if t_s.size < 10:
        return np.nan
    grid = np.arange(t_s[0], t_s[-1], 1.0 / fs_resample)
    if grid.size < 64:
        return np.nan
    y = np.interp(grid, t_s, ibi_ms)
    y = y - np.polyval(np.polyfit(grid, y, 1), grid)
    f, p = welch(y, fs=fs_resample, nperseg=min(256, grid.size))
    m = (f >= band[0]) & (f <= band[1])
    return float(np.trapezoid(p[m], f[m]))


def _window(t, ibi, valid, d, d_ok, t_d, e, window_s, hf_window_s, recent_s, min_valid_ratio, min_beats) -> tuple:
    """HR / RMSSD / HF for the window ending at ``e`` (s). Shared by the
    offline loop and the real-time processor, so both compute the same thing."""
    a, b = np.searchsorted(t, [e - window_s, e], side="right")
    n = b - a
    v = valid[a:b]
    n_valid = int(v.sum())
    ratio = n_valid / n if n else 0.0
    ra = np.searchsorted(t, e - recent_s, side="right")
    recent = valid[ra:b]
    recent_ratio = float(recent.mean()) if recent.size else 0.0

    hr = rmssd = hf = np.nan
    if n_valid >= min_beats and ratio >= min_valid_ratio:
        hr = 60000.0 / ibi[a:b][v].mean()
        da, db = np.searchsorted(t_d, [e - window_s, e], side="right")
        dd = d[da:db][d_ok[da:db]]
        if dd.size >= min_beats - 1:
            rmssd = float(np.sqrt(np.mean(dd**2)))
        ha = np.searchsorted(t, e - hf_window_s, side="right")
        hv = valid[ha:b]
        if hv.size and hv.mean() >= 0.8 and e >= hf_window_s:
            hf = hf_power(t[ha:b][hv], ibi[ha:b][hv])
    return (int(round(e * 1000)), hr, rmssd, hf, n, ratio, recent_ratio)


def _prepare(t_ibi_s, ibi_ms, valid):
    t = np.asarray(t_ibi_s, dtype=float)
    ibi = np.asarray(ibi_ms, dtype=float)
    valid = np.ones(t.size, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    # Successive differences usable for RMSSD: both beats valid.
    return t, ibi, valid, np.diff(ibi), valid[1:] & valid[:-1], t[1:]


def hrv_window(
    t_ibi_s: np.ndarray,
    ibi_ms: np.ndarray,
    valid: np.ndarray | None,
    t_end_s: float,
    window_s: float = 60.0,
    hf_window_s: float = 120.0,
    recent_s: float = 10.0,
    min_valid_ratio: float = 0.5,
    min_beats: int = 10,
) -> dict:
    """One window, ending at ``t_end_s``: a dict with the :data:`HRV_COLUMNS`."""
    row = _window(*_prepare(t_ibi_s, ibi_ms, valid), t_end_s, window_s, hf_window_s, recent_s, min_valid_ratio, min_beats)
    return dict(zip(HRV_COLUMNS, row))


def compute_hrv(
    t_ibi_s: np.ndarray,
    ibi_ms: np.ndarray,
    valid: np.ndarray | None = None,
    window_s: float = 60.0,
    step_s: float = 5.0,
    hf_window_s: float = 120.0,
    recent_s: float = 10.0,
    t_end_s: float | None = None,
    min_valid_ratio: float = 0.5,
    min_beats: int = 10,
) -> pd.DataFrame:
    """Windowed HR / RMSSD / HF.

    Returns
    -------
    DataFrame with columns :data:`HRV_COLUMNS`; ``t_ms`` is the window end.
    """
    prep = _prepare(t_ibi_s, ibi_ms, valid)
    t = prep[0]
    ends = window_ends(t_end_s if t_end_s is not None else (t[-1] if t.size else 0.0), window_s, step_s)
    rows = [_window(*prep, e, window_s, hf_window_s, recent_s, min_valid_ratio, min_beats) for e in ends]
    return pd.DataFrame(rows, columns=HRV_COLUMNS)
