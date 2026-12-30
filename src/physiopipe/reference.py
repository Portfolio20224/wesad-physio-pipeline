"""ECG reference: R peaks on the chest ECG (RespiBAN, 700 Hz).

WESAD records the chest ECG in sync with the wrist PPG (``SX.pkl``). The ECG
gives the beats far more reliably than a wrist PPG, so it is used as ground
truth to measure and tune the PPG chain (see validate.py).

Method: band-pass 5-20 Hz (QRS energy, removes baseline and T wave), polarity
chosen so that R waves point up, peaks at least 0.3 s apart whose height
reaches 40 % of the 95th percentile of the last 2 s, parabolic refinement.
This simple detector is enough on a resting/lab ECG; check it on the figures
(``scripts/plot_validation.py``) before trusting it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .peaks import parabolic_refine


def detect_r_peaks(ecg: np.ndarray, fs: float = 700.0, max_hr_bpm: float = 200.0, rel_height: float = 0.4) -> np.ndarray:
    """R-peak times in seconds."""
    x = np.asarray(ecg, dtype=float).ravel()
    sos = butter(3, [5.0, 20.0], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    # Polarity: R waves are the largest deflections; flip if they point down.
    if np.percentile(y, 0.5) < -np.percentile(y, 99.5):
        y = -y
    distance = int(fs * 60.0 / max_hr_bpm)
    idx, _ = find_peaks(y, distance=distance, height=0.0)
    if idx.size == 0:
        return np.empty(0)
    t = idx / fs
    lo = np.searchsorted(t, t - 2.0)
    ref = np.array([np.percentile(y[idx[a : i + 1]], 95) for i, a in enumerate(lo)])
    idx = idx[y[idx] >= rel_height * ref]
    return (idx + parabolic_refine(y, idx)) / fs


def local_lag(ref_s: np.ndarray, test_s: np.ndarray, half_window_s: float = 30.0, step_s: float = 10.0, bin_s: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Delay between ECG and PPG beats, estimated locally along the session.

    In WESAD the wrist (E4) and chest (RespiBAN) devices were synchronised
    once, by hand; their clocks then drift, so the R-wave -> PPG-peak delay
    wanders by several hundred ms over a session (0.15-0.72 s on S2). A
    single lag cannot match beats; this estimates it every ``step_s`` as the
    mode of the delays (PPG peak - preceding R peak) within +-``half_window_s``.

    Returns (grid_s, lag_s) for interpolation.
    """
    j = np.searchsorted(ref_s, test_s) - 1
    ok = j >= 0
    t, d = test_s[ok], test_s[ok] - ref_s[j[ok]]
    bins = np.arange(0.0, 1.5 + bin_s, bin_s)
    grid = np.arange(t[0], t[-1] + step_s, step_s) if t.size else np.empty(0)
    lags = np.full(grid.size, np.nan)
    for i, g in enumerate(grid):
        a, b = np.searchsorted(t, [g - half_window_s, g + half_window_s])
        if b - a < 10:
            continue
        h, _ = np.histogram(d[a:b], bins=bins)
        h = np.convolve(h, np.ones(5) / 5, mode="same")  # +-20 ms smoothing
        mode = bins[int(np.argmax(h))] + bin_s / 2
        near = d[a:b][np.abs(d[a:b] - mode) <= 0.05]
        lags[i] = float(np.median(near)) if near.size else mode
    good = np.isfinite(lags)
    return grid[good], lags[good]


def match_beats(ref_s: np.ndarray, test_s: np.ndarray, lag_s: float | None = None, tol_s: float = 0.1) -> dict:
    """Match PPG beats to ECG beats, allowing for transit time and clock drift.

    A PPG peak follows its R wave by a transit time (~0.15-0.35 s at the
    wrist), plus, in WESAD, a slowly drifting clock offset. Without ``lag_s``
    the lag is estimated locally (:func:`local_lag`); each R peak is then
    matched to at most one PPG peak within ``tol_s`` of ``R + lag(t)``.

    Returns sensitivity (R peaks found), precision (PPG peaks that are real
    beats), the median lag, its range, and the timing jitter.
    """
    ref = np.asarray(ref_s, dtype=float)
    test = np.asarray(test_s, dtype=float)
    empty = {"sensitivity": 0.0, "precision": 0.0, "lag_s": np.nan, "lag_range_s": np.nan, "jitter_ms": np.nan,
             "n_ref": int(ref.size), "n_test": int(test.size)}
    if ref.size == 0 or test.size < 2:
        return empty
    if lag_s is None:
        grid, lags = local_lag(ref, test)
        if grid.size == 0:
            return empty
        lag_t = np.interp(ref, grid, lags)
        lag_med, lag_rng = float(np.median(lags)), float(np.percentile(lags, 95) - np.percentile(lags, 5))
    else:
        lag_t = np.full(ref.size, float(lag_s))
        lag_med, lag_rng = float(lag_s), 0.0
    target = ref + lag_t
    k = np.clip(np.searchsorted(test, target), 1, test.size - 1)
    left, right = test[k - 1], test[k]
    nearest = np.where(np.abs(left - target) <= np.abs(right - target), k - 1, k)
    err = test[nearest] - target
    hit = np.abs(err) <= tol_s
    # One PPG peak cannot validate two R peaks.
    _, first = np.unique(nearest[hit], return_index=True)
    n_hit = first.size
    return {
        "sensitivity": n_hit / ref.size,
        "precision": n_hit / test.size,
        "lag_s": lag_med,
        "lag_range_s": lag_rng,
        "jitter_ms": float(np.std(err[hit]) * 1000) if n_hit > 1 else np.nan,
        "n_ref": int(ref.size),
        "n_test": int(test.size),
    }
