"""Artifact detection and indicator freezing for the physiological stream.

Detects unreliable windows in the IBI / accelerometer stream and freezes
the derived indicators so that a corrupted stretch never looks like a
stable signal.

Four complementary criteria are combined with AND
-------------------------------------------------
1. Physiological plausibility of each IBI (``min_ms``-``max_ms``,
   default 300-2000 ms, i.e. 30-200 bpm).
2. Beat-to-beat consistency: an IBI is rejected when it differs by more
   than ``max_rel_change`` from the median of its plausible neighbours.
   The median is centred (``median_window`` beats, 2 before / 2 after),
   which adds about ``median_window // 2`` beats of latency in real time.
3. Wrist motion: moving standard deviation of the accelerometer magnitude
   (gravity is constant, so it drops out) above ``threshold_g``.
4. Beat shape: correlation of each beat with the median of the previous
   ``n_template`` beats (:func:`template_sqi`). On WESAD this is the
   criterion that matters most (see ``validate.py``): it halves to quarters
   the RMSSD error.

Freezing
--------
A window flagged invalid by the combined mask keeps the last valid value
with ``frozen = 1`` for at most ``max_hold_s`` seconds. After that the
value becomes NaN (``frozen`` stays 1), so a long artifact never looks
like a stable signal. Freezing is performed independently per column:
a column not yet available (e.g. HF before ``hf_window_s``) does not
block the others.

Pipeline
--------
1. ``template_sqi``        : per-beat quality score (causal template).
2. ``ibi_artifact_mask``   : IBI plausibility + consistency.
3. ``acc_motion_mask``     : wrist-motion check.
4. ``artifact_mask``       : AND of the above -> per-IBI validity mask.
5. ``freeze``              : propagate last valid values onto invalid
                             windows, bounded by ``max_hold_s``.

Conventions
-----------
- IBI are in milliseconds; times in seconds unless suffixed ``_ms``.
- ACC from the Empatica E4 is in 1/64 g (``units_per_g = 64``).
- ``artifact_mask`` expects ``beat_sqi`` to have one value per beat,
  i.e. ``len(ibi) + 1``; an IBI is valid only if BOTH its bounding
  beats reach ``sqi_threshold``.
- ``template_sqi`` returns NaN for the first beats (no template yet);
  those are treated as invalid downstream via ``nan_to_num(..., nan=-1)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ibi_artifact_mask(
    ibi_ms: np.ndarray,
    min_ms: float = 300.0,
    max_ms: float = 2000.0,
    max_rel_change: float = 0.25,
    median_window: int = 5,
) -> np.ndarray:
    """True where the IBI is VALID."""
    ibi = np.asarray(ibi_ms, dtype=float)
    plausible = (ibi >= min_ms) & (ibi <= max_ms)
    s = pd.Series(np.where(plausible, ibi, np.nan))
    med = s.rolling(median_window, center=True, min_periods=1).median().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        consistent = np.abs(ibi - med) / med <= max_rel_change
    return plausible & consistent


def acc_motion_mask(
    acc: np.ndarray,
    fs: float,
    t_query_s: np.ndarray,
    window_s: float = 2.0,
    threshold_g: float = 0.1,
    units_per_g: float = 64.0,
) -> np.ndarray:
    """True where there is NO significant wrist motion over the ``window_s``
    seconds ending at each query time (E4 ACC is in 1/64 g)."""
    acc = np.asarray(acc, dtype=float)
    mag = np.linalg.norm(acc, axis=1) / units_per_g
    n = max(2, int(round(window_s * fs)))
    sd = pd.Series(mag).rolling(n, min_periods=2).std().bfill().to_numpy()
    idx = np.clip(np.round(np.asarray(t_query_s) * fs).astype(int), 0, sd.size - 1)
    return sd[idx] <= threshold_g


def template_sqi(
    x: np.ndarray, fs: float, beat_times_s: np.ndarray, before_s: float = 0.25, after_s: float = 0.6, n_template: int = 20
) -> np.ndarray:
    """Signal quality of each beat: correlation with the recent template.

    The template is the median of the ``n_template`` PREVIOUS beats (causal,
    usable in real time). A clean pulse correlates at 0.8-0.95 with its
    neighbours; noise detected as a beat does not. On WESAD this is what
    separates a real pulse from a motion-corrupted stretch where noise peaks
    still come at a plausible rate (e.g. S2 during the stress task), which
    the IBI and accelerometer criteria miss.

    Returns one value in [-1, 1] per beat, NaN when there is no template yet.
    """
    x = np.asarray(x, dtype=float).ravel()
    a, b = int(round(before_s * fs)), int(round(after_s * fs))
    idx = np.round(np.asarray(beat_times_s) * fs).astype(int)
    segs = np.full((idx.size, a + b), np.nan)
    inside = (idx - a >= 0) & (idx + b <= x.size)
    for k in np.flatnonzero(inside):
        segs[k] = x[idx[k] - a : idx[k] + b]
    out = np.full(idx.size, np.nan)
    finite = np.isfinite(segs).all(axis=1)
    for k in range(idx.size):
        if not finite[k]:
            continue
        prev = segs[max(0, k - n_template) : k][finite[max(0, k - n_template) : k]]
        if len(prev) < 5:
            continue
        tm = np.median(prev, axis=0)
        sk = segs[k]
        den = np.std(tm) * np.std(sk)
        out[k] = float(np.mean((tm - tm.mean()) * (sk - sk.mean())) / den) if den > 0 else np.nan
    return out


def artifact_mask(
    ibi_ms: np.ndarray,
    t_ibi_s: np.ndarray,
    acc: np.ndarray | None = None,
    acc_fs: float = 32.0,
    beat_sqi: np.ndarray | None = None,
    sqi_threshold: float | None = None,
    **acc_kwargs,
) -> np.ndarray:
    """Combined validity mask for every IBI.

    Physiology AND no wrist motion AND, if ``beat_sqi`` is given (one value
    per beat, i.e. len(ibi) + 1), both beats of the interval reach
    ``sqi_threshold``.
    """
    valid = ibi_artifact_mask(ibi_ms)
    if acc is not None and len(acc):
        valid &= acc_motion_mask(acc, acc_fs, t_ibi_s, **acc_kwargs)
    if beat_sqi is not None and sqi_threshold is not None:
        q = np.nan_to_num(np.asarray(beat_sqi, dtype=float), nan=-1.0)
        valid &= (q[1:] >= sqi_threshold) & (q[:-1] >= sqi_threshold)
    return valid


def freeze(
    indicators: pd.DataFrame,
    columns: list[str],
    valid: np.ndarray,
    max_hold_s: float = 10.0,
) -> pd.DataFrame:
    """Hold last valid values where ``valid`` is False, add a ``frozen`` column.

    ``indicators`` must have a ``t_ms`` column. Each column is held
    separately from its own last finite value, so a column that is not
    available yet (HF before ``hf_window_s``) does not block the others.
    """
    out = indicators.copy()
    valid = np.asarray(valid, dtype=bool)
    t = out["t_ms"].to_numpy()
    max_hold_ms = max_hold_s * 1000
    for col in columns:
        vals = np.array(out[col].to_numpy(dtype=float), copy=True)
        last_v, last_t = np.nan, None
        for i in range(len(vals)):
            if valid[i]:
                if np.isfinite(vals[i]):
                    last_v, last_t = vals[i], t[i]
            elif last_t is not None and (t[i] - last_t) <= max_hold_ms:
                vals[i] = last_v
            else:
                vals[i] = np.nan
        out[col] = vals
    out["frozen"] = (~valid).astype(int)
    return out
