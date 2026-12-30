"""Systolic peak detection and inter-beat intervals.

Three detectors are available, selectable via ``method``:

- ``"prominence"``: local maxima with adaptive causal prominence.
- ``"elgendi"``  : two-moving-averages method of Elgendi et al. (2013).
- ``"slope"``    : maximum upstroke slope — Elgendi's block detector
                   applied to the first derivative (the chain default).

Method (``"prominence"``)
-------------------------
1. Candidates: every local maximum at least ``60 / max_hr_bpm`` seconds
   apart (0.3 s for 200 bpm), with a very low prominence floor.
2. Adaptive selection: a candidate is kept if its prominence reaches
   ``rel_prominence`` x the 90th percentile of the prominences of the
   candidates in the previous ``local_window_s`` seconds (causal). This
   removes the diastolic wave, which stays a local maximum about 0.27 s
   after the systolic one after filtering, while following the large
   amplitude changes of a wrist PPG over a session.
   The window is short and causal on purpose: with a centred +-10 s window,
   the huge peaks of a motion artifact raised the reference and the clean
   beats next to it were lost (14 beats around a 15 s artifact on the
   synthetic data). With the causal window, only the beats in the few
   seconds right after an artifact can be missed; those windows are frozen.
3. Sub-sample refinement: at 64 Hz one sample is 15.6 ms, coarse for RMSSD.
   A parabola through the peak and its two neighbours gives the vertex.
   On the synthetic data this lowers the median timing error from about 4 ms
   to about 1.5 ms.

Why ``"slope"`` is the chain default
------------------------------------
On the Empatica E4, the systolic top is a broad plateau (0.1-0.4 s) while
the upstroke is sharp, so the maximum slope is the most stable fiducial
point. The detector is Elgendi's block detector applied to the first
derivative.

API
---
- ``PEAK_METHODS``: recommended band-pass (Hz) per detector, used by
  ``pipeline.py`` before detection.
- ``parabolic_refine(x, idx)``: sub-sample offset in [-0.5, 0.5] samples.
- ``detect_peaks(x_filt, fs, ..., method="prominence")``: dispatch to the
  selected detector; returns peak times in seconds from the start of
  ``x_filt`` (sub-sample precision when ``refine=True``).
- ``detect_peaks_elgendi(x_filt, fs, ...)``: Elgendi et al. (2013), expects
  a 0.5-8 Hz band-passed PPG.
- ``ibi_from_peaks(peak_times_s)``: ``(t_s, ibi_ms)``, each IBI indexed by
  the time of its SECOND beat (consistent with window-end indexing in
  ``hrv``).

Conventions
-----------
- ``x_filt`` must already be band-pass filtered with the band given by
  ``PEAK_METHODS[method]``.
- ``max_hr_bpm`` sets the refractory period (``60 / max_hr_bpm`` seconds).
- ``refine=True`` enables parabolic sub-sample interpolation, recommended
  when RMSSD matters.
- ``detect_peaks`` raises ``ValueError`` on an unknown ``method``.
- A signal shorter than 3 samples or with no candidate returns an empty
  array.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

# Band-pass recommended for each detector (Hz), used by pipeline.py.
PEAK_METHODS: dict[str, tuple[float, float]] = {"prominence": (0.5, 4.0), "elgendi": (0.5, 8.0), "slope": (0.5, 8.0)}


def parabolic_refine(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sub-sample offset of each peak, in samples, in [-0.5, 0.5]."""
    x = np.asarray(x, dtype=float)
    idx = np.asarray(idx, dtype=int)
    off = np.zeros(idx.size)
    inner = (idx > 0) & (idx < x.size - 1)
    i = idx[inner]
    a, b, c = x[i - 1], x[i], x[i + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        o = np.where(den != 0, 0.5 * (a - c) / den, 0.0)
    off[inner] = np.clip(o, -0.5, 0.5)
    return off


def detect_peaks(
    x_filt: np.ndarray,
    fs: float,
    max_hr_bpm: float = 200.0,
    refine: bool = True,
    rel_prominence: float = 0.4,
    local_window_s: float = 3.0,
    method: str = "prominence",
) -> np.ndarray:
    """Detect systolic peaks on a filtered PPG.

    ``method``:
    - ``"prominence"``: systolic peaks, adaptive prominence (below);
    - ``"elgendi"``: systolic peaks, :func:`detect_peaks_elgendi`;
    - ``"slope"`` (default of the chain): point of maximum upstroke slope,
      Elgendi's block detector applied to the first derivative. On the E4,
      the systolic top is a broad plateau (0.1-0.4 s) while the upstroke is
      sharp, so the maximum slope is the most stable fiducial point.
    Filter with the band given by :data:`PEAK_METHODS` for the chosen method.

    Returns
    -------
    Peak times in seconds from the start of ``x_filt`` (sub-sample
    precision when ``refine`` is True).
    """
    if method == "elgendi":
        return detect_peaks_elgendi(x_filt, fs, max_hr_bpm=max_hr_bpm, refine=refine)
    if method == "slope":
        return detect_peaks_elgendi(np.gradient(np.asarray(x_filt, dtype=float).ravel()) * fs, fs, max_hr_bpm=max_hr_bpm, refine=refine)
    if method != "prominence":
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(x_filt, dtype=float).ravel()
    if x.size < 3:
        return np.empty(0)
    distance = max(1, int(np.floor(fs * 60.0 / max_hr_bpm)))
    idx, props = find_peaks(x, distance=distance, prominence=1e-3 * np.std(x))
    if idx.size == 0:
        return np.empty(0)
    prom = props["prominences"]

    # Local reference amplitude, from the PAST candidates only (causal, as in
    # real time): an upcoming artifact cannot hide the beats before it.
    t = idx / fs
    lo = np.searchsorted(t, t - local_window_s)
    hi = np.arange(1, t.size + 1)
    ref = np.array([np.percentile(prom[a:b], 90) for a, b in zip(lo, hi)])
    idx = idx[prom >= rel_prominence * ref]

    offset = parabolic_refine(x, idx) if refine else 0.0
    return (idx + offset) / fs


def detect_peaks_elgendi(
    x_filt: np.ndarray,
    fs: float,
    w_peak_s: float = 0.111,
    w_beat_s: float = 0.667,
    beta: float = 0.02,
    max_hr_bpm: float = 200.0,
    refine: bool = True,
) -> np.ndarray:
    """Systolic peaks with the two-moving-averages method of Elgendi et al. (2013).

    Elgendi M. et al., "Systolic peak detection in acceleration
    photoplethysmograms measured from emergency responders in tropical
    conditions", PLoS ONE 8(10): e76585. Expects a 0.5-8 Hz band-passed PPG.

    1. Keep the positive part and square it (emphasises systolic waves).
    2. Two moving averages: one over a systolic peak (~111 ms), one over a
       beat (~667 ms). Blocks where the first exceeds the second plus an
       offset ``beta * mean`` are "blocks of interest".
    3. One peak per block at least ``w_peak_s`` long: its maximum.
    """
    x = np.asarray(x_filt, dtype=float).ravel()
    y = np.clip(x, 0, None) ** 2
    n1 = max(1, int(round(w_peak_s * fs)))
    n2 = max(n1 + 1, int(round(w_beat_s * fs)))
    ma_peak = uniform_filter1d(y, n1, mode="nearest")
    ma_beat = uniform_filter1d(y, n2, mode="nearest")
    blocks = ma_peak > ma_beat + beta * y.mean()

    edges = np.diff(blocks.astype(np.int8), prepend=0, append=0)
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    idx = [a + int(np.argmax(x[a:b])) for a, b in zip(starts, ends) if b - a >= n1]
    idx = np.asarray(idx, dtype=int)

    # Enforce the refractory period, keeping the larger of two close peaks.
    min_gap = int(np.floor(fs * 60.0 / max_hr_bpm))
    keep: list[int] = []
    for i in idx:
        if keep and i - keep[-1] < min_gap:
            if x[i] > x[keep[-1]]:
                keep[-1] = i
        else:
            keep.append(i)
    idx = np.asarray(keep, dtype=int)
    offset = parabolic_refine(x, idx) if refine else 0.0
    return (idx + offset) / fs


def ibi_from_peaks(peak_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inter-beat intervals.

    Returns
    -------
    (t_s, ibi_ms): time of the second beat of each pair, and the interval in ms.
    """
    peak_times_s = np.asarray(peak_times_s, dtype=float)
    return peak_times_s[1:], np.diff(peak_times_s) * 1000.0
