"""Systolic peak detection and inter-beat intervals (plan: 14-15 Dec).

TODO
- ``scipy.signal.find_peaks`` with a minimum distance set by the highest
  plausible HR (e.g. 200 bpm -> 0.3 s) and an adaptive prominence.
- Sub-sample refinement: at 64 Hz one sample is 15.6 ms, which is coarse for
  RMSSD. Fit a parabola through the peak and its two neighbours and keep the
  vertex. Report RMSSD with and without refinement in the technical note.
- Trap: after band-pass filtering the diastolic wave is still a local
  maximum about 0.27 s after the systolic one. A low prominence threshold
  counts it as a beat (the synthetic data reproduces this on purpose). Set the
  prominence relative to the typical beat amplitude, not to the noise.
"""

from __future__ import annotations

import numpy as np


def detect_peaks(x_filt: np.ndarray, fs: float, max_hr_bpm: float = 200.0, refine: bool = True) -> np.ndarray:
    """Detect systolic peaks on a filtered PPG.

    Returns
    -------
    Peak times in seconds from the start of ``x_filt`` (float, sub-sample
    precision when ``refine`` is True).
    """
    raise NotImplementedError("detect_peaks: plan 14-15 Dec")


def parabolic_refine(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sub-sample offset of each peak, in samples, in [-0.5, 0.5]."""
    raise NotImplementedError("parabolic_refine: plan 14-15 Dec")


def ibi_from_peaks(peak_times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inter-beat intervals.

    Returns
    -------
    (t_s, ibi_ms): time of the second beat of each pair, and the interval in ms.
    """
    peak_times_s = np.asarray(peak_times_s, dtype=float)
    return peak_times_s[1:], np.diff(peak_times_s) * 1000.0
