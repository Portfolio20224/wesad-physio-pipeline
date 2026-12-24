"""PPG band-pass filtering (plan: 14-15 Dec).

TODO
- Butterworth band-pass in second-order sections (``scipy.signal.butter(..., output="sos")``).
- Offline mode: zero-phase ``sosfiltfilt``.
- Causal mode for real time: ``sosfilt`` with the filter state ``zi`` kept
  between blocks (see :class:`CausalBandpass`). Measure the group delay it adds.
- Justify the band in the technical note: 0.5-4 Hz covers 30-240 bpm while
  removing baseline wander and high-frequency noise.
"""

from __future__ import annotations

import numpy as np


def filter_ppg(
    x: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 4.0,
    order: int = 4,
    causal: bool = False,
) -> np.ndarray:
    """Band-pass filter a raw PPG/BVP signal.

    Parameters
    ----------
    x : 1-D raw signal.
    fs : sampling rate in Hz (64 for the E4).
    causal : if True, single-pass causal filter (same as real time).

    Returns
    -------
    Filtered signal, same length as ``x``.
    """
    raise NotImplementedError("filter_ppg: plan 14-15 Dec")


class CausalBandpass:
    """Stateful band-pass filter for block-by-block processing.

    ``process(block)`` must give the same output as filtering the whole
    signal at once with ``filter_ppg(..., causal=True)``.
    """

    def __init__(self, fs: float, low_hz: float = 0.5, high_hz: float = 4.0, order: int = 4) -> None:
        self.fs = fs
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.order = order

    def process(self, block: np.ndarray) -> np.ndarray:
        raise NotImplementedError("CausalBandpass.process: plan 22-23 Dec")
