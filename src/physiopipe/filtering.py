"""PPG band-pass filtering: offline (zero phase) and causal (real time).

Two variants of the same Butterworth band-pass filter, chosen for two
different use cases:

- Offline (``filter_ppg(..., causal=False)``): ``sosfiltfilt``, zero phase,
  so peak times are not shifted. Used for offline analysis, validation and
  tests.
- Causal (``filter_ppg(..., causal=True)`` or :class:`CausalBandpass`):
  ``sosfilt`` single pass with the filter state kept between blocks. Used
  in real time. It delays the signal by a group delay of roughly 0.1-0.2 s
  in the pulse band. The delay is identical for every beat, so IBIs, HR
  and RMSSD are unaffected; only absolute beat times are shifted.

Design choices (to justify in the technical note)
-------------------------------------------------
- Butterworth band-pass 0.5-4 Hz, order 4, in second-order sections
  (numerically stable). 0.5-4 Hz covers 30-240 bpm and removes the baseline
  wander (breathing, vasomotion, sensor pressure) and high-frequency noise.
- The initial filter state is set from the first sample
  (``sosfilt_zi(sos) * x[0]``) to avoid a startup transient.
- :class:`CausalBandpass` and ``filter_ppg(..., causal=True)`` are
  guaranteed to produce the same output on the same signal, so the
  real-time and offline-causal modes are equivalent.

API
---
- ``design_bandpass(fs, low_hz, high_hz, order)`` -> SOS coefficients.
  Raises ``ValueError`` if the band is not strictly inside ``(0, fs/2)``.
- ``filter_ppg(x, fs, ..., causal=False)`` -> filtered signal, same length
  as ``x``.
- ``CausalBandpass(fs, ...)`` : stateful filter with ``process(block)``
  and ``reset()``, for block-by-block real-time processing.

Conventions
-----------
- ``fs`` is in Hz (64 for the Empatica E4).
- Input ``x`` is a 1-D PPG/BVP signal; it is raveled if needed.
- An empty block passed to ``CausalBandpass.process`` is returned as-is
  and leaves the state untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt


def design_bandpass(fs: float, low_hz: float = 0.5, high_hz: float = 4.0, order: int = 4) -> np.ndarray:
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError(f"band {low_hz}-{high_hz} Hz invalid for fs={fs} Hz")
    return butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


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
    causal : if True, single-pass causal filter, identical to what
        :class:`CausalBandpass` produces block by block.

    Returns
    -------
    Filtered signal, same length as ``x``.
    """
    x = np.asarray(x, dtype=float).ravel()
    sos = design_bandpass(fs, low_hz, high_hz, order)
    if causal:
        y, _ = sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])
        return y
    return sosfiltfilt(sos, x)


class CausalBandpass:
    """Stateful band-pass filter for block-by-block processing.

    ``process(block)`` gives the same output as filtering the whole signal at
    once with ``filter_ppg(..., causal=True)``.
    """

    def __init__(self, fs: float, low_hz: float = 0.5, high_hz: float = 4.0, order: int = 4) -> None:
        self.fs = fs
        self.sos = design_bandpass(fs, low_hz, high_hz, order)
        self._zi: np.ndarray | None = None

    def process(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=float).ravel()
        if block.size == 0:
            return block
        if self._zi is None:
            self._zi = sosfilt_zi(self.sos) * block[0]
        y, self._zi = sosfilt(self.sos, block, zi=self._zi)
        return y

    def reset(self) -> None:
        self._zi = None
