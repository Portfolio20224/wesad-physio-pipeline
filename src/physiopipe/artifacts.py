"""Artifact detection and indicator freezing (plan: 16-17 Dec).

Three complementary criteria:
1. Physiological plausibility of each IBI (300-2000 ms, i.e. 30-200 bpm).
2. Beat-to-beat change: reject an IBI that differs by more than ~20-25 %
   from the running median of its neighbours.
3. Wrist motion: energy of the accelerometer (32 Hz) above a threshold,
   after removing gravity.

Freezing: during an artifact the output keeps its last valid value and
``frozen = 1``, but only for ``max_hold_s``. After that it becomes NaN, so a
long artifact never looks like a stable signal.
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
    raise NotImplementedError("ibi_artifact_mask: plan 16-17 Dec")


def acc_motion_mask(
    acc: np.ndarray, fs: float, t_query_s: np.ndarray, window_s: float = 2.0, threshold: float | None = None
) -> np.ndarray:
    """True where there is NO significant wrist motion at the query times."""
    raise NotImplementedError("acc_motion_mask: plan 16-17 Dec")


def artifact_mask(ibi_ms: np.ndarray, t_ibi_s: np.ndarray, acc: np.ndarray | None = None, acc_fs: float = 32.0) -> np.ndarray:
    """Combined validity mask for every IBI (physiology AND no motion)."""
    raise NotImplementedError("artifact_mask: plan 16-17 Dec")


def freeze(indicators: pd.DataFrame, columns: list[str], valid: np.ndarray, max_hold_s: float = 10.0) -> pd.DataFrame:
    """Hold last valid values where ``valid`` is False, add a ``frozen`` column.

    ``indicators`` must have a ``t_ms`` column.
    """
    raise NotImplementedError("freeze: plan 16-17 Dec")
