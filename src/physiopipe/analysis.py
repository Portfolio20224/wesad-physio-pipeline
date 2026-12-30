"""Per-condition summaries of the indicator stream, for the evaluation.

This module aggregates windowed physiological indicators by experimental
condition, following the WESAD protocol. It is used during evaluation to
compare indicator distributions across conditions (baseline, stress,
amusement, meditation).

Pipeline
--------
1. ``condition_segments``   : build [start, end] time segments per condition.
2. ``windows_in_segments``  : assign each window to the condition that fully
                              contains it (boundary-crossing windows -> NaN).
3. ``condition_means``      : average each indicator per condition, excluding
                              frozen (unreliable) windows.

Conventions
-----------
- Timestamps are in milliseconds (``t_ms``).
- WESAD ``label_id`` values map to condition names via ``CONDITION_LABELS``.
  Unknown labels are ignored.
- The two meditation periods are disambiguated as ``meditation_1`` and
  ``meditation_2`` in chronological order, matching the ``# DIM`` lines of
  ``SX_quest.csv``.
- A window ``[t_end - window_ms, t_end]`` belongs to a segment only if it is
  fully contained in it; partial overlap is treated as unlabeled (NaN).
- Windows flagged ``frozen == 1`` are excluded from the per-condition means.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# WESAD protocol labels kept for the analysis, and SAM condition names.
CONDITION_LABELS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}


def condition_segments(events: pd.DataFrame, end_ms: int) -> pd.DataFrame:
    """Contiguous protocol segments, named like the SAM conditions.

    The two meditation segments become ``meditation_1`` and ``meditation_2``
    in time order, matching the ``# DIM`` lines of ``SX_quest.csv``.
    """
    ev = events.sort_values("t_ms").reset_index(drop=True)
    ends = list(ev["t_ms"].iloc[1:]) + [end_ms]
    rows, n_medi = [], 0
    for (_, e), stop in zip(ev.iterrows(), ends):
        name = CONDITION_LABELS.get(int(e["label_id"]))
        if name is None:
            continue
        if name == "meditation":
            n_medi += 1
            name = f"meditation_{n_medi}"
        rows.append({"condition": name, "start_ms": int(e["t_ms"]), "end_ms": int(stop)})
    return pd.DataFrame(rows, columns=["condition", "start_ms", "end_ms"])


def windows_in_segments(indicators: pd.DataFrame, segments: pd.DataFrame, window_ms: int) -> pd.Series:
    """Condition of each window whose whole span lies inside one segment (else NaN)."""
    t_end = indicators["t_ms"].to_numpy()
    cond = np.full(len(indicators), None, dtype=object)
    for _, s in segments.iterrows():
        inside = (t_end - window_ms >= s["start_ms"]) & (t_end <= s["end_ms"])
        cond[inside] = s["condition"]
    return pd.Series(cond, index=indicators.index, name="condition")


def condition_means(indicators: pd.DataFrame, conditions: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Mean of each column per condition, ignoring frozen windows."""
    df = indicators.assign(condition=conditions)
    if "frozen" in df:
        df = df[df["frozen"] == 0]
    return df.dropna(subset=["condition"]).groupby("condition")[columns].mean().reset_index()
