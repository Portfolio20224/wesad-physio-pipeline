"""Affective indices and their evaluation against self-reports (plan: 19-20 Dec).

TODO
- Arousal index: combination of baseline z-scores, e.g.
  ``z(hr) - z(rmssd) - z(temp_slope)``, mapped to [0, 1] with a logistic
  function so the OSC range is fixed. Start with equal weights, justify
  any other choice.
- Evaluation on the 15 subjects:
  * paired Wilcoxon test, mean index during baseline vs stress;
  * Spearman correlation between the mean index per condition and SAM arousal.
- Valence: exploratory only. Pulse and temperature are expected to predict
  it poorly; report the result honestly.
- Emotional contagion (perspective): windowed synchrony between participants.
  WESAD subjects were not recorded together and condition order varies, so
  any synchrony here is artificial; say so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def arousal_index(indicators: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Arousal index in [0, 1] from baseline-normalised indicators."""
    raise NotImplementedError("arousal_index: plan 19-20 Dec")


def evaluate_against_sam(per_subject: pd.DataFrame) -> dict:
    """Paired test + correlation with SAM.

    ``per_subject``: one row per (subject, condition) with columns
    ``index_mean``, ``sam_arousal``, ``sam_valence``.
    """
    raise NotImplementedError("evaluate_against_sam: plan 19-20 Dec")
