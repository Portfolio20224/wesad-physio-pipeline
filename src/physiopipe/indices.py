"""Affective indices and their evaluation against self-reports (SAM).

Two indices are considered:

Arousal index
    Weighted mean of baseline z-scores with the sign of the expected
    sympathetic response: HR up, RMSSD down, skin temperature slope down::

        s = mean(+z(hr), -z(rmssd), -z(temp_slope))   (equal weights)
        arousal = 1 / (1 + exp(-s / k))                in [0, 1]

    0.5 = baseline level. ``k`` sets how many z-units take the index from
    0.5 to ~0.73. Missing terms are skipped (the mean is taken over the
    available terms only), so the index survives a missing temperature or
    a frozen RMSSD. ``arousal_terms`` reports how many terms were used
    per window (0-3), making it visible when the index rests on skin
    temperature alone while the PPG is frozen.

Valence
    Not modelled: pulse and temperature carry little information on
    valence. The evaluation still reports the correlation with SAM
    valence, to show it.

Evaluation (15 WESAD subjects)
    * paired Wilcoxon test: mean index per subject, baseline vs stress;
    * Spearman correlation between the mean index per (subject, condition)
      and SAM arousal, pooled and after removing each subject's mean
      (within-subject, which avoids mixing between-person differences).

Functions
---------
- ``arousal_index``       : Series in [0, 1], NaN when no term is available.
- ``arousal_terms``       : Series of ints (0-3), number of finite terms.
- ``evaluate_against_sam``: dict with the paired test and the pooled /
  within-subject Spearman correlations for arousal and valence.

Constants
---------
:data:`DEFAULT_WEIGHTS` = ``{"hr_bpm_z": +1, "rmssd_ms_z": -1,
"temp_slope_c_per_min_z": -1}``. The sign encodes the expected
sympathetic direction; magnitudes are equal so the terms are averaged
uniformly.

Conventions
-----------
- ``indicators`` must already contain per-participant z-score columns
  (see ``baseline.normalize_baseline``).
- ``per_subject`` has one row per (subject, condition) with columns
  ``subject``, ``condition``, ``index_mean`` (or ``index_col``),
  ``sam_arousal``, ``sam_valence``.
- Wilcoxon and correlations require at least 5 subjects/points; below
  that the statistic is NaN (or the block is skipped).
- ``within-subject`` correlation centres both variables by their
  per-subject mean before computing Spearman; it measures the
  intra-participant relation, not between-participant differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_WEIGHTS: dict[str, float] = {"hr_bpm_z": 1.0, "rmssd_ms_z": -1.0, "temp_slope_c_per_min_z": -1.0}


def arousal_index(indicators: pd.DataFrame, weights: dict[str, float] | None = None, k: float = 2.0) -> pd.Series:
    """Arousal index in [0, 1] from baseline-normalised indicators."""
    weights = weights or DEFAULT_WEIGHTS
    cols = [c for c in weights if c in indicators]
    if not cols:
        return pd.Series(np.nan, index=indicators.index, name="arousal")
    z = indicators[cols].to_numpy(dtype=float) * np.array([weights[c] for c in cols])
    w = np.isfinite(z) * np.abs([weights[c] for c in cols])
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.nansum(z, axis=1) / w.sum(axis=1)
    return pd.Series(1.0 / (1.0 + np.exp(-s / k)), index=indicators.index, name="arousal")


def arousal_terms(indicators: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """How many terms the arousal index used in each window (0-3).

    When the PPG is frozen the index can rest on the skin temperature alone
    (another sensor, still valid): this column makes that visible.
    """
    cols = [c for c in (weights or DEFAULT_WEIGHTS) if c in indicators]
    return indicators[cols].notna().sum(axis=1).rename("arousal_terms")


def evaluate_against_sam(per_subject: pd.DataFrame, index_col: str = "index_mean") -> dict:
    """Paired test + correlations with SAM.

    ``per_subject``: one row per (subject, condition) with columns
    ``subject``, ``condition``, ``index_mean``, ``sam_arousal``, ``sam_valence``.
    """
    df = per_subject.dropna(subset=[index_col])
    res: dict = {}

    wide = df.pivot_table(index="subject", columns="condition", values=index_col)
    if {"baseline", "stress"} <= set(wide.columns):
        pair = wide[["baseline", "stress"]].dropna()
        diff = pair["stress"] - pair["baseline"]
        w = stats.wilcoxon(pair["stress"], pair["baseline"]) if len(pair) >= 5 else None
        res["baseline_vs_stress"] = {
            "n_subjects": int(len(pair)),
            "median_diff": float(diff.median()),
            "n_stress_higher": int((diff > 0).sum()),
            "wilcoxon_W": float(w.statistic) if w else np.nan,
            "p_value": float(w.pvalue) if w else np.nan,
        }

    for target in ("sam_arousal", "sam_valence"):
        if target not in df:
            continue
        d = df.dropna(subset=[target])
        if len(d) < 5:
            continue
        rho, p = stats.spearmanr(d[index_col], d[target])
        centred = d[[index_col, target]] - d.groupby("subject")[[index_col, target]].transform("mean")
        rho_w, p_w = stats.spearmanr(centred[index_col], centred[target])
        res[target] = {
            "n": int(len(d)),
            "spearman_pooled": float(rho),
            "p_pooled": float(p),
            "spearman_within": float(rho_w),
            "p_within": float(p_w),
        }
    return res
