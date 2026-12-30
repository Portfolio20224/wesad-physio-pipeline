"""End-to-end processing chain, shared by pipeline.py, validate.py and tests.

Orchestrates every processing module (filtering, peaks, artifacts, hrv,
temperature, baseline, indices) to turn one WESAD ``Session`` into:

- ``indicators``: one row per sliding window, with HRV, temperature,
  freezing flags, per-participant z-scores, arousal index and (when
  available) the protocol label.
- ``beats``: one row per detected beat (``t_ms``, ``ibi_ms``, ``valid``).

This module is the single entry point of the business logic: CLI, validation
scripts and tests all call :func:`process_session` (or :func:`ppg_beats`
when only beat-level output is needed).

Configuration
-------------
:class:`ChainConfig` groups every hyperparameter of the chain with sensible
defaults. Its ``name`` property produces a compact, filesystem-friendly
identifier (e.g. ``"slope-sqi0.6"``, ``"slope-inv-noacc"``) used to name
results and figures.

Pipeline (``process_session``)
------------------------------
1. ``ppg_beats``          : filter BVP -> detect peaks -> compute IBIs
                            -> build a per-IBI validity mask combining
                            plausibility, ACC motion and beat shape (SQI).
2. ``hrv.compute_hrv``    : per-window HRV features from valid beats only.
3. ``temperature.compute_temp_features`` : per-window temperature mean
                            and slope.
4. Merge temperature features onto the HRV window grid (on ``t_ms``).
5. ``artifacts.freeze``   : hold last valid values on windows whose
                            ``recent_valid_ratio`` < 0.5. The *recent*
                            ratio is used on purpose: HR/RMSSD already
                            use valid beats only, so a global window
                            ratio would keep the output frozen long after
                            the artifact ends.
6. ``baseline.normalize_baseline`` : per-participant z-scores in
                            ``"calibration"`` mode (online-friendly).
7. ``indices.arousal_index`` / ``arousal_terms`` : scalar arousal index
                            and its per-term decomposition.
8. Attach the protocol label at each window start (when the session has
   labels).

Column sets
-----------
- ``FREEZE_COLUMNS``: columns whose last valid value may be held across
  invalid windows (HR, RMSSD, HF).
- ``NORM_COLUMNS``: columns turned into per-participant z-scores
  (HR, RMSSD, temperature slope). Note that the two lists are deliberately
  different: HF is frozen but not normalised, temperature slope is
  normalised but not frozen.

Conventions
-----------
- Times in milliseconds (``t_ms``) inside the output DataFrames; internal
  helpers use seconds (``*_s``).
- ``valid`` is a boolean mask, one entry per IBI; it is exported as 0/1
  in ``beats``.
- ``cfg=None`` falls back to ``ChainConfig()``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import artifacts, baseline, filtering, hrv, indices, peaks, temperature
from .io.wesad import Session

FREEZE_COLUMNS = ["hr_bpm", "rmssd_ms", "hf_ms2"]
NORM_COLUMNS = ["hr_bpm", "rmssd_ms", "temp_slope_c_per_min"]


@dataclass
class ChainConfig:
    peak_method: str = "slope"  # see peaks.PEAK_METHODS
    invert: bool = False  # flip the BVP sign before detection
    use_acc: bool = True  # wrist motion criterion in the artifact mask
    acc_threshold_g: float = 0.1
    sqi_threshold: float | None = 0.6  # beat-shape quality; None = off
    window_s: float = 60.0
    step_s: float = 5.0
    calibration_s: float = 120.0
    calibration_start_s: float = 0.0

    @property
    def name(self) -> str:
        sqi = "" if self.sqi_threshold is None else f"-sqi{self.sqi_threshold:g}"
        return f"{self.peak_method}{'-inv' if self.invert else ''}{'' if self.use_acc else '-noacc'}{sqi}"


def ppg_beats(session: Session, cfg: ChainConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filtered PPG -> peaks -> IBIs -> validity mask.

    Returns (peak_times_s, t_ibi_s, ibi_ms, valid).
    """
    bvp = session.streams["BVP"]
    lo, hi = peaks.PEAK_METHODS[cfg.peak_method]
    x = filtering.filter_ppg(bvp.values[:, 0] * (-1.0 if cfg.invert else 1.0), bvp.fs, lo, hi)
    peak_t = peaks.detect_peaks(x, bvp.fs, method=cfg.peak_method)
    t_ibi, ibi = peaks.ibi_from_peaks(peak_t)
    sqi = None
    if cfg.sqi_threshold is not None:
        shape = np.gradient(x) if cfg.peak_method == "slope" else x
        sqi = artifacts.template_sqi(shape, bvp.fs, peak_t)
    acc = session.streams.get("ACC") if cfg.use_acc else None
    kw = dict(beat_sqi=sqi, sqi_threshold=cfg.sqi_threshold)
    if acc is not None:
        valid = artifacts.artifact_mask(ibi, t_ibi, acc=acc.values, acc_fs=acc.fs, threshold_g=cfg.acc_threshold_g, **kw)
    else:
        valid = artifacts.artifact_mask(ibi, t_ibi, **kw)
    return peak_t, t_ibi, ibi, valid


def process_session(session: Session, cfg: ChainConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every processing step on one session.

    Returns
    -------
    (indicators, beats): one row per window, one row per detected beat.
    """
    cfg = cfg or ChainConfig()
    bvp = session.streams["BVP"]
    temp = session.streams["TEMP"]
    _, t_ibi, ibi, valid = ppg_beats(session, cfg)

    feats = hrv.compute_hrv(t_ibi, ibi, valid=valid, window_s=cfg.window_s, step_s=cfg.step_s, t_end_s=bvp.duration_s)
    tfeats = temperature.compute_temp_features(temp.t_ms / 1000.0, temp.values[:, 0], cfg.window_s, cfg.step_s)
    feats = feats.merge(tfeats, on="t_ms", how="left")

    # Freeze on RECENT quality: HR/RMSSD already use valid beats only, so the
    # window ratio would keep the output frozen long after the artifact ends.
    good = feats["recent_valid_ratio"] >= 0.5
    feats = artifacts.freeze(feats, FREEZE_COLUMNS, valid=good.to_numpy())
    feats = baseline.normalize_baseline(
        feats, NORM_COLUMNS, mode="calibration", calibration_s=cfg.calibration_s, calibration_start_s=cfg.calibration_start_s
    )
    feats["arousal"] = indices.arousal_index(feats)
    feats["arousal_terms"] = indices.arousal_terms(feats)
    if session.labels is not None:
        feats["label"] = session.label_at(feats["t_ms"].to_numpy())

    beats = pd.DataFrame({"t_ms": np.round(t_ibi * 1000).astype(np.int64), "ibi_ms": ibi, "valid": valid.astype(int)})
    return feats, beats
