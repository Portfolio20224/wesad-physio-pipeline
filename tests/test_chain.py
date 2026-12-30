import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from physiopipe import artifacts, baseline, indices, temperature
from physiopipe.analysis import condition_segments, windows_in_segments
from physiopipe.io.wesad import session_from_dict
from physiopipe.synthetic import generate_cohort, generate_session

from physiopipe.chain import ChainConfig, ppg_beats, process_session  # noqa: E402


def test_freeze_holds_then_expires():
    df = pd.DataFrame({"t_ms": np.arange(0, 60_000, 5_000), "hr_bpm": np.arange(12, dtype=float)})
    valid = np.ones(12, bool)
    valid[4:9] = False  # 25 s of artifact
    out = artifacts.freeze(df, ["hr_bpm"], valid, max_hold_s=10)
    assert list(out["frozen"][3:10]) == [0, 1, 1, 1, 1, 1, 0]
    assert out["hr_bpm"][4] == 3 and out["hr_bpm"][5] == 3  # held (5 s, 10 s)
    assert np.isnan(out["hr_bpm"][6])  # 15 s > max hold
    assert out["hr_bpm"][9] == 9  # back to live values


def test_acc_mask_flags_motion():
    fs = 32
    acc = np.tile([0.0, 0.0, 64.0], (fs * 20, 1))
    acc[fs * 10 : fs * 12] += np.random.default_rng(0).normal(0, 30, (fs * 2, 3))
    ok = artifacts.acc_motion_mask(acc, fs, np.array([5.0, 11.5, 18.0]))
    assert list(ok) == [True, False, True]


def test_temperature_slope_sign():
    t = np.arange(0, 120, 0.25)
    temp = 33 - 0.2 * t / 60  # -0.2 degC/min
    f = temperature.compute_temp_features(t, temp, window_s=60, step_s=5)
    assert np.allclose(f["temp_slope_c_per_min"], -0.2, atol=1e-6)


def test_baseline_modes():
    df = pd.DataFrame({"t_ms": np.arange(0, 600_000, 5_000)})
    df["hr_bpm"] = np.where(df["t_ms"] < 300_000, 70.0, 90.0) + np.random.default_rng(1).normal(0, 3, len(df))
    cal = baseline.normalize_baseline(df, ["hr_bpm"], mode="calibration", calibration_s=120)
    assert abs(cal.loc[cal.t_ms < 120_000, "hr_bpm_z"].median()) < 0.5
    assert cal.loc[cal.t_ms > 400_000, "hr_bpm_z"].median() > 4
    prot = baseline.normalize_baseline(df, ["hr_bpm"], mode="protocol", baseline_mask=(df.t_ms >= 300_000).to_numpy())
    assert abs(prot.loc[prot.t_ms > 400_000, "hr_bpm_z"].median()) < 0.5
    with pytest.raises(ValueError):
        baseline.normalize_baseline(df, ["hr_bpm"], mode="protocol")


def test_arousal_direction_and_range():
    df = pd.DataFrame({"hr_bpm_z": [0, 3, -2, np.nan], "rmssd_ms_z": [0, -2, 2, np.nan], "temp_slope_c_per_min_z": [0, -1, np.nan, np.nan]})
    a = indices.arousal_index(df)
    assert a[0] == pytest.approx(0.5)
    assert a[1] > 0.7 and a[2] < 0.3  # s = +2 and -2 z-units, k = 2
    assert np.isnan(a[3])


def test_evaluate_against_sam():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(8):
        for cond, idx, sam in [("baseline", 0.5, 2), ("stress", 0.8, 7), ("amusement", 0.55, 4)]:
            rows.append({"subject": f"S{s}", "condition": cond, "index_mean": idx + rng.normal(0, 0.03), "sam_arousal": sam, "sam_valence": int(rng.integers(3, 8))})
    r = indices.evaluate_against_sam(pd.DataFrame(rows))
    assert r["baseline_vs_stress"]["n_stress_higher"] == 8
    assert r["baseline_vs_stress"]["p_value"] < 0.01
    assert r["sam_arousal"]["spearman_within"] > 0.7


def test_condition_segments_numbers_meditations():
    events = pd.DataFrame({"t_ms": [0, 1000, 5000, 6000, 8000, 9000], "label_id": [0, 1, 4, 2, 4, 0]})
    segs = condition_segments(events, 10_000)
    assert list(segs["condition"]) == ["baseline", "meditation_1", "stress", "meditation_2"]
    ind = pd.DataFrame({"t_ms": [3000, 5500, 8000]})
    assert list(windows_in_segments(ind, segs, 2000).fillna("-")) == ["baseline", "-", "stress"]


def test_chain_end_to_end_on_synthetic():
    data, _ = generate_session(seed=4)
    feats, beats = process_session(session_from_dict(data))
    by = feats.groupby("label")
    assert by["hr_bpm"].median()[2] > by["hr_bpm"].median()[1] + 15  # stress vs baseline
    assert by["rmssd_ms"].median()[2] < by["rmssd_ms"].median()[1]
    assert by["arousal"].median()[2] > 0.8 and by["arousal"].median()[4] < 0.35
    frozen_t = feats.loc[feats.frozen == 1, "t_ms"] / 1000
    assert len(frozen_t) and frozen_t.between(300, 325).all()  # only around the 300-310 s artifact
    assert (beats["valid"] == 0).sum() < 0.05 * len(beats)


def test_cohort_has_quest(tmp_path):
    subjects = generate_cohort(tmp_path, n=2)
    for s in subjects:
        assert (tmp_path / s / f"{s}.pkl").exists() and (tmp_path / s / f"{s}_quest.csv").exists()
