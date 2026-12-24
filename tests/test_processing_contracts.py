"""Expected behaviour of the processing steps, written before the code.

Each test is marked xfail while its function raises NotImplementedError.
Once a function is implemented the test runs for real: it must pass, or it
fails like any other test. Remove the marker when a step is done.
"""

import numpy as np
import pytest

from physiopipe import artifacts, filtering, hrv, peaks
from physiopipe.synthetic import Segment, generate_session

todo = pytest.mark.xfail(raises=NotImplementedError, reason="step not implemented yet", strict=False)

STEADY = [Segment(0, 300, 1, 75.0, rsa=0.04)]


@pytest.fixture(scope="module")
def clean():
    data, truth = generate_session(duration_s=300, protocol=STEADY, artifacts=[], seed=2)
    return data["signal"]["wrist"]["BVP"][:, 0], truth


@todo
def test_filter_keeps_length_and_removes_offset(clean):
    x, _ = clean
    y = filtering.filter_ppg(x + 1000.0, 64.0)
    assert y.shape == x.shape
    assert abs(np.mean(y)) < 0.05 * np.std(y)


@todo
def test_causal_blocks_equal_whole_signal(clean):
    x, _ = clean
    whole = filtering.filter_ppg(x, 64.0, causal=True)
    f = filtering.CausalBandpass(64.0)
    blocks = np.concatenate([f.process(b) for b in np.array_split(x, 37)])
    np.testing.assert_allclose(blocks, whole, rtol=1e-9, atol=1e-9)


@todo
def test_peaks_match_ground_truth(clean):
    x, truth = clean
    t = peaks.detect_peaks(filtering.filter_ppg(x, 64.0), 64.0)
    assert abs(len(t) - len(truth.peak_times_s)) <= 2
    hr = 60000.0 / np.median(np.diff(t) * 1000)
    assert abs(hr - 75.0) < 2.0


@todo
def test_refinement_improves_timing(clean):
    x, truth = clean
    y = filtering.filter_ppg(x, 64.0)
    def err(tp):
        return np.median([np.min(np.abs(truth.peak_times_s - p)) for p in tp])
    assert err(peaks.detect_peaks(y, 64.0, refine=True)) < err(peaks.detect_peaks(y, 64.0, refine=False))


@todo
def test_ibi_mask_rejects_implausible():
    ibi = np.array([800, 810, 790, 250, 805, 2500, 800, 1300, 795], dtype=float)
    valid = artifacts.ibi_artifact_mask(ibi)
    assert not valid[3] and not valid[5] and not valid[7]
    assert valid[0] and valid[1] and valid[8]


@todo
def test_hrv_on_known_series():
    ibi = np.tile([800.0, 820.0], 200)  # successive differences are all 20 ms
    t = np.cumsum(ibi) / 1000.0
    df = hrv.compute_hrv(t, ibi, window_s=60, step_s=5)
    assert set(hrv.HRV_COLUMNS) <= set(df.columns)
    steady = df.dropna(subset=["rmssd_ms"])
    assert np.allclose(steady["rmssd_ms"], 20.0, atol=0.5)
    assert np.allclose(steady["hr_bpm"], 60000 / 810, atol=0.5)
