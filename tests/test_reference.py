import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physiopipe.chain import ChainConfig, ppg_beats
from physiopipe.io.wesad import load_subject, session_from_dict
from physiopipe.reference import detect_r_peaks, match_beats
from physiopipe.synthetic import generate_session, save_as_wesad

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synth():
    return generate_session(duration_s=300, seed=7)


def test_r_peaks_match_truth(synth):
    data, truth = synth
    r = detect_r_peaks(data["signal"]["chest"]["ECG"][:, 0], 700.0)
    assert len(r) == len(truth.r_peak_times_s)
    err = np.abs(r - truth.r_peak_times_s)
    assert np.median(err) < 0.001 and err.max() < 0.005


def test_r_peaks_inverted_ecg(synth):
    data, truth = synth
    r = detect_r_peaks(-data["signal"]["chest"]["ECG"][:, 0], 700.0)
    assert abs(len(r) - len(truth.r_peak_times_s)) <= 1


def test_match_beats_counts_misses_and_extras():
    ref = np.arange(0, 100, 0.8)
    test = ref + 0.25
    test = np.sort(np.r_[np.delete(test, [10, 20, 30]), [5.0, 50.1]])  # 3 missed, 2 extra
    m = match_beats(ref, test)
    assert m["lag_s"] == pytest.approx(0.25, abs=0.01)
    assert m["sensitivity"] == pytest.approx((len(ref) - 3) / len(ref))
    assert m["precision"] == pytest.approx((len(ref) - 3) / len(test))


@pytest.mark.parametrize("method", ["prominence", "elgendi"])
def test_detectors_against_ecg(synth, method):
    data, _ = synth
    sess = session_from_dict(data, ecg=True)
    r = detect_r_peaks(sess.streams["ECG"].values[:, 0], 700.0)
    peak_t, *_ = ppg_beats(sess, ChainConfig(peak_method=method))
    m = match_beats(r, peak_t)
    assert m["sensitivity"] > 0.95 and m["precision"] > 0.95
    assert m["lag_s"] == pytest.approx(0.15, abs=0.02)


def test_export_npz_roundtrip(tmp_path, synth):
    save_as_wesad(synth[0], tmp_path / "raw")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_subset.py"), "--data-root", str(tmp_path / "raw"), "--subject", "SYN1", "--out", str(tmp_path / "exp")],
        check=True, capture_output=True,
    )
    a = load_subject(tmp_path / "raw", "SYN1", ecg=True)
    b = load_subject(tmp_path / "exp", "SYN1", ecg=True)
    assert set(a.streams) == set(b.streams)
    np.testing.assert_allclose(a.streams["BVP"].values, b.streams["BVP"].values, rtol=1e-6)
    np.testing.assert_array_equal(a.labels, b.labels)
