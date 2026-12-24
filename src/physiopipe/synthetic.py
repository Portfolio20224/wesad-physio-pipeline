"""Synthetic WESAD-like sessions with known ground truth.

Used for tests, for the example data shipped with the repo (WESAD itself
cannot be redistributed) and for the demo when the real data is absent.

The generated dictionary has the same layout as ``SX.pkl``, so the whole
pipeline runs on it unchanged.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .io.wesad import LABEL_FS, WRIST_FS


@dataclass
class Segment:
    start_s: float
    end_s: float
    label: int
    hr_bpm: float
    rsa: float = 0.04  # relative IBI modulation by breathing (drives RMSSD)
    temp_slope_c_per_min: float = 0.0


DEFAULT_PROTOCOL: list[Segment] = [
    Segment(0, 30, 0, 72),
    Segment(30, 210, 1, 70, rsa=0.05),
    Segment(210, 240, 0, 78),
    Segment(240, 420, 2, 92, rsa=0.015, temp_slope_c_per_min=-0.15),
    Segment(420, 450, 0, 80),
    Segment(450, 600, 4, 64, rsa=0.07, temp_slope_c_per_min=0.05),
]


@dataclass
class GroundTruth:
    peak_times_s: np.ndarray
    ibi_ms: np.ndarray
    artifact_intervals_s: list[tuple[float, float]] = field(default_factory=list)


def _segment_at(t: float, protocol: list[Segment]) -> Segment:
    for seg in protocol:
        if seg.start_s <= t < seg.end_s:
            return seg
    return protocol[-1]


def _beat_times(duration_s: float, protocol: list[Segment], rng: np.random.Generator) -> np.ndarray:
    beats = []
    t = 0.3
    breath_hz = 0.25
    while t < duration_s:
        beats.append(t)
        seg = _segment_at(t, protocol)
        ibi = 60.0 / seg.hr_bpm
        ibi *= 1.0 + seg.rsa * np.sin(2 * np.pi * breath_hz * t)
        ibi += rng.normal(0.0, 0.008)
        t += max(ibi, 0.3)
    return np.asarray(beats)


def generate_session(
    duration_s: float = 600.0,
    protocol: list[Segment] | None = None,
    artifacts: list[tuple[float, float]] | None = None,
    noise: float = 0.03,
    seed: int = 0,
    subject: str = "SYN1",
) -> tuple[dict, GroundTruth]:
    """Generate a WESAD-like session dictionary and its ground truth.

    ``artifacts`` lists (start_s, end_s) intervals where wrist motion
    corrupts the BVP and shows up on the accelerometer.
    """
    rng = np.random.default_rng(seed)
    protocol = protocol or DEFAULT_PROTOCOL
    artifacts = [(300.0, 310.0)] if artifacts is None else artifacts

    # --- BVP (64 Hz): one systolic + one diastolic gaussian per beat -------
    fs = WRIST_FS["BVP"]
    t = np.arange(int(duration_s * fs)) / fs
    bvp = np.zeros_like(t)
    beats = _beat_times(duration_s, protocol, rng)
    systolic_delay = 0.15
    for tb in beats:
        lo, hi = np.searchsorted(t, [tb - 0.2, tb + 1.2])
        tt = t[lo:hi] - tb
        bvp[lo:hi] += np.exp(-0.5 * ((tt - systolic_delay) / 0.05) ** 2)
        bvp[lo:hi] += 0.35 * np.exp(-0.5 * ((tt - 0.42) / 0.07) ** 2)
    bvp -= bvp.mean()
    bvp += 0.3 * np.sin(2 * np.pi * 0.05 * t)  # slow baseline wander
    bvp += rng.normal(0, noise, t.size)

    # --- ACC (32 Hz, 1/64 g): gravity on z + small tremor -----------------
    fs_acc = WRIST_FS["ACC"]
    t_acc = np.arange(int(duration_s * fs_acc)) / fs_acc
    acc = np.column_stack(
        [rng.normal(0, 1.0, t_acc.size), rng.normal(0, 1.0, t_acc.size), 64 + rng.normal(0, 1.0, t_acc.size)]
    )

    for a0, a1 in artifacts:
        m = (t >= a0) & (t < a1)
        bvp[m] += rng.normal(0, 1.5, m.sum()) + 2.0 * np.sin(2 * np.pi * 1.7 * t[m])
        ma = (t_acc >= a0) & (t_acc < a1)
        acc[ma] += rng.normal(0, 25.0, (ma.sum(), 3))

    bvp *= 50.0  # E4-like amplitude

    # --- TEMP (4 Hz) -------------------------------------------------------
    fs_temp = WRIST_FS["TEMP"]
    t_temp = np.arange(int(duration_s * fs_temp)) / fs_temp
    temp = np.empty_like(t_temp)
    level = 33.0
    for i, ti in enumerate(t_temp):
        level += _segment_at(ti, protocol).temp_slope_c_per_min / 60.0 / fs_temp
        temp[i] = level
    temp += rng.normal(0, 0.01, t_temp.size)
    temp = np.round(temp / 0.02) * 0.02  # E4 resolution

    # --- EDA (4 Hz), only to keep the structure complete -------------------
    eda = 1.0 + 0.1 * np.sin(2 * np.pi * t_temp / 120.0) + rng.normal(0, 0.005, t_temp.size)

    # --- Labels (700 Hz) ---------------------------------------------------
    n_lab = int(duration_s * LABEL_FS)
    t_lab = np.arange(n_lab) / LABEL_FS
    labels = np.zeros(n_lab, dtype=np.int8)
    for seg in protocol:
        labels[(t_lab >= seg.start_s) & (t_lab < seg.end_s)] = seg.label

    data = {
        "subject": subject,
        "signal": {
            "wrist": {"BVP": bvp[:, None], "ACC": acc, "EDA": eda[:, None], "TEMP": temp[:, None]},
        },
        "label": labels,
    }
    peaks = beats + systolic_delay
    peaks = peaks[peaks < duration_s]
    truth = GroundTruth(peak_times_s=peaks, ibi_ms=np.diff(peaks) * 1000.0, artifact_intervals_s=list(artifacts))
    return data, truth


def save_as_wesad(data: dict, root: str | Path) -> Path:
    """Write a generated session as ``root/<subject>/<subject>.pkl``."""
    folder = Path(root) / data["subject"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{data['subject']}.pkl"
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return path
