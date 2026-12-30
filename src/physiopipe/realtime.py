"""Real-time processing: the same chain, causal, block by block.

:class:`StreamingProcessor` receives blocks of raw samples (BVP, ACC, TEMP)
as a sensor would deliver them and emits one indicator row every
``step_s``. It reuses the offline functions on rolling buffers, so the two
modes compute the same quantities; the differences are listed below and
measured by tests/test_realtime.py.

Differences with the offline chain (all imposed by causality)
- Filter: single-pass causal band-pass with its state kept between blocks
  (offline: zero-phase). The constant group delay shifts beat times but not
  the intervals.
- Peaks: detected on the last ``buffer_s`` seconds; a peak is accepted once
  it is ``guard_s`` old, so that its whole pulse is available for the
  quality index.
- IBI consistency: median of the current and 4 PREVIOUS plausible intervals
  (offline: centred, 2 before and 2 after).
- Calibration: z-scores exist only once the calibration period is over;
  during it the rows have ``calibrating = 1`` and no z-score / arousal. It is
  extended (up to 3 extra minutes) until it holds 30 s of live pulse, and
  frozen windows are left out of its statistics.
- Each window is emitted ``emit_delay_s`` after its end (default 1 s), the
  time for its last beats to be accepted. Latency of an indicator = window
  end -> emission = ``emit_delay_s`` + at most one block.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import artifacts, baseline, indices, peaks
from .chain import FREEZE_COLUMNS, NORM_COLUMNS, ChainConfig
from .filtering import CausalBandpass
from .hrv import hrv_window
from .temperature import temp_window


@dataclass
class _Buffer:
    """Rolling buffer of samples with the absolute index of its first sample."""

    fs: float
    keep_s: float
    data: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    start: int = 0  # absolute sample index of data[0]

    def append(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=float)
        self.data = block.copy() if self.data.size == 0 else np.concatenate([self.data, block])
        excess = len(self.data) - int(self.keep_s * self.fs)
        if excess > 0:
            self.data = self.data[excess:]
            self.start += excess

    @property
    def end_s(self) -> float:
        return (self.start + len(self.data)) / self.fs


class StreamingProcessor:
    def __init__(
        self,
        cfg: ChainConfig | None = None,
        fs_bvp: float = 64.0,
        fs_acc: float = 32.0,
        fs_temp: float = 4.0,
        buffer_s: float = 12.0,
        guard_s: float = 0.8,
        emit_delay_s: float = 1.0,
        max_hold_s: float = 10.0,
        min_calib_windows: int = 6,
        max_calib_extra_s: float = 180.0,
    ) -> None:
        self.cfg = cfg or ChainConfig()
        lo, hi = peaks.PEAK_METHODS[self.cfg.peak_method]
        self.filter = CausalBandpass(fs_bvp, lo, hi)
        self.bvp = _Buffer(fs_bvp, buffer_s)
        self.acc = _Buffer(fs_acc, 4.0)
        self.temp = _Buffer(fs_temp, self.cfg.window_s + 5.0)
        self.guard_s = guard_s
        self.emit_delay_s = emit_delay_s
        self.max_hold_s = max_hold_s
        self.min_calib_windows = min_calib_windows
        self.max_calib_extra_s = max_calib_extra_s
        self.calib_end_s: float | None = None  # when calibration actually ended

        self.peak_times: list[float] = []
        self.peak_sqi: list[float] = []
        self.templates: deque = deque(maxlen=20)
        self.t_ibi: list[float] = []
        self.ibi: list[float] = []
        self.valid: list[bool] = []

        self.next_end_s = self.cfg.window_s
        self.last_hold: dict[str, tuple[float, float]] = {}
        self.calib_rows: list[dict] = []
        self.calib_stats: dict[str, tuple[float, float]] | None = None

    # ------------------------------------------------------------------ beats
    def _shape(self, x: np.ndarray) -> np.ndarray:
        return np.gradient(x) if self.cfg.peak_method == "slope" else x

    def _update_beats(self, now_s: float) -> None:
        fs = self.bvp.fs
        x = self.bvp.data
        if x.size < int(3 * fs):
            return
        found = peaks.detect_peaks(x, fs, method=self.cfg.peak_method) + self.bvp.start / fs
        last = self.peak_times[-1] if self.peak_times else -np.inf
        min_gap = 60.0 / 200.0
        shape = self._shape(x)
        a, b = int(round(0.25 * fs)), int(round(0.6 * fs))
        for t in found:
            if t <= last + min_gap or t > now_s - self.guard_s:
                continue
            i = int(round(t * fs)) - self.bvp.start
            seg = shape[i - a : i + b] if i - a >= 0 and i + b <= shape.size else None
            q = np.nan
            if seg is not None and len(self.templates) >= 5:
                tm = np.median(np.asarray(self.templates), axis=0)
                den = np.std(tm) * np.std(seg)
                q = float(np.mean((tm - tm.mean()) * (seg - seg.mean())) / den) if den > 0 else np.nan
            if seg is not None:
                self.templates.append(seg.copy())
            self._add_beat(t, q)
            last = t

    def _add_beat(self, t: float, q: float) -> None:
        if self.peak_times:
            ibi = (t - self.peak_times[-1]) * 1000.0
            prev = [v for v in self.ibi[-4:] if 300.0 <= v <= 2000.0]
            plausible = 300.0 <= ibi <= 2000.0
            med = np.median(prev + [ibi]) if plausible else np.nan
            ok = plausible and abs(ibi - med) / med <= 0.25
            if ok and self.cfg.use_acc and self.acc.data.size:
                ok = bool(artifacts.acc_motion_mask(self.acc.data, self.acc.fs, np.array([t - self.acc.start / self.acc.fs]),
                                                    threshold_g=self.cfg.acc_threshold_g)[0])
            if ok and self.cfg.sqi_threshold is not None:
                q_prev = self.peak_sqi[-1]
                ok = np.nan_to_num(q, nan=-1) >= self.cfg.sqi_threshold and np.nan_to_num(q_prev, nan=-1) >= self.cfg.sqi_threshold
            self.t_ibi.append(t)
            self.ibi.append(ibi)
            self.valid.append(bool(ok))
        self.peak_times.append(t)
        self.peak_sqi.append(q)
        # Keep what the longest window (HF) needs.
        horizon = t - max(self.cfg.window_s, 120.0) - 10.0
        while self.t_ibi and self.t_ibi[0] < horizon:
            self.t_ibi.pop(0), self.ibi.pop(0), self.valid.pop(0)
        if len(self.peak_times) > 400:
            del self.peak_times[:-200], self.peak_sqi[:-200]

    # ---------------------------------------------------------------- windows
    def _window_row(self, e: float) -> dict:
        cfg = self.cfg
        row = hrv_window(np.array(self.t_ibi), np.array(self.ibi), np.array(self.valid, dtype=bool), e, cfg.window_s)
        t_temp = (self.temp.start + np.arange(self.temp.data.size)) / self.temp.fs
        row["temp_mean_c"], row["temp_slope_c_per_min"] = temp_window(t_temp, self.temp.data, e, cfg.window_s)

        # Freeze, column by column, exactly like artifacts.freeze.
        good = row["recent_valid_ratio"] >= 0.5
        for col in FREEZE_COLUMNS:
            v = row[col]
            if good:
                if np.isfinite(v):
                    self.last_hold[col] = (v, e)
            elif col in self.last_hold and e - self.last_hold[col][1] <= self.max_hold_s:
                row[col] = self.last_hold[col][0]
            else:
                row[col] = np.nan
        row["frozen"] = int(not good)

        # Calibration, then z-scores and arousal. Calibration lasts
        # ``calibration_s`` but is extended (up to ``max_calib_extra_s``) until
        # it holds ``min_calib_windows`` windows with a live HR: a participant
        # who moves at the start would otherwise get no pulse reference.
        calib_end = cfg.calibration_start_s + cfg.calibration_s
        n_pulse = sum(np.isfinite(r["hr_bpm"]) and not r["frozen"] for r in self.calib_rows)
        still = e <= calib_end or (n_pulse < self.min_calib_windows and e <= calib_end + self.max_calib_extra_s)
        if self.calib_stats is None and still:
            if e >= cfg.calibration_start_s:
                self.calib_rows.append(row.copy())
            row["calibrating"] = 1
            for col in NORM_COLUMNS:
                row[f"{col}_z"] = np.nan
            row["arousal"], row["arousal_terms"] = np.nan, 0
            return row
        if self.calib_stats is None:
            self.calib_end_s = e
            cal = pd.DataFrame(self.calib_rows)
            cal = cal[cal["frozen"] == 0] if len(cal) else cal
            self.calib_stats = {}
            for col in NORM_COLUMNS:
                c, s = baseline.baseline_stats(cal[col].to_numpy() if len(cal) else np.empty(0))
                s = max(s, baseline.MIN_SCALE.get(col, 1e-9)) if np.isfinite(s) else np.nan
                self.calib_stats[col] = (c, s)
        row["calibrating"] = 0
        for col in NORM_COLUMNS:
            c, s = self.calib_stats[col]
            row[f"{col}_z"] = (row[col] - c) / s
        one = pd.DataFrame([row])
        row["arousal"] = float(indices.arousal_index(one).iloc[0])
        row["arousal_terms"] = int(indices.arousal_terms(one).iloc[0])
        return row

    # ------------------------------------------------------------------- API
    def process_block(self, t_ms_end: int, blocks: dict[str, np.ndarray]) -> list[dict]:
        """Consume one block per stream (raw samples up to ``t_ms_end``).

        Returns the indicator rows that became due (usually 0 or 1).
        """
        if "BVP" in blocks and len(blocks["BVP"]):
            self.bvp.append(self.filter.process(np.asarray(blocks["BVP"]).ravel()))
        if "ACC" in blocks and len(blocks["ACC"]):
            a = np.asarray(blocks["ACC"], dtype=float)
            if self.acc.data.size == 0:
                self.acc.data = np.empty((0, a.shape[1]))
            self.acc.data = np.vstack([self.acc.data, a])
            excess = len(self.acc.data) - int(self.acc.keep_s * self.acc.fs)
            if excess > 0:
                self.acc.data, self.acc.start = self.acc.data[excess:], self.acc.start + excess
        if "TEMP" in blocks and len(blocks["TEMP"]):
            self.temp.append(np.asarray(blocks["TEMP"]).ravel())

        now = t_ms_end / 1000.0
        self._update_beats(now)
        rows = []
        while now >= self.next_end_s + self.emit_delay_s:
            row = self._window_row(self.next_end_s)
            row["emitted_ms"] = int(t_ms_end)
            rows.append(row)
            self.next_end_s += self.cfg.step_s
        return rows
