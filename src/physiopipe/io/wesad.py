"""Loading WESAD and putting every stream on a common millisecond timeline.

Reference: WESAD readme (Schmidt et al., ICMI 2018).

Key facts from the readme that this module relies on:
- ``SX.pkl`` holds data already synchronised between the chest device
  (RespiBAN) and the wrist device (Empatica E4). Labels share the RespiBAN
  start time, so t = 0 ms is the start of the RespiBAN recording.
- Wrist sampling rates: BVP 64 Hz, ACC 32 Hz (units of 1/64 g),
  EDA 4 Hz, TEMP 4 Hz. Chest signals and labels: 700 Hz.
- Label IDs: 0 transient, 1 baseline, 2 stress, 3 amusement, 4 meditation,
  5/6/7 to be ignored.
- S1 and S12 do not exist.
- E4 files HR.csv and IBI.csv are derived data and must not be used as input.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

WRIST_FS: dict[str, float] = {"BVP": 64.0, "ACC": 32.0, "EDA": 4.0, "TEMP": 4.0}
CHEST_FS: float = 700.0
LABEL_FS: float = 700.0

WRIST_COLUMNS: dict[str, list[str]] = {
    "BVP": ["bvp"],
    "ACC": ["acc_x", "acc_y", "acc_z"],
    "EDA": ["eda_us"],
    "TEMP": ["temp_c"],
}
WRIST_UNITS: dict[str, str] = {
    "BVP": "a.u. (E4 photoplethysmograph)",
    "ACC": "1/64 g",
    "EDA": "microsiemens",
    "TEMP": "degC",
}

LABEL_NAMES: dict[int, str] = {
    0: "transient",
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
    5: "ignore",
    6: "ignore",
    7: "ignore",
}

SUBJECTS: list[str] = [f"S{i}" for i in range(2, 18) if i != 12]

# Condition names as written on the "# ORDER" line of SX_quest.csv.
QUEST_CONDITIONS: dict[str, str] = {
    "Base": "baseline",
    "TSST": "stress",
    "Fun": "amusement",
    "Medi 1": "meditation_1",
    "Medi 2": "meditation_2",
}
QUEST_IGNORED = {"bRead", "fRead", "sRead"}


@dataclass
class Stream:
    """One sensor stream at its native sampling rate.

    ``t_ms`` is the time of each sample in integer milliseconds since the
    session start (shared by every stream of the session).
    """

    name: str
    fs: float
    t_ms: np.ndarray
    values: np.ndarray  # shape (n_samples, n_channels)
    columns: list[str]
    unit: str = ""

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        if len(self.t_ms) != len(self.values):
            raise ValueError(f"{self.name}: t_ms and values lengths differ")
        if self.values.shape[1] != len(self.columns):
            raise ValueError(f"{self.name}: {self.values.shape[1]} channels, {len(self.columns)} column names")

    @property
    def duration_s(self) -> float:
        return len(self.t_ms) / self.fs

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.values, columns=self.columns)
        df.insert(0, "t_ms", self.t_ms)
        return df


@dataclass
class Session:
    subject: str
    streams: dict[str, Stream]
    events: pd.DataFrame  # t_ms, label_id, label_name, event
    label_fs: float = LABEL_FS
    labels: np.ndarray | None = field(default=None, repr=False)

    def label_at(self, t_ms: np.ndarray) -> np.ndarray:
        """Protocol label at arbitrary times (nearest previous label sample)."""
        if self.labels is None:
            raise ValueError("labels not loaded")
        idx = np.clip((np.asarray(t_ms) * self.label_fs / 1000.0).astype(int), 0, len(self.labels) - 1)
        return self.labels[idx]


def time_axis_ms(n_samples: int, fs: float) -> np.ndarray:
    """Integer millisecond timestamps for ``n_samples`` at ``fs`` Hz, starting at 0."""
    return np.round(np.arange(n_samples) * 1000.0 / fs).astype(np.int64)


def load_pkl(path: str | Path) -> dict:
    """Load a WESAD ``SX.pkl`` (pickled with Python 2, hence ``latin1``)."""
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def labels_to_events(labels: np.ndarray, fs: float = LABEL_FS) -> pd.DataFrame:
    """Turn the 700 Hz label vector into a table of condition changes.

    Each row marks the start of a new protocol segment, which is how the
    session format stores event markers.
    """
    labels = np.asarray(labels).astype(int).ravel()
    if labels.size == 0:
        return pd.DataFrame(columns=["t_ms", "label_id", "label_name", "event"])
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate([[0], change])
    ids = labels[starts]
    return pd.DataFrame(
        {
            "t_ms": np.round(starts * 1000.0 / fs).astype(np.int64),
            "label_id": ids,
            "label_name": [LABEL_NAMES.get(int(i), "unknown") for i in ids],
            "event": "condition_start",
        }
    )


def session_from_dict(data: dict, include_chest: bool = False, ecg: bool = False) -> Session:
    """Build a :class:`Session` from the dictionary stored in ``SX.pkl``.

    ``ecg=True`` adds only the chest ECG (700 Hz) as stream ``"ECG"``: the
    beat-by-beat reference used to validate the PPG. ``include_chest`` adds
    every chest channel (heavy).
    """
    wrist = data["signal"]["wrist"]
    streams: dict[str, Stream] = {}
    for name, fs in WRIST_FS.items():
        if name not in wrist:
            continue
        values = np.asarray(wrist[name], dtype=float)
        streams[name] = Stream(
            name=name,
            fs=fs,
            t_ms=time_axis_ms(len(values), fs),
            values=values,
            columns=WRIST_COLUMNS[name],
            unit=WRIST_UNITS[name],
        )

    chest = data["signal"].get("chest", {})
    if ecg and "ECG" in chest:
        v = np.asarray(chest["ECG"], dtype=np.float32)
        streams["ECG"] = Stream(name="ECG", fs=CHEST_FS, t_ms=time_axis_ms(len(v), CHEST_FS), values=v, columns=["ecg"], unit="mV")

    if include_chest and "chest" in data["signal"]:
        for name, values in data["signal"]["chest"].items():
            values = np.asarray(values, dtype=float)
            if values.ndim == 1:
                values = values[:, None]
            cols = [f"{name.lower()}_{i}" for i in range(values.shape[1])] if values.shape[1] > 1 else [name.lower()]
            streams[f"chest_{name}"] = Stream(
                name=f"chest_{name}", fs=CHEST_FS, t_ms=time_axis_ms(len(values), CHEST_FS), values=values, columns=cols
            )

    labels = np.asarray(data["label"]).astype(int).ravel()
    return Session(
        subject=str(data.get("subject", "unknown")),
        streams=streams,
        events=labels_to_events(labels, LABEL_FS),
        labels=labels,
    )


def load_subject(root: str | Path, subject: str, include_chest: bool = False, ecg: bool = False) -> Session:
    """Load one subject: ``root/SX/SX.pkl``, or the light export ``root/SX/SX.npz``."""
    folder = Path(root) / subject
    pkl, npz = folder / f"{subject}.pkl", folder / f"{subject}.npz"
    if pkl.exists():
        return session_from_dict(load_pkl(pkl), include_chest=include_chest, ecg=ecg)
    if npz.exists():
        return session_from_dict(load_npz(npz), ecg=ecg)
    raise FileNotFoundError(f"{pkl} not found. See data/README.md for how to get WESAD.")


def load_npz(path: str | Path) -> dict:
    """Read the light export written by scripts/export_subset.py, as a pkl-like dict."""
    z = np.load(path, allow_pickle=False)
    wrist = {k: z[k] for k in ("BVP", "ACC", "EDA", "TEMP") if k in z}
    chest = {"ECG": z["ECG"]} if "ECG" in z else {}
    return {"subject": str(z["subject"]), "signal": {"wrist": wrist, "chest": chest}, "label": z["label"]}


# ---------------------------------------------------------------------------
# Self-reports (SX_quest.csv)
# ---------------------------------------------------------------------------

def _min_sec_to_s(token: str) -> float:
    """Convert the readme's ``minutes.seconds`` format to seconds.

    ``"7.08"`` -> 7 min 8 s -> 428 s. A one-digit seconds part such as
    ``"39.5"`` is read as 39 min 50 s (the value written as a float with
    its trailing zero dropped). Check this against the real files.
    """
    token = token.strip()
    if "." not in token:
        return float(token) * 60.0
    minutes, seconds = token.split(".", 1)
    if len(seconds) == 1:
        seconds += "0"
    return int(minutes) * 60.0 + int(seconds)


def parse_quest(path: str | Path) -> dict:
    """Parse ``SX_quest.csv``: protocol order, segment times, SAM, PANAS, STAI.

    Returns a dict with:
    - ``protocol``: DataFrame (condition, start_s, end_s) for the five
      conditions, reading tasks removed;
    - ``sam``: DataFrame (condition, valence, arousal), one row per condition,
      in protocol order;
    - ``panas`` / ``stai``: lists of answer lists, in protocol order.
    """
    rows: dict[str, list[list[str]]] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(";")]
            if not parts or not parts[0].startswith("#"):
                continue
            key = parts[0].lstrip("#").strip().upper()
            values = [p for p in parts[1:] if p != ""]
            rows.setdefault(key, []).append(values)

    order = rows["ORDER"][0]
    starts = rows["START"][0]
    ends = rows["END"][0]
    protocol = []
    for name, s, e in zip(order, starts, ends):
        if name in QUEST_IGNORED:
            continue
        protocol.append(
            {"condition": QUEST_CONDITIONS.get(name, name), "start_s": _min_sec_to_s(s), "end_s": _min_sec_to_s(e)}
        )
    protocol_df = pd.DataFrame(protocol)

    conditions = list(protocol_df["condition"])
    sam_rows = []
    for cond, vals in zip(conditions, rows.get("DIM", [])):
        sam_rows.append({"condition": cond, "valence": float(vals[0]), "arousal": float(vals[1])})

    return {
        "protocol": protocol_df,
        "sam": pd.DataFrame(sam_rows),
        "panas": [[float(v) for v in r] for r in rows.get("PANAS", [])],
        "stai": [[float(v) for v in r] for r in rows.get("STAI", [])],
    }
