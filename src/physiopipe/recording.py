"""Session recording format: one file per sensor, millisecond timestamps, event markers.

Layout of a recorded session folder::

    <out>/<subject>/
        session.json      metadata: subject, format version, streams, units, rates
        BVP.csv           t_ms, bvp
        ACC.csv           t_ms, acc_x, acc_y, acc_z
        TEMP.csv          t_ms, temp_c
        EDA.csv           t_ms, eda_us
        events.csv        t_ms, label_id, label_name, event
        indicators.csv    (written by the pipeline) t_ms, hr_bpm, rmssd_ms, ...

All ``t_ms`` share the same origin (session start). See docs/session_format.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .io.wesad import Session, Stream

FORMAT_VERSION = "0.1"


def write_session(session: Session, out_dir: str | Path) -> Path:
    folder = Path(out_dir) / session.subject
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "format_version": FORMAT_VERSION,
        "subject": session.subject,
        "time_origin": "session start (WESAD: RespiBAN recording start)",
        "time_unit": "ms",
        "streams": {},
    }
    for name, stream in session.streams.items():
        stream.to_frame().to_csv(folder / f"{name}.csv", index=False, float_format="%.6g")
        meta["streams"][name] = {
            "file": f"{name}.csv",
            "fs_hz": stream.fs,
            "columns": stream.columns,
            "unit": stream.unit,
            "n_samples": int(len(stream.t_ms)),
        }
    session.events.to_csv(folder / "events.csv", index=False)
    meta["events_file"] = "events.csv"
    (folder / "session.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return folder


def write_indicators(indicators: pd.DataFrame, folder: str | Path) -> Path:
    """Write the timestamped indicator stream next to the raw streams."""
    path = Path(folder) / "indicators.csv"
    indicators.to_csv(path, index=False, float_format="%.6g")
    meta_path = Path(folder) / "session.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["indicators_file"] = "indicators.csv"
        meta["indicator_columns"] = list(indicators.columns)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return path


def read_session(folder: str | Path) -> Session:
    """Read a recorded session back (round-trip of :func:`write_session`)."""
    folder = Path(folder)
    meta = json.loads((folder / "session.json").read_text())
    streams = {}
    for name, info in meta["streams"].items():
        df = pd.read_csv(folder / info["file"])
        streams[name] = Stream(
            name=name,
            fs=info["fs_hz"],
            t_ms=df["t_ms"].to_numpy(),
            values=df[info["columns"]].to_numpy(),
            columns=info["columns"],
            unit=info.get("unit", ""),
        )
    events = pd.read_csv(folder / meta["events_file"])
    return Session(subject=meta["subject"], streams=streams, events=events)
