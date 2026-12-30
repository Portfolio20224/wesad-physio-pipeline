import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from physiopipe.chain import ChainConfig, process_session
from physiopipe.io.wesad import session_from_dict
from physiopipe.realtime import StreamingProcessor
from physiopipe.synthetic import generate_session

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realtime_sim import replay  # noqa: E402


@pytest.fixture(scope="module")
def runs():
    sess = session_from_dict(generate_session(seed=3)[0])
    off, _ = process_session(sess, ChainConfig())
    sp = StreamingProcessor(ChainConfig())
    rows = []
    for t_end, blocks in replay(sess, 250, 0):
        rows += sp.process_block(t_end, blocks)
    return off, pd.DataFrame(rows)


def test_realtime_matches_offline(runs):
    off, rt = runs
    m = off.merge(rt, on="t_ms", suffixes=("_off", "_rt"))
    post = m[m["calibrating"] == 0]
    both = post["hr_bpm_off"].notna() & post["hr_bpm_rt"].notna()
    assert both.mean() > 0.95
    assert ((post["hr_bpm_off"] - post["hr_bpm_rt"]).abs()[both] < 1).mean() > 0.97
    assert ((post["arousal_off"] - post["arousal_rt"]).abs() < 0.05).mean() > 0.9
    assert (post["frozen_off"] == post["frozen_rt"]).mean() > 0.95


def test_latency_and_calibration(runs):
    _, rt = runs
    assert (rt["emitted_ms"] - rt["t_ms"]).between(1000, 1250).all()
    cal = rt[rt["t_ms"] <= 120_000]
    assert (cal["calibrating"] == 1).all() and cal["arousal"].isna().all()
    assert rt.loc[rt["t_ms"] > 120_000, "arousal"].notna().mean() > 0.9


def test_osc_roundtrip():
    pytest.importorskip("pythonosc")
    from pythonosc.dispatcher import Dispatcher
    from pythonosc.osc_server import ThreadingOSCUDPServer

    from physiopipe.osc_out import OscSender

    got = {}
    d = Dispatcher()
    d.map("/physio/*", lambda addr, *a: got.__setitem__(addr, a[0]))
    server = ThreadingOSCUDPServer(("127.0.0.1", 0), d)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        s = OscSender("127.0.0.1", port)
        s.send_indicators("P1", {"hr_bpm": 250.0, "rmssd_ms": np.nan, "arousal": 0.7, "frozen": 1, "recent_valid_ratio": 0.4, "arousal_terms": 1, "calibrating": 0})
        s.send_group(0.6, 3)
        for _ in range(50):
            if len(got) >= 7:
                break
            time.sleep(0.02)
    finally:
        server.shutdown()
    assert got["/physio/P1/hr"] == pytest.approx(180.0)  # clipped to its range
    assert "/physio/P1/rmssd" not in got  # NaN is not sent
    assert got["/physio/P1/arousal"] == pytest.approx(0.7)
    assert got["/physio/P1/frozen"] == 1.0
    assert got["/physio/P1/arousal_terms"] == 1.0
    assert got["/physio/group/arousal_mean"] == pytest.approx(0.6)
    assert got["/physio/group/n_live"] == 3.0


def test_calibration_waits_for_pulse():
    # Motion over the first 150 s: no usable pulse during the normal calibration.
    sess = session_from_dict(generate_session(seed=5, artifacts=[(0.0, 150.0)])[0])
    sp = StreamingProcessor(ChainConfig())
    rows = []
    for t_end, blocks in replay(sess, 250, 0):
        rows += sp.process_block(t_end, blocks)
    rt = pd.DataFrame(rows)
    assert sp.calib_end_s is not None and 120.0 < sp.calib_end_s <= 300.0
    after = rt[rt["calibrating"] == 0]
    assert after["hr_bpm_z"].notna().mean() > 0.8  # the pulse got a reference
    assert (after["arousal_terms"] == 3).mean() > 0.8
