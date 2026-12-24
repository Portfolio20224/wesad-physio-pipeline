import numpy as np
import pytest

from physiopipe.io.wesad import (
    LABEL_FS,
    SUBJECTS,
    WRIST_FS,
    _min_sec_to_s,
    labels_to_events,
    load_subject,
    parse_quest,
    session_from_dict,
)
from physiopipe.recording import read_session, write_session
from physiopipe.synthetic import generate_session, save_as_wesad


@pytest.fixture(scope="module")
def synth():
    return generate_session(duration_s=300, seed=1)


def test_subject_list():
    assert len(SUBJECTS) == 15
    assert "S1" not in SUBJECTS and "S12" not in SUBJECTS


def test_streams_share_timeline(synth):
    data, _ = synth
    sess = session_from_dict(data)
    for name, fs in WRIST_FS.items():
        s = sess.streams[name]
        assert s.fs == fs
        assert s.t_ms[0] == 0
        assert np.all(np.diff(s.t_ms) > 0)
        assert abs(s.duration_s - 300) < 1.0
    assert sess.streams["ACC"].values.shape[1] == 3


def test_label_at_matches_protocol(synth):
    sess = session_from_dict(synth[0])
    assert sess.label_at(np.array([100_000]))[0] == 1  # baseline at 100 s
    assert sess.label_at(np.array([250_000]))[0] == 2  # stress at 250 s


def test_events_from_labels():
    labels = np.array([0] * 700 + [1] * 1400 + [2] * 700)
    ev = labels_to_events(labels, LABEL_FS)
    assert list(ev["t_ms"]) == [0, 1000, 3000]
    assert list(ev["label_name"]) == ["transient", "baseline", "stress"]


def test_load_subject_from_disk(tmp_path, synth):
    save_as_wesad(synth[0], tmp_path)
    sess = load_subject(tmp_path, "SYN1")
    assert set(sess.streams) == {"BVP", "ACC", "EDA", "TEMP"}


def test_recording_round_trip(tmp_path, synth):
    sess = session_from_dict(synth[0])
    folder = write_session(sess, tmp_path)
    assert (folder / "session.json").exists() and (folder / "events.csv").exists()
    back = read_session(folder)
    np.testing.assert_array_equal(back.streams["BVP"].t_ms, sess.streams["BVP"].t_ms)
    np.testing.assert_allclose(back.streams["TEMP"].values, sess.streams["TEMP"].values, rtol=1e-5)
    assert len(back.events) == len(sess.events)


def test_min_sec_format():
    assert _min_sec_to_s("7.08") == 428
    assert _min_sec_to_s("39.5") == 39 * 60 + 50
    assert _min_sec_to_s("12") == 720


def test_parse_quest(tmp_path):
    # Layout of SX_quest.csv as described in the WESAD readme. Check against a real file.
    text = "\n".join(
        [
            "# Subj;S2;;;;;;;",
            "# ORDER;Base;TSST;Medi 1;Fun;Medi 2;sRead;fRead;bRead",
            "# START;7.08;39.55;70.19;81.30;93.39;;;",
            "# END;26.32;50.30;77.12;87.51;100.30;;;",
            ";;;;;;;;",
            "# DIM;7;2;;;;;;",
            "# DIM;4;7;;;;;;",
            "# DIM;8;1;;;;;;",
            "# DIM;7;3;;;;;;",
            "# DIM;8;1;;;;;;",
        ]
    )
    path = tmp_path / "S2_quest.csv"
    path.write_text(text)
    q = parse_quest(path)
    assert list(q["protocol"]["condition"]) == ["baseline", "stress", "meditation_1", "amusement", "meditation_2"]
    assert q["protocol"]["start_s"].iloc[0] == 428
    assert q["sam"].set_index("condition").loc["stress", "arousal"] == 7
