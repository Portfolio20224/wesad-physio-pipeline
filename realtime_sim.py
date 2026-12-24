"""Real-time simulation: replay a session block by block (plan: 22-23 Dec).

The replay already works: it reads a session (WESAD or synthetic) and feeds
blocks of ``--block-ms`` at the speed of the original recording (or faster
with ``--speed``). What remains is :class:`StreamingProcessor`.

    python realtime_sim.py --synthetic --speed 10
    python realtime_sim.py --subject S2 --osc 127.0.0.1:9000

TODO in StreamingProcessor
- causal filter with state kept between blocks (filtering.CausalBandpass);
- peak detection on a buffer that overlaps the previous block, so beats on
  a block boundary are neither lost nor counted twice;
- calibration on the first N seconds, then z-scores (baseline "calibration" mode);
- freeze on artifacts, limited hold time;
- one indicator row every ``step_s``, sent over OSC;
- log the processing latency per block (needed for the technical note).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe.io.wesad import Session, load_subject, session_from_dict  # noqa: E402
from physiopipe.synthetic import generate_session  # noqa: E402


class StreamingProcessor:
    def __init__(self, fs: dict[str, float], calibration_s: float = 120.0, step_s: float = 5.0) -> None:
        self.fs = fs
        self.calibration_s = calibration_s
        self.step_s = step_s

    def process_block(self, t_ms_end: int, blocks: dict[str, np.ndarray]) -> dict | None:
        """Consume one block per stream; return an indicator row when one is due."""
        raise NotImplementedError("StreamingProcessor.process_block: plan 22-23 Dec")


def replay(session: Session, block_ms: int, speed: float):
    """Yield (t_ms_end, {stream: values in this block}) in recording order."""
    duration_ms = int(min(s.t_ms[-1] for s in session.streams.values()))
    cursors = {name: 0 for name in session.streams}
    start = time.perf_counter()
    for t_end in range(block_ms, duration_ms + block_ms, block_ms):
        blocks = {}
        for name, s in session.streams.items():
            j = int(np.searchsorted(s.t_ms, t_end, side="left"))
            blocks[name] = s.values[cursors[name] : j]
            cursors[name] = j
        if speed > 0:
            wait = t_end / 1000.0 / speed - (time.perf_counter() - start)
            if wait > 0:
                time.sleep(wait)
        yield t_end, blocks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/WESAD")
    p.add_argument("--subject", default="S2")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--block-ms", type=int, default=250)
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
    p.add_argument("--osc", default=None, help="host:port, e.g. 127.0.0.1:9000")
    args = p.parse_args()

    if args.synthetic:
        session = session_from_dict(generate_session()[0])
    else:
        session = load_subject(args.data_root, args.subject)

    proc = StreamingProcessor({k: s.fs for k, s in session.streams.items()})
    n_blocks = 0
    for t_end, blocks in replay(session, args.block_ms, args.speed):
        n_blocks += 1
        try:
            row = proc.process_block(t_end, blocks)
        except NotImplementedError as exc:
            if n_blocks == 1:
                print(f"replay OK, processing not implemented yet ({exc}); replaying only.")
            row = None
        if row is not None:
            print(row)
        if n_blocks % 240 == 0:
            print(f"t = {t_end / 1000:.0f} s")
    print(f"done: {n_blocks} blocks of {args.block_ms} ms")


if __name__ == "__main__":
    main()
