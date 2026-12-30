"""Real-time simulation: replay sessions block by block, as live sensors.

Each participant is replayed at the speed of the recording (or faster with
``--speed``) and processed by its own :class:`StreamingProcessor`. Several
participants replayed together stand for an audience: the group mean is
sent as ``/physio/group/arousal_mean``.

    python realtime_sim.py --synthetic --speed 10
    python realtime_sim.py --subject S2 --osc 127.0.0.1:9000
    python realtime_sim.py --subject S2,S3,S4,S10 --osc 127.0.0.1:9000 --start 1500
    python scripts/osc_monitor.py           # in another terminal, to see the OSC stream

Writes outputs/realtime/<participant>_live.csv (one row per emitted window,
with its emission time) and prints the processing time per block.

Note: WESAD participants were not recorded together and their protocol
orders differ, so the "audience" is simulated: its group mean shows the
mechanics, not a real emotional contagion.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from physiopipe.chain import ChainConfig  # noqa: E402
from physiopipe.io.wesad import Session, load_subject, session_from_dict  # noqa: E402
from physiopipe.realtime import StreamingProcessor  # noqa: E402
from physiopipe.synthetic import generate_session  # noqa: E402

STREAMS = ("BVP", "ACC", "TEMP")


def replay(session: Session, block_ms: int, speed: float, start_s: float = 0.0):
    """Yield (t_ms_end, {stream: samples in this block}) in recording order.

    ``speed`` 1 = real time, 10 = ten times faster, 0 = as fast as possible.
    ``start_s`` skips the beginning of the recording (the processor then
    calibrates on the first minutes after ``start_s``). Times are relative
    to ``start_s``.
    """
    streams = {k: s for k, s in session.streams.items() if k in STREAMS}
    duration_ms = int(min(s.t_ms[-1] for s in streams.values()))
    t0 = int(start_s * 1000)
    cursors = {name: int(np.searchsorted(s.t_ms, t0)) for name, s in streams.items()}
    wall0 = time.perf_counter()
    for t_end in range(t0 + block_ms, duration_ms + block_ms, block_ms):
        blocks = {}
        for name, s in streams.items():
            j = int(np.searchsorted(s.t_ms, t_end, side="left"))
            blocks[name] = s.values[cursors[name] : j]
            cursors[name] = j
        if speed > 0:
            wait = (t_end - t0) / 1000.0 / speed - (time.perf_counter() - wall0)
            if wait > 0:
                time.sleep(wait)
        yield t_end - t0, blocks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/WESAD")
    p.add_argument("--subject", default="S2", help="SX or S2,S3,... (an audience)")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--block-ms", type=int, default=250)
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = as fast as possible")
    p.add_argument("--start", type=float, default=0.0, help="start the replay at this time of the recording (s)")
    p.add_argument("--osc", default=None, help="host:port, e.g. 127.0.0.1:9000")
    p.add_argument("--sqi", type=float, default=0.6)
    p.add_argument("--calib", type=float, default=120.0)
    p.add_argument("--out", default="outputs/realtime")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    if args.synthetic:
        sessions = [session_from_dict(generate_session(seed=i)[0] | {"subject": f"SYN{i + 1}"}) for i in range(len(args.subject.split(",")))]
    else:
        sessions = [load_subject(args.data_root, s) for s in args.subject.split(",")]

    sender = None
    if args.osc:
        from physiopipe.osc_out import OscSender

        host, port = args.osc.split(":")
        sender = OscSender(host, int(port))

    cfg = ChainConfig(sqi_threshold=args.sqi if args.sqi >= 0 else None, calibration_s=args.calib)
    procs = {s.subject: StreamingProcessor(cfg) for s in sessions}
    feeds = {s.subject: replay(s, args.block_ms, args.speed, args.start) for s in sessions}
    rows: dict[str, list[dict]] = {k: [] for k in procs}
    last_arousal: dict[str, float] = {}
    block_times: list[float] = []

    print(f"replaying {', '.join(procs)} | block {args.block_ms} ms | speed {args.speed or 'max'} | "
          f"OSC {'-> ' + args.osc if sender else 'off'} | calibration {args.calib:.0f} s")
    while feeds:
        for name in list(feeds):
            try:
                t_end, blocks = next(feeds[name])
            except StopIteration:
                del feeds[name]
                continue
            w0 = time.perf_counter()
            new = procs[name].process_block(t_end, blocks)
            block_times.append(time.perf_counter() - w0)
            for r in new:
                rows[name].append(r)
                if np.isfinite(r.get("arousal", np.nan)):
                    last_arousal[name] = r["arousal"]
                elif r.get("frozen") and r.get("arousal_terms", 0) == 0:
                    last_arousal.pop(name, None)
                if sender:
                    sender.send_indicators(name, r)
                if not args.quiet:
                    a = r.get("arousal", np.nan)
                    state = "calib" if r["calibrating"] else ("FROZEN" if r["frozen"] else "live")
                    print(f"{r['t_ms'] / 1000:7.0f} s  {name:>5}  HR {r['hr_bpm']:6.1f}  RMSSD {r['rmssd_ms']:6.1f}  "
                          f"arousal {a:4.2f}  quality {r['recent_valid_ratio']:.2f}  {state}")
            if new and len(procs) > 1:
                live = [v for v in last_arousal.values() if np.isfinite(v)]
                mean = float(np.mean(live)) if live else np.nan
                if sender:
                    sender.send_group(mean, len(live))
                if not args.quiet and new:
                    print(f"{'':10}group arousal {mean:4.2f} ({len(live)}/{len(procs)} live)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        df = pd.DataFrame(r)
        df.to_csv(out / f"{name}_live.csv", index=False, float_format="%.5g")
    bt = np.array(block_times) * 1000
    delay = pd.concat([pd.DataFrame(r) for r in rows.values() if r])
    print(f"\nprocessing per block: mean {bt.mean():.2f} ms, p95 {np.percentile(bt, 95):.2f} ms, max {bt.max():.1f} ms "
          f"(budget {args.block_ms} ms) | window end -> emission: {np.median(delay['emitted_ms'] - delay['t_ms']):.0f} ms"
          + (f" | {sender.n_sent} OSC messages" if sender else "") + f" -> {out}")


if __name__ == "__main__":
    main()
