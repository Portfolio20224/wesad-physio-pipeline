"""Show the OSC stream as it arrives (stand-in for TouchDesigner / Unreal).

    python scripts/osc_monitor.py [--port 9000]

Prints one line per participant and per indicator row (every 5 s), with a
bar for the arousal. "FROZEN · temp. seule": the pulse is unreadable and
the arousal rests on skin temperature alone. Useful in the demo video to show what a creative tool receives.
"""

from __future__ import annotations

import argparse
import math

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

state: dict[str, dict[str, float]] = {}


def on_message(address: str, *args) -> None:
    parts = address.strip("/").split("/")  # physio/<p>/<key>
    if len(parts) != 3 or not args:
        return
    _, who, key = parts
    state.setdefault(who, {})[key] = float(args[0])
    # "calibrating" is the last message of each participant row, "n_live" of
    # each group update: print once the whole row has arrived.
    if key in ("calibrating", "n_live"):
        show(who)


def show(who: str) -> None:
    s = state[who]
    if who == "group":
        a = s.get("arousal_mean", math.nan)
        bar = "#" * int(round(a * 30)) if math.isfinite(a) else ""
        print(f"  GROUP  arousal {a:4.2f} |{bar:<30}| live {int(s.get('n_live', 0))}")
        return
    a = s.get("arousal", math.nan)
    bar = "#" * int(round(a * 30)) if math.isfinite(a) else ""
    if s.get("calibrating"):
        flag = "CALIB"
    elif s.get("frozen"):
        flag = "FROZEN · temp. seule" if s.get("arousal_terms") == 1 else "FROZEN"
    else:
        flag = "live"
    print(f"{who:>6}  arousal {a:4.2f} |{bar:<30}| HR {s.get('hr', math.nan):5.1f}  RMSSD {s.get('rmssd', math.nan):5.1f}  "
          f"quality {s.get('quality', math.nan):.2f}  {flag}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    args = p.parse_args()
    d = Dispatcher()
    d.map("/physio/*", on_message)
    print(f"listening for OSC on {args.host}:{args.port} (Ctrl+C to stop)")
    BlockingOSCUDPServer((args.host, args.port), d).serve_forever()


if __name__ == "__main__":
    main()
