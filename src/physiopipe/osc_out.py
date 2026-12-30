"""OSC output with fixed, documented ranges (contract with creative tools).

The address map below is the contract with creative tools (TouchDesigner,
Unreal Engine). Keep it in sync with ``docs/osc_ranges.md``.

Every value is clipped to its range before sending, so a receiving patch
can map it directly without guessing. NaN values (indicator unavailable:
frozen too long, calibrating) are NOT sent; the receiver keeps its last
value, and the ``frozen``, ``quality`` and ``calibrating`` channels tell
it how far to trust that value.

Address map
-----------
Per-participant channels (``{p}`` is replaced by the participant id):

- ``/physio/{p}/hr``            : 40-180 bpm
- ``/physio/{p}/rmssd``         : 0-200 ms
- ``/physio/{p}/temp_slope``    : -1..1 degC/min
- ``/physio/{p}/arousal``       : 0-1
- ``/physio/{p}/quality``       : 0-1 (share of valid beats in the window)
- ``/physio/{p}/frozen``        : 0/1 (indicators frozen by an artifact)
- ``/physio/{p}/arousal_terms`` : 0-3 (3 = pulse + temperature, 1 = temperature only)
- ``/physio/{p}/calibrating``   : 0/1 (sent LAST in each row, marks the end of a row)

Group channels:

- ``/physio/group/arousal_mean`` : 0-1 (mean arousal over participants)
- ``/physio/group/n_live``       : 0-64 (participants whose arousal is available)

Ordering and end-of-row marker
------------------------------
``SOURCE`` is an ordered mapping: the ``calibrating`` channel is sent last
in each row, so the receiver can detect a complete row by waiting for it.
Do not reorder ``SOURCE`` without updating the receiver-side logic.

Public API
----------
- ``OscChannel`` (frozen dataclass): address, lo, hi, unit, description.
- ``CHANNELS``: the canonical list of channels (the contract).
- ``SOURCE``: channel key -> indicator column name.
- ``BY_KEY``: channel key -> ``OscChannel`` (fast lookup).
- ``clip(value, channel)``: clamp a value into the channel range.
- ``OscSender(host, port)``: OSC/UDP sender.
  - ``send_indicators(participant, row)``: send one indicator row.
  - ``send_group(arousal_mean, n_live)``: send the group channels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OscChannel:
    address: str  # "{p}" is replaced by the participant id
    lo: float
    hi: float
    unit: str
    description: str


CHANNELS: list[OscChannel] = [
    OscChannel("/physio/{p}/hr", 40.0, 180.0, "bpm", "heart rate, clipped"),
    OscChannel("/physio/{p}/rmssd", 0.0, 200.0, "ms", "RMSSD, clipped"),
    OscChannel("/physio/{p}/temp_slope", -1.0, 1.0, "degC/min", "skin temperature slope, clipped"),
    OscChannel("/physio/{p}/arousal", 0.0, 1.0, "-", "arousal index"),
    OscChannel("/physio/{p}/quality", 0.0, 1.0, "-", "share of valid beats in the window"),
    OscChannel("/physio/{p}/frozen", 0.0, 1.0, "bool", "1 while the indicators are frozen by an artifact"),
    OscChannel("/physio/{p}/arousal_terms", 0.0, 3.0, "count", "signals behind the arousal: 3 = pulse + temperature, 1 = temperature only"),
    OscChannel("/physio/{p}/calibrating", 0.0, 1.0, "bool", "1 during the calibration period (no arousal yet); sent last in each row"),
    OscChannel("/physio/group/arousal_mean", 0.0, 1.0, "-", "mean arousal over participants"),
    OscChannel("/physio/group/n_live", 0.0, 64.0, "count", "participants whose arousal is available"),
]

# Indicator column feeding each per-participant channel.
SOURCE: dict[str, str] = {
    "hr": "hr_bpm",
    "rmssd": "rmssd_ms",
    "temp_slope": "temp_slope_c_per_min",
    "arousal": "arousal",
    "quality": "recent_valid_ratio",
    "frozen": "frozen",
    "arousal_terms": "arousal_terms",
    "calibrating": "calibrating",  # keep last: marks the end of a row
}
BY_KEY = {c.address.rsplit("/", 1)[1]: c for c in CHANNELS}


def clip(value: float, channel: OscChannel) -> float:
    return min(max(float(value), channel.lo), channel.hi)


class OscSender:
    """Sends indicator rows over OSC/UDP (``python-osc``).

    A NaN value (indicator unavailable: frozen too long, calibrating) is not
    sent, so the receiver keeps its last value; ``frozen``, ``quality`` and
    ``calibrating`` are always sent and say how far to trust it.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        from pythonosc.udp_client import SimpleUDPClient

        self.host, self.port = host, port
        self.client = SimpleUDPClient(host, port)
        self.n_sent = 0

    def _send(self, channel: OscChannel, value: float, participant: str = "") -> None:
        if value is None or not math.isfinite(float(value)):
            return
        self.client.send_message(channel.address.replace("{p}", participant), clip(value, channel))
        self.n_sent += 1

    def send_indicators(self, participant: str, row: dict) -> None:
        """Send one indicator row (keys = indicator columns, see SOURCE)."""
        for key, col in SOURCE.items():
            if col in row:
                self._send(BY_KEY[key], row[col], participant)

    def send_group(self, arousal_mean: float, n_live: int) -> None:
        self._send(BY_KEY["arousal_mean"], arousal_mean)
        self._send(BY_KEY["n_live"], n_live)
