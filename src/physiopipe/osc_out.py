"""OSC output with fixed, documented ranges (plan: 22-23 Dec).

The address map below is the contract with creative tools (TouchDesigner,
Unreal Engine). Keep it in sync with docs/osc_ranges.md.

Every value is clipped to its range before sending, so a receiving patch can
map it directly without guessing.
"""

from __future__ import annotations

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
    OscChannel("/physio/group/arousal_mean", 0.0, 1.0, "-", "mean arousal over participants"),
]


def clip(value: float, channel: OscChannel) -> float:
    return min(max(float(value), channel.lo), channel.hi)


class OscSender:
    """Thin wrapper around ``pythonosc.udp_client.SimpleUDPClient``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host = host
        self.port = port

    def send_indicators(self, participant: str, values: dict[str, float]) -> None:
        """Send one row of indicators, keyed by the last part of each address."""
        raise NotImplementedError("OscSender.send_indicators: plan 22-23 Dec")
