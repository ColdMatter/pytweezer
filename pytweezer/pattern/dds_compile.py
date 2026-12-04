"""Compile the CaF DDS share of a pattern into card steps, in SI units."""

import re
from dataclasses import dataclass, field

from pytweezer.pattern.channels import PatternError

N_CHANNELS = 4
_DDS_ALIAS = re.compile(r"DDS([1-4])")


@dataclass
class ChannelState:
    """One DDS output's settings at one step, in SI units.

    Attributes:
        freq: Frequency in Hz.
        amp: Fraction of the output level, 0 to 1.
        freq_slope: Hz per second.
        amp_slope: Amplitude per second.
    """

    freq: float = 0.0
    amp: float = 0.0
    freq_slope: float = 0.0
    amp_slope: float = 0.0


@dataclass
class DDSStep:
    """The four outputs, ``DDS1`` to ``DDS4``, from ``time_s`` after the card's start."""

    time_s: float
    channels: list[ChannelState] = field(
        default_factory=lambda: [ChannelState() for _ in range(N_CHANNELS)]
    )


def dds_steps(share: dict, clock_hz: int) -> list[DDSStep]:
    """One step for each tick that has a DDS event.

    A channel without an event at a step carries on from its last one, its
    ramp included.

    Args:
        share: The ``"CaF DDS"`` entry of ``PatternBuilder.split()``.
        clock_hz: Ticks per second.

    Raises:
        PatternError: If an event's alias is not ``DDS1`` to ``DDS4``.
    """
    last_events: list[dict | None] = [None] * N_CHANNELS
    events_by_tick: dict[int, list[tuple[int, dict]]] = {}
    for event in share["events"]:
        match = _DDS_ALIAS.fullmatch(event["alias"])
        if match is None:
            raise PatternError(
                f"{event['alias']!r} is not a DDS channel: use DDS1 to DDS4"
            )
        events_by_tick.setdefault(event["t"], []).append((int(match[1]) - 1, event))

    steps = []
    for tick in sorted(events_by_tick):
        for channel, event in events_by_tick[tick]:
            last_events[channel] = event
        channels = [_state_at(event, tick, clock_hz) for event in last_events]
        steps.append(DDSStep((tick + share["time_zero"]) / clock_hz, channels))
    return steps


def _state_at(event: dict | None, tick: int, clock_hz: int) -> ChannelState:
    if event is None:
        return ChannelState()
    elapsed_s = (tick - event["t"]) / clock_hz
    freq_slope = event["freq_slope"] * 1e6 * clock_hz
    amp_slope = event["amp_slope"] * clock_hz
    return ChannelState(
        freq=event["freq"] * 1e6 + freq_slope * elapsed_s,
        amp=event["amp"] + amp_slope * elapsed_s,
        freq_slope=freq_slope,
        amp_slope=amp_slope,
    )
