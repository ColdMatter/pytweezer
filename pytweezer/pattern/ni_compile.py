"""Compile one sequencer's share of a pattern into dense per-card NI buffers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pytweezer.pattern.builder import LINEAR_RAMP, POLYNOMIAL_RAMP, ramp_values
from pytweezer.pattern.channels import Channel, ChannelMap, PatternError

TRIGGER_PULSE_TICKS = 10


@dataclass
class CardBuffer:
    """What one NI card outputs, one sample per tick from the card's start.

    Attributes:
        board: NI device name.
        kind: ``"do"`` or ``"ao"``.
        channels: Bit indices (``do``) or ``aoN`` numbers (``ao``) the buffer drives.
        data: ``do``: ``uint32`` words, shape ``(n,)``, bit = channel index.
            ``ao``: ``float64`` volts, shape ``(len(channels), n)``.
    """

    board: str
    kind: Literal["do", "ao"]
    channels: list[int]
    data: np.ndarray


def card_buffers(
    share: dict,
    channels: ChannelMap,
    trigger_lines: Sequence[str],
    start_offset: int = 0,
) -> list[CardBuffer]:
    """The buffers for every card the share or the trigger lines drive.

    Hardware tick ``t + time_zero - start_offset`` is index ``t + time_zero -
    start_offset`` in a buffer of ``pattern_length - start_offset`` samples.
    Digital lines start low and analogue channels at 0 V, and both hold their
    last value.

    Args:
        share: One device's entry of ``PatternBuilder.split()``.
        channels: This sequencer's channels.
        trigger_lines: Digital aliases to pulse high for 10 ticks from
            hardware tick 0, to start the cards and devices waiting on them.
        start_offset: Ticks by which this sequencer starts after the master.

    Raises:
        PatternError: If a trigger line is not a digital channel, or the share
            already drives it during its pulse.
    """
    length = share["pattern_length"] - start_offset
    if length < 1:
        raise PatternError(
            f"start_offset {start_offset} leaves no ticks of the "
            f"{share['pattern_length']}-tick pattern"
        )
    shift = share["time_zero"] - start_offset

    digital_events: dict[str, list[dict]] = {}
    analogue_events: dict[str, list[dict]] = {alias: [] for alias in share["driven"]}
    for event in share["events"]:
        by_alias = digital_events if event["kind"] == "edge" else analogue_events
        by_alias.setdefault(event["alias"], []).append(event)
    for alias in trigger_lines:
        digital_events.setdefault(alias, [])

    buffers = [
        _digital_buffer(
            board, lines, digital_events, channels, shift, length, trigger_lines
        )
        for board, lines in _by_board(digital_events, channels, "do")
    ]
    buffers += [
        _analogue_buffer(board, lines, analogue_events, shift, length)
        for board, lines in _by_board(analogue_events, channels, "ao")
    ]
    return buffers


def _by_board(
    aliases, channels: ChannelMap, kind: str
) -> list[tuple[str, list[Channel]]]:
    boards: dict[str, list[Channel]] = {}
    for alias in aliases:
        channel = channels[alias]
        if channel.kind != kind:
            raise PatternError(
                f"{alias!r} is a {channel.kind!r} channel, not {kind!r}, "
                f"so it cannot be compiled for an NI card"
            )
        boards.setdefault(channel.board, []).append(channel)
    return [
        (board, sorted(lines, key=lambda channel: channel.index))
        for board, lines in sorted(boards.items())
    ]


def _digital_buffer(
    board, lines, events, channels, shift, length, trigger_lines
) -> CardBuffer:
    word = np.zeros(length, dtype=np.uint32)
    for channel in lines:
        edges = events[channel.alias]
        if channel.alias in trigger_lines:
            edges = _with_trigger_pulse(channel.alias, edges, shift)
        word |= _held_levels(edges, shift, length).astype(np.uint32) << np.uint32(
            channel.index
        )
    return CardBuffer(board, "do", [channel.index for channel in lines], word)


def _with_trigger_pulse(alias: str, edges: list[dict], shift: int) -> list[dict]:
    clashing = [edge for edge in edges if edge["t"] + shift < TRIGGER_PULSE_TICKS]
    if clashing:
        raise PatternError(
            f"{alias!r} is a trigger line pulsed at hardware tick 0, but the pattern "
            f"also drives it at tick {clashing[0]['t']}"
        )
    pulse = [
        {"t": -shift, "high": True},
        {"t": TRIGGER_PULSE_TICKS - shift, "high": False},
    ]
    return pulse + edges


def _held_levels(edges: list[dict], shift: int, length: int) -> np.ndarray:
    levels = np.zeros(length, dtype=bool)
    for edge, following in zip(edges, [*edges[1:], None]):
        stop = length if following is None else following["t"] + shift
        _put(levels, edge["t"] + shift, stop, edge["high"])
    return levels


def _analogue_buffer(board, lines, events, shift, length) -> CardBuffer:
    data = np.zeros((len(lines), length))
    for row, channel in zip(data, lines):
        channel_events = events[channel.alias]
        for event, following in zip(channel_events, [*channel_events[1:], None]):
            start = event["t"] + shift
            stop = length if following is None else following["t"] + shift
            if event["kind"] in (LINEAR_RAMP, POLYNOMIAL_RAMP):
                ramp = ramp_values(event, event["start_value"])
                _put(row, start, start + len(ramp), ramp)
                _put(row, start + len(ramp), stop, ramp[-1])
            else:
                _put(row, start, stop, event["volts"])
    return CardBuffer(board, "ao", [channel.index for channel in lines], data)


def _put(buffer: np.ndarray, start: int, stop: int, values) -> None:
    """Set ``buffer[start:stop]`` to ``values``, keeping only the part that is inside it.

    ``values`` is a scalar, or an array that begins at ``start``.
    """
    low, high = max(start, 0), min(stop, len(buffer))
    if high <= low:
        return
    buffer[low:high] = values[low - start : high - start] if np.ndim(values) else values
