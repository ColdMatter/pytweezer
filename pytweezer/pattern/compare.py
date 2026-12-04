"""Compare a pattern's card buffers with MOTMaster's record of the same shot.

MOTMaster's buffers are built from the record by ``card_buffers`` itself, so the
two sides can only differ because the events do. The DDS is not compared: the
record keeps its pattern as MOTMaster's own step list, which has no counterpart
in the buffers.
"""

from collections.abc import Iterable, Sequence

import numpy as np

from pytweezer.pattern.channels import Channel, ChannelMap
from pytweezer.pattern.ni_compile import CardBuffer, card_buffers

DEFAULT_TOLERANCE_VOLTS = 1e-9


def motmaster_buffers(
    record: dict, channels: ChannelMap, analogue_start: int = 0
) -> list[CardBuffer]:
    """The per-card buffers MOTMaster's record of a shot describes, on hardware time.

    Only the boards and aliases in ``channels`` are built. The record holds each
    analogue ramp as one event per tick, so ramps need no expanding. Before
    ``analogue_start`` an analogue channel holds what MOTMaster's card held
    when this shot is run again and again: its safe value if it has one, else
    the record's last value for it.

    Args:
        record: A parsed ``GoCachedRecording`` record (``SequenceRecord.cs``).
        channels: This sequencer's channels.
        analogue_start: Hardware tick at which MOTMaster starts the analogue
            cards, whose record times are relative to it (``TCLBlockStart`` on
            CaF, 0 on Rb).
    """
    buffers = []
    for board, digital in record.get("digital", {}).items():
        events = []
        for bit, edges in digital["edges"].items():
            alias = _alias_at(channels, "do", _device(board), int(bit))
            if alias is not None:
                events += [
                    {"kind": "edge", "alias": alias, "t": tick, "high": bool(level)}
                    for tick, level in edges
                ]
        length = digital.get("length") or 1 + max((e["t"] for e in events), default=0)
        buffers += _compiled(events, length, [], channels)

    for analogue in record.get("analog", {}).values():
        events, driven = [], []
        for alias, channel in analogue["channels"].items():
            if alias in channels:
                driven.append(alias)
                if analogue_start:
                    events.append(
                        {
                            "kind": "value",
                            "alias": alias,
                            "t": -analogue_start,
                            "volts": _held_before_start(channels[alias], channel),
                        }
                    )
                events += [
                    {"kind": "value", "alias": alias, "t": tick, "volts": volts}
                    for tick, volts in zip(channel["ticks"], channel["volts"])
                ]
        buffers += _compiled(
            events,
            analogue_start + analogue["length"],
            driven,
            channels,
            analogue_start,
        )
    return buffers


def compare_buffers(
    a: Sequence[CardBuffer],
    b: Sequence[CardBuffer],
    channels: ChannelMap | None = None,
    ignore: Iterable[str] = (),
    tolerance: float = DEFAULT_TOLERANCE_VOLTS,
) -> list[str]:
    """The differences between two sets of card buffers, one line each.

    A line names the card and channel, the first tick at which they differ and
    both values (``a`` then ``b``). A card or channel present on one side only,
    or buffers of different lengths, is a difference too; channels are compared
    over the shorter length.

    Args:
        a: Buffers, e.g. from ``card_buffers``.
        b: Buffers to compare with, e.g. from ``motmaster_buffers``.
        channels: Names channels by alias in the lines, and is needed for
            ``ignore``; without it lines say ``bit 14`` or ``ao5``.
        ignore: Aliases to leave out, e.g. the trigger lines a MOTMaster script
            pulses itself.
        tolerance: Volts by which analogue values may differ.
    """
    ignored = {_channel_key(channels, alias) for alias in ignore}
    by_card_a = {(card.board, card.kind): card for card in a}
    by_card_b = {(card.board, card.kind): card for card in b}
    lines = []
    for key in sorted(by_card_a.keys() | by_card_b.keys()):
        board, kind = key
        if key not in by_card_a or key not in by_card_b:
            side = "a" if key in by_card_a else "b"
            lines.append(f"{board} {kind}: only in {side}")
            continue
        card_a, card_b = by_card_a[key], by_card_b[key]
        rows_a, rows_b = _rows(card_a), _rows(card_b)
        length = min(len(card_a.data.T), len(card_b.data.T))
        if len(card_a.data.T) != len(card_b.data.T):
            lines.append(
                f"{board} {kind}: {len(card_a.data.T)} ticks in a, {len(card_b.data.T)} in b"
            )
        for index in sorted(rows_a.keys() | rows_b.keys()):
            if (board, kind, index) in ignored:
                continue
            name = _label(channels, board, kind, index)
            if index not in rows_a or index not in rows_b:
                lines.append(
                    f"{board} {name}: only in {'a' if index in rows_a else 'b'}"
                )
                continue
            line = _first_difference(
                rows_a[index][:length], rows_b[index][:length], tolerance
            )
            if line is not None:
                tick, value_a, value_b = line
                lines.append(
                    f"{board} {name}: first differs at tick {tick}: {value_a:g} vs {value_b:g}"
                )
    return lines


def _compiled(events, length, driven, channels, start=0) -> list[CardBuffer]:
    share = {
        "pattern_length": length,
        "time_zero": start,
        "events": events,
        "driven": driven,
    }
    return card_buffers(share, channels, [])


def _held_before_start(channel: Channel, recorded: dict) -> float:
    if channel.safe_volts is not None:
        return channel.safe_volts
    return recorded["volts"][-1] if recorded["volts"] else 0.0


def _device(board: str) -> str:
    return board.lstrip("/")


def _alias_at(channels: ChannelMap, kind: str, board: str, index: int) -> str | None:
    return next(
        (
            channel.alias
            for channel in channels
            if (channel.kind, channel.board, channel.index) == (kind, board, index)
        ),
        None,
    )


def _channel_key(channels: ChannelMap | None, alias: str) -> tuple[str, str, int]:
    if channels is None:
        raise ValueError("ignore names aliases, so compare_buffers needs channels")
    channel = channels[alias]
    return channel.board, channel.kind, channel.index


def _label(channels: ChannelMap | None, board: str, kind: str, index: int) -> str:
    if channels is not None:
        alias = _alias_at(channels, kind, board, index)
        if alias is not None:
            return alias
    return f"bit {index}" if kind == "do" else f"ao{index}"


def _rows(card: CardBuffer) -> dict[int, np.ndarray]:
    """One row of samples per channel: the line's level (``do``) or volts (``ao``)."""
    if card.kind == "do":
        return {bit: (card.data >> np.uint32(bit)) & 1 for bit in card.channels}
    return dict(zip(card.channels, card.data))


def _first_difference(
    a: np.ndarray, b: np.ndarray, tolerance: float
) -> tuple[int, float, float] | None:
    differing = np.flatnonzero(~np.isclose(a, b, rtol=0.0, atol=tolerance))
    if not len(differing):
        return None
    tick = int(differing[0])
    return tick, float(a[tick]), float(b[tick])
