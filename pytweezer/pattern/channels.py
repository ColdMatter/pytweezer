"""The channels a pattern can drive, read from the MOTMaster hardware file."""

import difflib
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Literal

from pytweezer.drivers.ni_hardware_file import HardwareFile

_DIGITAL_PHYSICAL = re.compile(r"(?P<device>[^/]+)/port(?P<port>\d+)/line(?P<line>\d+)")
_ANALOGUE_PHYSICAL = re.compile(r"(?P<device>[^/]+)/ao(?P<number>\d+)")


class PatternError(ValueError):
    """A pattern asks for something the hardware or the compiler cannot do."""


@dataclass(frozen=True)
class Channel:
    """One output a pattern can drive.

    Attributes:
        alias: Name used in patterns, as in the hardware file.
        device: CONFIG name of the device that drives the channel.
        kind: ``"do"`` digital, ``"ao"`` analogue or ``"dds"``.
        board: NI device name (``""`` for the DDS).
        index: Bit in the card's 32-bit word (``8 * port + line``) for ``do``,
            the ``aoN`` number for ``ao``, the DDS channel (0-3) for ``dds``.
        ao_range: Volts the alias is declared with, if any.
        safe_volts: The hardware file's ``DAQMxAnalogSafeState`` value for
            the alias, if it has one.
    """

    alias: str
    device: str
    kind: Literal["do", "ao", "dds"]
    board: str
    index: int
    ao_range: tuple[float, float] | None
    safe_volts: float | None = None


def sequencer_channels(
    hardware: HardwareFile,
    device: str,
    boards: Iterable[str],
    excluded: Iterable[str],
) -> list[Channel]:
    """The digital and analogue aliases of ``hardware`` on ``boards``, minus ``excluded``.

    Args:
        hardware: The parsed hardware file.
        device: CONFIG name of the device that drives these boards.
        boards: NI device names of the cards, e.g. ``"PXI1Slot4"``.
        excluded: Aliases that patterns may not use.

    Raises:
        PatternError: If a board is not declared in the hardware file.
    """
    devices = set(boards)
    declared = {board.device for board in hardware.boards.values()}
    if unknown := sorted(devices - declared):
        raise PatternError(
            f"Board(s) {', '.join(unknown)} not in the hardware file, which "
            f"declares {', '.join(sorted(declared)) or 'none'}"
        )
    board_names = {
        board.name for board in hardware.boards.values() if board.device in devices
    }
    excluded = set(excluded)
    channels = []
    for alias in hardware.aliases:
        if alias.kind not in ("do", "ao") or alias.board not in board_names:
            continue
        if alias.name in excluded:
            continue
        if alias.kind == "do":
            match = _DIGITAL_PHYSICAL.fullmatch(alias.physical)
            index = 8 * int(match["port"]) + int(match["line"]) if match else None
        else:
            match = _ANALOGUE_PHYSICAL.fullmatch(alias.physical)
            index = int(match["number"]) if match else None
        if match is None:
            continue
        channels.append(
            Channel(
                alias.name,
                device,
                alias.kind,
                match["device"],
                index,
                alias.ao_range,
                hardware.safe_states.get(alias.name),
            )
        )
    return channels


class ChannelMap:
    """Channels by alias, with helpful errors for unknown names."""

    def __init__(self, channels: Iterable[Channel]):
        self._channels = {channel.alias: channel for channel in channels}

    def __getitem__(self, alias: str) -> Channel:
        try:
            return self._channels[alias]
        except KeyError:
            message = f"Unknown channel {alias!r}"
            if close := difflib.get_close_matches(alias, self._channels, n=3):
                message += f"; did you mean {', '.join(repr(name) for name in close)}?"
            raise PatternError(message) from None

    def __contains__(self, alias: str) -> bool:
        return alias in self._channels

    def __iter__(self):
        return iter(self._channels.values())

    def devices(self) -> set[str]:
        """CONFIG names of the devices that drive these channels."""
        return {channel.device for channel in self._channels.values()}

    def to_list(self) -> list[dict]:
        """The channels as plain dicts, for RPC."""
        return [asdict(channel) for channel in self._channels.values()]

    @classmethod
    def from_list(cls, items: Iterable[dict]) -> "ChannelMap":
        """Rebuild a map from ``to_list`` output (``ao_range`` may be a list)."""
        return cls(
            Channel(
                **{
                    **item,
                    "ao_range": None
                    if item["ao_range"] is None
                    else tuple(item["ao_range"]),
                }
            )
            for item in items
        )
