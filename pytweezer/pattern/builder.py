"""The pattern builder: MOTMaster's calls in Python style, order-free.

Calls only record. ``events`` sorts each channel's events by time and checks the
result, so the order of calls never matters and every error names the channel,
the tick and the calls involved.
"""

from numbers import Integral

import numpy as np

from pytweezer.pattern.channels import ChannelMap, PatternError

POLYNOMIAL_RAMP = "polynomial_ramp"
LINEAR_RAMP = "linear_ramp"
RAMP_KINDS = (LINEAR_RAMP, POLYNOMIAL_RAMP)


def ramp_values(event: dict, start_value: float) -> np.ndarray:
    """The volts a ramp event writes on each of its ticks, ``start`` to ``start + steps - 1``.

    Linear ramps reach ``final`` on their last tick; polynomial ramps follow
    ``AnalogPatternBuilderSingleBoard.AddPolynomialRamp`` and are clamped to
    ``lower`` and ``upper``.

    Args:
        event: A ``linear_ramp`` or ``polynomial_ramp`` event.
        start_value: The value held at the ramp's start tick.
    """
    steps = event["steps"]
    final = event["final"]
    if event["kind"] == LINEAR_RAMP:
        return start_value + (np.arange(steps) + 1) * ((final - start_value) / steps)
    weight1, weight2, weight3, weight4 = event["weights"]
    norm = start_value + weight1 + weight2 + weight3 + weight4
    if norm == 0:
        raise PatternError(
            f"Polynomial ramp on {event['alias']!r} at {event['t']} has start value "
            f"plus weights summing to zero, so it cannot be normalised"
        )
    x = np.arange(steps) / steps
    polynomial = (
        start_value + weight1 * x + weight2 * x**2 + weight3 * x**3 + weight4 * x**4
    )
    return np.clip(final * polynomial / norm, event["lower"], event["upper"])


def _tick(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(
            f"{what} must be an int number of ticks, not {type(value).__name__} ({value!r})"
        )
    return int(value)


def _last_tick(event: dict) -> int:
    return (
        event["t"] + event["steps"] - 1 if event["kind"] in RAMP_KINDS else event["t"]
    )


def _held_after(event: dict) -> float:
    if event["kind"] == "value":
        return event["volts"]
    if event["kind"] == LINEAR_RAMP:
        return event["final"]
    return float(ramp_values(event, event["start_value"])[-1])


class PatternBuilder:
    """Records the events of one shot, for the compiler to turn into card buffers.

    Every time is an ``int`` number of ticks relative to t = 0, which lies
    ``time_zero`` ticks after the hardware's start.

    ``pattern_length`` and ``time_zero`` are int ticks too; floats are refused.
    """

    def __init__(self, channels: ChannelMap):
        self._channels = channels
        self._pattern_length: int | None = None
        self._time_zero = 0
        self._calls: list[tuple[dict, str]] = []
        self._declared: list[str] = []
        self._switch_off: list[str] = []
        self._switch_all_off = False

    @property
    def pattern_length(self) -> int | None:
        """Ticks from the hardware's start to the end of the shot."""
        return self._pattern_length

    @pattern_length.setter
    def pattern_length(self, value: int | None):
        self._pattern_length = None if value is None else _tick(value, "pattern_length")

    @property
    def channels(self) -> ChannelMap:
        """The channels this pattern can drive."""
        return self._channels

    @property
    def time_zero(self) -> int:
        """Ticks from the hardware's start to t = 0."""
        return self._time_zero

    @time_zero.setter
    def time_zero(self, value: int):
        self._time_zero = _tick(value, "time_zero")

    def add_edge(self, channel: str, t: int, high: bool):
        """Take a digital line high or low from ``t``."""
        t = _tick(t, "t")
        self._record(
            {"kind": "edge", "alias": channel, "t": t, "high": bool(high)},
            f"add_edge({channel!r}, {t}, {bool(high)})",
        )

    def pulse(self, channel: str, start: int, duration: int):
        """Hold a digital line high from ``start`` for ``duration`` ticks."""
        self._pulse(channel, start, duration, high=True, name="pulse")

    def down_pulse(self, channel: str, start: int, duration: int):
        """Hold a digital line low from ``start`` for ``duration`` ticks."""
        self._pulse(channel, start, duration, high=False, name="down_pulse")

    def add_analog_value(self, channel: str, t: int, volts: float):
        """Hold an analogue channel at ``volts`` from ``t``."""
        t = _tick(t, "t")
        self._record(
            {"kind": "value", "alias": channel, "t": t, "volts": float(volts)},
            f"add_analog_value({channel!r}, {t}, {volts})",
        )

    def add_linear_ramp(self, channel: str, start: int, steps: int, final: float):
        """Ramp from the value held at ``start`` to ``final``, reaching it on tick ``start + steps - 1``."""
        start = _tick(start, "start")
        steps = _tick(steps, "steps")
        self._check_steps(channel, steps, "add_linear_ramp")
        self._record(
            {
                "kind": LINEAR_RAMP,
                "alias": channel,
                "t": start,
                "steps": steps,
                "final": float(final),
            },
            f"add_linear_ramp({channel!r}, {start}, {steps}, {final})",
        )

    def add_polynomial_ramp(
        self,
        channel: str,
        start: int,
        stop: int,
        final: float,
        *,
        upper: float,
        lower: float,
        weights: tuple[float, float, float, float],
    ):
        """MOTMaster's polynomial ramp from ``start`` to ``stop``, clamped to ``lower`` and ``upper``."""
        start = _tick(start, "start")
        stop = _tick(stop, "stop")
        steps = stop - start
        self._check_steps(channel, steps, "add_polynomial_ramp")
        if len(weights) != 4:
            raise PatternError(
                f"add_polynomial_ramp on {channel!r} takes four weights, not {len(weights)}"
            )
        self._record(
            {
                "kind": POLYNOMIAL_RAMP,
                "alias": channel,
                "t": start,
                "steps": steps,
                "final": float(final),
                "upper": float(upper),
                "lower": float(lower),
                "weights": [float(weight) for weight in weights],
            },
            f"add_polynomial_ramp({channel!r}, {start}, {stop}, {final})",
        )

    def add_channel(self, channel: str):
        """Drive an analogue channel for the whole shot, holding 0 V unless it is set."""
        self._declared.append(channel)

    def switch_off_at_end_of_pattern(self, channel: str):
        """Set an analogue channel to 0 V on the last tick of the pattern."""
        self._switch_off.append(channel)

    def switch_all_off_at_end_of_pattern(self):
        """Set every analogue channel the shot drives to 0 V on the last tick of the pattern."""
        self._switch_all_off = True

    def add_dds_value(
        self,
        channel: str,
        t: int,
        freq: float,
        amp: float,
        freq_slope: float = 0.0,
        amp_slope: float = 0.0,
    ):
        """From ``t``, run a DDS channel at ``freq`` (MHz) and ``amp`` (0 to 1).

        The slopes, in MHz per tick and amplitude per tick, apply until the
        channel's next event.
        """
        t = _tick(t, "t")
        self._record(
            {
                "kind": "dds",
                "alias": channel,
                "t": t,
                "freq": float(freq),
                "amp": float(amp),
                "freq_slope": float(freq_slope),
                "amp_slope": float(amp_slope),
            },
            f"add_dds_value({channel!r}, {t}, {freq}, {amp})",
        )

    def events(self) -> list[dict]:
        """Every event, grouped by channel and sorted by time, after checking them.

        Ramp events carry ``start_value``, the value held at their first tick.

        Raises:
            PatternError: On the first clash, redundant edge, event outside the
                pattern, or call that does not suit its channel's kind.
        """
        calls = self._calls_with_end_of_pattern()
        by_alias: dict[str, list[tuple[dict, str]]] = {}
        for event, call in calls:
            by_alias.setdefault(event["alias"], []).append((event, call))
        for alias in self._declared:
            self._expect_kind(alias, "ao", "add_channel")
        events = []
        for alias, channel_calls in by_alias.items():
            events.extend(self._checked(alias, channel_calls))
        return events

    def analogue_end_values(self, device: str) -> dict[str, float]:
        """The volts each analogue channel of ``device`` the shot drives holds at its end."""
        held = {
            alias: 0.0
            for alias in self._declared
            if self._channels[alias].device == device
        }
        for event in self.events():
            channel = self._channels[event["alias"]]
            if channel.kind == "ao" and channel.device == device:
                held[channel.alias] = _held_after(event)
        return held

    def split(self) -> dict[str, dict]:
        """The events by device, each with what its compiler needs.

        Returns:
            ``{device: {"pattern_length", "time_zero", "events", "driven"}}``,
            plain data for RPC. ``driven`` lists the analogue and DDS aliases
            the shot drives: those with events and those named with ``add_channel``.
        """
        if self.pattern_length is None:
            raise PatternError("pattern_length is not set")
        shares: dict[str, dict] = {}
        for event in self.events():
            share = self._share(shares, self._channels[event["alias"]].device)
            share["events"].append(event)
        for alias in self._declared:
            self._share(shares, self._channels[alias].device)
        for share in shares.values():
            share["driven"] = self._driven(share["events"])
        for alias in self._declared:
            driven = shares[self._channels[alias].device]["driven"]
            if alias not in driven:
                driven.append(alias)
        return shares

    def to_record(self) -> dict:
        """The pattern for the measurement file: its length, time zero and every event."""
        return {
            "pattern_length": self.pattern_length,
            "time_zero": self.time_zero,
            "events": self.events(),
        }

    def _share(self, shares: dict, device: str) -> dict:
        return shares.setdefault(
            device,
            {
                "pattern_length": self.pattern_length,
                "time_zero": self.time_zero,
                "events": [],
                "driven": [],
            },
        )

    def _driven(self, events: list[dict]) -> list[str]:
        driven = []
        for event in events:
            alias = event["alias"]
            if self._channels[alias].kind != "do" and alias not in driven:
                driven.append(alias)
        return driven

    def _record(self, event: dict, call: str):
        self._calls.append((event, call))

    def _pulse(self, channel: str, start: int, duration: int, high: bool, name: str):
        start = _tick(start, "start")
        duration = _tick(duration, "duration")
        call = f"{name}({channel!r}, {start}, {duration})"
        if duration < 1:
            raise PatternError(
                f"{call} would run {channel!r} from tick {start} to "
                f"{start + duration}: a pulse lasts at least one tick"
            )
        self._record({"kind": "edge", "alias": channel, "t": start, "high": high}, call)
        self._record(
            {"kind": "edge", "alias": channel, "t": start + duration, "high": not high},
            call,
        )

    @staticmethod
    def _check_steps(channel: str, steps: int, name: str):
        if steps < 1:
            raise PatternError(
                f"{name} on {channel!r} needs at least one step, not {steps}"
            )

    def _calls_with_end_of_pattern(self) -> list[tuple[dict, str]]:
        calls = list(self._calls)
        if not (self._switch_off or self._switch_all_off):
            return calls
        if self.pattern_length is None:
            raise PatternError(
                "Switching off at the end of the pattern needs pattern_length"
            )
        last = self.pattern_length - 1 - self.time_zero
        targets = list(dict.fromkeys(self._switch_off))
        if self._switch_all_off:
            driven = [event["alias"] for event, _ in calls] + self._declared
            targets += [
                alias
                for alias in dict.fromkeys(driven)
                if alias not in targets and self._channels[alias].kind == "ao"
            ]
        for alias in targets:
            call = (
                f"switch_off_at_end_of_pattern({alias!r})"
                if alias in self._switch_off
                else "switch_all_off_at_end_of_pattern()"
            )
            event = {"kind": "value", "alias": alias, "t": last, "volts": 0.0}
            calls.append((event, call))
        return calls

    def _expect_kind(self, alias: str, kind: str, call: str):
        channel = self._channels[alias]
        if channel.kind != kind:
            raise PatternError(
                f"{call} is for {_KIND_NAMES[kind]} channels, but {alias!r} is {_KIND_NAMES[channel.kind]}"
            )

    @staticmethod
    def _check_range(channel, call: str, t: int, volts):
        if channel.ao_range is None:
            return
        low, high = channel.ao_range
        for value in volts:
            if not low - _RANGE_TOLERANCE <= value <= high + _RANGE_TOLERANCE:
                raise PatternError(
                    f"{channel.alias!r}: {call} at tick {t} gives {value} V, "
                    f"outside the channel's range {low} to {high} V"
                )

    def _checked(self, alias: str, calls: list[tuple[dict, str]]) -> list[dict]:
        channel = self._channels[alias]
        first_tick = -self.time_zero
        end_tick = (
            None
            if self.pattern_length is None
            else self.pattern_length - self.time_zero
        )
        calls = sorted(calls, key=lambda item: item[0]["t"])
        events = []
        busy_until, busy_call = None, None
        high: bool | None = None
        last_edge = None
        held = 0.0
        for event, call in calls:
            kind = _EVENT_CHANNEL_KIND[event["kind"]]
            if channel.kind != kind:
                self._expect_kind(alias, kind, call.split("(")[0])
            t, last = event["t"], _last_tick(event)
            if t < first_tick:
                raise PatternError(
                    f"{alias!r}: {call} at tick {t} is before the start of the pattern "
                    f"(tick {first_tick}, minus time_zero)"
                )
            if end_tick is not None and last >= end_tick:
                raise PatternError(
                    f"{alias!r}: {call} at tick {last} is past the end of the pattern "
                    f"(pattern_length {self.pattern_length}, last tick {end_tick - 1})"
                )
            if busy_until is not None and t <= busy_until:
                raise PatternError(
                    f"{alias!r}: {call} at tick {t} clashes with {busy_call}, "
                    f"which occupies the channel up to tick {busy_until}"
                )
            busy_until, busy_call = last, call
            event = dict(event)
            if event["kind"] == "edge":
                if t != first_tick and event["high"] == bool(high):
                    state = "high" if event["high"] else "low"
                    since = (
                        f"since {last_edge[0]} at tick {last_edge[1]}"
                        if last_edge
                        else "from the start"
                    )
                    raise PatternError(
                        f"{alias!r}: {call} sets the line {state} at tick {t}, "
                        f"but it is already {state} ({since})"
                    )
                high = event["high"]
                last_edge = (call, t)
            elif event["kind"] == "value":
                held = event["volts"]
                self._check_range(channel, call, t, [held])
            elif event["kind"] in RAMP_KINDS:
                event["start_value"] = held
                values = ramp_values(event, held)
                if event["kind"] == LINEAR_RAMP:
                    self._check_range(channel, call, t, [held, event["final"]])
                    held = event["final"]
                else:
                    self._check_range(channel, call, t, [held, *values])
                    held = float(values[-1])
            events.append(event)
        return events


_RANGE_TOLERANCE = 1e-9
_KIND_NAMES = {"do": "digital", "ao": "analogue", "dds": "DDS"}
_EVENT_CHANNEL_KIND = {
    "edge": "do",
    "value": "ao",
    LINEAR_RAMP: "ao",
    POLYNOMIAL_RAMP: "ao",
    "dds": "dds",
}
