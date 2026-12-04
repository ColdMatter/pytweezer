"""Experiments that build their shot as a pattern and run it on the sequencers.

::

    class TofImaging(PatternExperiment):
        rb = Device("Rb Sequencer")
        tof = Integer(100, unit="ms/100")

        def run_point(self):
            self.run_pattern()

        def pattern(self, p):
            p.pattern_length = 50000
            p.pulse("tHamCamTrig", 40000 + self.tof, 5)

:meth:`PatternExperiment.run_pattern` runs one shot: it builds the pattern
builder ``p`` from the channels of every declared device that describes them
(the sequencers and the DDS), calls :meth:`~PatternExperiment.pattern`, sends
each device its share of the events, arms every device that waits on a
trigger, fires the master sequencer and waits for all of them. A shot that
fails anywhere aborts every device it armed before the error reaches the
experiment.

The master is the sequencer whose ``device_triggers`` name every other device
taking part (the DDS included); it pulses their trigger lines, and any other
sequencer runs as a secondary, started by that pulse.

The first shot of a task aborts every pattern device before arming it: a
worker killed mid-shot leaves its devices armed, and they would refuse the next
``arm``.

Every shot is recorded in the measurement file's ``/pattern`` group (see
:mod:`pytweezer.experiment.storage`).
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pytweezer.experiment.experiment import Experiment
from pytweezer.logging_utils import get_logger
from pytweezer.pattern.builder import PatternBuilder
from pytweezer.pattern.channels import ChannelMap, PatternError

logger = get_logger("pytweezer.experiment.pattern")

#: Longest a single ``wait_done`` call may block its device.
WAIT_SLICE_S = 0.2
#: Time allowed past the pattern's own length before the shot is aborted.
DONE_MARGIN_S = 5.0


class PatternExperiment(Experiment):
    """Base class for an experiment whose shots are patterns built in :meth:`pattern`.

    Declare every sequencer and DDS the pattern uses with ``Device(...)``.
    """

    def __init__(self, args: dict[str, Any] | None = None) -> None:
        super().__init__(args)
        #: Channels of the declared devices, read once per task.
        self._pattern_channels: ChannelMap | None = None
        #: ``describe()`` of every device with channels, by CONFIG name.
        self._descriptions: dict[str, dict] = {}
        self._pattern_clients: dict[str, Any] = {}

    def pattern(self, p: PatternBuilder) -> None:
        """Add one shot's events to ``p``, reading this point's argument values."""
        raise NotImplementedError

    def run_pattern(self, **overrides: Any) -> None:
        """Build the pattern and run it once on every device it uses (blocking).

        Args:
            **overrides: Argument values for this shot only, e.g.
                ``background_drop=False``; the arguments are restored afterwards
                and the record shows the values used.

        Raises:
            TypeError: If an override is not an argument of the experiment.
            PatternError: If the pattern is invalid, or its sequencers have no
                single master.
            TimeoutError: If the devices are not done by the end of the pattern
                plus ``DONE_MARGIN_S``; every device is aborted first.
        """
        if self._writer is None:
            raise RuntimeError(
                "run_pattern() only works while the experiment is run by "
                "run_local() or the experiment manager"
            )
        with self._arguments_for_one_shot(overrides) as values_used:
            p = PatternBuilder(self._channel_map())
            self.pattern(p)
            shares = p.split()
            master = self._master(shares)
            shares[master]["trigger_lines"] = self._trigger_lines(master, shares)
            self._run_shot(master, shares, p.pattern_length)
            record = {
                "pattern": p.to_record(),
                "overrides": values_used,
                "master": master,
                "secondaries": self._secondaries(master, shares),
                "devices": {name: self._descriptions[name] for name in shares},
            }
        self._writer.record_pattern_run(record)

    @contextmanager
    def _arguments_for_one_shot(
        self, overrides: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        """Set ``overrides`` as argument values, yield them coerced, then restore."""
        arguments = self.arguments()
        if unknown := sorted(set(overrides) - set(arguments)):
            raise TypeError(
                f"{type(self).__name__} has no argument(s) {unknown} to override; "
                f"known: {sorted(arguments)}"
            )
        values = {
            name: arguments[name].coerce(value) for name, value in overrides.items()
        }
        previous = {name: getattr(self, name) for name in values}
        for name, value in values.items():
            setattr(self, name, value)
        try:
            yield values
        finally:
            for name, value in previous.items():
                setattr(self, name, value)

    def _channel_map(self) -> ChannelMap:
        if self._pattern_channels is not None:
            return self._pattern_channels
        owners: dict[str, str] = {}
        for attribute in self.devices():
            client = getattr(self, attribute)
            if not hasattr(client, "describe"):
                continue
            description = client.describe()
            for channel in description["channels"]:
                alias, device = channel["alias"], channel["device"]
                if owners.setdefault(alias, device) != device:
                    raise PatternError(
                        f"{alias!r} is a channel of both {owners[alias]!r} and "
                        f"{device!r}"
                    )
                self._descriptions[device] = description
                self._pattern_clients[device] = client
        self._pattern_channels = ChannelMap.from_list(
            channel
            for description in self._descriptions.values()
            for channel in description["channels"]
        )
        self._abort(list(self._pattern_clients))
        return self._pattern_channels

    def _is_sequencer(self, device: str) -> bool:
        return self._descriptions[device]["clock_hz"] is not None

    def _sequencers(self, shares: dict[str, dict]) -> list[str]:
        return [name for name in shares if self._is_sequencer(name)]

    def _master(self, shares: dict[str, dict]) -> str:
        """The sequencer that starts the shot: the one that triggers every other device taking part."""
        untriggered = {
            name: sorted(
                set(shares) - {name} - set(self._descriptions[name]["device_triggers"])
            )
            for name in self._sequencers(shares)
        }
        if not untriggered:
            raise PatternError(
                f"No sequencer takes part to start {sorted(shares)}: give the "
                "pattern events on the sequencer that triggers them"
            )
        masters = [name for name, missing in untriggered.items() if not missing]
        if len(masters) > 1:
            raise PatternError(
                f"Sequencers {masters} each trigger every other device taking "
                "part, so there is no single master to start the shot"
            )
        if not masters:
            reasons = "; ".join(
                f"{name} does not trigger {missing}"
                for name, missing in untriggered.items()
            )
            raise PatternError(
                f"No sequencer taking part starts all the others: {reasons}. "
                "Declare and use the sequencer that triggers them"
            )
        master = masters[0]
        if missing := [
            name
            for name in self._secondaries(master, shares)
            if not self._descriptions[name]["external_start"]
        ]:
            raise PatternError(
                f"Sequencer(s) {missing} have no external_start, so {master} "
                "cannot start them"
            )
        return master

    def _secondaries(self, master: str, shares: dict[str, dict]) -> list[str]:
        return [name for name in self._sequencers(shares) if name != master]

    def _trigger_lines(self, master: str, shares: dict[str, dict]) -> list[str]:
        triggers = self._descriptions[master]["device_triggers"]
        return [triggers[name] for name in shares if name != master]

    def _run_shot(self, master: str, shares: dict[str, dict], length: int) -> None:
        """Arm every device, fire the master and wait for all of them to finish."""
        clock_hz = self._descriptions[master]["clock_hz"]
        armed: list[str] = []
        try:
            for name in self._arming_order(master, shares):
                armed.append(name)
                self._arm(name, shares[name], master, clock_hz)
            self._pattern_clients[master].fire()
            self._wait_until_done(armed, length / clock_hz + DONE_MARGIN_S)
        except BaseException:
            self._abort(armed)
            raise

    def _arming_order(self, master: str, shares: dict[str, dict]) -> list[str]:
        """The secondary sequencers, then the other triggered devices, then the master."""
        secondaries = self._secondaries(master, shares)
        others = [name for name in shares if name not in [*secondaries, master]]
        return [*secondaries, *others, master]

    def _arm(self, name: str, share: dict, master: str, clock_hz: int) -> None:
        client = self._pattern_clients[name]
        if name == master:
            client.arm(share)
        elif self._is_sequencer(name):
            client.arm(share, secondary=True)
        else:
            client.arm(share, clock_hz)

    def _wait_until_done(self, armed: list[str], timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        running = list(armed)
        while running:
            running = [
                name
                for name in running
                if not self._pattern_clients[name].wait_done(WAIT_SLICE_S)
            ]
            if running and time.monotonic() > deadline:
                raise TimeoutError(
                    f"{running} still running {timeout_s:.1f} s after the shot "
                    "was fired"
                )

    def _abort(self, armed: list[str]) -> None:
        for name in armed:
            try:
                self._pattern_clients[name].abort()
            except Exception:
                logger.exception("Could not abort %s", name)

    def close_devices(self) -> None:
        self._pattern_channels = None
        self._descriptions.clear()
        self._pattern_clients.clear()
        super().close_devices()
