"""The pattern sequencer on one card PC: MOTMaster's replacement, run from Python.

It receives its share of a pattern over RPC (``PatternBuilder.split()``),
compiles it into one buffer per NI card (``card_buffers``) and runs those as
finite, non-regenerating DAQmx tasks, clocked and triggered as MOTMaster's
``DAQMxPatternGenerator`` and ``DAQMxAnalogPatternGenerator`` do: the master
digital card on its own clock, the other cards started by a trigger the master
gives. As a secondary, the master itself waits on ``external_start``, a
trigger from another PC.

A shot, once started, ends by itself: a thread watches the cards and, when the
master and every card on its own onboard clock are done, stops and releases
every task and sets the safe state. A card clocked from another card's
exported clock (CaF's ``Dev1``) starts a tick late and may never report done,
so it is stopped then rather than waited for. A worker killed mid-shot
therefore leaves no cards held.

Config entry shape (``CONFIG["Devices"][name]``)::

    {
        "class": "pytweezer.drivers.sequencer:Sequencer",
        "sim_class": "pytweezer.drivers.sequencer:SimulatedSequencer",
        "hardware_file": r"C:\\ControlPrograms\\EDMSuite\\DAQ\\RbTweezerHardware.cs",
        "clock_hz": 100_000,
        "cards": [
            {"board": "PXI1Slot5", "kind": "do", "master": True, "clock": None,
             "export_clock": None, "start_trigger": None},
            {"board": "PXI1Slot4", "kind": "ao", "master": False, "clock": None,
             "export_clock": None, "start_trigger": "/PXI1Slot5/do/StartTrigger"},
        ],
        "trigger_lines": ["aoTrigger"],
        "device_triggers": {},
        "external_start": "/PXI1Slot5/PFI5",
        "external_start_delay": 0,
        "excluded": ["tRbD1Lock"],
        "safe_state": False,
        "teardown": "abort",
        ...
    }
"""

import hashlib
import json
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np

from pytweezer.drivers.ni_hardware_file import (
    read_hardware_file,
    simulation_hardware_file,
)
from pytweezer.logging_utils import get_logger
from pytweezer.pattern.channels import ChannelMap, PatternError, sequencer_channels
from pytweezer.pattern.ni_compile import CardBuffer, card_buffers
from pytweezer.servers.simulated_device import simulate

logger = get_logger("pytweezer.drivers.sequencer")

DEFAULT_AO_RANGE = (-10.0, 10.0)
WRITE_TIMEOUT_S = 10.0
DONE_POLL_S = 0.002


@contextmanager
def _timed(timings: dict[str, float], stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start


class Sequencer:
    """Compile and run one PC's share of a pattern on its NI cards.

    Args:
        name: This device's CONFIG name, given by the device server; every
            channel it describes names it.
        hardware_file: Path to the PC's MOTMaster ``*Hardware.cs``.
        clock_hz: Sample clock of every card, in Hz.
        cards: One dict per card: ``board`` (NI device name), ``kind``
            (``"do"`` or ``"ao"``), ``master`` (exactly one, digital), ``clock``
            (sample-clock terminal, ``None`` for the card's own),
            ``export_clock`` (terminal to export the sample clock on, or
            ``None``) and ``start_trigger`` (digital-edge terminal that starts
            the card; required for every card but the master).
        trigger_lines: Digital aliases pulsed at the hardware's start of every
            shot, to start the cards and devices waiting on them.
        device_triggers: ``{device: alias}``: the line that starts each other
            device this one can trigger.
        external_start: Terminal whose edge starts the master when armed as a
            secondary; ``None`` if this sequencer is never a secondary.
        external_start_delay: Ticks from the primary's start to this one's,
            when armed as a secondary.
        excluded: Aliases patterns may not use. This protects analogue
            aliases only: every digital line of a card the shot drives is
            written each tick, low unless the pattern says otherwise.
        safe_state: After every shot, set the hardware file's
            ``DAQMxAnalogSafeState`` aliases to their safe values.
        cache_bytes: Bound on the compiled buffers kept for repeated shares.
    """

    def __init__(
        self,
        name: str,
        hardware_file: str,
        clock_hz: int,
        cards: list[dict],
        trigger_lines: list[str],
        device_triggers: dict[str, str],
        external_start: str | None,
        external_start_delay: int,
        excluded: list[str],
        safe_state: bool,
        cache_bytes: int = 512 * 2**20,
    ):
        hardware = read_hardware_file(hardware_file)
        with open(hardware_file, "rb") as file:
            self._hardware_file_sha256 = hashlib.sha256(file.read()).hexdigest()
        self._clock_hz = clock_hz
        self._cards = {card["board"]: card for card in cards}
        masters = [card for card in cards if card["master"]]
        if len(masters) != 1 or masters[0]["kind"] != "do":
            raise ValueError("Exactly one card, a digital one, must be the master")
        self._master = masters[0]["board"]
        if untriggered := [
            card["board"]
            for card in cards
            if not card["master"] and not card["start_trigger"]
        ]:
            raise ValueError(f"Card(s) {', '.join(untriggered)} have no start_trigger")
        self._channels = ChannelMap(
            sequencer_channels(hardware, name, list(self._cards), excluded)
        )
        for alias in [*trigger_lines, *device_triggers.values()]:
            if self._channels[alias].kind != "do":
                raise PatternError(f"Trigger line {alias!r} is not a digital channel")
        self._ranges = {
            (channel.board, channel.index): channel.ao_range or DEFAULT_AO_RANGE
            for channel in self._channels
            if channel.kind == "ao"
        }
        self._trigger_lines = list(trigger_lines)
        self._device_triggers = dict(device_triggers)
        self._external_start = external_start
        self._external_start_delay = external_start_delay
        self._safe_outputs = self._safe_outputs_from(hardware) if safe_state else []

        self._cache: OrderedDict[str, list[CardBuffer]] = OrderedDict()
        self._cache_bytes = cache_bytes
        self._cached_bytes = 0
        self._tasks: list[tuple[CardBuffer, object]] = []
        self._started_at: float | None = None
        # Guards the tasks against the watcher thread ending the shot.
        self._lock = threading.RLock()
        self._shot = 0
        self._awaited = False
        self._ended = threading.Event()
        self._shot_error: BaseException | None = None
        self._timings: dict[str, float] = {}
        self.last_buffers: list[CardBuffer] = []

    @staticmethod
    def _safe_outputs_from(hardware) -> list[tuple[str, tuple[float, float], float]]:
        analogue = {
            alias.name: alias for alias in hardware.aliases if alias.kind == "ao"
        }
        if missing := [name for name in hardware.safe_states if name not in analogue]:
            raise ValueError(
                f"Safe-state alias(es) {', '.join(missing)} are not analogue outputs"
            )
        return [
            (
                analogue[name].physical,
                analogue[name].ao_range or DEFAULT_AO_RANGE,
                volts,
            )
            for name, volts in hardware.safe_states.items()
        ]

    def describe(self) -> dict:
        """What a pattern builder needs (channels, clock, triggers) and what a record of the shot keeps."""
        return {
            "channels": self._channels.to_list(),
            "clock_hz": self._clock_hz,
            "device_triggers": dict(self._device_triggers),
            "external_start": self._external_start is not None,
            "external_start_delay": self._external_start_delay,
            "hardware_file_sha256": self._hardware_file_sha256,
        }

    def arm(self, share: dict, secondary: bool = False) -> None:
        """Compile ``share``, write it to the cards and start every card but the master.

        As a secondary the master is started too, to wait on ``external_start``,
        so the shot runs when the other PC's trigger arrives and ``fire`` is not
        called. On any error every task is released before it is raised.

        Args:
            share: This device's entry of ``PatternBuilder.split()``; it may
                also carry ``"trigger_lines"``, aliases to pulse besides the
                configured ones.
            secondary: Start on ``external_start`` instead of on ``fire``.
        """
        with self._lock:
            if self._tasks:
                raise RuntimeError("Already armed: wait_done or abort first")
            if secondary and self._external_start is None:
                raise ValueError("This sequencer has no external_start to arm on")
            self._timings = {}
            buffers = self._buffers(share, secondary)
            self._shot += 1
            self._awaited = True
            self._ended.clear()
            self._shot_error = None
            self._open_and_start(buffers, secondary)

    def _open_and_start(self, buffers: list[CardBuffer], secondary: bool) -> None:
        try:
            with _timed(self._timings, "configure"):
                for buffer in sorted(buffers, key=lambda b: b.board == self._master):
                    task = self._open_task(
                        buffer, self._start_trigger(buffer, secondary)
                    )
                    self._tasks.append((buffer, task))
            with _timed(self._timings, "write"):
                for buffer, task in self._tasks:
                    self._write(task, buffer)
            with _timed(self._timings, "start"):
                for buffer, task in self._tasks:
                    if buffer.board != self._master:
                        task.start()
                if secondary:
                    self._start_master()
        except BaseException:
            self.abort()
            raise

    def fire(self) -> None:
        """Start the master card, and with it the shot."""
        with self._lock:
            if not self._tasks:
                raise RuntimeError("Not armed")
            if self._started_at is not None:
                raise RuntimeError(
                    "The master is already started (fired, or armed as a secondary "
                    "waiting on external_start)"
                )
            with _timed(self._timings, "start"):
                self._start_master()

    def wait_done(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for the shot to end.

        The shot ends by itself once the master and every card on its own
        clock are done (see the module docstring); this only waits for that.

        Returns:
            True once the shot has ended: the tasks are released and the safe
            state set. False if it is still running; nothing is released, and
            the caller asks again (or calls ``abort``).

        Raises:
            Any error a task reported, after every task was released.
        """
        if not self._awaited:
            raise RuntimeError("Not armed")
        if not self._ended.wait(timeout_s):
            return False
        self._awaited = False
        if (error := self._shot_error) is not None:
            self._shot_error = None
            raise error
        return True

    def abort(self) -> None:
        """Stop and release every task, then set the safe state; never raises."""
        with self._lock:
            self._awaited = False
            if not self._tasks:
                return
            try:
                self._end_shot("aborted")
            except Exception:
                logger.exception("Could not set the safe state after aborting")

    def running(self) -> bool:
        """True from ``arm`` until the shot ends or is aborted and the cards are released."""
        return bool(self._tasks)

    def last_timings(self) -> dict[str, float]:
        """Seconds spent in each stage of the last shot."""
        return dict(self._timings)

    def _buffers(self, share: dict, secondary: bool) -> list[CardBuffer]:
        key = hashlib.sha256(
            json.dumps(
                {"share": share, "secondary": secondary}, sort_keys=True
            ).encode()
        ).hexdigest()
        if (buffers := self._cache.get(key)) is not None:
            with _timed(self._timings, "cache_hit"):
                self._cache.move_to_end(key)
        else:
            with _timed(self._timings, "compile"):
                buffers = self._compile(share, secondary)
                self._remember(key, buffers)
        self.last_buffers = buffers
        return buffers

    def _compile(self, share: dict, secondary: bool) -> list[CardBuffer]:
        start_offset = self._external_start_delay if secondary else 0
        buffers = card_buffers(
            share,
            self._channels,
            list(
                dict.fromkeys([*self._trigger_lines, *share.get("trigger_lines", [])])
            ),
            start_offset,
        )
        if not any(buffer.board == self._master for buffer in buffers):
            length = share["pattern_length"] - start_offset
            buffers.append(
                CardBuffer(self._master, "do", [], np.zeros(length, dtype=np.uint32))
            )
        return buffers

    def _remember(self, key: str, buffers: list[CardBuffer]) -> None:
        size = _nbytes(buffers)
        if size > self._cache_bytes:
            return
        while self._cached_bytes + size > self._cache_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes -= _nbytes(evicted)
        self._cache[key] = buffers
        self._cached_bytes += size

    def _start_trigger(self, buffer: CardBuffer, secondary: bool) -> str | None:
        if buffer.board == self._master and secondary:
            return self._external_start
        return self._cards[buffer.board]["start_trigger"]

    def _start_master(self) -> None:
        master_task = next(
            task for buffer, task in self._tasks if buffer.board == self._master
        )
        master_task.start()
        self._started_at = time.perf_counter()
        threading.Thread(
            target=self._watch,
            args=(self._shot,),
            name="sequencer shot watcher",
            daemon=True,
        ).start()

    def _watch(self, shot: int) -> None:
        while True:
            with self._lock:
                if shot != self._shot or not self._tasks:
                    return
                try:
                    done = self._shot_done()
                except BaseException as error:
                    self._finish_shot("failed", error)
                    return
                if done:
                    self._timings["run"] = time.perf_counter() - self._started_at
                    self._finish_shot("done")
                    return
            time.sleep(DONE_POLL_S)

    def _shot_done(self) -> bool:
        return all(
            task.is_task_done()
            for buffer, task in self._tasks
            if buffer.board == self._master
            or self._cards[buffer.board]["clock"] is None
        )

    def _finish_shot(self, outcome: str, error: BaseException | None = None) -> None:
        try:
            self._end_shot(outcome)
        except Exception as end_error:
            if error is None:
                error = end_error
            else:
                logger.exception("Could not set the safe state after a failed shot")
        self._shot_error = error
        self._ended.set()

    def _end_shot(self, outcome: str) -> None:
        logger.info(
            "Shot %s; timings (s): %s",
            outcome,
            ", ".join(
                f"{stage} {seconds:.4f}" for stage, seconds in self._timings.items()
            ),
        )
        tasks, self._tasks, self._started_at = self._tasks, [], None
        for buffer, task in tasks:
            for release in (task.stop, task.close):
                try:
                    release()
                except Exception:
                    logger.exception(
                        "Could not %s the task on %s", release.__name__, buffer.board
                    )
        if self._safe_outputs:
            self._write_safe_state()

    def _open_task(self, buffer: CardBuffer, start_trigger: str | None):
        import nidaqmx
        from nidaqmx.constants import (
            AcquisitionType,
            Edge,
            LineGrouping,
            RegenerationMode,
            TaskMode,
        )

        card = self._cards[buffer.board]
        samples = buffer.data.shape[-1]
        task = nidaqmx.Task()
        try:
            if buffer.kind == "do":
                task.do_channels.add_do_chan(
                    f"{buffer.board}/port0:3",
                    line_grouping=LineGrouping.CHAN_FOR_ALL_LINES,
                )
            else:
                for index in buffer.channels:
                    low, high = self._ranges[buffer.board, index]
                    task.ao_channels.add_ao_voltage_chan(
                        f"{buffer.board}/ao{index}", min_val=low, max_val=high
                    )
            task.timing.cfg_samp_clk_timing(
                self._clock_hz,
                source=card["clock"] or "",
                active_edge=Edge.RISING,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=samples,
            )
            task.out_stream.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION
            task.out_stream.output_buf_size = samples
            if card["export_clock"]:
                task.export_signals.samp_clk_output_term = card["export_clock"]
            if start_trigger:
                task.triggers.start_trigger.cfg_dig_edge_start_trig(
                    start_trigger, trigger_edge=Edge.RISING
                )
            task.control(TaskMode.TASK_COMMIT)
        except BaseException:
            task.close()
            raise
        return task

    def _write(self, task, buffer: CardBuffer) -> None:
        from nidaqmx.stream_writers import (
            AnalogMultiChannelWriter,
            DigitalSingleChannelWriter,
        )

        if buffer.kind == "do":
            DigitalSingleChannelWriter(
                task.out_stream, auto_start=False
            ).write_many_sample_port_uint32(
                np.ascontiguousarray(buffer.data, dtype=np.uint32),
                timeout=WRITE_TIMEOUT_S,
            )
        else:
            AnalogMultiChannelWriter(
                task.out_stream, auto_start=False
            ).write_many_sample(
                np.ascontiguousarray(buffer.data, dtype=np.float64),
                timeout=WRITE_TIMEOUT_S,
            )

    def _write_safe_state(self) -> None:
        import nidaqmx

        with nidaqmx.Task() as task:
            for physical, (low, high), _ in self._safe_outputs:
                task.ao_channels.add_ao_voltage_chan(
                    physical, min_val=low, max_val=high
                )
            task.write([volts for _, _, volts in self._safe_outputs], auto_start=True)


def _nbytes(buffers: list[CardBuffer]) -> int:
    return sum(buffer.data.nbytes for buffer in buffers)


class _IdleTask:
    def start(self) -> None:
        pass

    def is_task_done(self) -> bool:
        return True

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


@simulate(Sequencer)
class SimulatedSequencer(Sequencer):
    """``Sequencer`` without cards: it compiles and caches, and every shot ends once started.

    The compiled buffers of the last shot are in ``last_buffers``. A lab-PC
    path to the hardware file that does not exist here falls back to the same
    file in a sibling EDMSuite checkout.
    """

    def __init__(
        self,
        name: str,
        hardware_file: str,
        clock_hz: int,
        cards: list[dict],
        trigger_lines: list[str],
        device_triggers: dict[str, str],
        external_start: str | None,
        external_start_delay: int,
        excluded: list[str],
        safe_state: bool,
        cache_bytes: int = 512 * 2**20,
    ):
        super().__init__(
            name,
            simulation_hardware_file(hardware_file),
            clock_hz,
            cards,
            trigger_lines,
            device_triggers,
            external_start,
            external_start_delay,
            excluded,
            safe_state,
            cache_bytes,
        )

    def _open_task(self, buffer: CardBuffer, start_trigger: str | None):
        return _IdleTask()

    def _write(self, task, buffer: CardBuffer) -> None:
        pass

    def _write_safe_state(self) -> None:
        logger.info("Simulated safe state: %s", self._safe_outputs)
