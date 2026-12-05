"""Time each stage of running a pattern on the CaF NI cards, to decide how the sequencer should run them.

Run on the CaF PC (ph-bonesaw) while no experiment is running; from this PC,
``bin/ni_pattern_benchmark_remote.py`` copies it there, runs it and fetches the
results.

Channels: one per card, in ``HELD``: the trigger lines that start the slave
card and the analogue card, and BXAOM1att. Each is held at the value every CaF
``MERGE*`` script leaves it on, so a shot leaves the outputs where they were,
except a 10-tick pulse at tick 0 on the trigger lines, which starts nothing but
our own cards (and the DDS card's trigger input). Analogue write cost scales
with samples, so ``--write-only-sizes`` stands in for more channels.

Tasks are set up as MOTMaster does on this PC (``MoleculeMOTHardware.cs``,
live branch): ``PXI1Slot4`` master exporting its clock on ``PFI4``; ``Dev1``
slave clocked from ``PFI2`` and started on ``PFI6``; ``PXI1Slot2`` on its own
clock, started on ``PFI4``. Without ``--start`` tasks are committed and written
but never started. The int16 rows and ``--write-only-sizes`` are never started.

Stages (``all`` runs every one)::

    channels    list the channels it would open; touches no hardware
    inventory   what NI-DAQmx reports for each card; read-only
    compile     dense and change-only buffers in numpy; no hardware
    clocks      which sample-clock and reference-clock sources each card
                accepts, by committing one channel without starting
    lifecycle   create / configure / commit / write / [start / run / stop] /
                close of the whole arrangement, repeated, float64 and int16
    keepalive   the arrangement committed once and restarted shot after shot:
                no rewrite, a tenth rewritten, all rewritten (needs --start)
"""

import argparse
import json
import platform
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

HARDWARE_FILE = r"C:\ControlPrograms\EDMSuite\DAQ\MoleculeMOTHardware.cs"
CLOCK_HZ = 100_000
TRIGGER_PULSE_TICKS = 10

#: MOTMaster's live arrangement on the CaF PC (MoleculeMOTHardware.cs, lines 425-458).
MASTER = "PXI1Slot4"
MASTER_CLOCK_EXPORT = "/PXI1Slot4/PFI4"
SLAVES = {"Dev1": {"clock": "/Dev1/PFI2", "start": "/Dev1/PFI6"}}
ANALOGUE_STARTS = {"PXI1Slot2": "/PXI1Slot2/PFI4"}
#: Pulsed at tick 0: they start the slave and the analogue card (and the DDS input).
#: The hardware file names both analogue start lines without saying which is
#: wired to PXI1Slot2, so both are pulsed.
TRIGGER_ALIASES = ("slavePatternCardTrigger", "aoPatternTrigger", "DDS_Analog_Trg")
ANALOGUE_TRIGGERS = ("aoPatternTrigger", "DDS_Analog_Trg")
#: Every channel opened, at the value every CaF MERGE script ends it on.
HELD = {
    "slavePatternCardTrigger": False,
    "aoPatternTrigger": False,
    "DDS_Analog_Trg": False,
    "BXAOM1att": 10.0,
}
#: The PCI-6534 runs hardware-timed output only on whole ports, and port 1 only
#: with port 0, so its lines go out as these 16 lines, every line not in
#: ``HELD`` low, as MOTMaster leaves them.
WHOLE_PORTS = {"Dev1": "Dev1/port0:1"}
LINES_PER_PORT = 8


def port_bit(physical: str, whole_port: str) -> int:
    """The bit of ``physical`` in a word written to ``whole_port``, or -1 if not in it."""
    first, last = re.search(r"port(\d+)(?::(\d+))?$", whole_port).groups()
    first, last = int(first), int(last or first)
    port, line = map(int, re.search(r"port(\d+)/line(\d+)$", physical).groups())
    if not first <= port <= last:
        return -1
    return LINES_PER_PORT * (port - first) + line


CLOCK_TERMINAL = re.compile(r"/(PFI\d+|PXI_Trig\d+|PXI_Star\d*|PXIe_DStar\w+)$")


@contextmanager
def timed(into: dict[str, Any], name: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        into[name] = time.perf_counter() - start


def error_text(exc: Exception) -> str:
    code = getattr(exc, "error_code", None)
    text = str(exc).strip()
    first_line = text.splitlines()[0] if text else repr(exc)
    return f"{code}: {first_line}" if code is not None else first_line


def _maybe(read: Callable[[], Any]) -> Any:
    try:
        return read()
    except Exception as exc:
        return f"unavailable ({error_text(exc)})"


# -- which channels --------------------------------------------------------------


@dataclass
class Channels:
    """Physical channels to open, by board, each as ``(physical, held value)``."""

    ao: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    do: dict[str, list[tuple[str, bool]]] = field(default_factory=dict)
    triggers: set[str] = field(default_factory=set)

    def all_physical(self) -> list[str]:
        boards = [*self.ao.values(), *self.do.values()]
        return [p for chans in boards for p, _ in chans]


def select_channels(
    hardware_file: str, pulsed: tuple[str, ...] = TRIGGER_ALIASES
) -> Channels:
    """``HELD``'s aliases, refusing any that is not on a pattern board or is out of range.

    Only the trigger lines in ``pulsed`` get the tick-0 pulse; the rest stay held.
    """
    from pytweezer.drivers.ni_hardware_file import read_hardware_file

    hardware = read_hardware_file(hardware_file)
    pattern_devices = {address.strip("/") for address in hardware.pattern_boards}
    aliases = {alias.name: alias for alias in hardware.aliases}
    chosen = Channels()
    for name, value in HELD.items():
        alias = aliases.get(name)
        if alias is None or not alias.physical:
            raise SystemExit(f"{name} is not in {hardware_file}")
        device = alias.physical.split("/")[0]
        if device not in pattern_devices or name in hardware.safe_states:
            raise SystemExit(
                f"{name} ({alias.physical}) is not a plain pattern channel"
            )
        if alias.kind == "ao":
            low, high = alias.ao_range or (-10.0, 10.0)
            if not low <= value <= high:
                raise SystemExit(f"{name}: {value} V is outside {low}..{high} V")
            chosen.ao.setdefault(device, []).append((alias.physical, float(value)))
        elif alias.kind == "do":
            port = WHOLE_PORTS.get(device)
            if port is not None and port_bit(alias.physical, port) < 0:
                raise SystemExit(f"{name} ({alias.physical}) is not on {port}")
            chosen.do.setdefault(device, []).append((alias.physical, bool(value)))
            if name in pulsed:
                chosen.triggers.add(alias.physical)
        else:
            raise SystemExit(f"{name} is {alias.kind}, not an output")
    return chosen


def describe(channels: Channels, hardware_file: str) -> dict[str, Any]:
    from pytweezer.drivers.ni_hardware_file import read_hardware_file

    names = {a.physical: a.name for a in read_hardware_file(hardware_file).aliases}
    return {
        "ao": {
            b: [f"{names[p]} ({p}) {v:g} V" for p, v in c]
            for b, c in channels.ao.items()
        },
        "do": {
            b: [
                f"{names[p]} ({p}) {'high' if v else 'low'}"
                + (" with a pulse at tick 0" if p in channels.triggers else "")
                for p, v in c
            ]
            for b, c in channels.do.items()
        },
        "whole ports, other lines low": [
            port for board, port in WHOLE_PORTS.items() if board in channels.do
        ],
    }


# -- inventory and compile ---------------------------------------------------------


def inventory(channels: Channels) -> dict[str, Any]:
    import nidaqmx.system

    used = set(channels.all_physical())
    cards = {}
    for device in nidaqmx.system.System.local().devices:
        cards[device.name] = {
            "product_type": device.product_type,
            "ao_channels": len(device.ao_physical_chans.channel_names),
            "do_lines": len(device.do_lines.channel_names),
            "ao_max_rate": _maybe(lambda d=device: d.ao_max_rate),
            "do_max_rate": _maybe(lambda d=device: d.do_max_rate),
            "clock_terminals": [
                t for t in device.terminals if CLOCK_TERMINAL.search(t)
            ],
            "opened_by_benchmark": sorted(
                p for p in used if p.startswith(device.name + "/")
            ),
        }
    return cards


def synthetic_events(
    n_ticks: int, n_channels: int, rng: np.random.Generator
) -> list[list]:
    """Per channel, ``(start, steps, end_value)``: 20 held values and 3 ramps of 1000 steps."""
    channels = []
    for _ in range(n_channels):
        ticks = np.sort(rng.choice(n_ticks - 2000, size=20, replace=False))
        events = [(int(t), 0, float(rng.uniform(-5, 5))) for t in ticks]
        for t in rng.choice(ticks, size=3, replace=False):
            events.append((int(t) + 1, 1000, float(rng.uniform(-5, 5))))
        channels.append(sorted(events))
    return channels


def dense_analogue(events: list[list], n_ticks: int) -> np.ndarray:
    out = np.zeros((len(events), n_ticks))
    for row, channel in zip(out, events):
        value, last = 0.0, 0
        for start, steps, end in channel:
            if start < last:
                continue
            row[last:start] = value
            if steps:
                row[start : start + steps] = (
                    value + (end - value) * np.arange(1, steps + 1) / steps
                )
                value, last = end, start + steps
            else:
                value, last = end, start
        row[last:] = value
    return out


def compile_stage(sizes: list[int]) -> list[dict[str, Any]]:
    import hashlib

    rng = np.random.default_rng(0)
    rows = []
    for n_ticks in sizes:
        for n_channels in (8, 16, 32):
            events = synthetic_events(n_ticks, n_channels, rng)
            t: dict[str, Any] = {"ticks": n_ticks, "ao_channels": n_channels}
            with timed(t, "dense_ao_s"):
                dense = dense_analogue(events, n_ticks)
            with timed(t, "find_changes_s"):
                changed = np.any(dense[:, 1:] != dense[:, :-1], axis=0)
                samples = 1 + int(np.count_nonzero(changed))
            with timed(t, "sha256_events_s"):
                hashlib.sha256(json.dumps(events).encode()).hexdigest()
            t |= {
                "dense_ao_mb": dense.nbytes / 1e6,
                "change_only_samples": samples,
                "change_only_mb": samples * n_channels * 8 / 1e6,
            }
            rows.append(t)
    return rows


# -- the arrangement -----------------------------------------------------------


class Arrangement:
    """MOTMaster's CaF tasks on ``channels``: build, commit, write, run, close."""

    def __init__(self, channels: Channels, n: int, regenerate: bool = False) -> None:
        self.channels, self.n, self.regenerate = channels, n, regenerate
        self.ao: dict[str, Any] = {}
        self.do: dict[str, Any] = {}

    def build(self) -> None:
        import nidaqmx
        from nidaqmx.constants import AcquisitionType, LineGrouping, RegenerationMode

        def finite(task, source: str = "") -> None:
            task.timing.cfg_samp_clk_timing(
                CLOCK_HZ,
                source=source,
                sample_mode=AcquisitionType.FINITE,
                samps_per_chan=self.n,
            )
            # The buffer is otherwise sized by the first write, so committing
            # before writing fails with -201025.
            task.out_stream.output_buf_size = self.n
            if self.regenerate:
                task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION

        for board, lines in self.channels.do.items():
            task = nidaqmx.Task(f"bench_do_{board}")
            if board in WHOLE_PORTS:
                task.do_channels.add_do_chan(
                    WHOLE_PORTS[board], line_grouping=LineGrouping.CHAN_FOR_ALL_LINES
                )
            else:
                for line, _ in lines:
                    task.do_channels.add_do_chan(
                        line, line_grouping=LineGrouping.CHAN_PER_LINE
                    )
            if board == MASTER:
                finite(task)
                task.export_signals.samp_clk_output_term = MASTER_CLOCK_EXPORT
            else:
                finite(task, SLAVES[board]["clock"])
                task.triggers.start_trigger.cfg_dig_edge_start_trig(
                    SLAVES[board]["start"]
                )
            self.do[board] = task
        for board, chans in self.channels.ao.items():
            task = nidaqmx.Task(f"bench_ao_{board}")
            for physical, _ in chans:
                task.ao_channels.add_ao_voltage_chan(
                    physical, min_val=-10.0, max_val=10.0
                )
            finite(task)
            task.triggers.start_trigger.cfg_dig_edge_start_trig(ANALOGUE_STARTS[board])
            self.ao[board] = task

    def commit(self) -> None:
        from nidaqmx.constants import TaskMode

        for task in self.tasks():
            task.control(TaskMode.TASK_COMMIT)

    def write(self, raw: bool, offset: int = 0, length: int | None = None) -> None:
        from nidaqmx.constants import WriteRelativeTo
        from nidaqmx.stream_writers import (
            AnalogMultiChannelWriter,
            AnalogUnscaledWriter,
            DigitalSingleChannelWriter,
        )

        length = self.n - offset if length is None else length
        for board, task in self.ao.items():
            volts = np.array([v for _, v in self.channels.ao[board]])
            data = np.repeat(volts[:, None], length, axis=1)
            task.out_stream.relative_to = WriteRelativeTo.FIRST_SAMPLE
            task.out_stream.offset = offset
            if raw:
                codes = np.zeros(data.shape, dtype=np.int16)
                AnalogUnscaledWriter(task.out_stream, auto_start=False).write_int16(
                    codes
                )
            else:
                AnalogMultiChannelWriter(
                    task.out_stream, auto_start=False
                ).write_many_sample(np.ascontiguousarray(data))
        for board, task in self.do.items():
            lines = self.channels.do[board]
            task.out_stream.relative_to = WriteRelativeTo.FIRST_SAMPLE
            task.out_stream.offset = offset
            if board in WHOLE_PORTS:
                bits = {
                    line: 1 << port_bit(line, WHOLE_PORTS[board]) for line, _ in lines
                }
                word = np.full(
                    length, sum(bits[line] for line, held in lines if held), np.uint32
                )
                for line, _ in lines:
                    if line in self.channels.triggers and offset == 0:
                        word[:TRIGGER_PULSE_TICKS] |= bits[line]
                DigitalSingleChannelWriter(
                    task.out_stream, auto_start=False
                ).write_many_sample_port_uint32(word)
                continue
            data = np.zeros((len(lines), length), dtype=bool)
            for row, (line, held) in zip(data, lines):
                row[:] = held
                if line in self.channels.triggers and offset == 0:
                    row[:TRIGGER_PULSE_TICKS] = True
            task.write(data if len(lines) > 1 else data[0], auto_start=False)

    def run(self, into: dict[str, Any]) -> None:
        with timed(into, "start_s"):
            for task in self.ao.values():
                task.start()
            for board, task in self.do.items():
                if board != MASTER:
                    task.start()
            self.do[MASTER].start()
        with timed(into, "run_s"):
            self.do[MASTER].wait_until_done(timeout=self.n / CLOCK_HZ + 10)
            not_triggered = []
            for name, task in [*self.ao.items(), *self.do.items()]:
                try:
                    task.wait_until_done(timeout=2)
                except Exception as exc:
                    not_triggered.append(f"{name}: {error_text(exc)}")
            if not_triggered:
                into["not_finished"] = not_triggered
        into["run_overhead_s"] = into["run_s"] - self.n / CLOCK_HZ
        with timed(into, "stop_s"):
            for task in self.tasks():
                task.stop()

    def tasks(self) -> list[Any]:
        return [*self.ao.values(), *self.do.values()]

    def close(self) -> None:
        for task in self.tasks():
            try:
                task.close()
            except Exception:
                pass


def lifecycle_stage(
    channels: Channels,
    sizes: list[int],
    write_only_sizes: list[int],
    repeats: int,
    start: bool,
) -> list[dict[str, Any]]:
    """Each size in float64 and int16; only float64 rows of ``sizes`` are ever started.

    The int16 rows write zero codes, not the held values, so they must never run.
    """
    rows = []
    for n in [*sizes, *write_only_sizes]:
        for raw in (False, True):
            started = start and not raw and n in sizes
            for _ in range(repeats):
                rows.append(one_shot(channels, n, raw, started))
    return rows


def one_shot(channels: Channels, n: int, raw: bool, start: bool) -> dict[str, Any]:
    t: dict[str, Any] = {
        "ticks": n,
        "raw_int16": raw,
        "started": start,
        "ao_channels": sum(len(c) for c in channels.ao.values()),
    }
    rig = Arrangement(channels, n)
    try:
        with timed(t, "create_configure_s"):
            rig.build()
        with timed(t, "commit_s"):
            rig.commit()
        with timed(t, "write_s"):
            rig.write(raw)
        t["ao_onboard_buffer"] = {
            b: _maybe(lambda task=task: task.out_stream.output_onbrd_buf_size)
            for b, task in rig.ao.items()
        }
        if start:
            rig.run(t)
    except Exception as exc:
        t["error"] = error_text(exc)
    finally:
        with timed(t, "close_s"):
            rig.close()
    return t


def keepalive_stage(channels: Channels, n: int, shots: int) -> dict[str, Any]:
    results: dict[str, Any] = {"ticks": n}
    rig = Arrangement(channels, n, regenerate=True)
    try:
        rig.build()
        rig.commit()
        rig.write(raw=False)
        modes = {
            "no_rewrite": None,
            "rewrite_tenth": (n // 2, n // 10),
            "rewrite_all": (0, n),
        }
        for mode, rewrite in modes.items():
            overheads, error, unfinished = [], None, None
            for _ in range(shots):
                shot: dict[str, Any] = {}
                begin = time.perf_counter()
                try:
                    if rewrite is not None:
                        rig.write(raw=False, offset=rewrite[0], length=rewrite[1])
                    rig.run(shot)
                except Exception as exc:
                    error = error_text(exc)
                    break
                unfinished = shot.get("not_finished", unfinished)
                overheads.append(time.perf_counter() - begin - n / CLOCK_HZ)
            results[mode] = {
                "median_overhead_s": median(overheads) if overheads else None,
                "shots": len(overheads),
                "error": error,
                "not_finished": unfinished,
            }
    except Exception as exc:
        results["error"] = error_text(exc)
    finally:
        rig.close()
    return results


def clocks_stage(channels: Channels) -> dict[str, Any]:
    """Commit, never start, one channel per card with each candidate source."""
    import nidaqmx
    import nidaqmx.system
    from nidaqmx.constants import AcquisitionType, LineGrouping, TaskMode

    devices = {d.name: d for d in nidaqmx.system.System.local().devices}
    results: dict[str, Any] = {}

    def attempt(board: str, physical: str, analogue: bool, configure: Callable) -> str:
        task = nidaqmx.Task("bench_clock")
        try:
            if analogue:
                task.ao_channels.add_ao_voltage_chan(
                    physical, min_val=-10.0, max_val=10.0
                )
            else:
                task.do_channels.add_do_chan(
                    physical, line_grouping=LineGrouping.CHAN_FOR_ALL_LINES
                )
            task.timing.cfg_samp_clk_timing(
                CLOCK_HZ, sample_mode=AcquisitionType.FINITE, samps_per_chan=1000
            )
            task.out_stream.output_buf_size = 1000
            configure(task)
            task.control(TaskMode.TASK_COMMIT)
            return "ok"
        except Exception as exc:
            return error_text(exc)
        finally:
            task.close()

    cards = [(b, c[0][0], True) for b, c in channels.ao.items()]
    cards += [
        (b, WHOLE_PORTS.get(b, lines[0][0]), False) for b, lines in channels.do.items()
    ]
    for board, physical, analogue in cards:
        outcomes = {}
        for terminal in devices[board].terminals:
            if CLOCK_TERMINAL.search(terminal):

                def source(task, terminal=terminal):
                    task.timing.samp_clk_src = terminal

                outcomes[f"sample clock <- {terminal}"] = attempt(
                    board, physical, analogue, source
                )
        for ref, rate in (("PXI_Clk10", 10e6), ("PXIe_Clk100", 100e6)):

            def reference(task, ref=ref, rate=rate):
                task.timing.ref_clk_src, task.timing.ref_clk_rate = ref, rate

            outcomes[f"reference <- {ref}"] = attempt(
                board, physical, analogue, reference
            )
        results[board] = outcomes
    return results


# -- main ------------------------------------------------------------------------


def summarise(results: dict[str, Any]) -> None:
    for row in results.get("compile", []):
        print(
            f"compile {row['ticks']:>7} ticks x {row['ao_channels']:>2} ch: dense "
            f"{row['dense_ao_mb']:6.1f} MB in {row['dense_ao_s'] * 1e3:6.1f} ms; "
            f"change-only {row['change_only_samples']} samples ({row['change_only_mb']:.2f} MB)"
        )
    rows = results.get("lifecycle", [])
    stages = ("create_configure_s", "commit_s", "write_s", "start_s")
    stages += ("run_overhead_s", "stop_s", "close_s")
    for n in sorted({r["ticks"] for r in rows}):
        for raw in (False, True):
            group = [r for r in rows if r["ticks"] == n and r["raw_int16"] == raw]
            if not group:
                continue
            parts = [
                f"{s[:-2]} {median(r[s] for r in group if s in r) * 1e3:.0f}"
                for s in stages
                if any(s in r for r in group)
            ]
            started = "" if any(r["started"] for r in group) else ", not started"
            print(
                f"lifecycle {n:>7} ticks {'int16' if raw else 'float64'}{started} (ms): "
                + ", ".join(parts)
            )
            for problem in {
                str(r.get("error") or r.get("not_finished")) for r in group
            } - {"None"}:
                print(f"    problem: {problem}")
    for mode, row in results.get("keepalive", {}).items():
        if isinstance(row, dict):
            print(f"keepalive {mode}: {row}")
    for board, outcomes in results.get("clocks", {}).items():
        accepted = [k for k, v in outcomes.items() if v == "ok"]
        print(f"clocks {board}: {len(accepted)} accepted: {accepted}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage",
        choices=(
            "channels",
            "inventory",
            "compile",
            "clocks",
            "lifecycle",
            "keepalive",
            "all",
        ),
    )
    parser.add_argument("--hardware-file", default=HARDWARE_FILE)
    parser.add_argument("--sizes", type=int, nargs="+", default=[60_000, 400_000])
    parser.add_argument(
        "--write-only-sizes",
        type=int,
        nargs="*",
        default=[3_200_000],
        help="sizes whose lifecycle is timed but never started: one channel of "
        "3.2M samples writes as much as 8 channels of 400k",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--start", action="store_true", help="start tasks: drives the outputs"
    )
    parser.add_argument(
        "--yes", action="store_true", help="skip the --start confirmation"
    )
    parser.add_argument(
        "--analogue-trigger",
        choices=("both", *ANALOGUE_TRIGGERS),
        default="both",
        help="which analogue start line to pulse; a card it is not wired to "
        "never starts and is reported as not finished",
    )
    parser.add_argument("--out", default="ni_pattern_benchmark.json")
    args = parser.parse_args()

    pulsed = (
        TRIGGER_ALIASES
        if args.analogue_trigger == "both"
        else ("slavePatternCardTrigger", args.analogue_trigger)
    )
    channels = select_channels(args.hardware_file, pulsed)
    if args.stage == "channels":
        print(json.dumps(describe(channels, args.hardware_file), indent=2))
        return
    stages = (
        ["inventory", "compile", "clocks", "lifecycle", "keepalive"]
        if args.stage == "all"
        else [args.stage]
    )
    if args.start and not args.yes and {"lifecycle", "keepalive"} & set(stages):
        print(json.dumps(describe(channels, args.hardware_file), indent=2))
        if input("Start tasks on these channels? Type 'yes': ").strip() != "yes":
            raise SystemExit("Not confirmed; nothing was started.")

    results: dict[str, Any] = {
        "host": platform.node(),
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "channels": describe(channels, args.hardware_file),
    }
    if "inventory" in stages:
        results["inventory"] = inventory(channels)
    if "compile" in stages:
        results["compile"] = compile_stage(args.sizes)
    if "clocks" in stages:
        results["clocks"] = clocks_stage(channels)
    if "lifecycle" in stages:
        results["lifecycle"] = lifecycle_stage(
            channels, args.sizes, args.write_only_sizes, args.repeats, args.start
        )
    if "keepalive" in stages:
        results["keepalive"] = (
            keepalive_stage(channels, max(args.sizes), 5)
            if args.start
            else {"skipped": "needs --start"}
        )

    Path(args.out).write_text(json.dumps(results, indent=2, default=str))
    summarise(results)
    print(f"\nWrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
