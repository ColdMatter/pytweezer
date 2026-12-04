"""The Sequencer device: compiling a share, caching it and running it on NI cards."""

import sys
import time
import types
from functools import partial

import numpy as np
import pytest

from pytweezer.configuration.config import CONFIG
from pytweezer.drivers import sequencer as sequencer_module
from pytweezer.drivers.sequencer import Sequencer
from pytweezer.pattern.builder import PatternBuilder
from pytweezer.pattern.channels import ChannelMap
from pytweezer.pattern.ni_compile import card_buffers
from pytweezer.servers.device_server import build_spec

RB_HARDWARE = """
    Boards.Add("pg", "/PXI1Slot5");
    Boards.Add("aoBoard", "/PXI1Slot4");
    string pgBoard = (string)Boards["pg"];
    string aoBoard = (string)Boards["aoBoard"];
    AddDigitalOutputChannel("aoTrigger", pgBoard, 3, 6);
    AddDigitalOutputChannel("tHamCamTrig", pgBoard, 0, 1);
    AddDigitalOutputChannel("tRbD1Lock", pgBoard, 0, 2);
    AddAnalogOutputChannel("tMOTcc", aoBoard + "/ao0", -10, 10);
    AddAnalogOutputChannel("tMOTAmp", aoBoard + "/ao3", 0, 5);
    AddAnalogOutputChannel("tSpareAmp", aoBoard + "/ao5", -10, 10);
"""

CAF_HARDWARE = """
    string slaveBoard = "/Dev1";
    string masterBoard = "/PXI1Slot4";
    string aoBoard = "/PXI1Slot2";
    Boards.Add("pg2", masterBoard);
    Boards.Add("pg", slaveBoard);
    Boards.Add("analogPattern", aoBoard);
    Boards.Add("analogPattern2", "/PXI1Slot7");
    AddDigitalOutputChannel("cameraTrigger", slaveBoard, 0, 7);
    AddDigitalOutputChannel("aoPatternTrigger", slaveBoard, 1, 0);
    AddDigitalOutputChannel("slavePatternCardTrigger", masterBoard, 0, 0);
    AddDigitalOutputChannel("DDS_Analog_Trg", masterBoard, 0, 2);
    AddDigitalOutputChannel("rbTrigger", masterBoard, 1, 6);
    AddAnalogOutputChannel("MOTCoilsCurrent", aoBoard + "/ao13");
    AddAnalogOutputChannel("TCoolSidebandVCO", "/PXI1Slot7/ao3");
    Info.Add(DAQ.Analog.DAQMxAnalogSafeState.InfoKey, new Dictionary<string, double>
    {
        { "MOTCoilsCurrent", 0.0 },
    });
"""


class FakeTask:
    """An NI-DAQmx task that records what it is asked to do."""

    def __init__(self, daqmx):
        self.daqmx = daqmx
        self.channels = []
        self.closed = False
        self.do_channels = types.SimpleNamespace(add_do_chan=self._add_channel)
        self.ao_channels = types.SimpleNamespace(add_ao_voltage_chan=self._add_channel)
        self.timing = types.SimpleNamespace(cfg_samp_clk_timing=lambda *a, **k: None)
        self.triggers = types.SimpleNamespace(
            start_trigger=types.SimpleNamespace(
                cfg_dig_edge_start_trig=lambda *a, **k: None
            )
        )
        self.export_signals = types.SimpleNamespace()
        self.out_stream = types.SimpleNamespace(task=self)
        daqmx.tasks.append(self)

    def _add_channel(self, physical, *args, **kwargs):
        self.channels.append(physical)

    def control(self, action):
        pass

    def start(self):
        self.daqmx.calls.append(("start", self.channels[0]))

    def is_task_done(self):
        return self.daqmx.done and self.board not in self.daqmx.unfinished

    @property
    def board(self):
        return self.channels[0].strip("/").split("/")[0]

    def stop(self):
        pass

    def close(self):
        self.closed = True

    def write(self, data, auto_start=True, timeout=10.0):
        self.daqmx.calls.append(("safe state", self.channels, data))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeWriter:
    def __init__(self, out_stream, auto_start=False):
        self.task = out_stream.task

    def _write(self, data, timeout=10.0):
        daqmx = self.task.daqmx
        if daqmx.fail_writes:
            raise RuntimeError("DAQmx write failed")
        daqmx.calls.append(("write", self.task.channels[0], np.array(data)))

    write_many_sample_port_uint32 = _write
    write_many_sample = _write


class _Names:
    """An enum whose members are their own names."""

    def __getattr__(self, name):
        return name


class FakeDaqmx:
    """A stand-in for the ``nidaqmx`` package, recording calls in order."""

    def __init__(self):
        self.tasks: list[FakeTask] = []
        self.calls: list[tuple] = []
        self.fail_writes = False
        self.done = True
        self.unfinished: set[str] = set()

    def writes_to(self, board):
        return [
            call[2]
            for call in self.calls
            if call[0] == "write" and call[1].startswith(board)
        ]

    def open_tasks(self):
        return [task for task in self.tasks if not task.closed]

    def safe_state_writes(self):
        return [call[1:] for call in self.calls if call[0] == "safe state"]


@pytest.fixture
def daqmx(monkeypatch):
    fake = FakeDaqmx()
    package = types.ModuleType("nidaqmx")
    package.Task = lambda new_task_name="": FakeTask(fake)
    package.constants = types.ModuleType("nidaqmx.constants")
    for enum in (
        "AcquisitionType",
        "Edge",
        "LineGrouping",
        "RegenerationMode",
        "TaskMode",
    ):
        setattr(package.constants, enum, _Names())
    package.stream_writers = types.ModuleType("nidaqmx.stream_writers")
    package.stream_writers.DigitalSingleChannelWriter = FakeWriter
    package.stream_writers.AnalogMultiChannelWriter = FakeWriter
    monkeypatch.setitem(sys.modules, "nidaqmx", package)
    monkeypatch.setitem(sys.modules, "nidaqmx.constants", package.constants)
    monkeypatch.setitem(sys.modules, "nidaqmx.stream_writers", package.stream_writers)
    return fake


@pytest.fixture
def caf_hardware_file(tmp_path):
    path = tmp_path / "MoleculeMOTHardware.cs"
    path.write_text(CAF_HARDWARE)
    return str(path)


@pytest.fixture
def hardware_file(tmp_path):
    path = tmp_path / "RbTweezerHardware.cs"
    path.write_text(RB_HARDWARE)
    return str(path)


def rb_sequencer(hardware_file, **overrides):
    """The Rb Sequencer as the device server builds it, on the test hardware file."""
    entry = CONFIG["Devices"]["Rb Sequencer"]
    conf = {**entry, "simulate": False, "hardware_file": hardware_file, **overrides}
    sequencer = build_spec("Rb Sequencer", conf=conf).target
    assert isinstance(sequencer, Sequencer)
    return sequencer


def make_share(sequencer, build):
    p = PatternBuilder(ChannelMap.from_list(sequencer.describe()["channels"]))
    p.pattern_length = 1000
    build(p)
    return p.split()["Rb Sequencer"]


def shot(sequencer, share):
    sequencer.arm(share)
    sequencer.fire()
    assert sequencer.wait_done(1.0)


@pytest.fixture
def counted_compiles(monkeypatch):
    compiles = []

    def counting(*args, **kwargs):
        compiles.append(args[0])
        return card_buffers(*args, **kwargs)

    monkeypatch.setattr(sequencer_module, "card_buffers", counting)
    return compiles


def test_master_started_last(daqmx, hardware_file):
    sequencer = rb_sequencer(hardware_file)
    share = make_share(sequencer, lambda p: p.add_analog_value("tMOTcc", 10, 1.0))
    sequencer.arm(share)
    sequencer.fire()
    starts = [physical for call, physical, *_ in daqmx.calls if call == "start"]
    assert [physical.split("/")[0] for physical in starts] == ["PXI1Slot4", "PXI1Slot5"]


def test_ao_task_holds_only_driven_channels(daqmx, hardware_file):
    sequencer = rb_sequencer(hardware_file)
    shot(
        sequencer,
        make_share(sequencer, lambda p: p.add_analog_value("tMOTAmp", 10, 1.0)),
    )
    (ao_task,) = [
        task for task in daqmx.tasks if task.channels[0].startswith("PXI1Slot4")
    ]
    assert ao_task.channels == ["PXI1Slot4/ao3"]


def test_abort_after_failed_write_releases_tasks(daqmx, hardware_file):
    sequencer = rb_sequencer(hardware_file)
    share = make_share(sequencer, lambda p: p.add_analog_value("tMOTcc", 10, 1.0))
    daqmx.fail_writes = True
    with pytest.raises(RuntimeError, match="write failed"):
        sequencer.arm(share)
    sequencer.abort()
    assert daqmx.tasks and daqmx.open_tasks() == []
    assert not sequencer.running()


def test_wait_done_releases_nothing_until_the_shot_is_over(daqmx, hardware_file):
    sequencer = rb_sequencer(hardware_file)
    sequencer.arm(
        make_share(sequencer, lambda p: p.add_analog_value("tMOTcc", 10, 1.0))
    )
    daqmx.done = False
    sequencer.fire()
    assert sequencer.wait_done(0.01) is False
    assert sequencer.running() and len(daqmx.open_tasks()) == 2
    daqmx.done = True
    assert sequencer.wait_done(0.01) is True
    assert not sequencer.running() and daqmx.open_tasks() == []


def test_identical_share_compiles_once(daqmx, hardware_file, counted_compiles):
    sequencer = rb_sequencer(hardware_file)
    share = make_share(sequencer, lambda p: p.add_analog_value("tMOTcc", 10, 1.0))
    for _ in range(3):
        shot(sequencer, share)
    assert len(counted_compiles) == 1
    assert len(daqmx.writes_to("PXI1Slot4")) == 3


def _mot_coils_at(p, volts):
    p.add_analog_value("tMOTcc", 10, volts)


def test_one_value_changed_misses_cache(daqmx, hardware_file):
    sequencer = rb_sequencer(hardware_file)
    for volts in (1.0, 1.5):
        shot(sequencer, make_share(sequencer, partial(_mot_coils_at, volts=volts)))
    first, second = daqmx.writes_to("PXI1Slot4")
    assert first[0, 10] == 1.0 and second[0, 10] == 1.5


def test_cache_evicts_to_its_byte_bound(daqmx, hardware_file, counted_compiles):
    probe = rb_sequencer(hardware_file)
    first = make_share(probe, lambda p: p.add_analog_value("tMOTcc", 10, 1.0))
    second = make_share(probe, lambda p: p.add_analog_value("tMOTcc", 10, 2.0))
    channels = ChannelMap.from_list(probe.describe()["channels"])
    one_share_bytes = sum(
        buffer.data.nbytes for buffer in card_buffers(first, channels, ["aoTrigger"])
    )
    counted_compiles.clear()

    sequencer = rb_sequencer(hardware_file, cache_bytes=one_share_bytes + 1)
    for share in (first, second, first):
        shot(sequencer, share)
    assert len(counted_compiles) == 3


def caf_sequencer(caf_hardware_file):
    conf = {
        **CONFIG["Devices"]["CaF Sequencer"],
        "simulate": False,
        "hardware_file": caf_hardware_file,
    }
    return build_spec("CaF Sequencer", conf=conf).target


def test_caf_trigger_lines_fired_at_start(daqmx, caf_hardware_file):
    sequencer = caf_sequencer(caf_hardware_file)
    channels = ChannelMap.from_list(sequencer.describe()["channels"])
    p = PatternBuilder(channels)
    p.pattern_length = 1000
    p.pulse("cameraTrigger", 500, 10)
    sequencer.arm(p.split()["CaF Sequencer"])

    for alias, board in [
        ("slavePatternCardTrigger", "PXI1Slot4"),
        ("DDS_Analog_Trg", "PXI1Slot4"),
        ("aoPatternTrigger", "Dev1"),
    ]:
        (words,) = daqmx.writes_to(board)
        assert words[0] & (1 << channels[alias].index), alias


def test_caf_cards_export_their_sample_clocks_as_motmaster_does(
    daqmx, caf_hardware_file
):
    sequencer = caf_sequencer(caf_hardware_file)
    channels = ChannelMap.from_list(sequencer.describe()["channels"])
    p = PatternBuilder(channels)
    p.pattern_length = 1000
    p.add_analog_value("MOTCoilsCurrent", 10, 1.0)
    p.add_analog_value("TCoolSidebandVCO", 10, 1.0)
    sequencer.arm(p.split()["CaF Sequencer"])

    exported = {
        task.channels[0].split("/")[0]: getattr(
            task.export_signals, "samp_clk_output_term", None
        )
        for task in daqmx.tasks
    }
    assert exported == {
        "PXI1Slot4": "/PXI1Slot4/PFI4",
        "Dev1": None,
        "PXI1Slot2": "/PXI1Slot2/PFI6",
        "PXI1Slot7": "/PXI1Slot7/PFI3",
    }


def _caf_shot(sequencer):
    p = PatternBuilder(ChannelMap.from_list(sequencer.describe()["channels"]))
    p.pattern_length = 1000
    p.pulse("cameraTrigger", 500, 10)
    p.add_analog_value("MOTCoilsCurrent", 10, 1.0)
    return p.split()["CaF Sequencer"]


def test_shot_ends_without_the_card_on_the_masters_clock(daqmx, caf_hardware_file):
    sequencer = caf_sequencer(caf_hardware_file)
    sequencer.arm(_caf_shot(sequencer))
    daqmx.unfinished = {"Dev1", "PXI1Slot2"}
    sequencer.fire()
    assert sequencer.wait_done(0.05) is False

    daqmx.unfinished = {"Dev1"}
    assert sequencer.wait_done(1.0) is True
    assert daqmx.open_tasks() == []


def _wait_until(condition, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def test_fired_shot_ends_by_itself_and_sets_the_safe_state(daqmx, caf_hardware_file):
    sequencer = caf_sequencer(caf_hardware_file)
    sequencer.arm(_caf_shot(sequencer))
    daqmx.done = False
    sequencer.fire()
    assert sequencer.running()
    assert daqmx.safe_state_writes() == []

    daqmx.done = True
    _wait_until(lambda: not sequencer.running())
    assert daqmx.open_tasks() == []
    assert daqmx.safe_state_writes() == [(["PXI1Slot2/ao13"], [0.0])]


def test_abort_sets_the_safe_state(daqmx, caf_hardware_file):
    sequencer = caf_sequencer(caf_hardware_file)
    sequencer.arm(_caf_shot(sequencer))
    sequencer.abort()
    assert daqmx.open_tasks() == []
    assert daqmx.safe_state_writes() == [(["PXI1Slot2/ao13"], [0.0])]
