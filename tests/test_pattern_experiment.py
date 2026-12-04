import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pytweezer.configuration.config import CONFIG
from pytweezer.drivers.ni_hardware_file import read_hardware_file
from pytweezer.experiment import Bool, Device, PatternExperiment, Scan, run_local
from pytweezer.experiment.storage import read_pattern_sequence
from pytweezer.experiments.load_tweezers_sequenced import LoadTweezersSequenced
from pytweezer.pattern.builder import PatternBuilder
from pytweezer.pattern.channels import Channel, ChannelMap, sequencer_channels
from pytweezer.pattern.compare import compare_buffers, motmaster_buffers
from pytweezer.pattern.ni_compile import card_buffers


def _channels(device, kind, aliases):
    board = "" if kind == "dds" else "PXI1Slot4"
    return ChannelMap(
        Channel(alias, device, kind, board, index, None)
        for index, alias in enumerate(aliases)
    ).to_list()


class FakeSequencer:
    def __init__(self, log, name, aliases, device_triggers, external_start):
        self.log, self.name = log, name
        self.description = {
            "channels": _channels(name, "do", aliases),
            "clock_hz": 100_000,
            "device_triggers": device_triggers,
            "external_start": external_start,
            "external_start_delay": 0,
            "hardware_file_sha256": f"sha256 of {name}'s hardware file",
        }
        self.shares = []
        self.armed = False
        #: What successive wait_done calls return; True once it runs out.
        self.done_answers = iter(())

    def close_rpc(self):
        pass

    def describe(self):
        return self.description

    def arm(self, share, secondary=False):
        self.log.append((self.name, "arm", secondary))
        if self.armed:
            raise RuntimeError("Already armed: wait_done or abort first")
        self.armed = True
        self.shares.append(share)

    def fire(self):
        self.log.append((self.name, "fire"))

    def wait_done(self, timeout_s):
        done = next(self.done_answers, True)
        if done:
            self.log.append((self.name, "done"))
            self.armed = False
        return done

    def abort(self):
        self.log.append((self.name, "abort"))
        self.armed = False


class FakeDDS:
    def __init__(self, log):
        self.log, self.name = log, "CaF DDS"
        self.shares = []
        self.arm_error = None

    def close_rpc(self):
        pass

    def describe(self):
        return {
            "channels": _channels(self.name, "dds", ["DDS1", "DDS2"]),
            "clock_hz": None,
            "device_triggers": {},
            "external_start": False,
        }

    def arm(self, share, clock_hz):
        self.log.append((self.name, "arm", clock_hz))
        if self.arm_error:
            raise self.arm_error
        self.shares.append(share)

    def wait_done(self, timeout_s):
        self.log.append((self.name, "done"))
        return True

    def abort(self):
        self.log.append((self.name, "abort"))


class Camera:
    def close_rpc(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    log = []
    rig = SimpleNamespace(
        log=log,
        caf=FakeSequencer(
            log,
            "CaF Sequencer",
            ["cafLine", "dropLine"],
            {"Rb Sequencer": "rbTrigger", "CaF DDS": "DDS_Analog_Trg"},
            False,
        ),
        rb=FakeSequencer(log, "Rb Sequencer", ["rbLine"], {}, True),
        dds=FakeDDS(log),
    )
    fakes = {fake.name: fake for fake in (rig.caf, rig.rb, rig.dds)}
    fakes["Rb HamCam"] = Camera()
    monkeypatch.setattr(
        "pytweezer.experiment.experiment._get_device",
        lambda name, timeout: fakes[name],
    )
    return rig


class Merged(PatternExperiment):
    caf = Device("CaF Sequencer")
    rb = Device("Rb Sequencer")
    dds = Device("CaF DDS")
    camera = Device("Rb HamCam")
    background_drop = Bool(True)
    length = 1000

    def run_point(self):
        self.run_pattern()

    def pattern(self, p):
        p.pattern_length = self.length
        p.pulse("cafLine", 10, 5)
        p.pulse("rbLine", 20, 5)
        p.add_dds_value("DDS1", 0, 100.0, 0.1)
        if self.background_drop:
            p.pulse("dropLine", 30, 5)


class BackgroundShot(Merged):
    def run_point(self):
        self.run_pattern(background_drop=False)
        self.record("background_drop_after", self.background_drop)


class RbWithDDS(PatternExperiment):
    rb = Device("Rb Sequencer")
    dds = Device("CaF DDS")

    def run_point(self):
        self.run_pattern()

    def pattern(self, p):
        p.pattern_length = 1000
        p.pulse("rbLine", 20, 5)
        p.add_dds_value("DDS1", 0, 100.0, 0.1)


class Misspelt(Merged):
    def run_point(self):
        self.run_pattern(nonexistent=1)


def test_triggered_devices_armed_before_master_fires(rig):
    measurement = run_local(Merged)
    assert measurement.status == "completed", measurement.attrs["error"]
    fire = rig.log.index(("CaF Sequencer", "fire"))
    assert rig.log.index(("CaF DDS", "arm", 100_000)) < fire
    assert rig.log.index(("Rb Sequencer", "arm", True)) < fire
    assert rig.log.index(("CaF Sequencer", "arm", False)) < fire
    assert ("Rb Sequencer", "fire") not in rig.log
    assert sorted(rig.caf.shares[0]["trigger_lines"]) == ["DDS_Analog_Trg", "rbTrigger"]


def aborted_after(log, entry):
    return {e[0] for e in log[log.index(entry) :] if e[1] == "abort"}


def test_device_left_armed_is_aborted_before_first_shot(rig):
    rig.rb.armed = True
    measurement = run_local(Merged)
    assert measurement.status == "completed", measurement.attrs["error"]
    assert rig.log.index(("Rb Sequencer", "abort")) < rig.log.index(
        ("Rb Sequencer", "arm", True)
    )


def test_dds_without_its_sequencer_is_refused(rig):
    measurement = run_local(RbWithDDS)
    assert measurement.status == "failed"
    assert "PatternError" in measurement.attrs["error"]
    assert "CaF DDS" in measurement.attrs["error"]
    assert not [entry for entry in rig.log if entry[1] == "arm"]


def test_failed_arm_aborts_every_armed_device(rig):
    rig.dds.arm_error = RuntimeError("DDS did not report armed")
    measurement = run_local(Merged)
    assert measurement.status == "failed"
    assert "DDS did not report armed" in measurement.attrs["error"]
    armed = {entry[0] for entry in rig.log if entry[1] == "arm"}
    assert armed <= aborted_after(rig.log, ("CaF DDS", "arm", 100_000))
    assert ("CaF Sequencer", "fire") not in rig.log


def test_override_applies_to_one_shot(rig, tmp_path):
    measurement = run_local(BackgroundShot, path=tmp_path / "m.h5")
    assert measurement.status == "completed", measurement.attrs["error"]
    assert measurement.results["background_drop_after"][0]
    record = read_pattern_sequence(
        measurement.path, measurement.pattern_runs["sequence"][0]
    )
    assert record["overrides"] == {"background_drop": False}
    assert "dropLine" not in {e["alias"] for e in record["pattern"]["events"]}


def test_unknown_override_is_refused(rig):
    measurement = run_local(Misspelt)
    assert measurement.status == "failed"
    assert "TypeError" in measurement.attrs["error"]
    assert "nonexistent" in measurement.attrs["error"]


def test_pattern_record_reads_back(rig, tmp_path):
    measurement = run_local(Merged, Scan(repetitions=2), path=tmp_path / "m.h5")
    assert measurement.status == "completed", measurement.attrs["error"]
    runs = measurement.pattern_runs
    assert list(runs["point"]) == [0, 1]
    assert runs["sequence"][0] == runs["sequence"][1]
    record = read_pattern_sequence(measurement.path, runs["sequence"][0])
    sent = [
        event
        for fake in (rig.caf, rig.rb, rig.dds)
        for event in fake.shares[0]["events"]
    ]

    def key(event):
        return event["alias"], event["t"]

    assert sorted(record["pattern"]["events"], key=key) == sorted(sent, key=key)
    assert record["pattern"]["pattern_length"] == Merged.length
    assert record["master"] == "CaF Sequencer"
    assert record["secondaries"] == ["Rb Sequencer"]
    rb = record["devices"]["Rb Sequencer"]
    assert rb["clock_hz"] == 100_000
    assert rb["hardware_file_sha256"] == rig.rb.description["hardware_file_sha256"]


def test_waits_for_every_device_to_finish(rig):
    rig.rb.done_answers = iter([False, False, False])
    measurement = run_local(Merged)
    assert measurement.status == "completed", measurement.attrs["error"]
    assert ("Rb Sequencer", "done") in rig.log
    assert not aborted_after(rig.log, ("CaF Sequencer", "fire"))


def test_shot_that_never_ends_is_aborted(rig, monkeypatch):
    monkeypatch.setattr("pytweezer.experiment.pattern.DONE_MARGIN_S", 0.05)
    rig.caf.done_answers = itertools.repeat(False)
    measurement = run_local(Merged)
    assert measurement.status == "failed"
    assert "TimeoutError" in measurement.attrs["error"]
    assert aborted_after(rig.log, ("CaF Sequencer", "fire")) == {
        "CaF Sequencer",
        "Rb Sequencer",
        "CaF DDS",
    }


DATA = Path(__file__).parent / "data"
RB_RECORD = DATA / "RbTweezerBasic2026_2.record.json"

#: Each saved-backed argument of the Rb sequence: the script parameter it
#: replaces and the script's own value for it.
RB_SAVED_ARGUMENTS = {
    "mot_load_rep_vco": ("tMOTLoadRepVCO", 1.84),
    "mot_load_cool_vco": ("tMOTLoadCoolVCO", 4.0),
    "mot_load_rep_vva": ("tMOTLoadRepVVA", 1.0),
    "mot_load_cool_vva": ("tMOTLoadCoolVVA", 1.0),
    "molasses_cool_vco_1": ("tMolCoolVCO1", 1.10),
    "molasses_rep_vco_1": ("tMolRepVCO1", 3.0),
    "molasses_cool_vva_1": ("tMolCoolVVA1", 1.0),
    "molasses_rep_vva_1": ("tMolRepVVA1", 0.8),
    "molasses_cool_vco_2": ("tMolCoolVCO2", 2.73),
    "molasses_rep_vco_2": ("tMolRepVCO2", 3.0),
    "molasses_cool_vva_2": ("tMolCoolVVA2", 0.69),
    "molasses_rep_vva_2": ("tMolRepVVA2", 1.0),
    "mot_shim_x": ("tMOTShimXccValue", 1.07),
    "mot_shim_y": ("tMOTShimYccValue", 0.0),
    "mot_shim_z": ("tMOTShimZccValue", -0.47),
    "molasses_shim_x": ("tMolassesShimXccValue", 10.0),
    "molasses_shim_y": ("tMolassesShimYccValue", 2.80),
    "molasses_shim_z": ("tMolassesShimZccValue", 0.408),
    "image_cool_vco_1": ("tImgCoolVCO1", 3.0),
    "image_cool_vco_2": ("tImgCoolVCO2", 2.948),
    "image_cool_vva_1": ("tImgCoolVVA1", 1.5),
    "image_cool_vva_2": ("tImgCoolVVA2", 1.5),
}
#: The tick at which the second delay starts, at the script's own timings.
DELAY_2_START = 10 + 30000 + 1 + 1 + 10000 + 1000 + 5000


def rb_channels():
    """The Rb Sequencer's channels, from the hardware file in ``tests/data``."""
    entry = CONFIG["Devices"]["Rb Sequencer"]
    hardware = read_hardware_file(str(DATA / "RbTweezerHardware.cs"))
    boards = [card["board"] for card in entry["cards"]]
    return ChannelMap(
        sequencer_channels(hardware, "Rb Sequencer", boards, entry["excluded"])
    )


def rb_pattern(saved, **arguments):
    """The pattern ``LoadTweezersSequenced`` builds with ``saved`` values and ``arguments``."""
    experiment = LoadTweezersSequenced({**saved, **arguments})
    p = PatternBuilder(rb_channels())
    experiment.pattern(p)
    return p


def rb_edges(p, alias):
    return [(e["t"], e["high"]) for e in p.events() if e["alias"] == alias]


def test_load_tweezers_sequenced_matches_script():
    if not RB_RECORD.exists():
        pytest.skip(
            f"no recorded run of RbTweezerBasic2026_2 at {RB_RECORD}: record one "
            "with GoCachedRecording (a user step of the Rb tweezer sequence task)"
        )
    record = json.loads(RB_RECORD.read_text())
    saved = {
        argument: record["parameters"][parameter]
        for argument, (parameter, _) in RB_SAVED_ARGUMENTS.items()
    }
    channels = rb_channels()
    p = rb_pattern(saved)
    ours = card_buffers(
        p.split()["Rb Sequencer"],
        channels,
        CONFIG["Devices"]["Rb Sequencer"]["trigger_lines"],
    )
    theirs = motmaster_buffers(record, channels, analogue_start=0)

    assert compare_buffers(ours, theirs, channels, ignore=["aoTrigger"]) == []


def test_load_tweezers_sequenced_compiles_on_the_rb_channels():
    saved = {name: value for name, (_, value) in RB_SAVED_ARGUMENTS.items()}
    p = rb_pattern(saved)

    buffers = card_buffers(
        p.split()["Rb Sequencer"],
        rb_channels(),
        CONFIG["Devices"]["Rb Sequencer"]["trigger_lines"],
    )

    assert {(buffer.board, buffer.kind) for buffer in buffers} == {
        ("PXI1Slot5", "do"),
        ("PXI1Slot4", "ao"),
    }
    assert {len(buffer.data.T) for buffer in buffers} == {60000}


def test_tweezer_modulation_and_background_drop_follow_their_flags():
    saved = {name: value for name, (_, value) in RB_SAVED_ARGUMENTS.items()}
    plain = rb_pattern(saved)
    flagged = rb_pattern(saved, tweezer_modulation=True, background_drop=True)

    assert (DELAY_2_START, False) not in rb_edges(plain, "tTweezerModSwitch")
    assert rb_edges(flagged, "tTweezerModSwitch")[1:3] == [
        (DELAY_2_START, False),
        (DELAY_2_START + 2000, True),
    ]
    assert (DELAY_2_START, True) not in rb_edges(plain, "tTweezerSwitch")
    assert rb_edges(flagged, "tTweezerSwitch")[2:4] == [
        (DELAY_2_START, True),
        (DELAY_2_START + 800, False),
    ]
