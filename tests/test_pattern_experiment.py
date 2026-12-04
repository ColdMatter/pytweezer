import itertools
from types import SimpleNamespace

import pytest

from pytweezer.experiment import Bool, Device, PatternExperiment, Scan, run_local
from pytweezer.experiment.storage import read_pattern_sequence
from pytweezer.pattern.channels import Channel, ChannelMap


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
        }
        self.shares = []
        #: What successive wait_done calls return; True once it runs out.
        self.done_answers = iter(())

    def close_rpc(self):
        pass

    def describe(self):
        return self.description

    def arm(self, share, secondary=False):
        self.log.append((self.name, "arm", secondary))
        self.shares.append(share)

    def fire(self):
        self.log.append((self.name, "fire"))

    def wait_done(self, timeout_s):
        done = next(self.done_answers, True)
        if done:
            self.log.append((self.name, "done"))
        return done

    def abort(self):
        self.log.append((self.name, "abort"))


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
            {"Rb Sequencer": "rbTrigger"},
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
    assert rig.caf.shares[0]["trigger_lines"] == ["rbTrigger"]


def test_failed_arm_aborts_every_armed_device(rig):
    rig.dds.arm_error = RuntimeError("DDS did not report armed")
    measurement = run_local(Merged)
    assert measurement.status == "failed"
    assert "DDS did not report armed" in measurement.attrs["error"]
    armed = {entry[0] for entry in rig.log if entry[1] == "arm"}
    aborted = {entry[0] for entry in rig.log if entry[1] == "abort"}
    assert armed <= aborted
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


def test_waits_for_every_device_to_finish(rig):
    rig.rb.done_answers = iter([False, False, False])
    measurement = run_local(Merged)
    assert measurement.status == "completed", measurement.attrs["error"]
    assert ("Rb Sequencer", "done") in rig.log
    assert not [entry for entry in rig.log if entry[1] == "abort"]


def test_shot_that_never_ends_is_aborted(rig, monkeypatch):
    monkeypatch.setattr("pytweezer.experiment.pattern.DONE_MARGIN_S", 0.05)
    rig.caf.done_answers = itertools.repeat(False)
    measurement = run_local(Merged)
    assert measurement.status == "failed"
    assert "TimeoutError" in measurement.attrs["error"]
    aborted = {entry[0] for entry in rig.log if entry[1] == "abort"}
    assert aborted == {"CaF Sequencer", "Rb Sequencer", "CaF DDS"}
