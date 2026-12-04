import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bin import copy_saved_parameters as copier
from pytweezer.configuration.config import CONFIG
from pytweezer.drivers.ni_hardware_file import read_hardware_file
from pytweezer.experiment import Bool, Device, PatternExperiment, Scan, run_local
from pytweezer.experiment.storage import read_pattern_sequence
from pytweezer.experiments.caf_mot_sequenced import CaFMOTSequenced
from pytweezer.experiments.load_tweezers_sequenced import LoadTweezersSequenced
from pytweezer.experiments.merge_caf_tweezer_sequenced import (
    MergeCaFTweezerSequenced,
    hyperbolic_ramp_duration,
)
from pytweezer.experiments.rb_tweezer_sequence import RbTweezerSequence
from pytweezer.pattern.builder import PatternBuilder
from pytweezer.pattern.channels import Channel, ChannelMap, sequencer_channels
from pytweezer.pattern.compare import compare_buffers, motmaster_buffers
from pytweezer.pattern.dds_compile import dds_steps
from pytweezer.pattern.ni_compile import card_buffers
from pytweezer.servers.device_server import build_spec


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
CAF_MOT_RECORD = DATA / "0. MOT.record.json"

#: Each argument of the Rb sequence and the script parameter it replaces.
RB_SCRIPT_PARAMETERS = {
    "pattern_length": "PatternLength",
    "mot_loading_start": "tMOTLoadingStart",
    "mot_loading_duration": "tMOTLoadingDuration",
    "mot_compression_duration": "tMOTCompressionDuration",
    "molasses_duration": "tMolassesDuration",
    "delay_1": "tDelay1",
    "delay_2": "tDelay2",
    "mot_exposure": "tMOTExposure",
    "tweezer_exposure_1": "tTweezerExposure1",
    "tweezer_exposure_2": "tTweezerExposure2",
    "tweezer_modulation_duration": "tTweezerModulationDuration",
    "drop_duration": "tDropDuration",
    "background_drop": "BackgroundDrop",
    "tweezer_modulation": "TweezerModulation",
    "offset_voltage_rep": "tRbOffsetVoltageRep",
    "offset_voltage_cool": "tRbOffsetVoltageCool",
    "mot_coil_current": "tMOTccValue",
    "compression_coil_current": "tcMOTccValue",
    "mot_coil_switch_off": "tMOTccSwitch",
    "mot_shim_x": "tMOTShimXccValue",
    "mot_shim_y": "tMOTShimYccValue",
    "mot_shim_z": "tMOTShimZccValue",
    "molasses_shim_x": "tMolassesShimXccValue",
    "molasses_shim_y": "tMolassesShimYccValue",
    "molasses_shim_z": "tMolassesShimZccValue",
    "mot_load_cool_vco": "tMOTLoadCoolVCO",
    "mot_load_rep_vco": "tMOTLoadRepVCO",
    "mot_load_cool_vva": "tMOTLoadCoolVVA",
    "mot_load_rep_vva": "tMOTLoadRepVVA",
    "compression_cool_vco": "tcMOTLoadCoolVCO",
    "compression_rep_vco": "tcMOTLoadRepVCO",
    "compression_cool_vva": "tcMOTLoadCoolVVA",
    "compression_rep_vva": "tcMOTLoadRepVVA",
    "molasses_cool_vco_1": "tMolCoolVCO1",
    "molasses_rep_vco_1": "tMolRepVCO1",
    "molasses_cool_vva_1": "tMolCoolVVA1",
    "molasses_rep_vva_1": "tMolRepVVA1",
    "molasses_cool_vco_2": "tMolCoolVCO2",
    "molasses_rep_vco_2": "tMolRepVCO2",
    "molasses_cool_vva_2": "tMolCoolVVA2",
    "molasses_rep_vva_2": "tMolRepVVA2",
    "image_cool_vco_1": "tImgCoolVCO1",
    "image_rep_vco_1": "tImgRepVCO1",
    "image_cool_vva_1": "tImgCoolVVA1",
    "image_rep_vva_1": "tImgRepVVA1",
    "image_cool_vco_2": "tImgCoolVCO2",
    "image_rep_vco_2": "tImgRepVCO2",
    "image_cool_vva_2": "tImgCoolVVA2",
    "image_rep_vva_2": "tImgRepVVA2",
    "tweezer_set_vco": "tTweezerSetVCO",
    "tweezer_load_vco": "tTweezerLoadVCO",
    "tweezer_image_vco": "tTweezerImgVCO",
    "tweezer_set_vva_0": "tTweezerSetVVA0",
    "tweezer_set_vva_1": "tTweezerSetVVA1",
    "tweezer_modulation_vcf": "tTweezerModulationVCF",
}
#: The script's own value for each saved-backed argument of the Rb sequence.
RB_SAVED_VALUES = {
    "mot_load_rep_vco": 1.84,
    "mot_load_cool_vco": 4.0,
    "mot_load_rep_vva": 1.0,
    "mot_load_cool_vva": 1.0,
    "molasses_cool_vco_1": 1.10,
    "molasses_rep_vco_1": 3.0,
    "molasses_cool_vva_1": 1.0,
    "molasses_rep_vva_1": 0.8,
    "molasses_cool_vco_2": 2.73,
    "molasses_rep_vco_2": 3.0,
    "molasses_cool_vva_2": 0.69,
    "molasses_rep_vva_2": 1.0,
    "mot_shim_x": 1.07,
    "mot_shim_y": 0.0,
    "mot_shim_z": -0.47,
    "molasses_shim_x": 10.0,
    "molasses_shim_y": 2.80,
    "molasses_shim_z": 0.408,
    "image_cool_vco_1": 3.0,
    "image_cool_vco_2": 2.948,
    "image_cool_vva_1": 1.5,
    "image_cool_vva_2": 1.5,
}
#: The tick at which the second delay starts, at the script's own timings.
DELAY_2_START = 10 + 30000 + 1 + 1 + 10000 + 1000 + 5000

#: Each argument of CaFMOTSequenced's pattern and the ``0. MOT.cs`` parameter it replaces.
CAF_MOT_SCRIPT_PARAMETERS = {
    "tcl_block_start": "TCLBlockStart",
    "flash_to_q": "FlashToQ",
    "q_switch_pulse_duration": "QSwitchPulseDuration",
    "fire_q_switch": "fireQSwitch",
    "helium_shutter_to_q": "HeliumShutterToQ",
    "helium_shutter_duration": "HeliumShutterDuration",
    "slowing_chirp_start_time": "SlowingChirpStartTime",
    "slowing_chirp_duration": "SlowingChirpDuration",
    "slowing_chirp_start_value": "SlowingChirpStartValue",
    "slowing_chirp_end_value": "SlowingChirpEndValue",
    # The script's MOTFreqDDS0 to 3 drive DDS1 to 4.
    "mot_freq_dds_1": "MOTFreqDDS0",
    "mot_freq_dds_2": "MOTFreqDDS1",
    "mot_freq_dds_3": "MOTFreqDDS2",
    "mot_freq_dds_4": "MOTFreqDDS3",
    "mot_amp_dds_1": "MOTAmpDDS0",
    "mot_amp_dds_2": "MOTAmpDDS1",
    "mot_amp_dds_3": "MOTAmpDDS2",
    "mot_amp_dds_4": "MOTAmpDDS3",
    "pattern_length": "PatternLength",
    "frame_0_trigger": "Frame0Trigger",
    "frame_0_trigger_duration": "Frame0TriggerDuration",
    "slowing_repump_aom_off_start": "slowingRepumpAOMOffStart",
    "mot_coils_current": "MOTCoilsCurrentValue",
    "mot_coils_switch_off": "MOTCoilsSwitchOff",
    "slowing_coils_current": "slowingCoilsValue",
    "x_shim_load_current": "xShimLoadCurrent",
    "y_shim_load_current": "yShimLoadCurrent",
    "z_shim_load_current": "zShimLoadCurrent",
    "bx_aom_1_att": "BXAOM1att",
    "bx_aom_2_att": "BXAOM2att",
    "bx_attenuation": "BXAttenuation",
    "slowing_repump_attenuation": "SlowingRepumoAttenuation",
}


def arguments_from_record(parameters, script_parameters):
    """Each argument at its script parameter's value in a MOTMaster record's ``parameters``.

    Every argument, not only the saved-backed ones, so a record made after
    someone edited a value in the script still matches.
    """
    return {argument: parameters[name] for argument, name in script_parameters.items()}


@pytest.mark.parametrize(
    "sequence, script_parameters, not_in_pattern",
    [
        (RbTweezerSequence, RB_SCRIPT_PARAMETERS, set()),
        (
            CaFMOTSequenced,
            CAF_MOT_SCRIPT_PARAMETERS,
            {"iterations", "save_mean_image", "settle_s"},
        ),
    ],
)
def test_matches_script_tests_seed_every_pattern_argument(
    sequence, script_parameters, not_in_pattern
):
    assert set(script_parameters) == set(sequence.arguments()) - not_in_pattern


def test_rb_sequence_binds_the_keys_the_copier_writes():
    saved_keys = {a.saved for a in RbTweezerSequence.arguments().values() if a.saved}
    assert saved_keys == set(copier.RB_SAVED_PARAMETERS.values())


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
    channels = rb_channels()
    p = rb_pattern(arguments_from_record(record["parameters"], RB_SCRIPT_PARAMETERS))
    ours = card_buffers(
        p.split()["Rb Sequencer"],
        channels,
        CONFIG["Devices"]["Rb Sequencer"]["trigger_lines"],
    )
    theirs = motmaster_buffers(record, channels, analogue_start=0)

    assert compare_buffers(ours, theirs, channels, ignore=["aoTrigger"]) == []


def test_load_tweezers_sequenced_compiles_on_the_rb_channels():
    p = rb_pattern(RB_SAVED_VALUES)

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
    plain = rb_pattern(RB_SAVED_VALUES)
    flagged = rb_pattern(RB_SAVED_VALUES, tweezer_modulation=True, background_drop=True)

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


def caf_channels():
    """The CaF Sequencer's channels, from the hardware file in ``tests/data``, and the DDS's."""
    entry = CONFIG["Devices"]["CaF Sequencer"]
    hardware = read_hardware_file(str(DATA / "MoleculeMOTHardware.cs"))
    boards = [card["board"] for card in entry["cards"]]
    dds = [Channel(f"DDS{n + 1}", "CaF DDS", "dds", "", n, None) for n in range(4)]
    return ChannelMap(
        [
            *sequencer_channels(hardware, "CaF Sequencer", boards, entry["excluded"]),
            *dds,
        ]
    )


def caf_saved_values(experiment=CaFMOTSequenced, other_keys=()):
    """Each argument of ``experiment`` bound to a CaF global parameter, at its value in ``globalParameters.json``.

    Every saved key it binds is a CaF global parameter or one of ``other_keys``.
    """
    saved = copier.read_global_parameters(
        DATA / "globalParameters.json", copier.CAF_GLOBAL_PARAMETERS
    )
    keys = {
        name: argument.saved
        for name, argument in experiment.arguments().items()
        if argument.saved
    }
    assert set(keys.values()) - set(saved) == set(other_keys)
    return {name: saved[key][0] for name, key in keys.items() if key not in other_keys}


def caf_pattern(arguments):
    p = PatternBuilder(caf_channels())
    CaFMOTSequenced(arguments).pattern(p)
    return p


def test_caf_mot_sequenced_matches_script():
    """``0. MOT.cs``'s NI card buffers, as MOTMaster recorded them; the DDS is not compared."""
    if not CAF_MOT_RECORD.exists():
        pytest.skip(
            f"no recorded run of 0. MOT at {CAF_MOT_RECORD}: record one with "
            "GoCachedRecording (a user step of the CaF sequence task)"
        )
    record = json.loads(CAF_MOT_RECORD.read_text())
    # MOTMaster fires the Q-switch unless the script sets fireQSwitch false.
    parameters = {"fireQSwitch": True, **record["parameters"]}
    channels = caf_channels()
    p = caf_pattern(arguments_from_record(parameters, CAF_MOT_SCRIPT_PARAMETERS))
    ours = card_buffers(
        p.split()["CaF Sequencer"],
        channels,
        CONFIG["Devices"]["CaF Sequencer"]["trigger_lines"],
    )
    tcl_block_start = parameters["TCLBlockStart"]
    theirs = motmaster_buffers(record, channels, analogue_start=tcl_block_start)

    differences = compare_buffers(
        ours,
        theirs,
        channels,
        ignore=["slavePatternCardTrigger", "aoPatternTrigger", "DDS_Analog_Trg"],
    )

    # MOTMaster's analogue cards run PatternLength ticks from the Q-switch, past
    # the end of the digital pattern; ours end with it.
    length = parameters["PatternLength"]
    assert differences == [
        f"{board} ao: {length} ticks in a, {length + tcl_block_start} in b"
        for board in ("PXI1Slot2", "PXI1Slot7")
    ]


def test_caf_mot_sequenced_compiles_on_the_caf_channels():
    shares = caf_pattern(caf_saved_values()).split()
    # MOTMaster's analogue cards start at the Q-switch, holding until then the
    # last shot's final value, or the safe value.
    held_before_q_switch = {
        (channel.board, channel.index): channel
        for channel in caf_channels()
        if channel.kind == "ao"
    }

    buffers = card_buffers(
        shares["CaF Sequencer"],
        caf_channels(),
        CONFIG["Devices"]["CaF Sequencer"]["trigger_lines"],
    )
    (step,) = dds_steps(shares["CaF DDS"], clock_hz=100_000)

    assert {(buffer.board, buffer.kind) for buffer in buffers} == {
        ("PXI1Slot4", "do"),
        ("Dev1", "do"),
        ("PXI1Slot2", "ao"),
        ("PXI1Slot7", "ao"),
    }
    assert {len(buffer.data.T) for buffer in buffers} == {50000}
    for buffer in buffers:
        if buffer.kind == "ao":
            for index, volts in zip(buffer.channels, buffer.data):
                channel = held_before_q_switch[(buffer.board, index)]
                expected = (
                    volts[-1] if channel.safe_volts is None else channel.safe_volts
                )
                assert volts[0] == expected, f"{channel.alias} before the Q-switch"
    assert step.time_s == pytest.approx(4000 / 100_000)
    assert [channel.freq for channel in step.channels] == pytest.approx(
        [114.07e6, 156.17e6, 188.04e6, 175.44e6]
    )
    assert [channel.amp for channel in step.channels] == pytest.approx(
        [0.25, 0.6, 0.35, 0.1]
    )


class Linked(PatternExperiment):
    caf = Device("CaF Sequencer")
    rb = Device("Rb Sequencer")

    def run_point(self):
        self.run_pattern()

    def pattern(self, p):
        p.pattern_length = 5000
        p.time_zero = 4000
        p.pulse("tofTrigger", 100, 10)
        p.pulse("tHamCamTrig", 100, 10)


class ArmedAs:
    """A simulated sequencer that remembers whether it was armed as a secondary."""

    def __init__(self, sequencer):
        self.sequencer = sequencer
        self.secondary = None

    def __getattr__(self, name):
        return getattr(self.sequencer, name)

    def arm(self, share, secondary=False):
        self.secondary = secondary
        self.sequencer.arm(share, secondary)

    def close_rpc(self):
        pass


def simulated_sequencer(name, hardware_file, **overrides):
    conf = {
        **CONFIG["Devices"][name],
        "simulate": True,
        "hardware_file": str(DATA / hardware_file),
        **overrides,
    }
    return ArmedAs(build_spec(name, conf=conf).target)


def line(buffers, sequencer, alias):
    """``alias``'s level at every tick of the buffers ``sequencer`` compiled."""
    channel = ChannelMap.from_list(sequencer.describe()["channels"])[alias]
    (buffer,) = [b for b in buffers if b.board == channel.board and b.kind == "do"]
    return (buffer.data >> channel.index) & 1


def test_linked_pattern_split_and_shifted(monkeypatch):
    delay = 7
    caf = simulated_sequencer("CaF Sequencer", "MoleculeMOTHardware.cs")
    rb = simulated_sequencer(
        "Rb Sequencer", "RbTweezerHardware.cs", external_start_delay=delay
    )
    devices = {"CaF Sequencer": caf, "Rb Sequencer": rb}
    monkeypatch.setattr(
        "pytweezer.experiment.experiment._get_device",
        lambda name, timeout: devices[name],
    )

    measurement = run_local(Linked)

    assert measurement.status == "completed", measurement.attrs["error"]
    assert (caf.secondary, rb.secondary) == (False, True)
    rb_trigger = line(caf.last_buffers, caf, "rbTrigger")
    caf_line = line(caf.last_buffers, caf, "tofTrigger")
    rb_line = line(rb.last_buffers, rb, "tHamCamTrig")
    assert rb_trigger[0] == 1
    assert len(rb_line) == 5000 - delay
    assert caf_line.argmax() == 4100
    assert rb_line.argmax() == 4100 - delay


#: The saved keys ``MergeCaFTweezerSequenced`` binds that are not CaF global parameters.
MERGE_SLM_AND_SITE_KEYS = {
    "slm_blaze_x",
    "slm_blaze_y",
    "slm_fresnel_focal_length",
    "slm_pupil_dump_x",
    "slm_pupil_dump_y",
    "slm_pupil_radius",
    "caf_hamcam_angle",
    "caf_hamcam_centre_x",
    "caf_hamcam_centre_y",
    "caf_hamcam_px_per_m",
}


def merge_pattern():
    """The pattern ``MergeCaFTweezerSequenced`` builds at the CaF global parameters' values."""
    p = PatternBuilder(ChannelMap([*caf_channels(), *rb_channels()]))
    values = caf_saved_values(MergeCaFTweezerSequenced, MERGE_SLM_AND_SITE_KEYS)
    MergeCaFTweezerSequenced(values).pattern(p)
    return p


def test_merge_caf_tweezer_sequenced_compiles_on_both_pcs():
    shares = merge_pattern().split()
    tcl_block_start = 4000
    caf_buffers = card_buffers(
        shares["CaF Sequencer"],
        caf_channels(),
        [*CONFIG["Devices"]["CaF Sequencer"]["trigger_lines"], "rbTrigger"],
    )
    rb_buffers = card_buffers(
        shares["Rb Sequencer"],
        rb_channels(),
        CONFIG["Devices"]["Rb Sequencer"]["trigger_lines"],
        CONFIG["Devices"]["Rb Sequencer"]["external_start_delay"],
    )
    steps = dds_steps(shares["CaF DDS"], clock_hz=100_000)

    assert {(buffer.board, buffer.kind) for buffer in caf_buffers} == {
        ("PXI1Slot4", "do"),
        ("Dev1", "do"),
        ("PXI1Slot2", "ao"),
        ("PXI1Slot7", "ao"),
    }
    assert {(buffer.board, buffer.kind) for buffer in rb_buffers} == {
        ("PXI1Slot5", "do"),
        ("PXI1Slot4", "ao"),
    }
    assert {len(buffer.data.T) for buffer in [*caf_buffers, *rb_buffers]} == {395000}
    assert len(steps) == 11
    # As under linked MOTMaster, the Rb analogue card starts with the shot and
    # holds 0 V until its first event, at the Q-switch.
    (rb_ao,) = [buffer for buffer in rb_buffers if buffer.kind == "ao"]
    for volts in rb_ao.data:
        assert not volts[:tcl_block_start].any()
    t_shim_x = rb_channels()["tShimXcc"].index
    assert rb_ao.data[rb_ao.channels.index(t_shim_x), tcl_block_start] == 10.0
    # The CaF cards hold what MOTMaster's held before the Q-switch.
    x_shim = caf_channels()["xShimCoilCurrent"]
    (caf_ao,) = [b for b in caf_buffers if b.board == x_shim.board]
    assert caf_ao.data[caf_ao.channels.index(x_shim.index), 0] == -3.2


def test_hyperbolic_blue_mot_ramp_duration():
    # MERGE.CaFTweezer.cs's values: B0 = 0.1, a = 0.002, to BlueMOTField 1.42.
    assert hyperbolic_ramp_duration(0.1, 1.42, 0.002, 395000) == 4649
    with pytest.raises(ValueError, match="same sign"):
        hyperbolic_ramp_duration(0.1, 1.42, -0.002, 395000)
