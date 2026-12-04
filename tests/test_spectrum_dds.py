"""The CaF DDS device: the register writes that reach the Spectrum card."""

import sys
import types

import pytest

from pytweezer.configuration.config import CONFIG
from pytweezer.drivers.spectrum_dds import SpectrumDDSDevice
from pytweezer.pattern.builder import PatternBuilder
from pytweezer.pattern.channels import ChannelMap, PatternError
from pytweezer.servers.device_server import build_spec

# Values from spcm_core.regs, as EDMSuite's SpcmRegs.cs copies them.
REGS = {
    "ERRORTEXTLEN": 200,
    "SPC_M2CMD": 100,
    "M2CMD_CARD_WRITESETUP": 0x2,
    "M2CMD_CARD_START": 0x4,
    "M2CMD_CARD_ENABLETRIGGER": 0x8,
    "M2CMD_CARD_FORCETRIGGER": 0x10,
    "M2CMD_CARD_STOP": 0x40,
    "SPC_PCIEXTFEATURES": 2121,
    "SPCM_FEAT_EXTFW_DDS50": 0x20,
    "SPC_CARDMODE": 9500,
    "SPC_REP_STD_DDS": 0x4000000,
    "SPC_CHENABLE": 11000,
    "SPC_CLOCKMODE": 20200,
    "SPC_CM_INTPLL": 1,
    "SPC_ENABLEOUT0": 30091,
    "SPC_ENABLEOUT1": 30191,
    "SPC_AMP0": 30010,
    "SPC_AMP1": 30110,
    "SPC_FILTER0": 30080,
    "SPC_FILTER1": 30180,
    "SPC_TRIG_ORMASK": 40410,
    "SPC_TRIG_ANDMASK": 40430,
    "SPC_TRIG_EXT0_MODE": 40510,
    "SPC_TRIG_EXT0_LEVEL0": 42320,
    "SPC_TRIG_TERM": 40110,
    "SPC_TMASK_NONE": 0x0,
    "SPC_TMASK_EXT0": 0x2,
    "SPC_TM_POS": 0x1,
    "SPC_DDS_CMD": 608003,
    "SPCM_DDS_CMD_RESET": 0x1,
    "SPCM_DDS_CMD_EXEC_AT_TRG": 0x2,
    "SPCM_DDS_CMD_EXEC_NOW": 0x4,
    "SPCM_DDS_CMD_WRITE_TO_CARD": 0x8,
    "SPC_DDS_QUEUE_CMD_COUNT": 608006,
    "SPC_DDS_QUEUE_CMD_MAX": 608005,
    "SPC_DDS_TRG_SRC": 608000,
    "SPCM_DDS_TRG_SRC_TIMER": 1,
    "SPCM_DDS_TRG_SRC_CARD": 2,
    "SPC_DDS_TRG_TIMER": 608001,
    "SPC_DDS_TRG_COUNT": 608013,
    "SPC_DDS_STATUS": 608004,
    "SPCM_DDS_STAT_WAITING_FOR_TRG": 0x1,
    "SPC_DDS_NUM_CORES": 608007,
    "SPC_DDS_CORES_ON_CH0": 608040,
    "SPC_DDS_CORES_ON_CH1": 608041,
    "SPC_DDS_CORES_ON_CH2": 608042,
    "SPC_DDS_CORES_ON_CH3": 608043,
    "SPC_DDS_CORE0_FREQ": 603000,
    "SPC_DDS_CORE0_FREQ_SLOPE": 604000,
    "SPC_DDS_CORE0_AMP": 605000,
    "SPC_DDS_CORE0_AMP_SLOPE": 606000,
    "SPC_DDS_AVAIL_FREQ_MIN": 608500,
    "SPC_DDS_AVAIL_FREQ_MAX": 608501,
    "SPC_DDS_AVAIL_FREQ_SLOPE_MIN": 608503,
    "SPC_DDS_AVAIL_FREQ_SLOPE_MAX": 608504,
    "SPC_DDS_AVAIL_AMP_MIN": 608506,
    "SPC_DDS_AVAIL_AMP_MAX": 608507,
    "SPC_DDS_AVAIL_AMP_SLOPE_MIN": 608509,
    "SPC_DDS_AVAIL_AMP_SLOPE_MAX": 608510,
}
R = types.SimpleNamespace(**REGS)


class FakeSpcm:
    """The Spectrum driver library: keeps register values, records every write."""

    def __init__(self):
        self.writes: list[tuple[int, float]] = []
        self.values = {
            R.SPC_PCIEXTFEATURES: R.SPCM_FEAT_EXTFW_DDS50,
            R.SPC_DDS_NUM_CORES: 50,
            R.SPC_DDS_QUEUE_CMD_MAX: 4098,
            R.SPC_DDS_AVAIL_FREQ_MIN: 0.0,
            R.SPC_DDS_AVAIL_FREQ_MAX: 625e6,
            R.SPC_DDS_AVAIL_FREQ_SLOPE_MIN: -1.90735e14,
            R.SPC_DDS_AVAIL_FREQ_SLOPE_MAX: 1.90735e14,
            R.SPC_DDS_AVAIL_AMP_MIN: -1.0,
            R.SPC_DDS_AVAIL_AMP_MAX: 1.0,
            R.SPC_DDS_AVAIL_AMP_SLOPE_MIN: -305175.0,
            R.SPC_DDS_AVAIL_AMP_SLOPE_MAX: 305175.0,
            R.SPC_DDS_STATUS: R.SPCM_DDS_STAT_WAITING_FOR_TRG,
            R.SPC_DDS_TRG_COUNT: 0,
        }

    def set(self, handle, register, value):
        self.writes.append((register, value))
        self.values[register] = value
        return 0

    def get(self, handle, register, reference):
        reference._obj.value = self.values.get(register, 0)
        return 0

    def commands(self):
        """The M2CMD and DDS command writes, in order, by name."""
        names = {
            (R.SPC_M2CMD, R.M2CMD_CARD_FORCETRIGGER): "FORCETRIGGER",
            (R.SPC_DDS_CMD, R.SPCM_DDS_CMD_EXEC_AT_TRG): "EXEC_AT_TRG",
            (R.SPC_DDS_CMD, R.SPCM_DDS_CMD_WRITE_TO_CARD): "WRITE_TO_CARD",
        }
        return [names[write] for write in self.writes if write in names]


@pytest.fixture
def spcm(monkeypatch):
    fake = FakeSpcm()
    pyspcm = types.ModuleType("spcm_core.pyspcm")
    pyspcm.spcm_hOpen = lambda device: 1
    pyspcm.spcm_vClose = lambda handle: None
    pyspcm.spcm_dwSetParam_i64 = fake.set
    pyspcm.spcm_dwSetParam_d64 = fake.set
    pyspcm.spcm_dwGetParam_i32 = fake.get
    pyspcm.spcm_dwGetParam_i64 = fake.get
    pyspcm.spcm_dwGetParam_d64 = fake.get
    pyspcm.spcm_dwGetErrorInfo_i32 = lambda *args: 0
    regs = types.ModuleType("spcm_core.regs")
    regs.__dict__.update(REGS)
    package = types.ModuleType("spcm_core")
    package.pyspcm, package.regs = pyspcm, regs
    monkeypatch.setitem(sys.modules, "spcm_core", package)
    monkeypatch.setitem(sys.modules, "spcm_core.pyspcm", pyspcm)
    monkeypatch.setitem(sys.modules, "spcm_core.regs", regs)
    return fake


@pytest.fixture
def dds(spcm):
    """The CaF DDS as the device server builds it."""
    conf = {**CONFIG["Devices"]["CaF DDS"], "simulate": False}
    device = build_spec("CaF DDS", conf=conf).target
    assert isinstance(device, SpectrumDDSDevice)
    return device


def three_step_share(dds):
    p = PatternBuilder(ChannelMap.from_list(dds.describe()["channels"]))
    p.pattern_length = 5000
    p.add_dds_value("DDS1", 0, 100.0, 0.2)
    p.add_dds_value("DDS2", 1000, 90.0, 0.2)
    p.add_dds_value("DDS1", 3000, 110.0, 0.1)
    return p.split()["CaF DDS"]


def test_priming_force_trigger_before_pattern(spcm, dds):
    dds.arm(three_step_share(dds), clock_hz=100_000)

    commands = spcm.commands()
    pattern_flush = len(commands) - 1
    assert commands[pattern_flush] == "WRITE_TO_CARD"
    last_force = max(i for i, c in enumerate(commands) if c == "FORCETRIGGER")
    flushes_between = commands[last_force + 1 : pattern_flush].count("WRITE_TO_CARD")
    assert flushes_between == 0


def test_block_carries_timer_for_next_wait(spcm, dds):
    start = len(spcm.writes)
    dds.arm(three_step_share(dds), clock_hz=100_000)

    blocks, block = [], {}
    for register, value in spcm.writes[start:]:
        if (register, value) == (R.SPC_DDS_CMD, R.SPCM_DDS_CMD_EXEC_AT_TRG):
            blocks.append(block)
            block = {}
        else:
            block[register] = value
    assert len(blocks) == 3
    assert [b[R.SPC_DDS_TRG_SRC] for b in blocks] == [
        R.SPCM_DDS_TRG_SRC_TIMER,
        R.SPCM_DDS_TRG_SRC_TIMER,
        R.SPCM_DDS_TRG_SRC_CARD,
    ]
    assert blocks[0][R.SPC_DDS_TRG_TIMER] == pytest.approx(0.01)
    assert blocks[1][R.SPC_DDS_TRG_TIMER] == pytest.approx(0.02)
    assert R.SPC_DDS_TRG_TIMER not in blocks[2]


def test_done_counts_from_arming_baseline(spcm, dds):
    spcm.values[R.SPC_DDS_TRG_COUNT] = 41
    dds.arm(three_step_share(dds), clock_hz=100_000)

    spcm.values[R.SPC_DDS_TRG_COUNT] = 43
    assert dds.wait_done(0.0) is False
    spcm.values[R.SPC_DDS_TRG_COUNT] = 44
    assert dds.wait_done(0.0) is True
    assert not dds.running()


def test_first_step_after_trigger_holds_outputs_until_it(spcm, dds):
    p = PatternBuilder(ChannelMap.from_list(dds.describe()["channels"]))
    p.pattern_length = 5000
    p.time_zero = 400
    p.add_dds_value("DDS1", 0, 100.0, 0.2)
    start = len(spcm.writes)
    dds.arm(p.split()["CaF DDS"], clock_hz=100_000)

    hold = spcm.writes[
        start : spcm.writes.index((R.SPC_DDS_CMD, R.SPCM_DDS_CMD_EXEC_AT_TRG), start)
    ]
    assert hold == [
        (R.SPC_DDS_TRG_SRC, R.SPCM_DDS_TRG_SRC_TIMER),
        (R.SPC_DDS_TRG_TIMER, pytest.approx(0.004)),
    ]
    spcm.values[R.SPC_DDS_TRG_COUNT] = 1
    assert dds.wait_done(0.0) is False


def test_amplitude_above_clamp_never_reaches_card(spcm, dds):
    p = PatternBuilder(ChannelMap.from_list(dds.describe()["channels"]))
    p.pattern_length = 5000
    p.add_dds_value("DDS2", 0, 100.0, 0.7)
    start = len(spcm.writes)

    with pytest.raises(PatternError, match="DDS2.*safety clamp"):
        dds.arm(p.split()["CaF DDS"], clock_hz=100_000)
    assert spcm.writes[start:] == []
    assert not dds.running()


def _dds_builder(dds):
    p = PatternBuilder(ChannelMap.from_list(dds.describe()["channels"]))
    p.pattern_length = 100_000
    return p


def test_amplitude_ramp_past_clamp_is_refused(spcm, dds):
    p = _dds_builder(dds)
    p.add_dds_value("DDS1", 0, 100.0, 0.1, amp_slope=1e-4)
    p.add_dds_value("DDS1", 90_000, 100.0, 0.1)
    with pytest.raises(
        PatternError, match=r"DDS1 ramping until 0\.9 s: amplitude 9\.1 exceeds"
    ):
        dds.arm(p.split()["CaF DDS"], clock_hz=100_000)


def test_ramp_on_the_last_step_is_refused(spcm, dds):
    p = _dds_builder(dds)
    p.add_dds_value("DDS1", 0, 100.0, 0.1)
    p.add_dds_value("DDS2", 1000, 90.0, 0.2, freq_slope=1e-6)
    with pytest.raises(PatternError, match=r"DDS2 at 0\.01 s: the last step ramps"):
        dds.arm(p.split()["CaF DDS"], clock_hz=100_000)
