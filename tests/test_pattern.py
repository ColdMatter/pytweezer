"""The Python pattern sequencer: channels read from the MOTMaster hardware file."""

import json

import numpy as np
import pytest

from pytweezer.drivers.ni_hardware_file import parse_hardware_file
from pytweezer.pattern.builder import PatternBuilder, ramp_values
from pytweezer.pattern.channels import (
    Channel,
    ChannelMap,
    PatternError,
    sequencer_channels,
)
from pytweezer.pattern.compare import compare_buffers, motmaster_buffers
from pytweezer.pattern.dds_compile import dds_steps
from pytweezer.pattern.ni_compile import card_buffers

HARDWARE = parse_hardware_file(
    """
    string pg = "/PXI1Slot4";
    string ao = "/PXI1Slot2";
    Boards.Add("pg", pg);
    Boards.Add("ao", ao);
    AddDigitalOutputChannel("tMOTcc", pg, 1, 6);
    AddDigitalOutputChannel("tRbD1Lock", pg, 0, 2);
    AddAnalogOutputChannel("tMOTccAmp", ao + "/ao29", 0, 1.81);
    """
)


def _channels(excluded=()):
    return sequencer_channels(
        HARDWARE, "ni_cards", ["PXI1Slot4", "PXI1Slot2"], excluded
    )


def test_channels_from_hardware_file():
    channels = {channel.alias: channel for channel in _channels()}
    assert channels["tMOTcc"].index == 14
    assert channels["tRbD1Lock"].index == 2
    assert channels["tMOTccAmp"].index == 29
    assert channels["tMOTccAmp"].kind == "ao"
    assert channels["tMOTccAmp"].ao_range == (0.0, 1.81)
    assert channels["tMOTcc"].board == "PXI1Slot4"
    assert {channel.device for channel in channels.values()} == {"ni_cards"}


def test_board_missing_from_hardware_file_is_refused():
    with pytest.raises(PatternError, match="PXI1Slot9"):
        sequencer_channels(HARDWARE, "ni_cards", ["PXI1Slot4", "PXI1Slot9"], [])


def test_excluded_alias_is_unknown():
    channel_map = ChannelMap(_channels(excluded=["tRbD1Lock"]))
    with pytest.raises(PatternError, match="tRbD1Lock"):
        channel_map["tRbD1Lock"]


def test_unknown_alias_suggests_close_name():
    channel_map = ChannelMap(_channels())
    with pytest.raises(PatternError, match="tMOTcc"):
        channel_map["tMOTc"]


def test_channel_map_survives_rpc():
    dds = Channel("DDS1", "CaF DDS", "dds", "", 0, None)
    channel_map = ChannelMap([*_channels(), dds])
    rebuilt = ChannelMap.from_list(json.loads(json.dumps(channel_map.to_list())))
    assert list(rebuilt) == list(channel_map)
    assert rebuilt.devices() == {"ni_cards", "CaF DDS"}


BUILDER_CHANNELS = ChannelMap(
    [
        Channel("tHamCamTrig", "Rb Sequencer", "do", "PXI1Slot4", 3, None),
        Channel("tMOTcc", "Rb Sequencer", "ao", "PXI1Slot2", 5, (-10.0, 10.0)),
        Channel("tMOTccAmp", "Rb Sequencer", "ao", "PXI1Slot2", 6, (-10.0, 10.0)),
    ]
)


def _builder(pattern_length=1000):
    p = PatternBuilder(BUILDER_CHANNELS)
    p.pattern_length = pattern_length
    return p


def test_same_tick_clash_names_both_calls():
    p = _builder()
    p.add_analog_value("tMOTcc", 0, 1.0)
    p.add_analog_value("tMOTcc", 0, 2.0)
    with pytest.raises(PatternError, match=r"tMOTcc.*0") as error:
        p.events()
    assert "1.0" in str(error.value) and "2.0" in str(error.value)


def test_ramp_starts_from_value_written_after_it():
    p = _builder()
    p.add_linear_ramp("tMOTcc", 100, 10, 2.0)
    p.add_analog_value("tMOTcc", 50, 1.0)
    ramp = next(event for event in p.events() if event["kind"] == "linear_ramp")
    assert ramp["start_value"] == 1.0
    values = ramp_values(ramp, ramp["start_value"])
    assert values[0] == pytest.approx(1.1)
    assert values[-1] == pytest.approx(2.0)


def test_float_tick_is_refused():
    with pytest.raises(TypeError):
        _builder().pulse("tHamCamTrig", 10.5, 5)


def test_time_zero_allows_negative_times():
    p = _builder()
    p.time_zero = 4000
    p.add_analog_value("tMOTcc", -4000, 1.0)
    assert p.events()[0]["t"] == -4000
    p.add_analog_value("tMOTccAmp", -4001, 1.0)
    with pytest.raises(PatternError, match="tMOTccAmp"):
        p.events()


def test_redundant_edge_is_refused():
    p = _builder()
    p.pulse("tHamCamTrig", 10, 20)
    p.pulse("tHamCamTrig", 20, 20)
    with pytest.raises(PatternError, match="tHamCamTrig") as error:
        p.events()
    message = str(error.value)
    assert "pulse('tHamCamTrig', 20, 20)" in message and "tick 20" in message
    assert "pulse('tHamCamTrig', 10, 20)" in message and "tick 10" in message


def test_pulse_shorter_than_one_tick_is_refused():
    p = _builder()
    for duration in (0, -20):
        with pytest.raises(PatternError, match=rf"tHamCamTrig.*50 to {50 + duration}"):
            p.down_pulse("tHamCamTrig", 50, duration)


def test_float_time_zero_or_pattern_length_is_refused():
    p = _builder()
    with pytest.raises(TypeError, match="time_zero"):
        p.time_zero = 40e-3 / 10e-6
    with pytest.raises(TypeError, match="pattern_length"):
        p.pattern_length = 1000.0
    p.pattern_length = None


def test_add_channel_marks_driven_without_events():
    p = _builder()
    p.add_channel("tMOTccAmp")
    share = p.split()["Rb Sequencer"]
    assert share["driven"] == ["tMOTccAmp"]
    assert share["events"] == []
    json.dumps(share)


def test_polynomial_ramp_matches_motmaster():
    p = _builder(pattern_length=2000)
    weights = (1.0, -0.5, 1 / 6, -1 / 24)
    p.add_polynomial_ramp(
        "tMOTcc", 0, 1250, -0.30, upper=1.0, lower=-1.5, weights=weights
    )
    (ramp,) = p.events()
    values = ramp_values(ramp, ramp["start_value"])
    norm = sum(weights)
    for step in (0, 625, 1249):
        x = step / 1250
        expected = -0.30 * sum(w * x ** (n + 1) for n, w in enumerate(weights)) / norm
        assert values[step] == pytest.approx(expected)


def test_value_outside_channel_range_is_refused():
    p = _builder()
    p.add_analog_value("tMOTcc", 10, 10.0)
    p.add_analog_value("tMOTcc", 20, -10.0)
    p.events()
    p.add_linear_ramp("tMOTcc", 30, 5, 10.5)
    with pytest.raises(PatternError, match=r"tMOTcc.*30.*10\.5.*-10\.0 to 10\.0"):
        p.events()


COMPILE_CHANNELS = ChannelMap(
    [
        Channel("tMOTcc", "seq", "do", "PXI1Slot4", 14, None),
        Channel("tHamCamTrig", "seq", "do", "PXI1Slot4", 2, None),
        Channel("aoTrigger", "seq", "do", "PXI1Slot4", 0, None),
        Channel("tMOTccAmp", "seq", "ao", "PXI1Slot2", 5, (-10.0, 10.0)),
        Channel("tSpareAmp", "seq", "ao", "PXI1Slot2", 6, (-10.0, 10.0), 0.5),
    ]
)


def _compiled(build, time_zero=0, triggers=(), start_offset=0):
    p = PatternBuilder(COMPILE_CHANNELS)
    p.pattern_length = 1000
    p.time_zero = time_zero
    build(p)
    share = p.split()["seq"]
    buffers = card_buffers(share, COMPILE_CHANNELS, triggers, start_offset)
    return {buffer.board: buffer for buffer in buffers}


def test_digital_word_bits():
    def build(p):
        p.pulse("tMOTcc", 10, 10)
        p.add_edge("tHamCamTrig", 15, True)

    card = _compiled(build)["PXI1Slot4"]
    assert card.kind == "do"
    assert card.channels == [2, 14]
    assert card.data.dtype == np.uint32
    assert card.data.shape == (1000,)
    assert [int(card.data[tick]) for tick in (9, 10, 15, 20)] == [
        0,
        1 << 14,
        1 << 14 | 1 << 2,
        1 << 2,
    ]


def test_time_zero_shifts_every_card():
    def build(p):
        p.add_edge("tMOTcc", 0, True)
        p.add_analog_value("tMOTccAmp", 0, 1.5)

    cards = _compiled(build, time_zero=100)
    digital, analogue = cards["PXI1Slot4"].data, cards["PXI1Slot2"].data
    assert digital[99] == 0 and digital[100] == 1 << 14
    assert analogue[0, 99] == 0.0 and analogue[0, 100] == 1.5


def test_trigger_line_pulsed_at_hardware_start():
    cards = _compiled(
        lambda p: p.add_analog_value("tMOTccAmp", 0, 1.0), triggers=["aoTrigger"]
    )
    word = cards["PXI1Slot4"].data
    assert all(word[:10] == 1) and word[10] == 0


def test_trigger_line_the_share_drives_is_refused():
    with pytest.raises(PatternError, match="aoTrigger"):
        _compiled(lambda p: p.pulse("aoTrigger", 3, 5), triggers=["aoTrigger"])


def test_linear_ramp_steps_like_motmaster():
    def build(p):
        p.add_analog_value("tMOTccAmp", 5, 1.0)
        p.add_linear_ramp("tMOTccAmp", 10, 4, 2.0)

    values = _compiled(build)["PXI1Slot2"].data[0]
    assert values[4] == 0.0 and values[5] == 1.0 and values[9] == 1.0
    assert list(values[10:14]) == [1.25, 1.5, 1.75, 2.0]
    assert values[14] == 2.0 and values[-1] == 2.0


def test_polynomial_ramp_from_a_held_value_is_clamped():
    p = PatternBuilder(COMPILE_CHANNELS)
    p.pattern_length = 1000
    p.add_analog_value("tMOTccAmp", 0, 2.0)
    p.add_polynomial_ramp(
        "tMOTccAmp", 10, 20, 3.0, upper=2.5, lower=0.0, weights=(1.0, 0.0, 0.0, 0.0)
    )
    ramp = p.events()[1]
    # MOTMaster: final * (start + x) / (start + 1), x = 0, 0.1, ... 0.9, then clamped.
    expected = np.minimum(2.0 + np.arange(10) / 10, 2.5)
    assert ramp_values(ramp, ramp["start_value"]) == pytest.approx(expected)

    share = p.split()["seq"]
    (card,) = card_buffers(share, COMPILE_CHANNELS, ())
    values = card.data[0]
    assert values[9] == 2.0
    assert values[10:20] == pytest.approx(expected)
    assert values[20] == 2.5 and values[-1] == 2.5


def test_undriven_ao_channel_not_in_buffer():
    card = _compiled(lambda p: p.add_analog_value("tMOTccAmp", 0, 1.0))["PXI1Slot2"]
    assert card.kind == "ao"
    assert card.channels == [5]
    assert card.data.shape == (1, 1000)


def test_start_offset_shortens_and_shifts_buffers():
    def build(p):
        p.add_edge("tMOTcc", 50, True)
        p.add_analog_value("tMOTccAmp", 50, 1.0)

    cards = _compiled(build, start_offset=30)
    assert cards["PXI1Slot4"].data.shape == (970,)
    assert cards["PXI1Slot4"].data[19] == 0 and cards["PXI1Slot4"].data[20] != 0
    assert cards["PXI1Slot2"].data[0, 20] == 1.0


DDS_CHANNELS = ChannelMap(
    [Channel(f"DDS{n}", "CaF DDS", "dds", "", n - 1, None) for n in range(1, 5)]
)


def _dds_steps(build, time_zero=0):
    p = PatternBuilder(DDS_CHANNELS)
    p.pattern_length = 5000
    p.time_zero = time_zero
    build(p)
    return dds_steps(p.split()["CaF DDS"], clock_hz=100_000)


def test_steps_merge_channels_at_one_tick():
    def build(p):
        p.add_dds_value("DDS1", 0, 100.0, 0.5)
        p.add_dds_value("DDS3", 0, 80.0, 0.25)

    (step,) = _dds_steps(build)
    assert step.time_s == 0.0
    assert [state.freq for state in step.channels] == [100e6, 0.0, 80e6, 0.0]
    assert [state.amp for state in step.channels] == [0.5, 0.0, 0.25, 0.0]


def test_ramping_channel_carries_on_across_other_step():
    def build(p):
        p.add_dds_value("DDS1", 0, 100.0, 0.5, freq_slope=0.001)
        p.add_dds_value("DDS2", 1000, 90.0, 0.5)

    first, second = _dds_steps(build)
    assert first.channels[0].freq_slope == pytest.approx(1e6 * 1e5 * 0.001)
    assert second.time_s == pytest.approx(0.01)
    assert second.channels[0].freq == pytest.approx(101e6)
    assert second.channels[0].freq_slope == first.channels[0].freq_slope
    assert second.channels[1].freq == 90e6


def test_time_zero_offsets_steps():
    (step,) = _dds_steps(lambda p: p.add_dds_value("DDS1", 0, 100.0, 0.5), 4000)
    assert step.time_s == pytest.approx(0.04)


def test_dds_alias_outside_dds1_to_dds4_is_refused():
    share = {
        "time_zero": 0,
        "events": [
            {
                "kind": "dds",
                "alias": "DDS5",
                "t": 0,
                "freq": 1.0,
                "amp": 0.1,
                "freq_slope": 0.0,
                "amp_slope": 0.0,
            }
        ],
    }
    with pytest.raises(PatternError, match="DDS5"):
        dds_steps(share, 100_000)


TCL_BLOCK_START = 100


def _record(analogue_volts=(1.0, 1.5, 2.0)):
    """MOTMaster's record of a shot whose analogue cards start at the trigger, tick 100."""
    return {
        "digital": {
            "/PXI1Slot4": {
                "length": 1000,
                "edges": {
                    "14": [[10, 1], [20, 0]],
                    "2": [[15, 1]],
                    "0": [[TCL_BLOCK_START, 1], [TCL_BLOCK_START + 10, 0]],
                },
            }
        },
        "analog": {
            "/PXI1Slot2": {
                "length": 900,
                "channels": {
                    "tMOTccAmp": {
                        "ticks": [0, 10, 11],
                        "values": list(analogue_volts),
                        "volts": list(analogue_volts),
                    },
                    "tSpareAmp": {"ticks": [0], "values": [3.0], "volts": [3.0]},
                },
            }
        },
    }


def _equivalent_pattern():
    p = PatternBuilder(COMPILE_CHANNELS)
    p.pattern_length = 1000
    p.time_zero = TCL_BLOCK_START
    p.pulse("tMOTcc", 10 - TCL_BLOCK_START, 10)
    p.add_edge("tHamCamTrig", 15 - TCL_BLOCK_START, True)
    # Before the cards start, the last value, or the safe value.
    p.add_analog_value("tMOTccAmp", -TCL_BLOCK_START, 2.0)
    p.add_analog_value("tSpareAmp", -TCL_BLOCK_START, 0.5)
    p.add_analog_value("tMOTccAmp", 0, 1.0)
    p.add_linear_ramp("tMOTccAmp", 10, 2, 2.0)
    p.add_analog_value("tSpareAmp", 0, 3.0)
    return card_buffers(p.split()["seq"], COMPILE_CHANNELS, ["aoTrigger"])


def test_identical_patterns_compare_clean():
    ours = _equivalent_pattern()
    theirs = motmaster_buffers(_record(), COMPILE_CHANNELS, TCL_BLOCK_START)

    assert compare_buffers(ours, theirs, COMPILE_CHANNELS, ignore=["aoTrigger"]) == []

    triggers = compare_buffers(ours, theirs, COMPILE_CHANNELS)
    assert len(triggers) == 1 and "aoTrigger" in triggers[0] and "tick 0" in triggers[0]

    changed = motmaster_buffers(_record((1.0, 1.7, 2.0)), COMPILE_CHANNELS, 100)
    (line,) = compare_buffers(ours, changed, COMPILE_CHANNELS, ignore=["aoTrigger"])
    assert "tMOTccAmp" in line and "tick 110" in line and "1.7" in line

    unshifted = motmaster_buffers(_record(), COMPILE_CHANNELS)
    assert any(
        "tMOTccAmp" in line
        for line in compare_buffers(ours, unshifted, COMPILE_CHANNELS, ["aoTrigger"])
    )
