"""The Python pattern sequencer: channels read from the MOTMaster hardware file."""

import json

import pytest

from pytweezer.drivers.ni_hardware_file import parse_hardware_file
from pytweezer.pattern.builder import PatternBuilder, ramp_values
from pytweezer.pattern.channels import (
    Channel,
    ChannelMap,
    PatternError,
    sequencer_channels,
)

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
