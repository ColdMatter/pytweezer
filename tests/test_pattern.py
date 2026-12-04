"""The Python pattern sequencer: channels read from the MOTMaster hardware file."""

import json

import pytest

from pytweezer.drivers.ni_hardware_file import parse_hardware_file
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
