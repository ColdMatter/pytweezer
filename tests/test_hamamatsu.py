import contextlib
import subprocess
from typing import ClassVar

import pytest
from pylablib.devices.DCAM.DCAM import DCAMCamera
from pylablib.devices.DCAM.dcamprop_defs import DCAMPROPMODEVALUE

from pytweezer.drivers import hamamatsu

CAMERAS = [
    {"index": 0, "model": "C10600-10B (ORCA-R2)", "serial_number": "280187"},
    {"index": 1, "model": "C9100-23B", "serial_number": "000407"},
]


@pytest.fixture(autouse=True)
def connected_cameras(monkeypatch):
    monkeypatch.setattr(hamamatsu, "list_dcam_cameras", lambda: CAMERAS)


@pytest.mark.parametrize("serial", ["000407", "S/N: 000407"])
def test_selects_by_serial_regardless_of_model(serial):
    assert hamamatsu.find_dcam_index(serial, "C10600") == 1


def test_falls_back_to_model_without_serial():
    assert hamamatsu.find_dcam_index(None, "C9100") == 1
    assert hamamatsu.find_dcam_index(None, "C10600") == 0


def test_missing_serial_raises():
    with pytest.raises(RuntimeError, match="serial number 123456"):
        hamamatsu.find_dcam_index("123456", "C9100")


def test_ambiguous_model_raises(monkeypatch):
    monkeypatch.setattr(
        hamamatsu,
        "list_dcam_cameras",
        lambda: CAMERAS + [{"index": 2, "model": "C9100-23B", "serial_number": "1"}],
    )
    with pytest.raises(RuntimeError, match="found 2"):
        hamamatsu.find_dcam_index(None, "C9100")


class _FakeDCAMCamera:
    serials: ClassVar[dict[int, str]] = {0: "S/N: 280187", 1: "S/N: 000407"}

    def __init__(self, index):
        self.serial_number = self.serials[index]
        self.closed = False

    def get_device_info(self):
        return type("Info", (), {"serial_number": self.serial_number})

    def close(self):
        self.closed = True


@pytest.fixture
def fake_dcam(monkeypatch):
    monkeypatch.setattr(hamamatsu, "DCAMCamera", _FakeDCAMCamera)
    monkeypatch.setattr(hamamatsu, "_dcam_session", contextlib.nullcontext)
    monkeypatch.setattr(hamamatsu, "_probe_dcam_library", lambda: None)


def test_open_returns_the_requested_camera(fake_dcam):
    assert hamamatsu.open_dcam_camera("000407", "C9100").serial_number.endswith(
        "000407"
    )


def test_open_rejects_a_camera_with_the_wrong_serial(fake_dcam, monkeypatch):
    monkeypatch.setattr(_FakeDCAMCamera, "serials", {1: "S/N: 280187"})
    with pytest.raises(RuntimeError, match="expected 000407"):
        hamamatsu.open_dcam_camera("000407", "C9100")


def test_open_reports_a_crashing_dcam_library_instead_of_dying(monkeypatch):
    monkeypatch.setattr(
        hamamatsu.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, -1073740286, stdout="", stderr=""
        ),
    )
    monkeypatch.setattr(hamamatsu, "_dcam_session", pytest.fail)
    with pytest.raises(RuntimeError, match="0xc0000602"):
        hamamatsu.open_dcam_camera("000407", "C9100")


class RecordingDCAM:
    def __init__(self):
        self.calls = []

    def pausing_acquisition(self, **kwargs):
        return contextlib.nullcontext()

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, *args, *kwargs.items()))

        return call


@pytest.mark.parametrize(
    ("mode", "calls"),
    [
        ("internal", [("set_trigger_mode", "int")]),
        (
            "edge",
            [
                ("set_trigger_mode", "ext"),
                ("set_attribute_value", "trigger_active", 1),
                ("setup_ext_trigger", ("invert", True)),
            ],
        ),
        (
            "level",
            [
                ("set_trigger_mode", "ext"),
                ("set_attribute_value", "trigger_active", 2),
                ("setup_ext_trigger", ("invert", True)),
            ],
        ),
    ],
)
def test_dcam_exposure_mode_sets_the_trigger_activation(mode, calls):
    backend = RecordingDCAM()
    hamamatsu.set_dcam_exposure_mode(backend, mode)
    assert backend.calls == calls


class TriggerRegisters:
    """DCAM's trigger polarity register, written and read by pylablib's own methods."""

    setup_ext_trigger = DCAMCamera.setup_ext_trigger
    get_ext_trigger_parameters = DCAMCamera.get_ext_trigger_parameters

    def __init__(self):
        self.cav = {"TRIGGER POLARITY": None}

    def pausing_acquisition(self, **kwargs):
        return contextlib.nullcontext()

    def set_attribute_value(self, name, value, error_on_missing=True):
        pass

    def get_attribute_value(self, name, default=None):
        return {"trigger_active": 2}.get(name, default)

    def set_trigger_mode(self, mode):
        pass

    def get_trigger_mode(self):
        return "ext"


DCAM_POLARITY = {
    "rise": DCAMPROPMODEVALUE.DCAMPROP_TRIGGERPOLARITY__POSITIVE,
    "fall": DCAMPROPMODEVALUE.DCAMPROP_TRIGGERPOLARITY__NEGATIVE,
}


@pytest.mark.parametrize("polarity", ["rise", "fall"])
def test_trigger_polarity_sets_dcams_polarity_of_that_name(polarity):
    registers = TriggerRegisters()
    hamamatsu.set_dcam_trigger_polarity(registers, polarity)
    assert registers.cav["TRIGGER POLARITY"] == DCAM_POLARITY[polarity]


@pytest.mark.parametrize("polarity", ["rise", "fall"])
def test_trigger_polarity_reads_back_dcams_polarity(polarity):
    registers = TriggerRegisters()
    registers.cav["TRIGGER POLARITY"] = DCAM_POLARITY[polarity]
    assert hamamatsu.dcam_trigger_controls(registers)["trigger_polarity"] == polarity


@pytest.mark.parametrize("mode", ["edge", "level"])
def test_external_exposure_modes_trigger_on_the_rising_edge(mode):
    registers = TriggerRegisters()
    hamamatsu.set_dcam_exposure_mode(registers, mode)
    assert registers.cav["TRIGGER POLARITY"] == DCAM_POLARITY["rise"]
