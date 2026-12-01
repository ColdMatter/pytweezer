import numpy as np
import pytest

from pytweezer.drivers.imagemX2 import SimulatedImagEMX2Camera
from pytweezer.experiment import ListAxis, Scan, run_local
from pytweezer.experiment.introspect import runnable_experiments
from pytweezer.experiments import camera_software_trigger
from pytweezer.experiments.camera_software_trigger import RbHamCamSoftwareTrigger
from pytweezer.servers import device_server

CAMERAS: list["LiveCamera"] = []


#: How the lab's Hamamatsu cameras are left: the trigger pulse's width sets the exposure.
APPLET_SETTINGS = {
    "exposure": 20e-3,
    "exposure_mode": "level",
    "trigger_source": "ext",
    "trigger_polarity": "fall",
}


class LiveCamera(SimulatedImagEMX2Camera):
    """A HamCam its applet left live on :data:`APPLET_SETTINGS`, noting its
    exposure mode, trigger source and exposure at each software trigger."""

    def __init__(self):
        super().__init__()
        self.apply_controls(APPLET_SETTINGS)
        self.start_live()
        self.triggers: list[tuple[str, str, float]] = []
        CAMERAS.append(self)

    def trigger(self):
        self.triggers.append(
            tuple(
                self._kept[name]
                for name in ("exposure_mode", "trigger_source", "exposure")
            )
        )
        super().trigger()


@pytest.fixture
def camera(monkeypatch):
    devices = {"Rb HamCam": {"sim_class": f"{__name__}:LiveCamera"}}
    monkeypatch.setattr(device_server, "get_config", lambda: {"Devices": devices})
    CAMERAS.clear()
    yield lambda: CAMERAS[0]
    for live_camera in CAMERAS:
        live_camera.close()


def test_one_experiment_per_camera_is_listed():
    names = {cls.__name__ for cls in runnable_experiments(camera_software_trigger)}
    assert names == {
        "RbHamCamSoftwareTrigger",
        "ORCASoftwareTrigger",
        "CaFMOTCamSoftwareTrigger",
    }


def test_each_point_records_its_frames_and_their_statistics(camera):
    measurement = run_local(
        RbHamCamSoftwareTrigger, Scan(repetitions=2), simulate=True, frames=3
    )
    assert measurement.status == "completed", measurement.attrs["error"]
    images = measurement.results["images"].astype(float)
    assert images.shape[:2] == (2, 3)
    pixels = (2, 3)
    np.testing.assert_allclose(measurement.results["mean"], images.mean(axis=pixels))
    np.testing.assert_array_equal(measurement.results["min"], images.min(axis=pixels))
    np.testing.assert_array_equal(measurement.results["max"], images.max(axis=pixels))
    np.testing.assert_allclose(measurement.results["std"], images.std(axis=pixels))


def test_frames_are_taken_in_software_trigger_mode_at_each_points_exposure(camera):
    scan = Scan(axes=[ListAxis(argument="exposure_time", values=[1e-3, 2e-3])])
    measurement = run_local(RbHamCamSoftwareTrigger, scan, simulate=True, frames=2)
    assert measurement.status == "completed", measurement.attrs["error"]
    assert camera().triggers == [
        ("edge", "software", 1e-3),
        ("edge", "software", 1e-3),
        ("edge", "software", 2e-3),
        ("edge", "software", 2e-3),
    ]


def test_finish_puts_back_the_cameras_trigger_mode_and_exposure(camera):
    measurement = run_local(RbHamCamSoftwareTrigger, simulate=True, exposure_time=1e-3)
    assert measurement.status == "completed", measurement.attrs["error"]
    controls = {c["name"]: c["value"] for c in camera().read_controls()}
    assert {name: controls[name] for name in APPLET_SETTINGS} == APPLET_SETTINGS


def test_finish_puts_a_live_camera_back_live(camera):
    measurement = run_local(RbHamCamSoftwareTrigger, simulate=True)
    assert measurement.status == "completed", measurement.attrs["error"]
    assert camera().is_live()
