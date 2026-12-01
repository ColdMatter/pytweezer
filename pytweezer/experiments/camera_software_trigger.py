"""Take frames on a camera by software trigger, with no MOTMaster sequence.

The experiments put the camera in software trigger mode and set its exposure
time, then put it back as they found it; every other setting (ROI, binning,
gain, ...) is whatever its applet left.
"""

import time

import numpy as np

from pytweezer.analysis.frame_statistics import frame_statistics
from pytweezer.drivers.hamamatsu import HamamatsuCamera
from pytweezer.drivers.imagemX2 import ImagEMX2Camera
from pytweezer.drivers.orca_fusion import ORCAFusionCamera
from pytweezer.drivers.orca_r2 import ORCAR2Camera
from pytweezer.experiment import Device, Experiment, Integer, Number

#: A software trigger starts an exposure of the set time; in ``"level"`` mode
#: the exposure would wait for a trigger pulse's width, which software has not.
SOFTWARE_TRIGGER_MODE = {"exposure_mode": "edge", "trigger_source": "software"}
#: What the task changes and ``finish`` puts back. ``apply_controls`` sets them
#: in an order where setting the exposure mode cannot undo the polarity.
RESTORED_CONTROLS = ("exposure", "exposure_mode", "trigger_source", "trigger_polarity")


class SoftwareTriggeredFrames:
    """Each point software-triggers the camera ``frames`` times and records the
    frames as ``images``, with each frame's ``mean``, ``min``, ``max`` and ``std``.

    For the task the camera is in software trigger mode: each software trigger
    starts one exposure of ``exposure_time`` (DCAM's edge exposure mode). It is
    off live mode, because live mode's software-trigger pacer would fire
    triggers of its own, so its applet shows nothing meanwhile. ``finish`` puts
    back the trigger mode, exposure time and live mode the camera had.

    Mixed into one experiment per camera, which declares ``camera``.
    """

    frames = Integer(
        10,
        min=1,
        scannable=False,
        tooltip="Software triggers per point, one frame each",
    )
    wait_time = Number(
        0.0,
        min=0,
        unit="ms",
        scale=1e-3,
        tooltip="Wait after each frame arrives before sending the next trigger",
    )
    exposure_time = Number(10e-3, min=1e-6, unit="ms", scale=1e-3)

    camera: HamamatsuCamera
    #: The camera's state before the task, which ``finish`` puts back.
    camera_before: dict | None = None

    def prepare(self) -> None:
        self.camera_before = self.read_camera_state()
        self.camera.stop_live()
        self.camera.apply_controls(SOFTWARE_TRIGGER_MODE)

    def run_point(self) -> None:
        self.camera.set_exposure_time(self.exposure_time)
        frames = self.take_frames()
        self.record("images", frames, unit="counts")
        for name, values in frame_statistics(frames).items():
            self.record(name, values, unit="counts")

    def finish(self) -> None:
        if self.camera_before is not None:
            self.restore_camera_state(self.camera_before)

    def read_camera_state(self) -> dict:
        controls = {
            control["name"]: control["value"] for control in self.camera.read_controls()
        }
        return {
            "controls": {name: controls[name] for name in RESTORED_CONTROLS},
            "live": self.camera.is_live(),
        }

    def take_frames(self) -> np.ndarray:
        """Trigger, wait for that frame, wait ``wait_time``; ``frames`` times."""
        self.camera.arm(buffer_frames=self.frames)
        frames = []
        try:
            for index in range(self.frames):
                if index:
                    time.sleep(self.wait_time)
                self.camera.trigger()
                frames.append(self.camera.wait_frames(index, 1)[0])
        finally:
            self.camera.stop_acquisition()
        return np.stack(frames)

    def restore_camera_state(self, state: dict) -> None:
        self.camera.stop_live()
        self.camera.apply_controls(state["controls"])
        if state["live"]:
            self.camera.start_live()


class RbHamCamSoftwareTrigger(SoftwareTriggeredFrames, Experiment):
    """Software-triggered frames on the Rb HamCam (ImagEM X2)."""

    camera: ImagEMX2Camera = Device("Rb HamCam")


class ORCASoftwareTrigger(SoftwareTriggeredFrames, Experiment):
    """Software-triggered frames on the ORCA (ORCA-R2)."""

    camera: ORCAR2Camera = Device("ORCA")


class CaFMOTCamSoftwareTrigger(SoftwareTriggeredFrames, Experiment):
    """Software-triggered frames on the CaFMOT Cam (ORCA-Fusion BT)."""

    camera: ORCAFusionCamera = Device("CaFMOT Cam")
