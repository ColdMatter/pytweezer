"""Run the Rb tweezer-loading pattern and image the tweezers twice on the HamCam."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pytweezer.drivers.imagemX2 import ImagEMX2Camera
from pytweezer.experiment.arguments import Bool, Device, Number
from pytweezer.experiments.rb_tweezer_imaging import (
    RbTweezerImaging,
    hamcam_roi_argument,
)
from pytweezer.experiments.rb_tweezer_sequence import RbTweezerSequence

if TYPE_CHECKING:
    # Imports cupy where it is installed, so only for the annotation.
    from pytweezer.coordinators.rearrangement import Rearrangement


class LoadTweezersSequenced(RbTweezerImaging, RbTweezerSequence):
    """Run the Rb tweezer-loading sequence and image the tweezers twice per point.

    Each shot takes two frames on ``hamcam``, exposed by the trigger pulse, with
    EM gain on and ``hamcam_gain`` as its sensitivity. It records what
    :class:`~pytweezer.experiments.load_tweezers.LoadTweezers` records, from
    the same saved trap sites.
    """

    analyses = ("tweezer_histogram", "tweezer_photon_histogram")

    hamcam: ImagEMX2Camera = Device("Rb HamCam")
    rig: Rearrangement = Device("Rb Rearrangement Rig")

    hamcam_gain = Number(
        600,
        min=0,
        group="Camera",
        tooltip="EM-gain sensitivity of the HamCam, set once before the first point",
        scannable=False,
    )
    hamcam_roi_x0 = hamcam_roi_argument(110, size=False)
    hamcam_roi_width = hamcam_roi_argument(256, size=True)
    hamcam_roi_y0 = hamcam_roi_argument(220, size=False)
    hamcam_roi_height = hamcam_roi_argument(256, size=True)
    save_raw_images = Bool(
        True,
        group="Camera",
        tooltip="record the camera frames; without them only each site's "
        "occupancy and counts are kept",
    )
    save_tweezer_counts = Bool(
        True,
        group="Camera",
        tooltip="record the sum of the raw pixel values in each site's window, "
        "beside its occupancy",
    )

    def prepare(self) -> None:
        super().prepare()
        self.set_up_hamcam()
        self.read_trap_sites()

    def run_point(self) -> None:
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_pattern()
        frames = np.asarray(self.hamcam.wait_frames(mark, 2))
        self.record_data(frames)

    def finish(self) -> None:
        try:
            self.hamcam.start_live()  # does nothing unless a failure left it stopped
            self.hamcam.end_shots()

        finally:
            super().finish()
