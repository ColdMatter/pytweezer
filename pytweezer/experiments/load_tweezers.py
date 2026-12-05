"""Load the Rb tweezers at the saved sequence parameters and image them twice on the HamCam."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pytweezer.analysis.cloud_fit import SPECIES_MASS_AMU, fit_frames
from pytweezer.drivers.imagemX2 import ImagEMX2Camera
from pytweezer.experiment.arguments import Bool, Device, Number
from pytweezer.experiment.motmaster import MotMaster, MotMasterExperiment
from pytweezer.experiments.rb_tweezer_imaging import (
    RbTweezerImaging,
    hamcam_roi_argument,
)
from pytweezer.experiments.slm_tweezer_array import SlmArray
from pytweezer.servers.device_client import get_device_config

if TYPE_CHECKING:
    # Imports cupy where it is installed, so only for the annotation.
    from pytweezer.coordinators.rearrangement import Rearrangement

_SAVED_UNDER_OWN_NAME = (
    "tMOTLoadRepVCO",
    "tMOTLoadCoolVCO",
    "tMOTLoadRepVVA",
    "tMOTLoadCoolVVA",
    "tMolCoolVCO1",
    "tMolRepVCO1",
    "tMolCoolVVA1",
    "tMolRepVVA1",
    "tMolCoolVCO2",
    "tMolRepVCO2",
    "tMolCoolVVA2",
    "tMolRepVVA2",
    "tMOTShimXccValue",
    "tMOTShimYccValue",
    "tMOTShimZccValue",
    "tMolassesShimXccValue",
    "tMolassesShimYccValue",
    "tMolassesShimZccValue",
)


class LoadTweezers(RbTweezerImaging, MotMasterExperiment):
    """Run the Rb tweezer-loading sequence and image the tweezers twice per point.

    Every shot runs the sequence at the saved parameters ``rb`` binds
    (``LoadTweezers.rb.saved``); a script parameter set in the form wins over
    its saved value, and the values used are recorded as ``saved_sequence``.
    With ``use_motmaster_parameter_overrides`` off it sends none of them, so the
    script's own values run; the trap sites are still the saved ones.

    Each shot takes two frames on ``hamcam``, exposed by the trigger pulse,
    with EM gain on and ``hamcam_gain`` as its sensitivity. The HamCam stays
    live, during the task and after it: its live mode broadcasts each shot's
    frames, tagged with the task's ``rid`` and their ``index`` in the shot. Binning is fixed at
    1, because the trap sites are saved in sensor pixels; the ROI cannot be
    scanned, because the sites are placed in the ROI set at :meth:`prepare`.

    ``signal_counts`` is the summed first frame minus the summed second.
    :meth:`prepare` also loads the accepted trap sites (see
    :meth:`get_trap_site_positions`) and records them in this ROI's pixels as
    ``trap_sites``, with the ``trap_window_size``, ``trap_feature_size`` and
    occupancy ``threshold`` they are scored with. With them, each point records
    whether each site was occupied in each frame (``first_occupied``,
    ``second_occupied``: its top-hat filtered photons above the threshold), the
    fraction of sites occupied in the first frame (``loading``), the fraction
    of those still occupied in the second (``survival``, NaN if none were) and,
    with ``save_tweezer_counts``, the sum of the camera's raw pixel values in
    its window (``first_counts``, ``second_counts``). The frames themselves
    (``hamcam_images``, ``(2, H, W)`` per point) are recorded only with
    ``save_raw_images``, which needs no sites.
    """

    rb = MotMaster(
        "Rb MotMaster",
        script="RbTweezerBasic2026_2",
        saved=(
            *_SAVED_UNDER_OWN_NAME,
            {
                "tImgCoolVCO1": "tImgCoolVCO",
                "tImgCoolVCO2": "tImgCoolVCO",
                "tImgCoolVVA1": "tImgCoolVVA",
                "tImgCoolVVA2": "tImgCoolVVA",
            },
        ),
    )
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
        self.run_motmaster_sequence()
        frames = np.asarray(self.hamcam.wait_frames(mark, 2))
        self.record_data(frames)

    def finish(self) -> None:
        try:
            self.hamcam.start_live()  # does nothing unless a failure left it stopped
            self.hamcam.end_shots()

        finally:
            super().finish()


class LoadTweezersSlmArray(SlmArray, LoadTweezers):
    """:class:`LoadTweezers` that puts the tweezer array on the SLM first.

    The mask is written before the first point and again whenever an SLM
    argument changes, so the array and the Fresnel lens can be scanned; each
    write waits ``slm_settle_time``. Every point also records the quality of
    the mask on the SLM (``uniformity``, ``min_max_ratio``, ``mse``).

    The trap sites are checked against the array the rig had before this task
    wrote its own, and are the ones fitted by the last accepted
    ``FindTrapSites``: after changing the array, run that again.
    """

    slm_settle_time = Number(1, unit="s", min=0, group="Array")

    def prepare(self) -> None:
        super().prepare()
        self.read_slm_settings()

    def run_point(self) -> None:
        self.update_slm_array(self.slm_settle_time)
        super().run_point()

    def finish(self) -> None:
        try:
            self.record_slm_arrays()
        finally:
            super().finish()


class LoadTweezersNImages(LoadTweezers):
    """Load the tweezers and image them ``n_images`` times per point."""

    rb = MotMaster(
        "Rb MotMaster",
        script="RbTweezerBasic2026_multiple_images",
    )

    def run_point(self) -> None:
        # The live mode broadcasts the frames; nothing is recorded.
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_motmaster_sequence()
        self.hamcam.wait_frames(mark, 1)


class LoadTweezersMOTImage(LoadTweezers):
    """:class:`LoadTweezers` that also fits the Rb MOT imaged on the ORCA.

    The ORCA takes one frame in the same MOTMaster run as the HamCam's two, so
    each point is still one shot. A Gaussian fit to it is recorded as
    ``orca_<field>`` for every field of
    :data:`~pytweezer.analysis.cloud_fit.FIELDS` and ``orca_<field>_error`` for
    each of :data:`~pytweezer.analysis.cloud_fit.ERROR_FIELDS`, with no
    background subtracted: in metres when the ORCA's CONFIG entry gives
    ``object_pixel_m``, in pixels otherwise, and NaN where the fit found
    nothing. The frame itself is recorded as ``orca_mean_image`` only with
    ``save_mean_image``. The Rb mass is recorded as ``cloud_mass_amu``.
    """

    analyses = (*LoadTweezers.analyses, "cloud_fit", "cloud_temperature")

    orca = Device("ORCA")

    save_mean_image = Bool(
        True,
        group="Camera",
        tooltip="record the ORCA's frame, beside the fit to it",
    )

    def prepare(self) -> None:
        super().prepare()
        self.orca.stop_live()
        self.orca.set_trigger_source("ext")
        self.orca.start_live()
        self.record("cloud_mass_amu", SPECIES_MASS_AMU["Rb"], unit="u")

    def run_point(self) -> None:
        orca_mark = self.orca.start_shot({"rid": self.rid})
        super().run_point()
        self.record_cloud_fit(np.asarray(self.orca.wait_frames(orca_mark, 1)))

    def finish(self) -> None:
        try:
            self.orca.start_live()  # does nothing unless a failure left it stopped
            self.orca.end_shots()
        finally:
            super().finish()

    def record_cloud_fit(self, frames: np.ndarray) -> None:
        """Fit the mean of the ORCA's ``frames`` and record the cloud as ``orca_*``."""
        pixel_m = get_device_config("ORCA").get("object_pixel_m")
        # Read from the camera, which may have been set up outside this experiment.
        binning, (x0, y0) = self.orca.frame_geometry()
        resolution = None if pixel_m is None else (pixel_m * binning,) * 2
        values, mean_image = fit_frames(
            frames, None, resolution, (x0 / binning, y0 / binning)
        )
        length = "px" if resolution is None else "m"
        for field, value in values.items():
            quantity = field.removesuffix("_error")
            unit = {"angle": "rad", "amplitude": "counts", "offset": "counts"}.get(
                quantity, "counts" if quantity == "integral" else length
            )
            self.record(f"orca_{field}", value, unit=unit)
        if self.save_mean_image:
            self.record("orca_mean_image", mean_image, unit="counts")
