"""CaF into the tweezers with MERGE.CaFTweezer, imaged on the HamCam and the CaFMOT Cam."""

from __future__ import annotations

import math

import numpy as np

from pytweezer.drivers.imagemX2 import ImagEMX2Camera
from pytweezer.drivers.orca_fusion import ORCAFusionCamera
from pytweezer.experiment import Choice, Device, Number
from pytweezer.experiment.motmaster import MotMaster, MotMasterExperiment
from pytweezer.experiments.rb_tweezer_imaging import hamcam_roi_argument, set_up_hamcam
from pytweezer.experiments.slm_tweezer_array import SlmArray

#: The Λ imaging light of CaFTweezer, sent from saved
#: parameters of the same names.
IMAGING_PARAMETERS = (
    "tLambdaImaging1Amp",
    "tLambdaImaging2Amp",
    "tLambdaImagingGlobalOffset",
    "tLambdaImagingRelativeOffset",
)


class CaFTweezerImaging:
    """The SLM array and the two cameras of the CaF-into-tweezers experiments.

    A mixin, first among the bases of an experiment that is also an
    :class:`~pytweezer.experiments.slm_tweezer_array.SlmArray`. ``prepare``
    reads the SLM settings and sets up the HamCam and the CaFMOT Cam on their
    external triggers; ``finish`` records the arrays written and leaves both
    cameras live. Each point records ``hamcam_image`` and ``cafmot_image`` with
    their sums ``hamcam_counts`` and ``cafmot_counts`` (see :meth:`record_frame`).

    The mask is written before the first point and again whenever an SLM
    argument changes, so the array and the Fresnel lens can be scanned; each
    write waits ``slm_settle_time``. Every point records the quality of the
    mask on the SLM (``uniformity``, ``min_max_ratio``, ``mse``).

    The ``site_*`` arguments are where the CaF imaging puts the array on the
    HamCam: the blaze spot's sensor pixel, and the scale and rotation from
    focal-plane µm to pixels, with x mirrored as in
    :func:`~pytweezer.analysis.trap_sites.geometry_to_pixels`. They are separate
    from the Rb ``trap_*`` calibration because the CaF imaging differs. The
    run does not use them; the ``caf_tweezer_sites`` analysis places the sites
    with them, the ROI origin and binning the camera set (``hamcam_roi_origin``,
    ``(x0, y0)``, and ``hamcam_binning``) and each point's array arguments.
    """

    analyses = (
        "caf_tweezer_sites",
        "caf_tweezer_histogram",
        "caf_tweezer_photon_histogram",
    )

    hamcam: ImagEMX2Camera = Device("Rb HamCam")
    cafmot_cam: ORCAFusionCamera = Device("CaFMOT Cam")

    slm_settle_time = Number(1, unit="s", min=0, group="Array")
    hamcam_gain = Number(
        600,
        min=0,
        group="Camera",
        tooltip="EM-gain sensitivity of the HamCam, set once before the first point",
        scannable=False,
    )
    hamcam_roi_x0 = hamcam_roi_argument(164, size=False)
    hamcam_roi_width = hamcam_roi_argument(75, size=True)
    hamcam_roi_y0 = hamcam_roi_argument(264, size=False)
    hamcam_roi_height = hamcam_roi_argument(75, size=True)
    hamcam_binning = Choice(
        ["1", "2", "4"],
        group="Camera",
        tooltip="Sensor pixels binned together along each side of a HamCam pixel; "
        "the ROI stays in unbinned sensor pixels",
        scannable=False,
    )

    site_centre_x = Number(
        saved="caf_hamcam_centre_x",
        unit="px",
        group="Sites",
        tooltip="Sensor x pixel of the blaze spot on the HamCam, for the analysis",
        scannable=False,
    )
    site_centre_y = Number(
        saved="caf_hamcam_centre_y",
        unit="px",
        group="Sites",
        tooltip="Sensor y pixel of the blaze spot on the HamCam, for the analysis",
        scannable=False,
    )
    site_scale = Number(
        saved="caf_hamcam_px_per_m",
        unit="px/µm",
        scale=1e6,
        min=0,
        group="Sites",
        tooltip="HamCam pixels per µm in the focal plane, for the analysis",
        scannable=False,
    )
    site_angle = Number(
        saved="caf_hamcam_angle",
        unit="deg",
        scale=math.pi / 180,
        group="Sites",
        tooltip="Rotation of the focal plane on the HamCam, for the analysis",
        scannable=False,
    )

    def prepare(self) -> None:
        super().prepare()
        self.read_slm_settings()
        roi_origin = set_up_hamcam(
            self.hamcam,
            self.hamcam_gain,
            (
                self.hamcam_roi_x0,
                self.hamcam_roi_width,
                self.hamcam_roi_y0,
                self.hamcam_roi_height,
            ),
            binning=int(self.hamcam_binning),
        )
        self.hamcam_roi_origin = roi_origin
        self.record("hamcam_roi_origin", np.array(roi_origin), unit="px")
        binning, _ = self.hamcam.frame_geometry()
        self.hamcam_frame_binning = int(binning)
        self.record("hamcam_binning", self.hamcam_frame_binning)
        readout_speed = self.hamcam.get_readout_speed()
        if readout_speed is not None:
            self.record("hamcam_readout_speed", int(readout_speed))
        self.set_up_cafmot_cam()

    def finish(self) -> None:
        try:
            self.record_slm_arrays()
        finally:
            try:
                self.restore_cameras()
            finally:
                super().finish()

    def restore_cameras(self) -> None:
        """Leave both cameras live, broadcasting untagged frames."""
        try:
            self.hamcam.start_live()  # does nothing unless a failure left it stopped
            self.hamcam.end_shots()
        finally:
            self.cafmot_cam.start_live()
            self.cafmot_cam.end_shots()

    def set_up_cafmot_cam(self) -> None:
        """Expose the CaFMOT Cam on its external trigger, live."""
        self.cafmot_cam.stop_live()
        self.cafmot_cam.set_trigger_source("ext")
        self.cafmot_cam.start_live()

    def record_frame(self, camera: str, frames) -> None:
        image = np.asarray(frames)[0]
        self.record(f"{camera}_image", image)
        self.record(f"{camera}_counts", float(image.sum(dtype=float)), unit="counts")


class MergeCaFTweezer(CaFTweezerImaging, SlmArray, MotMasterExperiment):
    """Put the tweezer array on the SLM, run MERGE.CaFTweezer linked, and image each shot.

    The script runs on the CaF MOTMaster in linked mode, driving RbTweezer too,
    at its own parameter values; scan any of them by name. Its ``tHamCamTrig``
    and ``tMOTCamTrig`` pulses each take one frame, recorded as
    :class:`CaFTweezerImaging` says.
    """

    caf = MotMaster("CaF MotMaster", script="MERGE.CaFTweezer", linked=True)

    def run_point(self) -> None:
        self.update_slm_array(self.slm_settle_time)
        hamcam_mark = self.hamcam.start_shot({"rid": self.rid})
        cafmot_mark = self.cafmot_cam.start_shot({"rid": self.rid})
        self.run_motmaster_sequence()
        self.record_frame("hamcam", self.hamcam.wait_frames(hamcam_mark, 1))
        self.record_frame("cafmot", self.cafmot_cam.wait_frames(cafmot_mark, 1))


class MergeCaFTweezerHamCamBackground(MergeCaFTweezer):
    """:class:`MergeCaFTweezer` with a HamCam background frame in every shot.

    CaFTweezer fires the HamCam a second time,
    ``HamCamBackgroundGap`` (10 us ticks, scannable by name) after the first
    frame ends. That frame is recorded as ``hamcam_background``, and
    ``hamcam_signal_counts`` is the summed image minus the summed background.
    The Λ imaging light is sent from the saved :data:`IMAGING_PARAMETERS`.
    """

    caf = MotMaster(
        "CaF MotMaster",
        script="CaFTweezer",
        linked=True,
        saved=IMAGING_PARAMETERS,
    )

    def run_point(self) -> None:
        self.update_slm_array(self.slm_settle_time)
        hamcam_mark = self.hamcam.start_shot({"rid": self.rid})
        cafmot_mark = self.cafmot_cam.start_shot({"rid": self.rid})
        self.run_motmaster_sequence()
        image, background = np.asarray(self.hamcam.wait_frames(hamcam_mark, 2))
        self.record("hamcam_image", image)
        self.record("hamcam_background", background)
        self.record(
            "hamcam_signal_counts",
            float(image.sum(dtype=float) - background.sum(dtype=float)),
            unit="counts",
        )
        self.record_frame("cafmot", self.cafmot_cam.wait_frames(cafmot_mark, 1))


class MergeCaFTweezerThreeShot(MergeCaFTweezer):
    """:class:`MergeCaFTweezer` with three HamCam frames in every shot.

    CaFTweezer fires the HamCam during Λ loading, at the
    tweezer image and for a background, recorded as ``loading_image``,
    ``imaging_image`` and ``background``. ``loading_signal`` and
    ``imaging_signal`` are each summed image minus the summed background.
    The Λ imaging light is sent from the saved :data:`IMAGING_PARAMETERS`.
    """

    caf = MotMaster(
        "CaF MotMaster",
        script="CaFTweezer",
        linked=True,
        saved=IMAGING_PARAMETERS,
    )

    def run_point(self) -> None:
        self.update_slm_array(self.slm_settle_time)
        hamcam_mark = self.hamcam.start_shot({"rid": self.rid})
        cafmot_mark = self.cafmot_cam.start_shot({"rid": self.rid})
        self.run_motmaster_sequence()
        lambda_loading, lambda_imaging, background = np.asarray(
            self.hamcam.wait_frames(hamcam_mark, 3)
        )
        self.record("loading_image", lambda_loading)
        self.record("imaging_image", lambda_imaging)
        self.record("background", background)
        self.record(
            "loading_signal",
            float(lambda_loading.sum(dtype=float) - background.sum(dtype=float)),
            unit="counts",
        )
        self.record(
            "imaging_signal",
            float(lambda_imaging.sum(dtype=float) - background.sum(dtype=float)),
            unit="counts",
        )
        self.record_frame("cafmot", self.cafmot_cam.wait_frames(cafmot_mark, 1))
