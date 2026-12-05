"""The HamCam and trap-site half of the Rb tweezer experiments, shared by those that run MOTMaster and those that run patterns."""

from __future__ import annotations

import numpy as np

from pytweezer.analysis.array_loading import TrapSites
from pytweezer.analysis.trap_sites import same_geometry, to_roi
from pytweezer.drivers.imagemX2 import ImagEMX2Camera
from pytweezer.experiment.arguments import Integer
from pytweezer.experiment.client import get_saved_parameters
from pytweezer.logging_utils import get_logger

logger = get_logger(__name__)

#: The saved parameters a trap-site fit is accepted into.
TRAP_SITE_KEYS = (
    "trap_sites",
    "trap_threshold",
    "trap_window_size",
    "trap_feature_size",
    "trap_geometry",
)


def hamcam_roi_argument(default: int, *, size: bool) -> Integer:
    return Integer(
        default,
        min=1 if size else 0,
        unit="px",
        group="Camera",
        tooltip="Unbinned sensor pixels; the trap sites are placed in the ROI set "
        "before the first point, so it cannot be scanned",
        scannable=False,
    )


def set_up_hamcam(
    hamcam: ImagEMX2Camera,
    gain: float,
    roi: tuple[int, int, int, int],
    binning: int = 1,
) -> tuple[int, int]:
    """Put the HamCam in external exposure with EM gain, ``binning`` and ``roi`` (x0, width, y0, height), live.

    Returns:
        The ROI's origin ``(x0, y0)`` as the camera set it, which may be rounded.
    """
    hamcam.stop_live()
    hamcam.set_binning(binning)
    origin = tuple(hamcam.set_roi(*roi))
    hamcam.set_trigger_source("ext")
    hamcam.set_external_exposure_mode()
    hamcam.enable_em_gain(True)
    hamcam.enable_direct_em_gain(True)
    hamcam.set_gain(gain)
    hamcam.start_live()
    return origin


class RbTweezerImaging:
    """Image the tweezers twice per shot on the HamCam and score the trap sites.

    A mixin for an experiment that declares the devices ``hamcam`` and ``rig``
    and the arguments ``hamcam_gain``, ``hamcam_roi_x0``, ``hamcam_roi_width``,
    ``hamcam_roi_y0``, ``hamcam_roi_height``, ``save_raw_images`` and
    ``save_tweezer_counts``. It calls :meth:`set_up_hamcam` and
    :meth:`read_trap_sites` in ``prepare``, and :meth:`record_data` for every shot.
    """

    #: The saved parameters the experiment has already read; ``None`` if it has not.
    saved_parameters: dict | None = None

    def set_up_hamcam(self) -> None:
        """Put the HamCam in external exposure with EM gain, binning 1 and the chosen ROI, live,
        and record the readout speed it reads out at (which sets the counts-to-photons
        conversion)."""
        self.roi_origin = set_up_hamcam(
            self.hamcam,
            self.hamcam_gain,
            (
                self.hamcam_roi_x0,
                self.hamcam_roi_width,
                self.hamcam_roi_y0,
                self.hamcam_roi_height,
            ),
        )
        self.hamcam_readout_speed = self.hamcam.get_readout_speed()
        if self.hamcam_readout_speed is not None:
            self.record("hamcam_readout_speed", int(self.hamcam_readout_speed))

    def read_trap_sites(self) -> None:
        """Load the accepted trap sites into ``trap_sites`` and record them, or record why there are none."""
        # A MotMasterExperiment fetched them for its sequence bindings, unless it has none.
        saved = self.saved_parameters or get_saved_parameters()
        self.trap_sites, self.no_trap_sites_reason = self.get_trap_site_positions(saved)
        if self.trap_sites is None:
            if not self.no_trap_sites_reason:
                return
            if not self.save_raw_images:
                raise RuntimeError(
                    "without raw images only the site occupancy is recorded, "
                    f"which needs trap sites: {self.no_trap_sites_reason}"
                )
            logger.info("Recording no trap sites: %s", self.no_trap_sites_reason)
            return
        self.record("trap_sites", np.array(list(self.trap_sites.positions.values())))
        self.record("trap_window_size", self.trap_sites.window_size, unit="px")
        self.record("trap_feature_size", self.trap_sites.feature_size, unit="px")
        self.record("threshold", self.trap_sites.threshold, unit="photons")

    def record_data(self, frames: np.ndarray) -> None:
        """Record the frames, signal and per-site results of one shot's two HamCam ``frames``."""
        if self.save_raw_images:
            self.record("hamcam_images", frames)
        first_image, second_image = frames
        self.record(
            "signal_counts",
            float(first_image.sum(dtype=float) - second_image.sum(dtype=float)),
            unit="counts",
        )
        if self.trap_sites is None:
            return

        first, second = self.trap_sites.occupied(frames)
        self.record("first_occupied", first)
        self.record("second_occupied", second)
        self.record("loading", float(first.mean()))
        self.record("survival", float(second[first].mean()) if first.any() else np.nan)
        if self.save_tweezer_counts:
            first_counts, second_counts = self.trap_sites.counts(frames)
            self.record("first_counts", first_counts, unit="counts")
            self.record("second_counts", second_counts, unit="counts")

    def get_trap_site_positions(self, saved: dict) -> tuple[TrapSites | None, str]:
        """The accepted trap sites in ``saved``, placed in whole pixels of this ROI; or ``None`` and why.

        An empty reason means the experiment wants none. Sites fitted to another
        array than the rig has on the SLM are used with a warning; if the rig
        does not know its array, or cannot be reached, they are used unchecked.
        """
        if any(key not in saved for key in TRAP_SITE_KEYS):
            return None, (
                "no trap sites are saved; run FindTrapSites and accept its proposal"
            )
        try:
            array = self.rig.get_array()
        except Exception as error:  # an unreachable rig must not stop the run
            logger.warning("Could not ask the rig for its array: %r", error)
            array = None
        if array and not same_geometry(
            saved["trap_geometry"], array["x_um"], array["y_um"]
        ):
            logger.warning(
                "The saved trap sites were fitted to another array than the rig "
                "has on the SLM; using them anyway. Run FindTrapSites again and "
                "accept its proposal to fit the current array."
            )
        window_size = int(saved["trap_window_size"])
        # The camera may round the ROI's corner; sites are placed by the one it used.
        roi_x0, roi_y0 = self.roi_origin
        roi_width, roi_height = self.hamcam_roi_width, self.hamcam_roi_height
        sites = np.rint(to_roi(saved["trap_sites"], roi_y0, roi_x0)).astype(int)
        half = window_size // 2
        outside = [
            index
            for index, (y, x) in enumerate(sites)
            if min(y, x) < half or y + half >= roi_height or x + half >= roi_width
        ]
        if outside:
            return None, (
                f"the summing windows of trap sites {outside} leave the camera's ROI"
            )
        positions = {index: (int(y), int(x)) for index, (y, x) in enumerate(sites)}
        return TrapSites(
            positions,
            window_size,
            int(saved["trap_feature_size"]),
            float(saved["trap_threshold"]),
            self.hamcam_readout_speed,
        ), ""
