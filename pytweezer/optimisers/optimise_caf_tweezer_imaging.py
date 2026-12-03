"""Tune the Λ imaging light of the CaF tweezers for the most fluorescence at the sites.

The four saved parameters it proposes (:data:`IMAGING_PARAMETERS`) must exist
before a run, as must the script parameters in MERGE.CaFTweezerHamCamBackground:
every three-image CaF tweezer run sends them.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from pytweezer.analyses.default.caf_tweezer_sites import SiteSettings
from pytweezer.analysis.site_photometry import (
    merge_overlapping,
    sites_inside,
    summed_site_signal,
)
from pytweezer.analysis.trap_sites import array_roi_pixels
from pytweezer.experiment.arguments import Bool, Integer, Number
from pytweezer.experiment.optimisers import SEARCH, BayesianOptimisation, Dimension
from pytweezer.experiments.merge_caf_tweezer import (
    IMAGING_PARAMETERS,
    MergeCaFTweezerThreeShot,
)

AMP1, AMP2, GLOBAL_OFFSET, RELATIVE_OFFSET = IMAGING_PARAMETERS


class OptimiseCaFTweezerImaging(BayesianOptimisation, MergeCaFTweezerThreeShot):
    """Find the Λ imaging powers and detunings that give the most light at the tweezer sites.

    Each evaluation takes ``shots`` shots at one setting and scores the mean,
    over the shots, of the signal summed over every site in ``imaging_image``
    less ``background``. The sites are the SLM array's traps placed on the
    HamCam by the ``site_*`` calibration, never found from the frames.
    ``free_fall_duration`` is the time the Λ light is off before the image.
    Settings switched off stay at their saved values.
    """

    objective = "site_signal"
    goal = "max"
    dimensions: ClassVar[list[Dimension]] = [
        Dimension("imaging_amp1", span=0.1, save_as=AMP1, limits=(0, 0.28)),
        Dimension("imaging_amp2", span=0.05, save_as=AMP2, limits=(0, 0.115)),
        Dimension("imaging_global_offset", span=3.0, save_as=GLOBAL_OFFSET),
        Dimension("imaging_relative_offset", span=1.0, save_as=RELATIVE_OFFSET),
    ]
    proposal_units: ClassVar[dict[str, str]] = {
        GLOBAL_OFFSET: "MHz",
        RELATIVE_OFFSET: "MHz",
    }
    proposal_group = "CaF tweezer imaging"

    n_calls = Integer(40, min=1, group=SEARCH)
    n_initial = Integer(10, min=1, group=SEARCH)
    shots = Integer(20, min=1, group="Analysis", tooltip="shots per evaluation")
    free_fall_duration = Integer(
        2000,
        min=0,
        group="Analysis",
        tooltip="the script's tFreeFallDuration: Λ light off before the image, "
        "in 10 µs ticks",
    )
    site_aperture = Number(
        SiteSettings.aperture,
        unit="px",
        min=0,
        group="Sites",
        tooltip="radius of the disc summed at each site",
        scannable=False,
    )
    site_ring_inner = Number(
        SiteSettings.ring_inner,
        unit="px",
        min=0,
        group="Sites",
        tooltip="inner radius of the ring each site's local background is taken from",
        scannable=False,
    )
    site_ring_outer = Number(
        SiteSettings.ring_outer,
        unit="px",
        min=0,
        group="Sites",
        tooltip="outer radius of that ring",
        scannable=False,
    )
    save_raw_images = Bool(
        False,
        group="Camera",
        tooltip="record every shot's three HamCam frames as hamcam_images",
    )

    def measure(self, **settings: float) -> dict[str, float]:
        self.update_slm_array(self.slm_settle_time)
        overrides = {
            dimension.save_as: settings[dimension.setting]
            for dimension in self.dimensions
            if dimension.setting in settings
        }
        sites, _ = merge_overlapping(self.site_pixels(), self.site_aperture)
        loading, imaging, background, cafmot_counts = self.take_shots(
            sites, tFreeFallDuration=self.free_fall_duration, **overrides
        )
        per_shot = summed_site_signal(
            imaging - background,
            sites,
            self.site_aperture,
            self.site_ring_inner,
            self.site_ring_outer,
        )
        self.record("shot_site_signals", per_shot, unit="counts")
        return {
            "site_signal": float(per_shot.mean()),
            "site_signal_se": float(per_shot.std(ddof=1) / math.sqrt(len(per_shot)))
            if len(per_shot) > 1
            else math.nan,
            "loading_signal": float((loading - background).sum(axis=(1, 2)).mean()),
            "cafmot_counts": float(np.mean(cafmot_counts)),
        }

    def site_pixels(self) -> np.ndarray:
        """``(traps, 2)`` ``(y, x)`` HamCam pixels of the array now on the SLM."""
        array = self._slm_arrays[-1]
        return array_roi_pixels(
            array["x_um"],
            array["y_um"],
            self.site_scale * 1e-6,
            math.degrees(self.site_angle),
            self.site_centre_x,
            self.site_centre_y,
            self.hamcam_roi_origin,
            self.hamcam_frame_binning,
        )

    def take_shots(self, sites: np.ndarray, **overrides) -> tuple[np.ndarray, ...]:
        """``shots`` shots with script-parameter ``overrides``.

        Raises:
            ValueError: After the first shot, if a site's background ring
                leaves the frame.

        Returns:
            The loading, imaging and background frames, each ``(shots, H, W)``,
            and each shot's summed CaFMOT Cam frame.
        """
        stacks, cafmot_counts = [], []
        for _ in range(self.shots):
            hamcam_mark = self.hamcam.start_shot({"rid": self.rid})
            cafmot_mark = self.cafmot_cam.start_shot({"rid": self.rid})
            self.run_motmaster_sequence(**overrides)
            stacks.append(np.asarray(self.hamcam.wait_frames(hamcam_mark, 3), float))
            if len(stacks) == 1:
                sites_inside(sites, stacks[0].shape[1:], self.site_ring_outer)
            cafmot = np.asarray(self.cafmot_cam.wait_frames(cafmot_mark, 1))
            cafmot_counts.append(float(cafmot.sum(dtype=float)))
        stacks = np.array(stacks)
        if self.save_raw_images:
            self.record("hamcam_images", stacks)
        return stacks[:, 0], stacks[:, 1], stacks[:, 2], cafmot_counts
