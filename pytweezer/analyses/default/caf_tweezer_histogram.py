"""The loading histogram of a ``MergeCaFTweezer`` file: ``caf_tweezer_histogram`` and ``caf_tweezer_photon_histogram``.

The CaF counterpart of :mod:`~pytweezer.analyses.default.tweezer_histogram`,
giving the same ``(header, values)`` pair for
:class:`~pytweezer.GUI.views.tweezer_loading.TweezerLoadingPlots`. A shot's
value at a site is the photometry of
:mod:`~pytweezer.analyses.default.caf_tweezer_sites` (aperture sum less the
ring's level), so it is the number that analysis and the imaging optimiser
report. The sites start where the calibration puts the array, and the whole
array is moved by the one offset
(:func:`~pytweezer.analysis.site_photometry.fit_array_offset`) fitted to the
mean of every frame taken with it, not only the shots selected, so the sites
stay put as the selection changes. In photons the values are scaled by the
HamCam's conversion factor without its offset, which the ring has removed.

The empty positions of the same frames show what an empty site gives, so the
two-Gaussian threshold fit is kept only if its empty peak matches them and its
threshold sits clear of them: on frames of noise alone the fit happily splits
one peak in two. Otherwise, and
with fewer than :data:`MIN_FIT_VALUES` values, the threshold is ``BRIGHT_Z``
noise widths above the empty positions.
"""

from dataclasses import dataclass

import numpy as np

from pytweezer.analyses.default.caf_tweezer_sites import (
    BRIGHT_Z,
    images,
    point_arrays,
    selected_array,
    shots_selected,
    site_frames,
    site_positions,
)
from pytweezer.analysis.analysis import hamcam_conversion
from pytweezer.analysis.array_loading import loading_statistics
from pytweezer.analysis.site_photometry import (
    fit_array_offset,
    merge_overlapping,
    score_sites,
)
from pytweezer.experiment.storage import Measurement

#: The HamCam's quantum efficiency, as ``convert_counts_to_photons`` takes it.
QUANTUM_EFFICIENCY = 0.7
#: Fewest shot-site values the threshold is fitted to.
MIN_FIT_VALUES = 20
#: Largest distance, in the empty positions' noise widths, between the fitted
#: empty peak's centre and theirs; its width may differ from theirs by this factor.
EMPTY_PEAK_TOLERANCE = 1.0
EMPTY_WIDTH_FACTOR = 2.0
#: Fewest noise widths above the empty positions' mean a fitted threshold may sit.
MIN_THRESHOLD_Z = 1.0


@dataclass(frozen=True)
class CafHistogramSettings:
    """What to histogram, and the photometry's sizes in pixels.

    Attributes:
        image: Which frame of each shot (see ``caf_tweezer_sites.IMAGES``);
            ``None`` for the file's first.
        unit: ``"counts"`` or ``"photons"``.
        group: Index into ``point_groups``; ``None`` for every point.
        aperture: Radius of the disc summed at each site.
        ring_inner: Inner radius of the background ring.
        ring_outer: Outer radius of the background ring.
        search_radius: Furthest the offset fit moves the array along each axis.
    """

    image: str | None = None
    unit: str = "counts"
    group: int | None = None
    aperture: float = 4.0
    ring_inner: float = 8.0
    ring_outer: float = 12.0
    search_radius: int = 6


def caf_tweezer_histogram(
    measurement: Measurement, settings: CafHistogramSettings
) -> tuple[dict, np.ndarray | None]:
    """The header and ``(shots, sites)`` values in ``settings.unit`` for the selected shots.

    The header also gives ``offset``, ``[dy, dx]`` pixels the sites were moved
    from the calibration, or ``None`` if the mean frame was too faint to fit.
    When there are no shots, or they span differently placed arrays, the
    values are ``None`` and the header's ``"error"`` says why.
    """
    image = settings.image or images(measurement)[0]
    head = {"shots": 0, "sites": 0, "unit": settings.unit, "image": image}
    mask = shots_selected(measurement, settings.group)
    if not mask.any():
        return head | {"error": "No shots in this selection"}, None
    try:
        array = selected_array(measurement, mask)
    except ValueError as error:
        return head | {"error": str(error)}, None

    sites, _ = merge_overlapping(
        site_positions(measurement, *array[:2]), settings.aperture
    )
    with_array = np.array([a == array for a in point_arrays(measurement)])
    mean_frame = site_frames(measurement, image, with_array)[0].mean(axis=0)
    offset = fit_array_offset(
        mean_frame,
        sites,
        settings.aperture,
        settings.ring_inner,
        settings.ring_outer,
        settings.search_radius,
    )
    if offset is not None:
        sites = sites + offset
    frames, _ = site_frames(measurement, image, mask)
    scores = score_sites(
        frames, sites, settings.aperture, settings.ring_inner, settings.ring_outer
    )
    values, empty = scores.counts, scores.empty_counts
    if settings.unit == "photons":
        photons_per_count = (
            hamcam_conversion(measurement.constants.get("hamcam_readout_speed"))[0]
            / QUANTUM_EFFICIENCY
        )
        values, empty = values * photons_per_count, empty * photons_per_count
    pixels = {i: (int(y), int(x)) for i, (y, x) in enumerate(np.rint(sites))}
    head |= {
        "shots": len(values),
        "sites": len(pixels),
        "offset": None if offset is None else [int(offset[0]), int(offset[1])],
    }
    return head | threshold_statistics(values, empty, pixels), values


def threshold_statistics(
    values: np.ndarray, empty: np.ndarray, sites: dict[int, tuple[int, int]]
) -> dict:
    """``loading_statistics`` of ``values``, its fit kept only if its empty peak matches ``empty``."""
    empty_mean, empty_sd = float(empty.mean()), float(empty.std())
    noise_threshold = empty_mean + BRIGHT_Z * empty_sd
    if values.size >= MIN_FIT_VALUES:
        fitted = loading_statistics(values, sites, noise_threshold)
        peak = fitted["background"]
        if peak is not None:
            centre, variance, _ = peak
            width_ratio = np.sqrt(variance) / empty_sd
            if (
                abs(centre - empty_mean) < EMPTY_PEAK_TOLERANCE * empty_sd
                and 1 / EMPTY_WIDTH_FACTOR < width_ratio < EMPTY_WIDTH_FACTOR
                and fitted["threshold"] > empty_mean + MIN_THRESHOLD_Z * empty_sd
            ):
                return fitted
    return loading_statistics(values, sites, noise_threshold, fit=False)
