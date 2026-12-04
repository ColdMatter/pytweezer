"""Light at the tweezer sites of a ``MergeCaFTweezer`` file: ``caf_tweezer_sites``.

The sites are each point's SLM array, the rectangle its ``rows``,
``columns``, ``spacing`` and ``angle`` describe, placed on the HamCam by the
run's ``site_*`` arguments and the ROI origin and binning the camera set
(``hamcam_roi_origin``, ``hamcam_binning``; files without the binning were
unbinned). Only the simulated trap plane drawn beside them needs the arrays the
rig recorded (``slm_arrays``, indexed by each point's ``slm_array``), and the
run records those as it finishes, so a running file has none. Traps whose
apertures would overlap are one site, at their mean position, since their light
can't be told apart. Each shot's HamCam frame (one of :data:`IMAGES`; a
``MergeCaFTweezerThreeShot`` file has two), less its background frame when the
file has one, is scored at the sites against empty positions of the same frame
(:mod:`pytweezer.analysis.site_photometry`). Files from before these were
recorded can't be analysed.
"""

import math
from dataclasses import dataclass

import numpy as np

from pytweezer.analyses.default.tweezer_histogram import point_groups
from pytweezer.analysis.site_photometry import merge_overlapping, score_sites
from pytweezer.analysis.trap_sites import array_roi_pixels
from pytweezer.experiment.layouts import rectangle
from pytweezer.experiment.storage import Measurement

#: HamCam frames a file may hold: name -> (label, the background frame beside it).
IMAGES = {
    "hamcam_image": ("image", "hamcam_background"),
    "imaging_image": ("tweezer image", "background"),
    "loading_image": ("Λ loading image", "background"),
}
ARRAY_INDEX = "slm_array"
ARRAYS = "slm_arrays"
#: The arguments of ``SlmArray`` that place its traps in the focal plane.
ARRAY_ARGUMENTS = ("rows", "columns", "spacing", "angle", "blaze_x", "blaze_y")
ROI_ORIGIN = "hamcam_roi_origin"
BINNING = "hamcam_binning"
CALIBRATION = ("site_centre_x", "site_centre_y", "site_scale", "site_angle")
#: Score above which a shot counts as showing light at a site.
BRIGHT_Z = 3.0


@dataclass(frozen=True)
class SiteSettings:
    """Which shots to analyse and the photometry's radii in pixels.

    Attributes:
        image: Which of :data:`IMAGES` to score; ``None`` for the file's first.
        group: Index into :func:`point_groups`; ``None`` for every point.
        aperture: Radius of the disc summed at each site.
        ring_inner: Inner radius of the background ring.
        ring_outer: Outer radius of the background ring.
    """

    image: str | None = None
    group: int | None = None
    aperture: float = 4.0
    ring_inner: float = 8.0
    ring_outer: float = 12.0


@dataclass(frozen=True)
class SiteAnalysis:
    """The sites, their light shot by shot, and the simulated array they come from.

    Attributes:
        image: The frame analysed, one of :data:`IMAGES`.
        shots: Shots analysed.
        background_subtracted: Whether each frame had its background frame subtracted.
        mean_image: Mean analysed frame, ``(H, W)``.
        sites: ``(sites, 2)`` positions in the frame, ``(y, x)`` pixels.
        site_traps: For each site, the indices into ``traps_um`` of the traps it holds.
        counts: ``(shots, sites)`` signal at each site, counts.
        z: ``(shots, sites)`` score at each site.
        empty_z: Scores at every empty position of every shot, flat.
        bright_by_chance: Shots per site expected above :data:`BRIGHT_Z` by chance.
        combined: Per shot, the sites' scores summed, unit variance if independent.
        combined_chance: Mean ``combined`` over the shots for random sets of empty positions.
        offset: Per shot, the frame's median, counts.
        trap_plane: Simulated intensity in the trap plane, row index along y;
            ``None`` while the file has no ``slm_arrays``.
        trap_plane_extent: ``(x_min, x_max, y_min, y_max)`` of ``trap_plane``,
            µm; ``None`` with it.
        traps_um: ``(sites, 2)`` trap positions ``(x, y)`` in the focal plane, µm.
    """

    image: str
    shots: int
    background_subtracted: bool
    mean_image: np.ndarray
    sites: np.ndarray
    site_traps: tuple[tuple[int, ...], ...]
    counts: np.ndarray
    z: np.ndarray
    empty_z: np.ndarray
    bright_by_chance: float
    combined: np.ndarray
    combined_chance: np.ndarray
    offset: np.ndarray
    trap_plane: np.ndarray | None
    trap_plane_extent: tuple[float, float, float, float] | None
    traps_um: np.ndarray


def images(measurement: Measurement) -> list[str]:
    """The :data:`IMAGES` the file recorded."""
    return [name for name in IMAGES if name in measurement.result_shapes]


def missing(measurement: Measurement) -> str | None:
    """What the file lacks for :func:`caf_tweezer_sites`, or ``None`` if nothing."""
    if not images(measurement):
        return "This file recorded no HamCam images."
    if any(measurement.arguments.get(name) is None for name in ARRAY_ARGUMENTS):
        return "This file has no SLM array arguments."
    if ROI_ORIGIN not in measurement.constants:
        return "This file predates recording the HamCam ROI origin."
    if any(measurement.arguments.get(name) is None for name in CALIBRATION):
        return "This file has no CaF site calibration (site_* arguments)."
    return None


def needed_results(measurement: Measurement) -> list[str]:
    """The results :func:`caf_tweezer_sites` reads from this file."""
    names = [ARRAY_INDEX]
    for image in images(measurement):
        background = IMAGES[image][1]
        names += [image, background]
    return [name for name in dict.fromkeys(names) if name in measurement.result_shapes]


def site_label(traps: tuple[int, ...]) -> str:
    """A site's name from the traps it holds: ``"2"``, or ``"0+1+2+3"`` for merged traps."""
    return "+".join(str(trap) for trap in traps)


def point_arrays(measurement: Measurement) -> list[tuple]:
    """Each point's array: ``(x_um, y_um, blaze_um)``, positions µm from the blaze spot.

    An argument's value is its scan column if it was scanned, else the run's.
    """
    n_points = len(measurement.points["index"])
    columns = [
        measurement.points[name]
        if name in measurement.points
        else [measurement.arguments[name]] * n_points
        for name in ARRAY_ARGUMENTS
    ]
    keys = list(zip(*columns, strict=True))
    arrays = {}
    for rows, cols, spacing, angle, blaze_x, blaze_y in dict.fromkeys(keys):
        traps = rectangle(int(rows), int(cols), spacing * 1e6, math.degrees(angle))
        arrays[rows, cols, spacing, angle, blaze_x, blaze_y] = (
            tuple(trap.x_um for trap in traps),
            tuple(trap.y_um for trap in traps),
            (blaze_x * 1e6, blaze_y * 1e6),
        )
    return [arrays[key] for key in keys]


def site_positions(measurement: Measurement, x_um, y_um) -> np.ndarray:
    """``(sites, 2)`` ``(y, x)`` pixels of traps at ``x_um``/``y_um`` in the file's HamCam frames."""
    arguments = measurement.arguments
    return array_roi_pixels(
        x_um,
        y_um,
        arguments["site_scale"] * 1e-6,
        math.degrees(arguments["site_angle"]),
        arguments["site_centre_x"],
        arguments["site_centre_y"],
        tuple(np.asarray(measurement.constants[ROI_ORIGIN], float)),
        int(measurement.constants.get(BINNING, 1)),
    )


def shots_selected(measurement: Measurement, group: int | None) -> np.ndarray:
    """Which points are in :func:`point_groups` group ``group``; every point for ``None``."""
    if group is None:
        return np.ones(len(measurement.points["index"]), dtype=bool)
    return point_groups(measurement)[group][1]


def selected_array(measurement: Measurement, mask: np.ndarray) -> tuple:
    """The :func:`point_arrays` entry shared by the points ``mask`` selects.

    Raises:
        ValueError: If they were taken with differently placed arrays.
    """
    used = {
        array
        for array, selected in zip(point_arrays(measurement), mask, strict=True)
        if selected
    }
    if len(used) > 1:
        raise ValueError(
            "these shots were taken with differently placed SLM arrays; "
            "pick one scan value in Shots from"
        )
    return used.pop()


def site_frames(
    measurement: Measurement, image: str, mask: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Frames ``image`` of the points ``mask`` selects, less their background frames if recorded.

    Returns:
        The ``(shots, H, W)`` frames, and whether the background was subtracted.
    """
    frames = np.asarray(measurement.results[image][mask], float)
    background = IMAGES[image][1]
    if background not in measurement.results:
        return frames, False
    return frames - np.asarray(measurement.results[background][mask], float), True


def caf_tweezer_sites(measurement: Measurement, settings: SiteSettings) -> SiteAnalysis:
    """Score the selected shots at the sites of the SLM array they were taken with.

    Raises:
        ValueError: If the selection has no shots or spans arrays with different
            trap positions, or a site's background ring leaves the frame.
    """
    mask = shots_selected(measurement, settings.group)
    if not mask.any():
        raise ValueError("no shots in this selection")
    x_um, y_um, (blaze_x, blaze_y) = selected_array(measurement, mask)
    image = settings.image or images(measurement)[0]
    frames, subtracted = site_frames(measurement, image, mask)
    sites, site_traps = merge_overlapping(
        site_positions(measurement, x_um, y_um), settings.aperture
    )
    scores = score_sites(
        frames, sites, settings.aperture, settings.ring_inner, settings.ring_outer
    )
    trap_plane, trap_plane_extent = simulated_trap_plane(measurement, mask)
    mean_image = frames.mean(axis=0)
    return SiteAnalysis(
        image=image,
        shots=len(frames),
        background_subtracted=subtracted,
        mean_image=mean_image,
        sites=sites,
        site_traps=tuple(site_traps),
        counts=scores.counts,
        z=scores.z,
        empty_z=scores.empty_z.ravel(),
        bright_by_chance=float((scores.empty_z > BRIGHT_Z).mean() * len(frames)),
        combined=scores.combined(),
        combined_chance=scores.combined_chance(),
        offset=np.median(frames.reshape(len(frames), -1), axis=1),
        trap_plane=trap_plane,
        trap_plane_extent=trap_plane_extent,
        traps_um=np.column_stack(
            [np.asarray(x_um) + blaze_x, np.asarray(y_um) + blaze_y]
        ),
    )


def simulated_trap_plane(
    measurement: Measurement, mask: np.ndarray
) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
    """The recorded simulation of the first selected point's array and its extent, µm.

    ``(None, None)`` if the file has no ``slm_arrays``, as while it runs.
    """
    if ARRAYS not in measurement.constants or ARRAY_INDEX not in measurement.results:
        return None, None
    index = int(measurement.results[ARRAY_INDEX][mask][0])
    array = measurement.constants[ARRAYS]["arrays"][index]
    blaze_x, blaze_y = array["blaze_um"]
    grid_x = np.asarray(array["grid_x_um"]) + blaze_x
    grid_y = np.asarray(array["grid_y_um"]) + blaze_y
    half_x, half_y = (grid_x[1] - grid_x[0]) / 2, (grid_y[1] - grid_y[0]) / 2
    extent = (
        grid_x[0] - half_x,
        grid_x[-1] + half_x,
        grid_y[0] - half_y,
        grid_y[-1] + half_y,
    )
    return np.asarray(array["simulated_trap_plane"], float), extent
