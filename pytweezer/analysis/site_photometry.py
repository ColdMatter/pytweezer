"""Light at expected sites in camera frames, scored against the same measurement at empty positions.

A site's signal is the sum over a disc of ``aperture`` pixels about it, less
the disc's area times the mean of a ring ``ring_inner`` to ``ring_outer``
pixels out, so a uniform offset cancels. The same signal at empty positions of
the same frame, a grid at least ``aperture + ring_outer`` from every site and
``ring_outer`` from the edge, gives the frame's noise: a site's score ``z`` is
its signal less the empty positions' mean, over their standard deviation.
Positions are ``(y, x)`` pixels; a site is measured about the pixel nearest it.

:func:`fit_array_offset` moves a whole array of sites by the one whole-pixel
shift that puts the most of this signal on them. It keeps the shift only if
that signal clears :data:`OFFSET_MIN_Z` noise widths, far beyond the best of
the couple of hundred shifts it tries on a frame with no spots, and beats the
unshifted sites by :data:`OFFSET_MIN_GAIN_Z` noise widths of the difference,
so noise does not move sites that sit on their spots.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

#: Random sets of empty positions drawn to estimate the combined score's chance level.
RANDOM_SETS = 2000
#: Noise widths the summed signal at fitted sites must clear for the offset to count.
OFFSET_MIN_Z = 5.0
#: Noise widths by which a shift must beat the unshifted sites to be kept.
OFFSET_MIN_GAIN_Z = 3.0


@dataclass(frozen=True)
class SiteScores:
    """Per-shot site signals and scores, and the empty positions they are judged against.

    Attributes:
        counts: ``(shots, sites)`` signal at each site, in the frames' units.
        z: ``(shots, sites)`` score at each site.
        empty_z: ``(shots, empty)`` score at each empty position.
        empty: ``(empty, 2)`` the empty positions, ``(y, x)``.
        empty_counts: ``(shots, empty)`` signal at each empty position.
    """

    counts: np.ndarray
    z: np.ndarray
    empty_z: np.ndarray
    empty: np.ndarray
    empty_counts: np.ndarray

    def combined(self) -> np.ndarray:
        """Per shot, the sites' scores summed and scaled to unit variance for independent sites."""
        return self.z.sum(axis=1) / np.sqrt(self.z.shape[1])

    def combined_chance(self, rng=None) -> np.ndarray:
        """Mean :meth:`combined` over the shots for random sets of as many empty positions."""
        rng = np.random.default_rng(0) if rng is None else rng
        n_sites, n_empty = self.z.shape[1], self.empty_z.shape[1]
        if n_empty < n_sites:
            return np.array([])
        picks = np.array(
            [rng.choice(n_empty, n_sites, replace=False) for _ in range(RANDOM_SETS)]
        )
        sums = self.empty_z[:, picks].sum(axis=2) / np.sqrt(n_sites)
        return sums.mean(axis=0)


def merge_overlapping(
    sites: np.ndarray, aperture: float
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Sites whose apertures overlap, chained, as one site at their mean position.

    Returns:
        The ``(merged, 2)`` positions, and for each the indices into ``sites``
        of the sites it holds, in order.
    """
    sites = np.asarray(sites, dtype=float).reshape(-1, 2)
    group = list(range(len(sites)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            if np.hypot(*(sites[i] - sites[j])) < 2 * aperture:
                group[root(j)] = root(i)
    members: dict[int, list[int]] = {}
    for i in range(len(sites)):
        members.setdefault(root(i), []).append(i)
    held = [tuple(indices) for indices in members.values()]
    return np.array([sites[list(indices)].mean(axis=0) for indices in held]), held


def disc(radius: float) -> np.ndarray:
    """A 0/1 kernel of the pixels within ``radius`` of its centre pixel."""
    r = int(np.floor(radius))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return (np.hypot(x, y) <= radius).astype(float)


def ring(inner: float, outer: float) -> np.ndarray:
    """A 0/1 kernel of the pixels from ``inner`` to below ``outer`` from its centre pixel."""
    r = int(np.ceil(outer))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    distance = np.hypot(x, y)
    return ((distance >= inner) & (distance < outer)).astype(float)


def signal_maps(
    frames: np.ndarray, aperture: float, ring_inner: float, ring_outer: float
) -> np.ndarray:
    """``(shots, H, W)`` signal with each pixel as the site: disc sum less area × ring mean."""
    frames = np.asarray(frames, dtype=float)
    disc_kernel, ring_kernel = disc(aperture), ring(ring_inner, ring_outer)
    ring_kernel = ring_kernel / ring_kernel.sum()
    sums = signal.fftconvolve(frames, disc_kernel[None], mode="same", axes=(1, 2))
    rings = signal.fftconvolve(frames, ring_kernel[None], mode="same", axes=(1, 2))
    return sums - disc_kernel.sum() * rings


def empty_positions(
    shape: tuple[int, int], sites: np.ndarray, aperture: float, ring_outer: float
) -> np.ndarray:
    """``(n, 2)`` grid positions, a disc apart, clear of the sites and of the edge by a ring."""
    margin = int(np.ceil(ring_outer))
    step = max(int(np.ceil(aperture)), 1)
    ys = np.arange(margin, shape[0] - margin, step)
    xs = np.arange(margin, shape[1] - margin, step)
    grid = np.stack(np.meshgrid(ys, xs, indexing="ij"), axis=-1).reshape(-1, 2)
    if len(sites):
        distance = np.hypot(*(grid[:, None, :] - np.asarray(sites)[None]).T).T
        grid = grid[distance.min(axis=1) > aperture + ring_outer]
    return grid


def score_sites(
    frames: np.ndarray,
    sites: np.ndarray,
    aperture: float = 4,
    ring_inner: float = 8,
    ring_outer: float = 12,
) -> SiteScores:
    """Each frame's signal and score at ``sites`` (``(y, x)`` pixels of the frames).

    Raises:
        ValueError: If a site's ring leaves the frame, or the frame has fewer
            than two empty positions to judge against.
    """
    frames = np.asarray(frames, dtype=float)
    sites = np.asarray(sites, dtype=float).reshape(-1, 2)
    shape = frames.shape[1:]
    pixels = sites_inside(sites, shape, ring_outer)
    empty = empty_positions(shape, sites, aperture, ring_outer)
    if len(empty) < 2:
        raise ValueError("too few empty positions in the image to estimate the noise")
    maps = signal_maps(frames, aperture, ring_inner, ring_outer)
    counts = maps[:, pixels[:, 0], pixels[:, 1]]
    noise = maps[:, empty[:, 0], empty[:, 1]]
    mean, sd = noise.mean(axis=1, keepdims=True), noise.std(axis=1, keepdims=True)
    return SiteScores(
        counts=counts,
        z=(counts - mean) / sd,
        empty_z=(noise - mean) / sd,
        empty=empty,
        empty_counts=noise,
    )


def summed_site_signal(
    frames: np.ndarray,
    sites: np.ndarray,
    aperture: float = 4,
    ring_inner: float = 8,
    ring_outer: float = 12,
) -> np.ndarray:
    """``(shots,)`` signal of each frame summed over ``sites`` (``(y, x)`` pixels).

    Merge overlapping traps first (:func:`merge_overlapping`), or their light
    is counted once for each.

    Raises:
        ValueError: If a site's ring leaves the frame.
    """
    frames = np.asarray(frames, dtype=float)
    pixels = sites_inside(sites, frames.shape[1:], ring_outer)
    maps = signal_maps(frames, aperture, ring_inner, ring_outer)
    return maps[:, pixels[:, 0], pixels[:, 1]].sum(axis=1)


def sites_inside(sites, shape: tuple[int, int], ring_outer: float) -> np.ndarray:
    """The sites' nearest pixels in a frame of ``shape``.

    Raises:
        ValueError: If a site's background ring leaves the frame.
    """
    pixels = np.rint(np.asarray(sites, dtype=float).reshape(-1, 2)).astype(int)
    margin = int(np.ceil(ring_outer))
    if (pixels < margin).any() or (pixels >= np.array(shape) - margin).any():
        raise ValueError(
            f"a site's background ring ({ring_outer:g} px) leaves the "
            f"{shape[1]}×{shape[0]} px image"
        )
    return pixels


def fit_array_offset(
    frame: np.ndarray,
    sites: np.ndarray,
    aperture: float,
    ring_inner: float,
    ring_outer: float,
    search_radius: int,
) -> tuple[int, int] | None:
    """The whole-pixel ``(dy, dx)`` that puts the most light on ``sites`` in ``frame``.

    Every shift up to ``search_radius`` along each axis that keeps the sites'
    rings on the frame is tried. The best is returned only if the sites' summed
    signal there is more than :data:`OFFSET_MIN_Z` noise widths above the same
    sum at as many empty positions; otherwise ``None``. ``(0, 0)`` is returned
    instead of a shift that beats the unshifted sites by less than
    :data:`OFFSET_MIN_GAIN_Z` noise widths of the difference.
    """
    frame = np.asarray(frame, dtype=float)
    pixels = np.rint(np.asarray(sites, dtype=float).reshape(-1, 2)).astype(int)
    maps = signal_maps(frame[None], aperture, ring_inner, ring_outer)[0]
    margin = int(np.ceil(ring_outer))
    upper = np.array(frame.shape) - margin
    totals = {}
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            shifted = pixels + [dy, dx]
            if (shifted < margin).any() or (shifted >= upper).any():
                continue
            totals[dy, dx] = maps[shifted[:, 0], shifted[:, 1]].sum()
    if not totals:
        return None
    best = max(totals, key=totals.get)
    empty = empty_positions(frame.shape, pixels + best, aperture, ring_outer)
    if len(empty) < 2:
        return None
    n_sites = len(pixels)
    noise = maps[empty[:, 0], empty[:, 1]]
    excess = totals[best] - n_sites * noise.mean()
    if not excess > OFFSET_MIN_Z * noise.std() * np.sqrt(n_sites):
        return None
    if best != (0, 0) and (0, 0) in totals:
        moved = empty + best
        inside = ((moved >= 0) & (moved < frame.shape)).all(axis=1)
        gain_noise = (
            maps[moved[inside, 0], moved[inside, 1]]
            - maps[empty[inside, 0], empty[inside, 1]]
        ).std()
        gain = totals[best] - totals[0, 0]
        if not gain > OFFSET_MIN_GAIN_Z * gain_noise * np.sqrt(n_sites):
            return (0, 0)
    return best
