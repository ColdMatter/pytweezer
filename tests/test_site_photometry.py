import numpy as np
import pytest

from pytweezer.analysis.site_photometry import (
    fit_array_offset,
    merge_overlapping,
    summed_site_signal,
)

SITES = np.array([[40.0, 60.0], [40.0, 40.0]])


def spots(shape, centres, amplitude=50.0):
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    return sum(
        amplitude * np.exp(-((rows - y) ** 2 + (columns - x) ** 2) / 8)
        for y, x in centres
    )


def test_summed_site_signal_is_the_light_at_every_site_above_the_offset():
    frames = np.full((2, 64, 64), 100.0)
    frames[0, 20, 20] += 500.0
    frames[0, 40, 44] += 300.0
    sums = summed_site_signal(frames, np.array([[20, 20], [40, 44]]))
    assert sums == pytest.approx([800.0, 0.0], abs=1e-6)


def test_overlapping_traps_merged_first_are_counted_once():
    frames = np.zeros((1, 64, 64))
    frames[0, 32, 32] = 400.0
    merged, _ = merge_overlapping(np.array([[32, 31], [32, 33]]), 4.0)
    assert summed_site_signal(frames, merged) == pytest.approx([400.0], abs=1e-6)


def test_a_site_whose_ring_leaves_the_frame_is_refused():
    with pytest.raises(ValueError, match="ring"):
        summed_site_signal(np.zeros((1, 64, 64)), np.array([[5, 32]]))


def test_array_offset_is_the_shift_that_puts_the_sites_on_the_spots():
    noise = np.random.default_rng(1).normal(size=(80, 100))
    frame = spots((80, 100), SITES + [2, -3]) + noise
    assert fit_array_offset(frame, SITES, 4, 8, 12, 6) == (2, -3)


def test_no_offset_is_fitted_to_a_frame_without_spots():
    frame = np.random.default_rng(2).normal(size=(80, 100))
    assert fit_array_offset(frame, SITES, 4, 8, 12, 6) is None


def test_offsets_that_push_a_ring_off_the_frame_are_skipped():
    near_edge = np.array([[14.0, 50.0]])
    noise = np.random.default_rng(3).normal(size=(80, 100))
    frame = spots((80, 100), near_edge + [1, 0]) + noise
    assert fit_array_offset(frame, near_edge, 4, 8, 12, 6) == (1, 0)


@pytest.mark.parametrize("seed", range(1, 5))
def test_noise_does_not_move_faint_sites_off_their_spots(seed):
    noise = np.random.default_rng(seed).normal(size=(80, 100))
    frame = spots((80, 100), SITES, amplitude=1.5) + noise
    assert fit_array_offset(frame, SITES, 4, 8, 12, 6) == (0, 0)
