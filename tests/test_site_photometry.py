import numpy as np
import pytest

from pytweezer.analysis.site_photometry import merge_overlapping, summed_site_signal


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
