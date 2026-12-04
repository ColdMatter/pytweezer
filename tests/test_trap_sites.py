import numpy as np
import pytest

from pytweezer.analysis.trap_sites import (
    array_roi_pixels,
    default_geometry,
    fit_trap_sites,
    geometry_to_pixels,
    same_geometry,
    to_roi,
)

SHAPE = (128, 160)


def array_image(sites, dark=(), amplitude=300.0, seed=0):
    """Gaussian spots at ``sites`` ((y, x) pixels), except those indexed by ``dark``, on noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    image = rng.normal(0, 5, SHAPE)
    for index, (sy, sx) in enumerate(sites):
        if index not in dark:
            image += amplitude * np.exp(-((y - sy) ** 2 + (x - sx) ** 2) / (2 * 1.5**2))
    return image


def test_the_default_grid_is_row_major_from_the_top_left_of_the_image():
    sites = geometry_to_pixels(default_geometry(), 2.0, 0.0, 50.0, 50.0)

    assert len(sites) == 64
    np.testing.assert_allclose(sites[0], [15.0, 15.0])
    np.testing.assert_allclose(sites[1], [15.0, 25.0])
    np.testing.assert_allclose(sites[8], [25.0, 15.0])


def test_the_fit_recovers_a_known_transform_with_dark_sites():
    geometry = default_geometry()
    truth = geometry_to_pixels(geometry, 2.0, -1.0, 70.7, 60.3)
    image = array_image(truth, dark=range(0, 60, 3))

    fit = fit_trap_sites(image, geometry)

    assert np.abs(fit.sites - truth).max() < 0.5
    assert fit.scale == pytest.approx(2.0, rel=0.01)
    assert fit.angle_deg == pytest.approx(-1.0, abs=0.3)


def test_the_fit_accepts_an_unevenly_loaded_array():
    geometry = default_geometry()
    truth = geometry_to_pixels(geometry, 2.0, -1.0, 70.7, 60.3)
    image = array_image(truth[48:], seed=1) + array_image(
        truth[:48], dark=[i for i in range(48) if i % 8 >= 4], amplitude=60.0
    )

    fit = fit_trap_sites(image, geometry)

    assert np.abs(fit.sites - truth).max() < 0.5


def test_a_geometry_a_row_short_of_the_array_is_refused():
    truth = geometry_to_pixels(default_geometry(6, 5), 2.07, -2.5, 80.0, 64.0)

    with pytest.raises(ValueError, match="a site off"):
        fit_trap_sites(array_image(truth), default_geometry(5, 5))


def test_a_rig_geometry_keeps_its_own_order():
    geometry = default_geometry(3, 3)[[4, 0, 8, 2, 6, 1, 3, 5, 7]]
    truth = geometry_to_pixels(geometry, 2.07, -2.5, 80.0, 64.0)
    image = array_image(truth)

    fit = fit_trap_sites(image, geometry)

    assert np.abs(fit.sites - truth).max() < 0.5


@pytest.mark.parametrize(
    "image",
    [
        np.random.default_rng(3).normal(0, 5, SHAPE),
        array_image(geometry_to_pixels(default_geometry(5, 5), 3.0, 0.0, 80.0, 64.0)),
    ],
    ids=["blank", "scale far from the camera's"],
)
def test_an_image_without_the_array_at_the_expected_scale_is_refused(image):
    with pytest.raises(ValueError):
        fit_trap_sites(image, default_geometry(5, 5))


def test_to_roi_subtracts_the_roi_origin():
    sites = np.array([[230.0, 125.5], [240.0, 135.0]])
    np.testing.assert_allclose(to_roi(sites, 220, 110), [[10.0, 15.5], [20.0, 25.0]])


def test_to_roi_puts_a_site_at_the_centre_of_its_binned_pixel():
    # Binned 2x2, pixel (0, 0) holds sensor pixels 220-221 by 110-111: centre 220.5, 110.5.
    sites = np.array([[220.5, 110.5], [224.0, 113.0]])
    np.testing.assert_allclose(
        to_roi(sites, 220, 110, binning=2), [[0.0, 0.0], [1.75, 1.25]]
    )


def test_same_geometry_allows_only_a_small_move_of_the_same_sites():
    saved = default_geometry(2, 2)
    x_um, y_um = saved.T
    assert same_geometry(saved, x_um + 0.05, y_um)
    assert not same_geometry(saved, x_um + 0.2, y_um)
    assert not same_geometry(saved, x_um[:3], y_um[:3])


def test_the_blaze_spot_lands_at_the_centre_less_the_roi_origin():
    pixels = array_roi_pixels([0.0], [0.0], 2.139, -3.0, 194.7, 304.6, (160, 256))
    assert pixels[0] == pytest.approx([304.6 - 256, 194.7 - 160])


def test_array_roi_pixels_places_and_bins_as_geometry_to_pixels_then_to_roi():
    pixels = array_roi_pixels(
        [6.0], [2.0], 2.0, 10.0, 200.0, 300.0, (160, 256), binning=2
    )
    sensor = geometry_to_pixels(np.array([[6.0, 2.0]]), 2.0, 10.0, 200.0, 300.0)
    assert pixels == pytest.approx(to_roi(sensor, 256, 160, 2))
