import dataclasses

import numpy as np
import pytest

from pytweezer.analyses.default.caf_tweezer_histogram import (
    CafHistogramSettings,
    caf_tweezer_histogram,
)
from pytweezer.analyses.default.caf_tweezer_sites import needed_results
from pytweezer.analysis import analysis as an
from pytweezer.experiment import ListAxis, Scan
from pytweezer.experiment.archive import ResultsArchive
from pytweezer.experiment.runner import open_writer
from pytweezer.GUI.default_analyses.caf_tweezer_histogram import CafTweezerHistogramView
from tests.helpers import until
from tests.test_caf_tweezer_sites import TRAP_PIXELS, TwoTraps

SHOTS = 40
CONVERSION_FACTOR = 1.4
#: The traps' calibrated pixels in site order: trap 0 (+x in µm) is at x 60.
CALIBRATED = [TRAP_PIXELS[1], TRAP_PIXELS[0]]
SPOT_OFFSET = (2, -3)


class FakeParameters:
    def get_parameter(self, name):
        return {
            f"conversion_factor_speed{an.DEFAULT_READOUT_SPEED}": CONVERSION_FACTOR,
            f"conversion_offset_speed{an.DEFAULT_READOUT_SPEED}": 0.0,
        }[name]


@pytest.fixture(autouse=True)
def known_photon_conversion(monkeypatch):
    monkeypatch.setattr(an, "ExpParameterManager", FakeParameters)


def running_file(tmp_path, amplitude=50.0, spacings=(20e-6,), noise_sd=1.0):
    """``SHOTS`` points run of ``2 * SHOTS``; site 0 lit in even shots, site 1 in all."""
    values = [spacings[i % len(spacings)] for i in range(2 * SHOTS)]
    scan = Scan(axes=[ListAxis(argument="spacing", values=values)])
    _, points, writer = open_writer(
        tmp_path / "run.h5", TwoTraps, {}, scan, {"rid": 1, "label": ""}
    )
    writer.record("hamcam_roi_origin", np.array([50, 20]))
    rows, columns = np.mgrid[:80, :100]
    noise = np.random.default_rng(0)
    for point in points[:SHOTS]:
        lit = CALIBRATED if point.index % 2 == 0 else CALIBRATED[1:]
        frame = noise.normal(scale=noise_sd, size=rows.shape)
        for y, x in lit:
            y, x = y + SPOT_OFFSET[0], x + SPOT_OFFSET[1]
            frame += amplitude * np.exp(-((rows - y) ** 2 + (columns - x) ** 2) / 8)
        writer.begin_point(point)
        writer.record("hamcam_image", frame)
        writer.record("slm_array", 0)
        writer.end_point()
    writer.close()
    archive = ResultsArchive(tmp_path)
    header = archive.load("run.h5", results=[])
    return archive.load("run.h5", results=needed_results(header))


def scored_sites(head):
    return list(zip(head["site_rows"], head["site_cols"], strict=True))


def test_shots_are_scored_at_the_sites_shifted_onto_the_spots(tmp_path):
    head, values = caf_tweezer_histogram(running_file(tmp_path), CafHistogramSettings())

    assert head["offset"] == list(SPOT_OFFSET)
    shifted = [(y + SPOT_OFFSET[0], x + SPOT_OFFSET[1]) for y, x in CALIBRATED]
    assert scored_sites(head) == shifted
    assert head["site_loading"] == pytest.approx([0.5, 1.0])


def test_a_frame_too_faint_to_fit_is_scored_at_the_calibrated_sites(tmp_path):
    head, values = caf_tweezer_histogram(
        running_file(tmp_path, amplitude=0.0), CafHistogramSettings()
    )

    assert head["offset"] is None
    assert scored_sites(head) == CALIBRATED
    assert values.shape == (SHOTS, 2)


@pytest.mark.parametrize("points", [2, SHOTS])
def test_frames_of_noise_alone_show_no_loading(tmp_path, points):
    measurement = running_file(tmp_path, amplitude=0.0, noise_sd=15.0)
    measurement = dataclasses.replace(
        measurement,
        points={name: column[:points] for name, column in measurement.points.items()},
        results={name: column[:points] for name, column in measurement.results.items()},
    )

    head, values = caf_tweezer_histogram(measurement, CafHistogramSettings())

    assert values.shape == (points, 2)
    assert head["loading"] < 0.05


def test_photons_are_the_counts_times_the_conversion_factor(tmp_path):
    measurement = running_file(tmp_path)

    _, counts = caf_tweezer_histogram(measurement, CafHistogramSettings())
    _, photons = caf_tweezer_histogram(
        measurement, CafHistogramSettings(unit="photons")
    )

    np.testing.assert_allclose(photons, counts * CONVERSION_FACTOR / 0.7)


def test_shots_with_differently_placed_arrays_are_refused(tmp_path):
    measurement = running_file(tmp_path, spacings=(20e-6, 30e-6))

    head, values = caf_tweezer_histogram(measurement, CafHistogramSettings())

    assert values is None
    assert "pick one scan value" in head["error"]


def test_the_view_draws_a_running_file(qapp, tmp_path):
    running_file(tmp_path)
    archive = ResultsArchive(tmp_path)
    view = CafTweezerHistogramView()

    view.set_measurement(archive, "run.h5", archive.load("run.h5", results=[]))

    assert until(lambda: "loading" in view.plots.readout.text(), qapp=qapp)
    assert "shifted by (2, -3) px" in view.placement.text()
