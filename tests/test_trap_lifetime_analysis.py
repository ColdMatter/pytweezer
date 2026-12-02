import numpy as np
import pytest

from pytweezer.analyses.default.trap_lifetime import trap_lifetime
from pytweezer.experiment import ListAxis, Scan
from pytweezer.experiment.archive import ResultsArchive
from pytweezer.experiments.trap_lifetime import TrapLifetimeScan
from pytweezer.GUI.default_analyses import ANALYSES
from pytweezer.GUI.default_analyses.trap_lifetime import TrapLifetimeView
from tests.helpers import until, write_run

LIFETIME_S = 1.8
AMPLITUDE = 0.93
HOLD_TIMES_S = np.geomspace(50e-3, 5.0, 12)
SITES = 100


# The helpers' Sweep scans "x"; the hold time is in seconds as hold_time would be.
def decay_file(tmp_path, occupancy=True, lifetime_s=LIFETIME_S, repetitions=5):
    """A lifetime scan with each site loaded half the time, surviving as ``A exp(-t/τ)``."""
    rng = np.random.default_rng(0)

    def record(point):
        p = AMPLITUDE * np.exp(-point.values["x"] / lifetime_s)
        first = rng.random(SITES) < 0.5
        second = first & (rng.random(SITES) < p)
        if occupancy:
            return {"first_occupied": first, "second_occupied": second}
        return {"survival": second[first].mean()}

    scan = Scan(
        axes=[ListAxis(argument="x", values=list(HOLD_TIMES_S))],
        repetitions=repetitions,
    )
    write_run(tmp_path / "lifetime.h5", scan=scan, record=record)
    return ResultsArchive(tmp_path).load("lifetime.h5")


@pytest.mark.parametrize("occupancy", [True, False])
def test_the_lifetime_is_fitted_from_the_survival_decay(tmp_path, occupancy):
    fit = trap_lifetime(decay_file(tmp_path, occupancy), "x")

    assert fit.success, fit.message
    assert fit.lifetime_s == pytest.approx(LIFETIME_S, rel=0.1)
    assert abs(fit.lifetime_s - LIFETIME_S) < 4 * fit.lifetime_err_s
    assert fit.amplitude == pytest.approx(AMPLITUDE, abs=0.05)


def test_a_lifetime_far_beyond_the_holds_is_flagged(tmp_path):
    fit = trap_lifetime(decay_file(tmp_path, lifetime_s=1e4), "x")

    assert "hold for longer" in fit.message


def test_the_lifetime_scan_offers_its_analysis_first():
    assert TrapLifetimeScan.analyses[0] == "trap_lifetime"
    assert "trap_lifetime" in ANALYSES


def test_the_view_shows_the_lifetime_and_the_fitted_decay(qapp, tmp_path):
    view = TrapLifetimeView()
    view.set_measurement(ResultsArchive(tmp_path), "lifetime.h5", decay_file(tmp_path))
    until(lambda: view.readout.text(), qapp=qapp)

    assert view.readout.text().startswith("τ = 1.")
    assert len(view.points.getData()[0]) == len(HOLD_TIMES_S)
    fit_t, _ = view.fit.getData()
    assert fit_t[0] == 0
    assert fit_t[-1] == pytest.approx(HOLD_TIMES_S[-1])
