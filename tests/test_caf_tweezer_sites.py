import numpy as np

from pytweezer.analyses.default.caf_tweezer_sites import (
    BRIGHT_Z,
    SiteSettings,
    caf_tweezer_sites,
    needed_results,
)
from pytweezer.experiment import Experiment, Integer, ListAxis, Number, Scan
from pytweezer.experiment.archive import ResultsArchive
from pytweezer.experiment.runner import open_writer


class TwoTraps(Experiment):
    """Two traps 20 µm apart along x, at 1 px per µm on the HamCam."""

    x = Number(0.0)
    rows = Integer(1)
    columns = Integer(2)
    spacing = Number(20e-6)
    angle = Number(0.0)
    blaze_x = Number(0.0)
    blaze_y = Number(0.0)
    site_centre_x = Number(100.0)
    site_centre_y = Number(60.0)
    site_scale = Number(1e6)
    site_angle = Number(0.0)

    def run_point(self):
        pass


#: Where the traps fall in a frame read from ROI origin (50, 20): x is
#: mirrored, so the trap at +10 µm is at sensor x 90.
TRAP_PIXELS = [(40, 40), (40, 60)]


def test_a_running_file_is_scored_at_the_sites_its_arguments_place(tmp_path):
    scan = Scan(axes=[ListAxis(argument="x", values=list(range(10)))])
    _, points, writer = open_writer(
        tmp_path / "run.h5", TwoTraps, {}, scan, {"rid": 1, "label": ""}
    )
    writer.record("hamcam_roi_origin", np.array([50, 20]))
    rows, columns = np.mgrid[:80, :100]
    spots = sum(
        50 * np.exp(-((rows - y) ** 2 + (columns - x) ** 2) / 8) for y, x in TRAP_PIXELS
    )
    noise = np.random.default_rng(0)
    for point in points[:6]:
        writer.begin_point(point)
        writer.record("hamcam_image", spots + noise.normal(size=spots.shape))
        writer.record("slm_array", 0)
        writer.end_point()
    archive = ResultsArchive(tmp_path)
    header = archive.load("run.h5", results=[])
    measurement = archive.load("run.h5", results=needed_results(header))

    result = caf_tweezer_sites(measurement, SiteSettings())

    assert measurement.status == "running"
    assert sorted(map(tuple, result.sites)) == TRAP_PIXELS
    assert result.shots == 6
    assert (result.z > BRIGHT_Z).all()
    assert result.trap_plane is None
    writer.close()
