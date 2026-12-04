import socket

import h5py
import pytest

from pytweezer.analyses.default import service
from pytweezer.analyses.default.analyser import AnalysisUnavailable, RemoteAnalyser
from pytweezer.analyses.default.registry import WIRE_TYPES
from pytweezer.analyses.default.service import analyse_file
from pytweezer.experiment.archive import ResultsArchive
from pytweezer.experiment.wire import from_wire, to_wire
from tests.helpers import write_run
from tests.test_results_analyses import cloud_fit_file

RELATIVE = "2026/12/03/000007_Sweep.h5"
RID = 7


def survival_file(root, n_done):
    """A run over ``x`` = 1, 2, 3 V recording a survival per point, as if ``n_done`` had run."""
    path = write_run(root / RELATIVE, rid=RID, record=lambda point: {"survival": 0.5})
    with h5py.File(path, "r+") as f:
        f.attrs.update(status="running", n_done=n_done)
    return path


def lifetime(root, rid=RID):
    return analyse_file(str(root), "trap_lifetime", RELATIVE, rid, to_wire("x"))


def test_a_running_file_is_reanalysed_with_its_new_points(tmp_path):
    path = survival_file(tmp_path, n_done=2)
    assert len(from_wire(lifetime(tmp_path)["result"], WIRE_TYPES).hold_time) == 2

    with h5py.File(path, "r+") as f:
        f.attrs["n_done"] = 3

    assert len(from_wire(lifetime(tmp_path)["result"], WIRE_TYPES).hold_time) == 3


def test_a_file_with_another_rid_is_refused(tmp_path):
    survival_file(tmp_path, n_done=3)

    assert lifetime(tmp_path, rid=RID + 1) == {
        "error": "wrong_file",
        "message": "This file is not the one on PH-BEAST at that path.",
    }


def test_an_unknown_analysis_is_a_version_mismatch(tmp_path):
    survival_file(tmp_path, n_done=3)

    reply = analyse_file(str(tmp_path), "from_the_future", RELATIVE, RID, None)

    assert reply["error"] == "version"


def test_a_failed_load_is_not_cached(tmp_path, monkeypatch):
    survival_file(tmp_path, n_done=3)
    failures = [OSError("mid-flush")]

    class FlakyArchive(ResultsArchive):
        def load(self, path, results=None):
            if failures and results:
                raise failures.pop()
            return super().load(path, results)

    monkeypatch.setattr(service, "ResultsArchive", FlakyArchive)

    assert lifetime(tmp_path)["error"] == "failed"
    assert "result" in lifetime(tmp_path)


def test_cloud_fit_reads_only_the_chosen_points_mean_image(tmp_path, monkeypatch):
    relative = cloud_fit_file(tmp_path)
    reads = []

    class RecordingArchive(ResultsArchive):
        def load(self, path, results=None):
            reads.append(("load", tuple(results or ())))
            return super().load(path, results)

        def point_result(self, path, name, index):
            reads.append(("point", name, index))
            return super().point_result(path, name, index)

    monkeypatch.setattr(service, "ResultsArchive", RecordingArchive)
    rid = ResultsArchive(tmp_path).load(relative, results=[]).attrs["rid"]

    reply = analyse_file(
        str(tmp_path), "cloud_fit", relative, rid, to_wire(("thorcam", "x", 3))
    )

    assert "result" in reply
    loaded = [name for read in reads if read[0] == "load" for name in read[1]]
    assert "thorcam_sigma_x" in loaded
    assert not [name for name in loaded if name.endswith("_mean_image")]
    assert [read for read in reads if read[0] == "point"] == [
        ("point", "thorcam_mean_image", 3)
    ]


def test_an_unreachable_service_is_unavailable():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    with pytest.raises(AnalysisUnavailable):
        RemoteAnalyser(("127.0.0.1", port), timeout=1).analyse(
            "trap_lifetime", RELATIVE, RID, "x"
        )


def test_a_running_files_older_loads_are_not_kept(tmp_path):
    path = survival_file(tmp_path, n_done=1)
    lifetime(tmp_path)
    for n_done in (2, 3):
        with h5py.File(path, "r+") as f:
            f.attrs["n_done"] = n_done
        lifetime(tmp_path)

    mine = [key for key in service._loaded if key[:2] == (str(tmp_path), RELATIVE)]
    assert [key[2] for key in mine] == [3]
