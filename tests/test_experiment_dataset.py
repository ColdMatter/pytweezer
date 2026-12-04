"""Dataset: getting a measurement's points and results out for analysis."""

import numpy as np
import pytest

from pytweezer.experiment import Dataset, Experiment, ListAxis, Number, Scan
from pytweezer.experiment.runner import open_writer, run_points
from pytweezer.experiment.task import Action


class Seen(Experiment):
    x = Number(0.0)

    def run_point(self):
        self.record("seen_x", self.x)
        self.record("count", 10 * self.point.index)
        self.record("image", np.full((2, 2), self.point.index, dtype=np.uint16))
        self.record("note", f"point {self.point.index}")


POINTS_RUN = 4
POINT_COLUMNS = ["index", "repetition", "x", "t_start", "t_end"]


@pytest.fixture
def dataset(tmp_path):
    """A shuffled 3-value scan with 2 repetitions, terminated after 4 of its 6 points."""
    scan = Scan(
        axes=[ListAxis(argument="x", values=[1.0, 2.0, 3.0])],
        repetitions=2,
        order="shuffle",
    )
    path = tmp_path / "m.h5"
    experiment, points, writer = open_writer(path, Seen, {}, scan, {"rid": 3})

    def control(progress):
        return Action.TERMINATE if progress.done == POINTS_RUN else Action.CONTINUE

    run_points(experiment, points, writer, control)
    writer.close()
    return Dataset(path)


def test_dataframe_has_a_row_per_point_run_in_run_order(dataset):
    frame = dataset.get_dataframe()
    assert list(frame.columns[:5]) == POINT_COLUMNS
    assert set(frame.columns[5:]) == {"seen_x", "count", "note"}
    assert list(frame["index"]) == list(range(POINTS_RUN))
    assert list(frame["x"]) == list(frame["seen_x"])
    assert list(frame["count"]) == [0, 10, 20, 30]
    # >= because Windows' clock can stamp consecutive points identically.
    assert (frame["t_start"].diff().dropna() >= 0).all()


def test_dict_stacks_each_points_array_result_in_run_order(dataset):
    images = dataset.get_dict()["image"]
    assert images.shape == (POINTS_RUN, 2, 2)
    for index, image in enumerate(images):
        np.testing.assert_array_equal(image, np.full((2, 2), index))


def test_array_holds_only_numeric_per_point_values(dataset):
    array = dataset.get_array()
    assert list(array.dtype.names[:5]) == POINT_COLUMNS
    assert set(array.dtype.names[5:]) == {"seen_x", "count"}
    assert list(array["count"]) == [0, 10, 20, 30]


def _linked_record(link_run_id):
    def part(machine, secondary):
        link = {"role": "primary" if secondary else "secondary"}
        if link_run_id is not None:
            link["link_run_id"] = link_run_id
        if secondary:
            link["secondary"] = secondary
        return {
            "machine": machine,
            "digital": {"/Dev1": {"edges": {"0": [10, 20]}}},
            "script": {"file": f"{machine}.cs", "sha256": machine, "text": machine},
            "link": link,
        }

    return part("PRIMARY", part("SECONDARY", None))


def test_repeats_of_a_linked_sequence_are_stored_once_and_read_back_whole(tmp_path):
    path = tmp_path / "m.h5"
    scan = Scan(axes=[ListAxis(argument="x", values=[1.0, 2.0])])
    _, points, writer = open_writer(path, Seen, {}, scan, {"rid": 1})
    for point, link_run_id in zip(points, ["run-a", "run-b"]):
        writer.begin_point(point)
        writer.record_motmaster_run(_linked_record(link_run_id))
        writer.end_point()
    writer.close()

    dataset = Dataset(path)
    assert len(set(dataset.motmaster_runs["sequence"])) == 1
    for point in (0, 1):
        assert dataset.motmaster_sequence(point) == _linked_record(None)


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    for rid, day in [(5, "2026/12/02"), (6, "2026/12/03"), (7, "2026/12/03")]:
        folder = root / day
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{rid:06d}_Seen.h5"
        experiment, points, writer = open_writer(
            path,
            Seen,
            {},
            Scan(axes=[ListAxis(argument="x", values=[1.0])]),
            {"rid": rid},
        )
        run_points(experiment, points, writer, lambda progress: Action.CONTINUE)
        writer.close()
    return root


def test_find_runs_lists_rids_newest_first_and_filters(data_root):
    runs = Dataset.find_runs(root=data_root)
    assert [run["rid"] for run in runs] == [7, 6, 5]
    assert {run["class_name"] for run in runs} == {"Seen"}
    assert [r["rid"] for r in Dataset.find_runs("2026/12/02", root=data_root)] == [5]
    assert Dataset.find_runs(class_name="Unseen", root=data_root) == []
    assert Dataset.find_runs(class_name="ee", root=data_root) == runs
    assert Dataset.find_runs(status="running", root=data_root) == []
    assert Dataset(runs[0]["rid"], root=data_root).rid == 7
