import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from pytweezer.experiment import Experiment, ListAxis, Number, Scan, load_measurement
from pytweezer.experiment.arguments import Bool, Choice, Integer, Text
from pytweezer.experiment.runner import open_writer
from pytweezer.experiment.sequence_differences import sequence_differences
from pytweezer.experiment.storage import (
    RecordError,
    find_measurement,
    highest_rid,
    measurement_relpath,
    read_arguments,
    read_header,
    read_motmaster_sequence,
    read_planned_points,
)


class Sweep(Experiment):
    x = Number(0.0, unit="V")

    def run_point(self):
        pass


class Configured(Experiment):
    x = Number(0.0, unit="V")
    mode = Choice(["fast", "slow"])
    n = Integer(3)
    flag = Bool(False)
    note = Text("")

    def run_point(self):
        pass


SCAN = Scan(axes=[ListAxis(argument="x", values=[1.0, 2.0, 3.0])])


def make_writer(path=None):
    """Returns ``(points, writer)`` for a three-point scan of ``Sweep``."""
    _, points, writer = open_writer(path, Sweep, {}, SCAN, {"rid": 7, "label": "t"})
    return points, writer


def test_results_and_constants_read_back_unchanged(tmp_path):
    path = tmp_path / "m.h5"
    points, writer = make_writer(path)
    writer.record("reference", np.arange(4, dtype=np.int16), unit="px")
    writer.record("settings", {"gain": 2, "taps": [1, 2]})
    writer.record("comment", "hello")
    writer.record("offset", 0.25, unit="V")
    images = [np.arange(6, dtype=np.uint16).reshape(2, 3) + 100 * i for i in range(3)]
    for point, image in zip(points, images):
        writer.begin_point(point)
        writer.record("image", image, unit="counts")
        writer.record("count", 10 * point.index)
        writer.record("flag", point.index == 1)
        writer.record("y", 0.1 * point.index, unit="mW")
        writer.record("amplitude", complex(point.index, -0.5))
        writer.record("note", f"point {point.index}")
        writer.record("meta", {"index": point.index, "tags": ["a", "b"]})
        writer.end_point()
    writer.close()

    m = load_measurement(path)
    assert m.results["image"].dtype == np.uint16
    np.testing.assert_array_equal(m.results["image"], np.stack(images))
    assert m.results["count"].dtype == np.int64
    assert list(m.results["count"]) == [0, 10, 20]
    assert m.results["flag"].dtype == bool
    assert list(m.results["flag"]) == [False, True, False]
    assert list(m.results["y"]) == [0.0, 0.1, 0.2]
    assert m.results["amplitude"].dtype == np.complex128
    assert list(m.results["amplitude"]) == [complex(i, -0.5) for i in range(3)]
    assert list(m.results["note"]) == ["point 0", "point 1", "point 2"]
    assert m.results["meta"] == [{"index": i, "tags": ["a", "b"]} for i in range(3)]
    assert m.constants["reference"].dtype == np.int16
    assert list(m.constants["reference"]) == [0, 1, 2, 3]
    assert m.constants["settings"] == {"gain": 2, "taps": [1, 2]}
    assert m.constants["comment"] == "hello"
    assert m.constants["offset"] == 0.25
    assert m.units == {
        "image": "counts",
        "y": "mW",
        "reference": "px",
        "offset": "V",
        **dict.fromkeys(
            ["count", "flag", "amplitude", "note", "meta", "settings", "comment"], ""
        ),
    }


def test_header_arguments_scan_and_source_read_back(tmp_path):
    path = tmp_path / "m.h5"
    scan = Scan(
        axes=[
            ListAxis(argument="mode", values=["slow", "fast"]),
            ListAxis(argument="x", values=[1.0, 2.0]),
        ],
        repetitions=2,
        order="shuffle",
    )
    _, points, writer = open_writer(
        path,
        Configured,
        {"n": 5, "note": "test run"},
        scan,
        {"rid": 12, "label": None, "submitter": "tw"},
    )
    writer.close()

    m = load_measurement(path)
    assert m.rid == 12
    assert m.attrs["class_name"] == "Configured"
    assert m.attrs["label"] == ""
    assert m.attrs["submitter"] == "tw"
    expected = {"x": 0.0, "mode": "fast", "n": 5, "flag": False, "note": "test run"}
    assert m.arguments == expected
    assert read_arguments(path) == expected
    assert type(m.arguments["n"]) is int and m.arguments["flag"] is False
    assert set(m.argument_schema) == set(expected)
    # The stored scan, with its shuffle seed, reproduces the order that was run.
    assert m.scan == scan
    planned = read_planned_points(path)
    assert [p.values for p in m.scan.points(Configured)] == [p.values for p in points]
    assert list(planned["mode"]) == [p.values["mode"] for p in points]
    assert all(type(mode) is str for mode in planned["mode"])
    assert list(planned["repetition"]) == [p.repetition for p in points]
    source = Path(__file__).read_text()
    assert m.source == {Configured.__module__: source}
    with h5py.File(path, "r") as f:
        stored_hash = f["source"][Configured.__module__].attrs["sha256"]
    assert stored_hash == hashlib.sha256(source.encode()).hexdigest()


def test_points_missing_a_result_are_flagged_and_left_blank():
    points, writer = make_writer()
    for point in points:
        writer.begin_point(point)
        if point.index != 1:
            writer.record("count", point.index)
            writer.record("y", float(point.index))
            writer.record("amplitude", complex(point.index, 1))
            writer.record("note", "seen")
            writer.record("meta", {"i": point.index})
        writer.end_point()
    m = load_measurement(writer.file)
    for name in ("count", "y", "amplitude", "note", "meta"):
        assert list(m.recorded[name]) == [True, False, True]
    assert list(m.results["count"][m.recorded["count"]]) == [0, 2]
    assert np.isnan(m.results["y"][1])
    assert np.isnan(m.results["amplitude"][1].real)
    assert np.isnan(m.results["amplitude"][1].imag)
    assert m.results["note"] == ["seen", None, "seen"]
    assert m.results["meta"] == [{"i": 0}, None, {"i": 2}]
    writer.close()


def test_a_result_refuses_values_that_would_be_recast():
    points, writer = make_writer()
    writer.begin_point(points[0])
    writer.record("image", np.ones((2, 3), dtype=np.uint16))
    writer.record("count", 3)
    writer.record("note", "text")
    writer.record("meta", {"a": 1})
    writer.end_point()
    writer.begin_point(points[1])
    with pytest.raises(RecordError, match="shape"):
        writer.record("image", np.ones((3, 2), dtype=np.uint16))
    with pytest.raises(RecordError, match="uint16"):
        writer.record("image", np.ones((2, 3), dtype=np.int32))
    with pytest.raises(RecordError, match="dtype int64"):
        writer.record("count", 2.5)
    with pytest.raises(RecordError, match="text"):
        writer.record("count", "4")
    with pytest.raises(RecordError, match="text"):
        writer.record("note", 4)
    with pytest.raises(RecordError, match="string"):
        writer.record("note", {"a": 1})
    with pytest.raises(RecordError, match="dict"):
        writer.record("meta", "plain")
    writer.record("count", np.uint8(4))  # widening loses nothing, so is allowed
    writer.end_point()
    m = load_measurement(writer.file)
    assert m.results["image"].dtype == np.uint16
    assert list(m.results["count"]) == [3, 4]
    assert m.results["note"] == ["text", None]
    assert m.results["meta"] == [{"a": 1}, None]
    writer.close()


def test_nothing_already_written_is_overwritten(tmp_path):
    path = tmp_path / "m.h5"
    points, writer = make_writer(path)
    writer.record("reference", 1.0)
    writer.begin_point(points[0])
    writer.record("y", 1.5)
    with pytest.raises(RecordError, match="twice"):
        writer.record("y", 2.5)
    writer.end_point()
    with pytest.raises(RecordError, match="already recorded"):
        writer.record("reference", 2.0)
    writer.close()

    with pytest.raises(FileExistsError):
        make_writer(path)
    m = load_measurement(path)
    assert m.n_done == 1
    assert list(m.results["y"]) == [1.5]
    assert m.constants["reference"] == 1.0


def test_file_is_readable_mid_run_up_to_the_last_finished_point(tmp_path):
    path = tmp_path / "m.h5"
    points, writer = make_writer(path)
    writer.begin_point(points[0])
    writer.record("y", 1.5, unit="counts")
    writer.end_point()
    writer.begin_point(points[1])
    writer.record("y", 2.5)
    m = load_measurement(path)
    assert m.status == "running"
    assert m.n_done == 1
    assert list(m.results["y"]) == [1.5]
    assert list(m.recorded["y"]) == [True]
    assert m.units["y"] == "counts"
    assert list(m.points["x"]) == [1.0]
    assert len(m.points["t_start"]) == 1
    planned = read_planned_points(path)
    assert list(planned["x"]) == [1.0, 2.0, 3.0]
    assert list(planned["index"]) == [0, 1, 2]
    writer.close()


def test_a_failed_point_is_not_counted_and_later_records_are_constants(tmp_path):
    path = tmp_path / "m.h5"
    points, writer = make_writer(path)
    writer.begin_point(points[0])
    writer.record("y", 1.0)
    writer.end_point()
    writer.begin_point(points[1])
    writer.record("y", 2.0)
    # As the runner does when run_point raises: abandon the point, run finish().
    writer.abandon_point()
    writer.record("y", 3.0)
    writer.finalise("failed", "Traceback: boom")
    writer.close()

    m = load_measurement(path)
    assert m.n_done == 1
    assert list(m.results["y"]) == [1.0]
    assert m.constants["y"] == 3.0
    header = read_header(path)
    assert header["status"] == "failed"
    assert header["error"] == "Traceback: boom"
    assert header["t_end"] != ""
    assert type(header["n_done"]) is int


def test_point_scalars_hold_only_this_points_numeric_scalars():
    points, writer = make_writer()
    writer.begin_point(points[0])
    writer.record("y", 1.5)
    writer.record("count", np.uint8(3))
    writer.record("flag", True)
    writer.record("image", np.zeros((2, 2)))
    writer.record("note", "text")
    writer.record("meta", {"a": 1})
    writer.end_point()
    assert writer.point_scalars == {"y": 1.5, "count": 3.0, "flag": 1.0}
    assert all(type(value) is float for value in writer.point_scalars.values())
    writer.begin_point(points[1])
    writer.record("y", 2.0)
    writer.end_point()
    assert writer.point_scalars == {"y": 2.0}
    writer.close()


def test_load_only_selected_results_but_know_all_shapes():
    points, writer = make_writer()
    writer.begin_point(points[0])
    writer.record("image", np.zeros((8, 8)))
    writer.record("y", 1.0)
    writer.record("note", "text")
    writer.end_point()
    m = load_measurement(writer.file, results=["y"])
    assert list(m.results) == ["y"]
    assert m.result_shapes == {"image": (8, 8), "y": (), "note": ()}
    assert m.result_kinds == {"image": "f", "y": "f", "note": "O"}
    writer.close()


def test_files_are_found_by_exact_rid_and_the_highest_rid_is_known(tmp_path):
    rel = measurement_relpath(42, "Sweep", datetime(2026, 3, 4, 5, 6, tzinfo=UTC))
    assert rel == Path("2026", "03", "04", "000042_Sweep.h5")
    assert highest_rid(tmp_path) == 0
    written = {}
    for day, rid in enumerate((100, 11, 1), start=1):
        path = tmp_path / measurement_relpath(
            rid, "Sweep", datetime(2026, 1, day, tzinfo=UTC)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        written[rid] = path
    (tmp_path / "2026" / "01" / "01" / "notes.h5").touch()
    (tmp_path / "999999_Stray.h5").touch()  # not in a YYYY/MM/DD folder
    assert highest_rid(tmp_path) == 100
    for rid, path in written.items():
        assert find_measurement(rid, tmp_path) == path
    with pytest.raises(FileNotFoundError):
        find_measurement(2, tmp_path)


def _ramp_record():
    """A linked MOTMaster record (as parsed from its JSON) with ramps sampled on every tick."""
    ramp = np.linspace(-1.0, 1.0, 1001).tolist()  # crosses zero
    calibrated = np.linspace(0.0, 1.0, 100)
    secondary = {
        "machine": "SECONDARY",
        "script": {"file": "b.cs", "sha256": "b", "text": "script b"},
        "analog": {
            "/PXI1Slot4": {
                "length": 2000,
                "channels": {"coils": {"ticks": [0], "values": [3], "volts": [3]}},
            }
        },
        "link": {"role": "secondary", "link_run_id": "run-1"},
    }
    channels = {
        "coils": {"ticks": list(range(100, 1101)), "values": ramp, "volts": list(ramp)},
        "vca": {
            "ticks": list(range(2000, 2100)),
            "values": calibrated.tolist(),
            "volts": (2 * calibrated).tolist(),
        },
        "aom": {"ticks": [0, 50], "values": [0, 2.5], "volts": [-0.0, 0.1 + 0.2]},
        "unused": {"ticks": [], "values": [], "volts": []},
    }
    return {
        "format": 1,
        "machine": "PRIMARY",
        "script": {"file": "a.cs", "sha256": "a", "text": "script a"},
        "parameters": {"tRamp": 1000},
        "analog": {"/PXI1Slot2": {"length": 5000, "channels": channels}},
        "link": {"role": "primary", "link_run_id": "run-1", "secondary": secondary},
    }


def _as_floats(record):
    """``record`` with analog values and volts as floats, as MOTMaster's doubles."""
    record = json.loads(json.dumps(record))
    for part in (record, record["link"]["secondary"]):
        for board in part["analog"].values():
            for channel in board["channels"].values():
                for key in ("values", "volts"):
                    channel[key] = [float(v) for v in channel[key]]
    return record


def _json(record):
    return json.dumps(record, sort_keys=True)


def _changed_record():
    """:func:`_ramp_record` with one parameter, one ramp point and the secondary's coils changed."""
    record = _ramp_record()
    record["parameters"]["tRamp"] = 1200
    record["analog"]["/PXI1Slot2"]["channels"]["coils"]["volts"][500] += 0.5
    secondary = record["link"]["secondary"]["analog"]["/PXI1Slot4"]["channels"]
    secondary["coils"]["volts"] = [4]
    return record


def test_motmaster_sequences_read_back_bit_for_bit(tmp_path):
    points, writer = make_writer(tmp_path / "m.h5")
    digests = [
        writer.record_motmaster_run(r) for r in (_ramp_record(), _changed_record())
    ]
    writer.close()
    for digest, record in zip(digests, (_ramp_record(), _changed_record())):
        expected = _as_floats(record)
        for part in (expected, expected["link"]["secondary"]):
            part["link"].pop("link_run_id")  # not kept
        # Equal JSON text means every float is equal bit for bit, -0.0 included.
        assert _json(read_motmaster_sequence(tmp_path / "m.h5", digest)) == _json(
            expected
        )


def test_a_sequence_has_the_same_key_and_record_as_in_a_schema_2_file(tmp_path):
    record = _ramp_record()
    for part in (record, record["link"]["secondary"]):
        part["script"].pop("text")
        part["link"].pop("link_run_id")
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    old_digest = hashlib.sha256(text.encode()).hexdigest()
    with h5py.File(tmp_path / "old.h5", "w") as f:
        f.create_dataset(
            f"motmaster/sequences/{old_digest}",
            data=np.frombuffer(text.encode(), np.uint8),
            compression="gzip",
        )
        for name in ("a", "b"):
            f[f"motmaster/scripts/{name}"] = np.frombuffer(
                f"script {name}".encode(), np.uint8
            )
    points, writer = make_writer(tmp_path / "new.h5")
    new_digest = writer.record_motmaster_run(_ramp_record())
    writer.close()

    assert new_digest == old_digest
    assert _json(read_motmaster_sequence(tmp_path / "old.h5", old_digest)) == _json(
        read_motmaster_sequence(tmp_path / "new.h5", new_digest)
    )


def _read_back(tmp_path, *records):
    points, writer = make_writer(tmp_path / "m.h5")
    digests = [writer.record_motmaster_run(record) for record in records]
    writer.close()
    return [read_motmaster_sequence(tmp_path / "m.h5", d) for d in digests]


def test_differences_name_each_changed_parameter_and_channel(tmp_path):
    lines = sequence_differences(
        *_read_back(tmp_path, _ramp_record(), _changed_record())
    )
    assert [line.split(":")[0] for line in lines] == [
        "analog./PXI1Slot2.channels.coils.volts",
        "link.secondary.analog./PXI1Slot4.channels.coils.volts",
        "parameters.tRamp",
    ]
    assert "1 of 1001 events differ, the first at tick 600" in lines[0]
