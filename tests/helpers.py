"""Helpers shared by several test modules (fixtures live in conftest.py)."""

import json
import threading
import time
from contextlib import contextmanager

import numpy as np
from PyQt6 import QtCore

from pytweezer.drivers.ni_cards import CardInfo
from pytweezer.experiment import Experiment, ListAxis, Number, Scan
from pytweezer.experiment.client import ExperimentManagerClient
from pytweezer.experiment.runner import open_writer
from pytweezer.experiments.rabi_demo import RabiDemo


def until(condition, timeout=5.0, qapp=None):
    """Poll ``condition`` until it holds or ``timeout`` passes; return its last value.

    Pass ``qapp`` to keep processing Qt events while waiting.
    """
    deadline = time.monotonic() + timeout
    while not (result := condition()) and time.monotonic() < deadline:
        if qapp is not None:
            qapp.processEvents()
        time.sleep(0.01)
    return result


def settle(qapp, thread_prefix, timeout=5.0):
    """Wait until no thread named ``thread_prefix...`` runs and its replies are shown.

    A reply signalled from a worker thread can land a processEvents() pass
    after the thread ends, hence several quiet passes in a row.
    """
    deadline = time.monotonic() + timeout
    quiet = 0
    while quiet < 3:
        assert time.monotonic() < deadline, f"{thread_prefix} threads never finished"
        qapp.processEvents()
        busy = any(t.name.startswith(thread_prefix) for t in threading.enumerate())
        quiet = 0 if busy else quiet + 1
        time.sleep(0.01)


class RecordingDB:
    """Stand-in for :class:`~pytweezer.database.writer.DBWriter` that records rows."""

    def __init__(self):
        self.runs = []
        self.points = []
        self.writes = []
        self.measurements = []
        self.closed = False

    def record_run(self, run):
        self.runs.append(dict(run))

    def record_point(self, rid, point_index, t_start, t_end, scan_values, scalars):
        self.points.append(
            {
                "rid": rid,
                "point_index": point_index,
                "t_start": t_start,
                "t_end": t_end,
                "scan_values": scan_values,
                "scalars": scalars,
            }
        )

    def write(self, measurement, fields, tags=None, time=None):
        self.writes.append((measurement, fields, tags, time))

    def reading_times(self, measurement):
        return {
            (field, time)
            for name, fields, _tags, time in self.writes
            if name == measurement
            for field in fields
        }

    def record_measurement(self, measurement, logger, interval_s, limits, active):
        self.measurements.append((measurement, logger, interval_s, limits, active))

    def close(self):
        self.closed = True


class FakeFeed(QtCore.QObject):
    """Stands in for the GUI's live queue/points feed from the Experiment Manager."""

    queue_changed = QtCore.pyqtSignal(dict)
    point_received = QtCore.pyqtSignal(dict)
    connection_changed = QtCore.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.connected = True
        self.rows = {}

    def points(self, rid):
        return list(self.rows.get(rid, []))

    def close(self):
        pass


class Sweep(Experiment):
    x = Number(0.0, unit="V")

    def run_point(self):
        pass


def _counts_and_image(point):
    counts = {} if point.index == 1 else {"counts": 10 * point.index}
    return counts | {"image": np.zeros((2, 2))}


def write_run(
    path,
    rid=7,
    points_run=None,
    point_s=0.0,
    scan=None,
    record=_counts_and_image,
    constants=None,
    units=None,
):
    """A run of ``Sweep`` over ``scan`` of which the first ``points_run`` ran.

    The scan is ``x`` = 1, 2, 3 V unless given. Each point records
    ``record(point)``, ``{result: value}``; by default a 2 x 2 ``image``, and
    ``counts`` except at point 1. Each point lasts at least ``point_s``, so a
    reading can be placed inside it. ``constants`` are recorded before the first
    point as ``{name: (value, unit)}``; ``units`` is ``{result: unit}``.
    """
    scan = scan or Scan(axes=[ListAxis(argument="x", values=[1.0, 2.0, 3.0])])
    _, points, writer = open_writer(path, Sweep, {}, scan, {"rid": rid, "label": "t"})
    for name, (value, unit) in (constants or {}).items():
        writer.record(name, value, unit=unit)
    for point in points[:points_run]:
        writer.begin_point(point)
        for name, value in record(point).items():
            writer.record(name, value, unit=(units or {}).get(name, ""))
        time.sleep(point_s)
        writer.end_point()
    writer.finalise("completed" if points_run in (None, len(points)) else "terminated")
    writer.close()
    return path


class FakeConnection:
    """Postgres at the network edge; records executemany() rows per table.

    Unless TimescaleDB is preloaded, CREATE EXTENSION timescaledb is FATAL: the
    server drops the connection rather than raising an ordinary error.
    """

    def __init__(self, sent, preloaded=True, schema_fails=False):
        self.sent = sent
        self.preloaded = preloaded
        self.schema_fails = schema_fails
        self.closed = False

    def execute(self, sql, params=None):
        if self.closed:
            raise ConnectionError("the connection is lost")
        if self.schema_fails:
            raise RuntimeError("permission denied for schema public")
        if "CREATE EXTENSION" in sql and not self.preloaded:
            self.closed = True
            raise ConnectionError('extension "timescaledb" must be preloaded')
        return self

    def fetchone(self):
        return (1,) if self.preloaded else None

    @contextmanager
    def transaction(self):
        yield

    @contextmanager
    def cursor(self):
        yield self

    def executemany(self, sql, rows):
        table = sql.split()[2]
        self.sent.setdefault(table, []).extend(rows)

    def close(self):
        self.closed = True


class FakeDatabase:
    """A connect() callable that can be switched between up and down."""

    def __init__(self, up=True, preloaded=True, schema_failures=0):
        self.up = up
        self.preloaded = preloaded
        self.schema_failures = schema_failures
        self.sent = {}

    def __call__(self, dsn):
        if not self.up:
            raise ConnectionError("database down")
        schema_fails = self.schema_failures > 0
        self.schema_failures -= 1
        return FakeConnection(self.sent, self.preloaded, schema_fails)


# A hardware file for the NI Cards driver tests, used with FakeIO.
HARDWARE = """
string dio = "/PXI1Slot4";
Boards.Add("digitalPattern2", dio);
string analog = "/PXI1Slot2";
Boards.Add("analogPattern", analog);
string tcl2 = "/PXI1Slot8";
Boards.Add("tclBoard2", tcl2);
string usb = "/Dev3";
Boards.Add("usbBoard2", usb);

AddDigitalOutputChannel("MOT3Shutter", dio, 3, 7);
AddDigitalOutputChannel("rbOPShutter", dio, 3, 7);
AddDigitalOutputChannel("MOT1Shutter", dio, 3, 5);
AddAnalogOutputChannel("v21Lock", analog + "/ao0", 0.0, 1.0);
AddAnalogOutputChannel("MOTCoilsCurrent", analog + "/ao1");
AddAnalogInputChannel("v00PD", analog + "/ai0", AITerminalConfiguration.Rse);
AddDigitalInputChannel("bXLockBlockFlag", analog, 0, 1);
AddAnalogInputChannel("sourceTemp", tcl2 + "/ai4", AITerminalConfiguration.Rse);
AddAnalogOutputChannel("v10Lock", usb + "/ao1", 0, 5);
"""


class FakeIO:
    """Cards as NI-DAQmx would report them; records what reaches the hardware."""

    def __init__(self):
        self.calls = []
        self.cards = {
            "PXI1Slot4": CardInfo(
                "PXI-6535",
                ao=[],
                ai=[],
                lines=[
                    "PXI1Slot4/port0/line10",
                    "PXI1Slot4/port3/line7",
                    "PXI1Slot4/port0/line2",
                    "PXI1Slot4/port3/line5",
                ],
                ao_range=(0.0, 0.0),
            ),
            "PXI1Slot2": CardInfo(
                "PXIe-6738",
                ao=["PXI1Slot2/ao0", "PXI1Slot2/ao1"],
                ai=["PXI1Slot2/ai0", "PXI1Slot2/ai1"],
                lines=["PXI1Slot2/port0/line1"],
                ao_range=(-10.0, 10.0),
            ),
            "PXI1Slot8": CardInfo(
                "PXI-6221",
                ao=["PXI1Slot8/ao0"],
                ai=["PXI1Slot8/ai4", "PXI1Slot8/ai9"],
                lines=["PXI1Slot8/port0/line0"],
                ao_range=(-10.0, 10.0),
            ),
        }

    def card(self, device):
        card = self.cards.get(device)
        if isinstance(card, Exception):
            raise card
        return card

    def write_do(self, physical, high):
        self.calls.append(("write_do", physical, high))

    def write_ao(self, physical, volts, low, high):
        self.calls.append(("write_ao", physical, volts, low, high))

    def read_ai(self, physicals, terminals):
        self.calls.append(("read_ai", list(physicals), list(terminals)))
        return [1.5] * len(physicals)

    def read_di(self, physicals):
        self.calls.append(("read_di", list(physicals)))
        return [True] * len(physicals)


DEMO = "pytweezer.experiments.rabi_demo"
OPTIMISER = "pytweezer.optimisers.demo_optimiser"
BROKEN = {
    "module": "pytweezer.experiments.broken",
    "classes": [],
    "warnings": [],
    "error": "Traceback (most recent call last):\n  ...\nSyntaxError: invalid syntax\n",
}


class StaticCatalogue:
    """A catalogue whose entries are given, never read from files."""

    def __init__(self, package, entries):
        self.package = package
        self._entries = entries
        self.busy = False
        self.rereading = set()

    def refresh(self):
        return False

    def poll(self):
        return False

    def describe_again(self, module):
        if module not in {entry["module"] for entry in self._entries}:
            raise KeyError(module)

    def entries(self):
        return self._entries

    def pending(self, module):
        return module in self.rereading

    def close(self):
        pass


def demo_schema(class_name="RabiDemo", reserves=("Rb MotMaster",), error=None):
    return RabiDemo.schema() | {
        "class_name": class_name,
        "reserves": None if reserves is None else list(reserves),
        "reserve_error": error,
    }


class InProcess:
    """Routes client requests straight into a manager, through JSON as on the wire."""

    def __init__(self, manager):
        self.manager = manager

    def request(self, payload, *, retry=True):
        return self.manager.handle(json.loads(json.dumps(payload)))

    def close(self):
        pass


def in_process_client(manager):
    client = ExperimentManagerClient(endpoint="tcp://127.0.0.1:1")
    client._req = InProcess(manager)
    return client


def motmaster_record(parameters, script="fake"):
    """JSON shaped as MOTMaster's ``GoCachedRecording`` record, with no events."""
    return json.dumps(
        {
            "format": 1,
            "machine": "fake",
            "script": {"file": f"{script}.cs", "sha256": script, "text": script},
            "parameters": dict(parameters or {}),
            "digital": {},
            "analog": {},
            "link": None,
        }
    )
