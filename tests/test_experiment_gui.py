"""Experiments tab widgets, offscreen, with a fake manager client and feed."""

import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6 import QtCore
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel, QMessageBox, QWidget

from pytweezer.experiment import (
    Choice,
    Experiment,
    Integer,
    LinearAxis,
    ListAxis,
    Number,
    Scan,
)
from pytweezer.experiment.client import ManagerError, ManagerUnavailable
from pytweezer.experiment.motmaster import (
    MotMaster,
    MotMasterExperiment,
    MotMasterNumber,
)
from pytweezer.experiment.queue import UNKNOWN_DEVICES, now
from pytweezer.experiment.recipes import Recipe
from pytweezer.experiment.saved_parameters import SavedParameter, SavedParameterChange
from pytweezer.experiment.task import Task, TaskRequest
from pytweezer.experiments.rabi_demo import RabiDemo
from pytweezer.GUI.experiments import queue_view
from pytweezer.GUI.experiments.arg_editor import ArgumentEditor, parse_list
from pytweezer.GUI.experiments.catalogue_view import CatalogueView
from pytweezer.GUI.experiments.motmaster_params import DeviceFetcher
from pytweezer.GUI.experiments.panel import ExperimentsPanel
from pytweezer.GUI.experiments.queue_view import (
    COLUMNS,
    QueueView,
    queue_summary,
)
from pytweezer.GUI.optimisers import OptimisersPanel
from pytweezer.GUI.saved_parameters import SavedParametersPanel, display_value
from pytweezer.optimisers.demo_bayesian import DemoBayesian
from pytweezer.optimisers.demo_staged_scan import DemoStagedScan
from pytweezer.optimisers.find_trap_sites import FindTrapSites
from tests.helpers import FakeFeed, settle, until


class Demo(Experiment):
    """A demo."""

    detuning = Number(-5e6, unit="MHz", scale=1e6, min=-20e6, max=0)
    shots = Integer(3, min=1)
    mode = Choice(["a", "b"])

    def run_point(self):
        pass


SCHEMA = Demo.schema()
MODULES = [
    {"module": SCHEMA["module"], "classes": [SCHEMA], "warnings": [], "error": None},
    {"module": "pytweezer.experiments.broken", "classes": [], "error": "boom"},
]


class FakeClient:
    def __init__(self):
        self.calls = []
        self.last = None
        self.recipes = []
        self.recipes_version = 0
        self.errors = {}
        self.modules = MODULES
        self.experiments_version = 1

    def call(self, command, **fields):
        self.calls.append((command, fields))
        if command in self.errors:
            raise ManagerError(self.errors[command])
        if command == "experiments":
            return {
                "ok": True,
                "modules": self.modules,
                "version": self.experiments_version,
            }
        if command == "recipes":
            return {
                "ok": True,
                "recipes": self.recipes,
                "version": self.recipes_version,
            }
        if command == "submit_recipe":
            return {"ok": True, "rid": 13}
        return {"ok": True}

    def submit(self, request):
        self.calls.append(("submit", request))
        return 12

    def last_request(self, module, class_name):
        return self.last

    def close(self):
        pass


def commands(client, name):
    return [fields for command, fields in client.calls if command == name]


def task(rid, status, **kwargs):
    return {
        "rid": rid,
        "status": status,
        "experiment": "pytweezer.experiments.rabi_demo",
        "class_name": "Demo",
        "args": {},
        "scan": {"axes": []},
        "priority": 0,
        "label": "",
        "pipeline": "main",
        "devices": None,
        "submitter": "me",
        "t_submit": "2026-10-07T12:00:00+01:00",
        "points_done": 1,
        "points_total": 4,
        "requested": None,
        "error": None,
        **kwargs,
    }


@pytest.fixture
def editor(qapp):
    editor = ArgumentEditor()
    editor.set_experiment(SCHEMA)
    return editor


class Calibrated(Experiment):
    blaze = Number(saved="slm_blaze_x", unit="um", scale=1e-6)

    def run_point(self):
        pass


CALIBRATED = Calibrated.schema()


@pytest.fixture
def calibrated(qapp):
    editor = ArgumentEditor()
    editor.set_saved_parameters({"slm_blaze_x": 48e-6})
    editor.set_experiment(CALIBRATED)
    return editor


def test_a_saved_backed_field_is_blank_and_shows_the_saved_value(calibrated):
    field = calibrated.rows["blaze"].value
    assert field.widget.text() == ""
    assert field.widget.placeholderText() == "48 um (saved)"
    assert calibrated.request().args == {"blaze": None}

    field.widget.setText("50")
    assert calibrated.rows["blaze"].label.property("state") == "modified"
    assert calibrated.request().args["blaze"] == pytest.approx(50e-6)

    field.widget.setText("fifty")
    with pytest.raises(ValueError, match="not a number"):
        calibrated.request()


def test_a_saved_value_changed_elsewhere_shows_in_the_blank_field(calibrated):
    calibrated.set_saved_parameters({})
    assert (
        "no saved slm_blaze_x"
        in calibrated.rows["blaze"].value.widget.placeholderText()
    )
    calibrated.set_saved_parameters({"slm_blaze_x": 51e-6})
    assert calibrated.rows["blaze"].value.widget.placeholderText() == "51 um (saved)"


def test_scanning_a_blank_saved_backed_argument_starts_at_its_saved_value(calibrated):
    row = calibrated.rows["blaze"]
    row.scan_button.setChecked(True)
    assert row.scan.start.value() == pytest.approx(48e-6)


def test_a_request_that_leaves_it_unset_loads_back_blank(calibrated):
    calibrated.rows["blaze"].value.widget.setText("50")
    calibrated.load_request(
        TaskRequest(experiment=CALIBRATED["module"], class_name="Calibrated")
    )
    assert calibrated.rows["blaze"].value.widget.text() == ""


def test_panel_refetches_saved_parameters_when_they_change(qapp):
    client, feed = FakeClient(), FakeFeed()
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    fetched = len(commands(client, "saved_parameters"))
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "saved_parameters_version": 7}
    )
    assert len(commands(client, "saved_parameters")) == fetched + 1


def test_form_shows_display_units_and_returns_si(editor):
    row = editor.rows["detuning"]
    assert row.value.widget.value() == pytest.approx(-5.0)
    assert row.unit.text() == "MHz"
    assert row.value.widget.minimum() == pytest.approx(-20)
    row.value.widget.setValue(-7.5)
    assert row.label.property("state") == "modified"
    request = editor.request()
    assert request.args == {"detuning": -7.5e6, "shots": 3, "mode": "a"}
    assert request.experiment == SCHEMA["module"]
    assert request.class_name == "Demo"


def test_optimisers_are_not_offered_in_the_experiments_tab(qapp):
    view = CatalogueView()
    view.set_modules(
        [
            {
                "module": "pytweezer.experiments.rabi_demo",
                "classes": [SCHEMA, DemoStagedScan.schema()],
                "warnings": [],
                "error": None,
            }
        ]
    )
    root = view.tree.invisibleRootItem()
    names = [root.child(i).text(0) for i in range(root.childCount())]
    assert names == ["Demo"]
    assert view.schema_for("pytweezer.experiments.rabi_demo", "DemoStagedScan") is None


class Tiny(Experiment):
    pulse = Number(2e-7, unit="s")

    def run_point(self):
        pass


def test_a_small_default_without_ndecimals_is_submitted_unchanged(qapp):
    editor = ArgumentEditor()
    editor.set_experiment(Tiny.schema())
    assert editor.request().args["pulse"] == pytest.approx(2e-7, rel=1e-12)
    assert editor.rows["pulse"].label.property("state") != "modified"


def test_scan_axes_and_point_count(editor):
    detuning = editor.rows["detuning"]
    detuning.scan_button.setChecked(True)
    assert detuning.label.property("state") == "scanned"
    detuning.scan.start.widget.setValue(-10)
    detuning.scan.stop.widget.setValue(0)
    detuning.scan.steps.setValue(5)
    mode = editor.rows["mode"]
    mode.scan_button.setChecked(True)
    mode.scan.values.setText("a, b")
    editor.repetitions.setValue(3)
    editor.order.setCurrentText("snake")
    assert editor.point_count.text() == "30 points"

    request = editor.request()
    assert "detuning" not in request.args and "mode" not in request.args
    assert request.scan.repetitions == 3 and request.scan.order == "snake"
    [linear, listed] = request.scan.axes
    assert (linear.start, linear.stop, linear.n) == (pytest.approx(-10e6), 0, 5)
    assert listed.values == ["a", "b"]
    assert len(request.scan.points(Demo)) == 30


def test_an_invalid_form_is_reported_not_submitted_or_saved(editor):
    emitted = []
    editor.submit_requested.connect(emitted.append)
    editor.save_recipe_requested.connect(emitted.append)
    shots = editor.rows["shots"]
    shots.scan_button.setChecked(True)
    shots.scan.mode.setCurrentText("list")
    shots.scan.values.setText("1, 0")
    editor.submit_button.click()
    editor.save_recipe_button.click()
    assert emitted == []
    assert "outside the allowed range" in editor.error.text()

    # Only MOTMaster script parameters are held to whole linear steps.
    shots.scan.mode.setCurrentText("linear")
    shots.scan.start.set_value(1)
    shots.scan.stop.set_value(2)
    shots.scan.steps.setValue(3)
    assert editor.request().scan.axes[0].argument == "shots"


def test_parse_list_handles_units_and_kinds():
    assert parse_list("-1, -2.5", SCHEMA["arguments"]["detuning"]) == [-1e6, -2.5e6]
    assert parse_list("true,0", {"kind": "bool"}) == [True, False]
    with pytest.raises(ValueError, match="not one of"):
        parse_list("c", SCHEMA["arguments"]["mode"])
    with pytest.raises(ValueError, match="empty"):
        parse_list(" , ", SCHEMA["arguments"]["shots"])


def test_load_request_round_trips(editor):
    request = TaskRequest(
        experiment=SCHEMA["module"],
        class_name="Demo",
        args={"shots": 5, "mode": "b", "removed_argument": 1},
        scan=Scan(
            axes=[LinearAxis(argument="detuning", start=-2e6, stop=-1e6, n=3)],
            repetitions=2,
            order="shuffle",
            seed=4,
        ),
        priority=3,
        label="again",
    )
    editor.load_request(request)
    again = editor.request()
    assert again.args == {"shots": 5, "mode": "b"}
    assert again.scan.axes == request.scan.axes
    assert (again.priority, again.label, again.scan.repetitions) == (3, "again", 2)
    editor.load_request(
        request.model_copy(
            update={"scan": Scan(axes=[ListAxis(argument="shots", values=[1, 2])])}
        )
    )
    assert editor.rows["shots"].scan.values.text() == "1, 2"


def test_form_submits_the_chosen_or_typed_pipeline(editor):
    assert editor.request().pipeline == "main"
    editor.pipeline.setCurrentText("CaF")
    assert editor.request().pipeline == "CaF"


def test_load_request_restores_the_pipeline(editor):
    request = editor.request().model_copy(update={"pipeline": "Rb"})
    editor.load_request(request)
    assert editor.pipeline.currentText() == "Rb"
    assert editor.request().pipeline == "Rb"


def test_set_pipelines_sorts_keeps_main_and_keeps_the_typed_name(editor):
    editor.pipeline.setCurrentText("custom")
    editor.set_pipelines(["Rb", "CaF"])
    items = [editor.pipeline.itemText(i) for i in range(editor.pipeline.count())]
    assert items == ["CaF", "Rb", "main"]
    assert editor.pipeline.currentText() == "custom"


def test_set_pipelines_with_unchanged_names_leaves_the_typing_alone(editor):
    editor.set_pipelines(["Rb"])
    line = editor.pipeline.lineEdit()
    line.setText("CaF2")
    line.setCursorPosition(2)
    editor.set_pipelines(["Rb", "main"])
    assert (line.text(), line.cursorPosition()) == ("CaF2", 2)


def test_panel_offers_pipelines_seen_in_the_queue(qapp):
    panel = ExperimentsPanel(client=FakeClient(), feed=FakeFeed())
    panel._queue_changed(
        {
            "running": [task(1, "running", pipeline="CaF")],
            "queue": [task(2, "queued", pipeline="Rb")],
            "history": [task(3, "done", pipeline="old")],
            "experiments_version": 1,
        }
    )
    combo = panel.editor.pipeline
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items == ["CaF", "Rb", "main", "old"]


def test_queue_view_rows_and_buttons(qapp, monkeypatch):
    opened = []
    monkeypatch.setattr(queue_view, "open_in_browser", opened.append)
    view = QueueView()
    view.set_snapshot(
        {
            "running": [task(3, "running", t_start="2026-10-07T12:01:00+01:00")],
            "queue": [task(4, "queued"), task(5, "held")],
            "history": [task(2, "failed", error="Traceback\nValueError: bad")],
        }
    )
    assert [view.table.item(r, 0).text() for r in range(4)] == ["3", "4", "5", "2"]
    status = COLUMNS.index("Status")
    assert "ValueError: bad" in view.table.item(3, status).toolTip()

    actions = []
    view.action_requested.connect(
        lambda command, fields: actions.append((command, fields))
    )
    view.table.selectRow(0)
    assert view.buttons["pause"].isEnabled() and not view.buttons["delete"].isEnabled()
    view.buttons["pause"].click()
    view.confirm = lambda question: False
    view.buttons["abort"].click()
    view.confirm = lambda question: True
    view.buttons["abort"].click()
    view.buttons["grafana"].click()
    assert len(opened) == 1 and "var-rid=3" in opened[0]

    view.table.selectRow(1)
    assert view.buttons["hold"].isEnabled() and not view.buttons["pause"].isEnabled()
    assert not view.buttons["grafana"].isEnabled(), "not started yet"
    view.buttons["raise"].click()
    assert actions == [
        ("pause", {"rid": 3}),
        ("abort", {"rid": 3}),
        ("set_priority", {"rid": 4, "priority": 1}),
    ]

    # selection survives a refresh
    view.set_snapshot({"running": [], "queue": [task(4, "queued")], "history": []})
    assert view.selected_task()["rid"] == 4


PIPELINE_SNAPSHOT = {
    "running": [
        task(43, "running", pipeline="background", devices=["Rb Camera"]),
        task(41, "running", pipeline="CaF", devices=["Rb MotMaster"]),
    ],
    "queue": [
        task(44, "queued", pipeline="Rb", waiting_for={"Rb MotMaster": 41}),
        task(45, "queued", pipeline="CaF"),
    ],
    "history": [],
}


def column_texts(view, name):
    column = COLUMNS.index(name)
    return [view.table.item(r, column).text() for r in range(view.table.rowCount())]


def visible_rids(view):
    return [
        view.table.item(r, 0).text()
        for r in range(view.table.rowCount())
        if not view.table.isRowHidden(r)
    ]


def test_queue_view_shows_pipeline_and_why_a_task_waits(qapp):
    view = QueueView()
    view.set_snapshot(PIPELINE_SNAPSHOT)
    assert column_texts(view, "RID") == ["41", "43", "44", "45"]
    assert column_texts(view, "Pipeline") == ["CaF", "background", "Rb", "CaF"]
    assert column_texts(view, "Status")[2:] == [
        "waiting: Rb MotMaster (RID 41)",
        "queued",
    ]
    status = COLUMNS.index("Status")
    blocked, free = (view.table.item(r, status).background() for r in (2, 3))
    assert blocked != free


def test_queue_view_says_when_a_head_waits_for_its_reservation(qapp):
    view = QueueView()
    view.set_snapshot(
        {
            "running": [],
            "queue": [
                task(50, "queued", pipeline="CaF"),
                task(51, "queued", pipeline="CaF"),
            ],
        }
    )
    assert column_texts(view, "Status") == ["waiting: reading experiments", "queued"]
    status = COLUMNS.index("Status")
    shade = view.table.item(0, status).background().color()
    assert shade == queue_view._ROW_SHADES["blocked"]

    view.set_snapshot(
        {
            "running": [task(41, "running", pipeline="Rb")],
            "queue": [task(52, "queued", waiting_for={UNKNOWN_DEVICES: 41})],
        }
    )
    assert column_texts(view, "Status")[1] == "waiting: all devices (RID 41)"


def test_pipeline_chips_count_and_filter(qapp):
    view = QueueView()
    view.set_snapshot(PIPELINE_SNAPSHOT)
    chips = view.chips
    assert [b.text() for b in chips.buttons.values()] == [
        "All",
        "background ●",
        "CaF ● 1",
        "Rb 1",
    ]
    assert chips.selected() is None
    assert visible_rids(view) == ["41", "43", "44", "45"]

    chips.buttons["CaF"].click()
    assert chips.selected() == "CaF"
    assert visible_rids(view) == ["41", "45"]

    view.set_snapshot(
        {**PIPELINE_SNAPSHOT, "running": [PIPELINE_SNAPSHOT["running"][0]]}
    )
    assert chips.selected() == "CaF", "45 still waits in CaF"
    view.set_snapshot({"running": [], "queue": [PIPELINE_SNAPSHOT["queue"][0]]})
    assert chips.selected() is None
    assert visible_rids(view) == ["44"]


def test_hiding_a_row_drops_its_selection(qapp):
    view = QueueView()
    view.set_snapshot(PIPELINE_SNAPSHOT)
    view.table.selectRow(0)
    view.chips.buttons["Rb"].click()
    assert view.selected_task() is None


def test_snapshot_without_running_list_renders(qapp):
    view = QueueView()
    snapshot = {"running": None, "queue": [task(4, "queued")], "history": []}
    view.set_snapshot(snapshot)
    assert column_texts(view, "RID") == ["4"]
    assert queue_summary(snapshot) == "nothing running, 1 waiting"


def test_details_list_pipeline_and_devices(qapp):
    view = QueueView()
    view.set_snapshot(PIPELINE_SNAPSHOT)
    view._show_details(0, 0)
    view._show_details(3, 0)
    texts = [box.text() for box in view.findChildren(QMessageBox)]
    assert any("Pipeline: CaF" in t and "Devices: Rb MotMaster" in t for t in texts)
    assert any("Devices: not yet known" in t for t in texts)
    view.set_snapshot({"queue": [task(46, "queued", devices=[])]})
    view._show_details(0, 0)
    assert any("Devices: none" in box.text() for box in view.findChildren(QMessageBox))


def test_queue_summary_counts_running_tasks():
    snapshot = {"running": [{"rid": 41}, {"rid": 43}], "queue": [{}] * 3}
    assert queue_summary(snapshot) == "2 running (41, 43), 3 waiting"
    assert queue_summary({"running": [], "queue": []}) == (
        "nothing running, nothing waiting"
    )


def test_queue_view_selects_nothing_when_the_selected_task_disappears(qapp):
    view = QueueView()
    view.set_snapshot({"queue": [task(4, "queued"), task(5, "queued")]})
    view.table.selectRow(0)
    view.set_snapshot({"queue": [task(5, "queued")]})
    assert view.selected_task() is None
    assert not view.buttons["delete"].isEnabled()


def test_terminate_acts_on_the_selected_task_else_the_newest_running(qapp):
    view = QueueView()
    older = task(7, "running", pipeline="a", t_start="2026-10-07T12:00:00+01:00")
    newer = task(5, "paused", pipeline="b", t_start="2026-10-07T12:05:00+01:00")
    actions = []
    view.action_requested.connect(lambda *action: actions.append(action))
    view.set_snapshot(
        {
            "running": [older, newer],
            "queue": [task(9, "queued")],
            "history": [task(3, "completed")],
        }
    )

    view.buttons["terminate"].click()
    view.table.selectRow(1)  # RID 7
    view.buttons["terminate"].click()
    view.table.selectRow(2)  # RID 9, waiting: cancelled
    view.buttons["terminate"].click()
    assert actions == [
        ("terminate", {"rid": 5}),
        ("terminate", {"rid": 7}),
        ("delete", {"rid": 9}),
    ]
    view.table.selectRow(3)  # finished: nothing to stop
    assert not view.buttons["terminate"].isEnabled()

    view.set_snapshot({"running": [{**newer, "requested": "terminate"}]})
    assert not view.buttons["terminate"].isEnabled()
    view.set_snapshot({"running": []})
    assert not view.buttons["terminate"].isEnabled()


def test_queue_keys_pause_terminate_and_abort(qapp, monkeypatch):
    view = QueueView()
    monkeypatch.setattr(view, "confirm", lambda question: True)
    actions = []
    view.action_requested.connect(lambda *action: actions.append(action))
    running = task(7, "running", t_start="2026-10-07T12:00:00+01:00")
    view.set_snapshot({"running": [running], "queue": [task(9, "queued")]})
    view.show()
    view.activateWindow()
    assert QTest.qWaitForWindowActive(view)  # shortcuts fire only in the active window
    view.table.setFocus()

    def press(key, modifier=QtCore.Qt.KeyboardModifier.NoModifier):
        QTest.keyClick(view.table, key, modifier)

    press(QtCore.Qt.Key.Key_Space)
    view.set_snapshot({"running": [{**running, "status": "paused"}]})
    press(QtCore.Qt.Key.Key_Space)
    press(QtCore.Qt.Key.Key_Delete)
    press(QtCore.Qt.Key.Key_Delete, QtCore.Qt.KeyboardModifier.ShiftModifier)
    assert actions == [
        (command, {"rid": 7}) for command in ("pause", "resume", "terminate", "abort")
    ]


def test_submit_row_stays_out_of_the_scrolled_arguments(editor):
    assert not editor.scroll.isAncestorOf(editor.submit_button)
    assert editor.scroll.isAncestorOf(editor.arguments_box)


def test_panel_submits_and_forwards_actions(qapp):
    client, feed = FakeClient(), FakeFeed()
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    assert panel.catalogue.select(SCHEMA["module"], "Demo")
    assert panel.editor.schema["class_name"] == "Demo"

    panel.editor.rows["shots"].value.widget.setValue(9)
    panel.editor.label.setText("first run")
    panel.editor.submit_button.click()
    [request] = commands(client, "submit")
    assert request.args["shots"] == 9 and "@" in request.submitter
    assert request.label == "first run"
    assert panel.editor.label.text() == ""
    assert "12" in panel.status.text()

    feed.queue_changed.emit(
        {
            "running": [task(12, "running")],
            "queue": [],
            "history": [],
            "experiments_version": 1,
        }
    )
    panel.queue_view.table.selectRow(0)
    panel.queue_view.buttons["terminate"].click()
    assert ("terminate", {"rid": 12}) in client.calls
    catalogue_fetches = len(commands(client, "experiments"))
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "experiments_version": 2}
    )
    assert len(commands(client, "experiments")) == catalogue_fetches + 1


def test_panel_prefills_last_request_and_keeps_drafts(qapp):
    client, feed = FakeClient(), FakeFeed()
    client.last = TaskRequest(
        experiment=SCHEMA["module"], class_name="Demo", args={"shots": 7}
    )
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    panel.catalogue.select(SCHEMA["module"], "Demo")
    assert panel.editor.rows["shots"].value.value() == 7

    panel.editor.rows["shots"].value.widget.setValue(8)
    panel._save_draft()
    panel._current_key = None
    panel._experiment_selected(SCHEMA)
    assert panel.editor.rows["shots"].value.value() == 8


def test_defaults_asks_for_a_fresh_description_and_applies_it(qapp):
    client, feed = FakeClient(), FakeFeed()
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    panel.catalogue.select(SCHEMA["module"], "Demo")
    panel.editor.rows["shots"].value.widget.setValue(9)

    panel.editor.defaults_button.click()
    assert commands(client, "describe_again") == [{"module": SCHEMA["module"]}]
    assert panel.editor.rows["shots"].value.value() == 9

    changed = {
        **SCHEMA,
        "arguments": {
            **SCHEMA["arguments"],
            "shots": {**SCHEMA["arguments"]["shots"], "default": 999},
        },
    }
    client.modules = [{**MODULES[0], "classes": [changed]}, MODULES[1]]
    client.experiments_version = 2
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "experiments_version": 2}
    )
    assert panel.editor.rows["shots"].value.value() == 999


def test_defaults_for_a_module_that_no_longer_imports_shows_its_error(qapp):
    client, feed = FakeClient(), FakeFeed()
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    panel.catalogue.select(SCHEMA["module"], "Demo")
    panel.editor.defaults_button.click()

    client.modules = [
        {
            "module": SCHEMA["module"],
            "classes": [],
            "warnings": [],
            "error": "Traceback (most recent call last):\nSyntaxError: oops",
        },
        MODULES[1],
    ]
    client.experiments_version = 2
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "experiments_version": 2}
    )
    assert "SyntaxError: oops" in panel.status.text()
    assert panel.status.property("state") == "crashed"


def test_defaults_with_the_manager_unreachable_leaves_the_form_alone(qapp):
    client = FakeClient()
    client.errors["describe_again"] = "not responding"
    panel = ExperimentsPanel(client=client, feed=FakeFeed())
    panel.refresh_catalogue()
    panel.catalogue.select(SCHEMA["module"], "Demo")
    panel.editor.rows["shots"].value.widget.setValue(77)

    panel.editor.defaults_button.click()
    assert panel.editor.rows["shots"].value.value() == 77
    assert "not responding" in panel.status.text()


def test_panel_resubmit_selects_the_experiment(qapp):
    panel = ExperimentsPanel(client=FakeClient(), feed=FakeFeed())
    panel.refresh_catalogue()
    panel.load_request(
        TaskRequest(experiment=SCHEMA["module"], class_name="Demo", args={"mode": "b"})
    )
    assert panel.catalogue.selected_key() == (SCHEMA["module"], "Demo")
    assert panel.editor.rows["mode"].value.value() == "b"
    panel.load_request(TaskRequest(experiment="gone", class_name="X"))
    assert "not in the catalogue" in panel.status.text()


class OldManagerMirror:
    """Holds the state a manager from before pipelines publishes."""

    def __init__(self, host, port, name, keep_mods=False):
        old_task = {
            key: value
            for key, value in task(3, "running").items()
            if key not in ("pipeline", "devices")
        }
        self.state = {
            "alive": 1.0,
            "running": old_task,
            "queue": [{**old_task, "rid": 4, "status": "queued"}],
            "history": [],
            "points": {"rid": 3, "rows": [{"index": 0}]},
        }
        self.mods = [
            {"action": "init", "struct": self.state},
            {"action": "append", "path": ["points", "rows"], "x": {"index": 1}},
        ]
        self.connected = True

    def drain(self):
        mods, self.mods = self.mods, []
        return mods

    def read(self, fn):
        return fn(self.state)

    def close(self):
        pass


def test_a_snapshot_from_an_older_manager_still_shows(qapp, monkeypatch):
    from pytweezer.GUI.experiments import feed as feed_module

    monkeypatch.setattr(feed_module, "SyncMirror", OldManagerMirror)
    feed = feed_module.ExperimentFeed(address=("old", 0), poll_interval_ms=10_000)
    snapshots, points = [], []
    feed.queue_changed.connect(snapshots.append)
    feed.point_received.connect(points.append)
    try:
        feed.poll()
        [snapshot] = snapshots
        assert points == [] and feed.points(3) == []
        assert [t["pipeline"] for t in snapshot["running"]] == ["main"]

        view = QueueView()
        view.set_snapshot(snapshot)
        assert column_texts(view, "RID") == ["3", "4"]
        panel = ExperimentsPanel(client=FakeClient(), feed=FakeFeed())
        panel._queue_changed(snapshot)
        assert column_texts(panel.queue_view, "Pipeline") == ["main", "main"]
    finally:
        feed.close()


def test_real_feed_signals_queue_changes_and_points(qapp):
    from sipyco.sync_struct import Notifier

    from pytweezer.GUI.experiments.feed import ExperimentFeed
    from pytweezer.servers.sync import SyncServer

    notifier = Notifier(
        {
            "alive": 0.0,
            "running": [],
            "queue": [],
            "history": [],
            "points": {"3": [{"index": 0, "scalars": {"n": 1.0}}]},
        }
    )
    server = SyncServer({"experiment": notifier}, "127.0.0.1", 0)
    feed = ExperimentFeed(address=("127.0.0.1", server.port), poll_interval_ms=20)
    snapshots, points, connections = [], [], []
    feed.queue_changed.connect(snapshots.append)
    feed.point_received.connect(points.append)
    feed.connection_changed.connect(connections.append)

    try:
        assert until(lambda: snapshots and connections == [True], qapp=qapp)
        assert "points" not in snapshots[0]
        assert feed.points(3) == [{"index": 0, "scalars": {"n": 1.0}}]
        assert feed.points(4) == []

        snapshots.clear()
        server.call(notifier.__setitem__, "alive", 1.0).result()
        server.call(notifier["points"]["3"].append, {"index": 1}).result()
        server.call(notifier["points"].__setitem__, "4", []).result()
        server.call(notifier["points"]["4"].append, {"index": 0}).result()
        server.call(notifier["points"].__delitem__, "3").result()
        assert until(lambda: len(points) == 2, qapp=qapp)
        assert until(lambda: feed.points(3) == [], qapp=qapp)
        assert points == [{"rid": 3, "index": 1}, {"rid": 4, "index": 0}]
        assert snapshots == [], "alive bumps and points are not queue changes"
        assert feed.points(4) == [{"index": 0}]

        server.call(notifier.__setitem__, "queue", [{"rid": 5}]).result()
        assert until(lambda: snapshots, qapp=qapp)
        assert snapshots[-1]["queue"] == [{"rid": 5, "pipeline": "main"}]
    finally:
        feed.close()
        server.close()


class Sequenced(MotMasterExperiment):
    """A MOTMaster experiment."""

    rb = MotMaster("Rb MotMaster", script="RbTweezerBasic")
    pulse = MotMasterNumber(1e-6, parameter="tPulse")


SEQUENCED = Sequenced.schema()
PARAMETERS = {
    "tDelay1": 5,
    "tPulse": 20e-6,
    "coil_current": 1.5,
    "label": "x",
    "enabled": True,
}


class Source:
    def __init__(self, parameters=None, error=None):
        self.parameters, self.error, self.calls = parameters, error, []

    def __call__(self, device, script):
        self.calls.append((device, script))
        if self.error:
            raise RuntimeError(self.error)
        return dict(self.parameters)


class SlowSource(Source):
    """Answers only once ``release`` is set."""

    def __init__(self, parameters):
        super().__init__(parameters)
        self.release = threading.Event()

    def __call__(self, device, script):
        self.release.wait(5)
        return super().__call__(device, script)


def sequenced_editor(source):
    editor = ArgumentEditor()
    editor.fetcher.threaded = False
    editor.set_parameter_source(source)
    editor.set_experiment(SEQUENCED)
    return editor


def sequenced_request(args=None, axes=()):
    return TaskRequest(
        experiment=SEQUENCED["module"],
        class_name="Sequenced",
        args=args or {},
        scan=Scan(axes=list(axes)),
    )


def load_before_fetch(qapp, request):
    """Load ``request`` while the script's parameters are still in flight.

    Returns the editor once the fetch has landed, and each row's kind before it.
    """
    source = SlowSource(PARAMETERS)
    editor = ArgumentEditor()
    editor.set_parameter_source(source)
    try:
        editor.set_experiment(SEQUENCED)
        editor.load_request(request)
        kinds = {name: row.schema["kind"] for name, row in editor.rows.items()}
    finally:
        source.release.set()
    assert until(lambda: editor.motmaster_box.defaults, qapp=qapp)
    return editor, kinds


def test_script_parameters_are_added_from_the_search(qapp):
    source = Source(PARAMETERS)
    editor = sequenced_editor(source)
    assert source.calls == [("Rb MotMaster", "RbTweezerBasic")]
    box = editor.motmaster_box
    assert box.defaults == {"tDelay1": 5, "tPulse": 20e-6, "coil_current": 1.5}
    offered = [label.split(" · ")[0] for label in box.completer.model().stringList()]
    assert offered == ["tDelay1", "coil_current"], "tPulse is declared as pulse"
    box.choose("tPulse")
    assert set(editor.rows) == {"pulse"}

    editor.show()
    QTest.keyClicks(box.search, "del")
    assert box.completer.completionCount() == 1
    QTest.keyClick(box.completer.popup(), QtCore.Qt.Key.Key_Down)
    QTest.keyClick(box.completer.popup(), QtCore.Qt.Key.Key_Return)
    editor.close()
    assert box.search.text() == ""
    row = editor.rows["tDelay1"]
    assert row.schema["kind"] == "integer" and row.value.value() == 5
    assert editor.request().args == {"pulse": 1e-6, "tDelay1": 5}


def test_selecting_the_experiment_again_reads_the_scripts_parameters_afresh(qapp):
    source = Source(PARAMETERS)
    editor = sequenced_editor(source)
    source.parameters = PARAMETERS | {"new_parameter": 1.0}
    editor.set_experiment(SEQUENCED)
    assert len(source.calls) == 2
    assert "new_parameter" in editor.motmaster_box.defaults


def test_a_searched_parameter_can_be_scanned_removed_and_reset(qapp):
    editor = sequenced_editor(Source(PARAMETERS))
    box = editor.motmaster_box
    box.choose("coil_current")
    row = editor.rows["coil_current"]
    assert row.schema["kind"] == "number" and row.value.value() == 1.5
    row.scan_button.setChecked(True)
    assert [axis.argument for axis in editor.request().scan.axes] == ["coil_current"]
    row.remove_button.click()
    assert "coil_current" not in editor.rows
    assert editor.request().scan.axes == []
    assert editor.point_count.text() == "1 point"

    box.choose("tDelay1")
    editor.reset_to_defaults()
    assert set(editor.rows) == {"pulse"}


def test_load_request_restores_searched_rows_and_flags_missing_ones(qapp):
    editor = sequenced_editor(Source(PARAMETERS))
    editor.load_request(
        sequenced_request(
            {"tDelay1": 9, "gone": 1.5},
            [LinearAxis(argument="coil_current", start=0, stop=2, n=3)],
        )
    )
    assert editor.rows["tDelay1"].value.value() == 9
    assert editor.rows["coil_current"].scanning
    assert "not in script" in editor.rows["gone"].label.toolTip()
    assert "not in script" not in editor.rows["tDelay1"].label.toolTip()
    assert editor.request().args == {"pulse": 1e-6, "tDelay1": 9, "gone": 1.5}


def test_load_request_leaves_out_the_dotted_names_of_older_requests(qapp):
    editor = sequenced_editor(Source(PARAMETERS))
    editor.load_request(
        sequenced_request({"rb.tDelay1": 9, "hamcam.gain": 600, "coil_current": 2})
    )
    assert set(editor.rows) == {"pulse", "coil_current"}
    assert editor.request().args == {"pulse": 1e-6, "coil_current": 2.0}


def test_a_script_parameter_named_like_an_argument_is_not_offered(qapp):
    editor = sequenced_editor(Source(PARAMETERS | {"pulse": 2.0}))
    offered = editor.motmaster_box.completer.model().stringList()
    assert not any(label.startswith("pulse") for label in offered)


def test_an_unreachable_sequencer_shows_the_error_and_a_retry(qapp):
    source = Source(error="no route to host")
    editor = sequenced_editor(source)
    box = editor.motmaster_box
    assert "no route to host" in box.status.text()
    assert not box.retry.isHidden()
    with pytest.raises(ValueError, match="tDelay1"):
        editor.add_motmaster_row("tDelay1")
    assert "tDelay1" not in editor.rows

    source.error, source.parameters = None, PARAMETERS
    box.retry.click()
    assert box.retry.isHidden() and "tDelay1" in box.defaults
    assert editor.request().args == {"pulse": 1e-6}


def test_a_threaded_fetch_is_delivered_on_the_gui_thread(qapp):
    fetcher = DeviceFetcher(Source(PARAMETERS))
    delivered = []
    fetcher.fetched.connect(
        lambda *args: delivered.append((args, threading.current_thread()))
    )
    fetcher.request("Rb MotMaster", "RbTweezerBasic")
    assert until(lambda: delivered, qapp=qapp)
    assert delivered[0][0] == (("Rb MotMaster", "RbTweezerBasic"), PARAMETERS)
    assert delivered[0][1] is threading.main_thread()


def test_the_panel_reads_simulated_sequencers_when_the_manager_simulates(qapp):
    feed = FakeFeed()
    panel = ExperimentsPanel(client=FakeClient(), feed=feed)
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "simulated": True}
    )
    parameters = panel.editor.fetcher.source("Rb MotMaster", "RbTweezerBasic")
    assert "tDelay1" in parameters


def test_rows_restored_before_the_fetch_are_retyped_from_the_script(qapp):
    axis = LinearAxis(argument="tDelay1", start=0, stop=4, n=5)
    editor, kinds_before = load_before_fetch(
        qapp, sequenced_request({"coil_current": 2}, [axis])
    )
    assert kinds_before["tDelay1"] == "number"
    assert kinds_before["coil_current"] == "integer"

    delay, current = editor.rows["tDelay1"], editor.rows["coil_current"]
    assert (delay.schema["kind"], delay.schema["default"]) == ("integer", 5)
    assert (current.schema["kind"], current.schema["default"]) == ("number", 1.5)
    assert delay.scanning and editor.request().scan.axes == [axis]
    assert current.value.value() == 2.0
    assert editor.request().args == {"pulse": 1e-6, "coil_current": 2.0}


def test_a_non_whole_value_for_an_integer_parameter_is_kept_and_reported(qapp):
    axis = LinearAxis(argument="tDelay1", start=0, stop=2.5, n=2)
    editor, _ = load_before_fetch(qapp, sequenced_request(axes=[axis]))
    row = editor.rows["tDelay1"]
    assert row.schema["default"] == 5 and row.scan.stop.value() == 2.5
    with pytest.raises(ValueError, match="tDelay1 is an integer parameter"):
        editor.request()


def test_an_integer_parameter_scans_in_whole_steps_but_a_draft_keeps_any(qapp):
    client = FakeClient()
    panel = ExperimentsPanel(client=client, feed=FakeFeed())
    editor = panel.editor
    editor.fetcher.threaded = False
    editor.set_parameter_source(Source(PARAMETERS))
    editor.set_experiment(SEQUENCED)
    panel._current_key = (SEQUENCED["module"], "Sequenced")
    editor.motmaster_box.choose("tDelay1")
    row = editor.rows["tDelay1"]
    row.scan_button.setChecked(True)
    row.scan.start.set_value(0)
    row.scan.stop.set_value(5)
    row.scan.steps.setValue(3)
    message = "tDelay1 is an integer parameter: 0 to 5 in 3 steps gives non-whole"
    with pytest.raises(ValueError, match=message):
        editor.request()
    editor.submit_button.click()
    assert commands(client, "submit") == []
    assert "non-whole" in editor.error.text()
    panel._save_draft()
    assert panel._drafts[panel._current_key].scan.axes[0].argument == "tDelay1"

    row.scan.stop.set_value(4)
    row.scan.steps.setValue(5)
    assert editor.request().scan.axes[0].raw_values() == [0, 1, 2, 3, 4]
    row.scan.mode.setCurrentText("list")
    row.scan.values.setText("1, 2, 7")
    assert editor.request().scan.axes[0].values == [1, 2, 7]


def recipe_dict(name="check", class_name="Demo", **kwargs):
    return Recipe(
        experiment=SCHEMA["module"],
        class_name=class_name,
        name=name,
        submitter="me@pc",
        **kwargs,
    ).model_dump(mode="json")


def recipe_panel(*recipes):
    client, feed = FakeClient(), FakeFeed()
    client.recipes = list(recipes)
    panel = ExperimentsPanel(client=client, feed=feed)
    panel.refresh_catalogue()
    return panel, client, feed


def recipe_menu_entries(editor):
    return [a.text() for a in editor.recipes_button.menu().actions() if a.text()]


def choose_recipe(editor, name, submenu=None):
    menu = editor.recipes_button.menu()
    if submenu is not None:
        menu = next(a.menu() for a in menu.actions() if a.text() == submenu)
    next(a for a in menu.actions() if a.text().rstrip("…") == name).trigger()


def tree_layout(item):
    """``{text: children}`` below ``item``, a leaf's children being ``None``."""
    return {
        item.child(i).text(0): tree_layout(item.child(i))
        if item.child(i).childCount()
        else None
        for i in range(item.childCount())
    }


def schema_in(module, class_name, doc=""):
    return {**SCHEMA, "module": module, "class_name": class_name, "doc": doc}


def test_catalogue_tree_is_the_folder_structure_with_one_item_per_experiment(qapp):
    package = "pytweezer.experiments"
    view = CatalogueView(package)
    view.set_modules(
        [
            {
                "module": f"{package}.cameras",
                "classes": [
                    schema_in(f"{package}.cameras", "ThorCamSettings"),
                    schema_in(f"{package}.cameras", "OrcaSettings"),
                ],
            },
            {
                "module": f"{package}.rb.tweezers.load",
                "classes": [schema_in(f"{package}.rb.tweezers.load", "LoadTweezers")],
            },
            {"module": f"{package}.rb.bases", "classes": []},
            {"module": f"{package}.rb.broken", "classes": [], "error": "boom"},
            {
                "module": f"{package}.caf.mot",
                "classes": [schema_in(f"{package}.caf.mot", "Mot")],
            },
        ]
    )
    assert tree_layout(view.tree.invisibleRootItem()) == {
        "caf": {"Mot": None},
        "rb": {"tweezers": {"LoadTweezers": None}, "broken.py": None},
        "OrcaSettings": None,
        "ThorCamSettings": None,
    }
    assert view.select(f"{package}.rb.tweezers.load", "LoadTweezers")

    view.filter.setText("rb")
    shown = [
        item.text(0)
        for item in view.tree.findItems(
            "", QtCore.Qt.MatchFlag.MatchContains | QtCore.Qt.MatchFlag.MatchRecursive
        )
        if not item.isHidden()
    ]
    assert shown == ["rb", "tweezers", "LoadTweezers", "broken.py"]


def test_docstrings_show_only_their_first_line(qapp):
    doc = "Atom number against loading time.\n\nScans the MOT loading time."
    schema = schema_in(SCHEMA["module"], "Demo", doc)
    view = CatalogueView()
    view.set_modules([{"module": SCHEMA["module"], "classes": [schema]}])
    assert view.select(SCHEMA["module"], "Demo")
    assert view.tree.currentItem().toolTip(0).splitlines()[0] == (
        "Atom number against loading time."
    )
    assert "Scans" not in view.tree.currentItem().toolTip(0)
    editor = ArgumentEditor()
    editor.set_experiment(schema)
    assert editor.doc.text() == "Atom number against loading time."


def test_a_catalogue_refresh_keeps_the_selection_quietly(qapp):
    view = CatalogueView()
    view.set_modules(MODULES)
    selected = []
    view.experiment_selected.connect(selected.append)
    assert view.select(SCHEMA["module"], "Demo")
    view.set_modules(MODULES)
    assert len(selected) == 1
    assert view.selected_key() == (SCHEMA["module"], "Demo")


def test_recipes_button_offers_only_the_current_experiments_recipes(qapp):
    panel, _client, _feed = recipe_panel(
        recipe_dict("b"), recipe_dict("a"), recipe_dict("x", class_name="Other")
    )
    assert not panel.editor.recipes_button.isEnabled()
    panel.catalogue.select(SCHEMA["module"], "Demo")
    assert panel.editor.recipes_button.isEnabled()
    assert recipe_menu_entries(panel.editor) == ["a", "b", "Submit now", "Delete"]


def test_panel_lists_recipes_and_refetches_when_they_change(qapp):
    panel, client, feed = recipe_panel(recipe_dict("a"))
    assert [r["name"] for r in panel.editor.recipes] == ["a"]
    fetches = len(commands(client, "recipes"))
    snapshot = {"running": [], "queue": [], "history": [], "recipes_version": 0}
    feed.queue_changed.emit(snapshot)
    assert len(commands(client, "recipes")) == fetches
    client.recipes = [recipe_dict("a"), recipe_dict("b")]
    feed.queue_changed.emit({**snapshot, "recipes_version": 1})
    assert [r["name"] for r in panel.editor.recipes] == ["a", "b"]


def test_choosing_a_recipe_fills_the_form_and_a_list_refresh_keeps_edits(qapp):
    recipe = recipe_dict("check", args={"shots": 5, "mode": "b"}, label="nightly")
    panel, client, feed = recipe_panel(recipe)
    panel.catalogue.select(SCHEMA["module"], "Demo")
    choose_recipe(panel.editor, "check")
    assert panel.editor.rows["shots"].value.value() == 5
    assert panel.editor.rows["mode"].value.value() == "b"
    assert panel.editor.label.text() == "nightly"
    assert panel.editor.recipe_name == "check"

    panel.editor.rows["shots"].value.widget.setValue(8)
    client.recipes = [recipe, recipe_dict("new")]
    feed.queue_changed.emit(
        {"running": [], "queue": [], "history": [], "recipes_version": 1}
    )
    assert panel.editor.rows["shots"].value.value() == 8
    assert panel.editor.recipe_name == "check"


def test_save_as_recipe_asks_for_a_name_and_confirms_a_replacement(qapp):
    panel, client, _feed = recipe_panel(recipe_dict("check"))
    panel.catalogue.select(SCHEMA["module"], "Demo")
    asked, confirmed = [], []
    panel.ask_recipe_name = lambda default: asked.append(default) or " new one "
    panel.confirm = lambda title, question: confirmed.append(question) or True
    panel.editor.rows["shots"].value.widget.setValue(4)
    panel.editor.save_recipe_button.click()
    [fields] = commands(client, "save_recipe")
    assert fields["recipe"]["name"] == "new one" and not fields["overwrite"]
    assert fields["recipe"]["args"]["shots"] == 4
    assert "@" in fields["recipe"]["submitter"]
    assert confirmed == [] and asked == [""]
    assert panel.editor.recipe_name == "new one"

    panel.ask_recipe_name = lambda default: "check"
    panel.confirm = lambda title, question: False
    panel.editor.save_recipe_button.click()
    assert len(commands(client, "save_recipe")) == 1
    panel.confirm = lambda title, question: True
    panel.editor.save_recipe_button.click()
    assert commands(client, "save_recipe")[-1]["overwrite"] is True

    panel.ask_recipe_name = lambda default: "  "
    panel.editor.save_recipe_button.click()
    assert len(commands(client, "save_recipe")) == 2


def test_submit_now_queues_the_recipe_or_shows_why_not(qapp):
    recipe = recipe_dict("check")
    panel, client, _feed = recipe_panel(recipe)
    panel.editor.recipe_action_requested.emit("submit", recipe)
    [fields] = commands(client, "submit_recipe")
    assert (fields["experiment"], fields["class_name"], fields["name"]) == (
        SCHEMA["module"],
        "Demo",
        "check",
    )
    assert "@" in fields["submitter"]
    assert "13" in panel.status.text()

    client.errors["submit_recipe"] = "Demo no longer has argument(s) ['old']"
    panel.editor.recipe_action_requested.emit("submit", recipe)
    assert "no longer has argument(s) ['old']" in panel.status.text()


def test_deleting_a_recipe_needs_confirmation(qapp):
    recipe = recipe_dict("check")
    panel, client, _feed = recipe_panel(recipe)
    panel.confirm = lambda title, question: False
    panel.editor.recipe_action_requested.emit("delete", recipe)
    assert commands(client, "delete_recipe") == []
    panel.confirm = lambda title, question: True
    panel.editor.recipe_action_requested.emit("delete", recipe)
    assert commands(client, "delete_recipe") == [
        {"experiment": SCHEMA["module"], "class_name": "Demo", "name": "check"}
    ]


class FakeSavedParameterClient:
    def __init__(self):
        self.calls = []
        self.unavailable = False
        self.parameters = [
            SavedParameter(
                key=key,
                value=value,
                group=group,
                updated_at=now(),
                updated_by="me@pc",
            )
            for key, value, group in [
                ("level", 3.0, "Resonances"),
                ("count", 4, "EMCCD"),
                ("enabled", True, "EMCCD"),
            ]
        ]

    def saved_parameters(self):
        if self.unavailable:
            raise ManagerUnavailable("not responding")
        return [parameter.model_copy() for parameter in self.parameters]

    def saved_parameter_history(self, key=None, *, limit=None):
        return []

    def set_saved_parameters(self, values, reason, who, **kwargs):
        self.calls.append(("set_saved_parameters", values, reason))
        return []

    def close(self):
        pass


def make_saved_panel(client=None, feed=None):
    panel = SavedParametersPanel(
        client=client or FakeSavedParameterClient(), feed=feed or FakeFeed()
    )
    panel.show()
    return panel


def test_apply_sends_the_value_with_its_reason(qapp):
    panel = make_saved_panel()
    panel.select("level")
    panel.value_edit.setText("3.1")
    panel.why_edit.setText("lifetime scan")
    panel.apply()
    assert panel.client.calls[-1] == (
        "set_saved_parameters",
        {"level": 3.1},
        "set by hand: lifetime scan",
    )


@pytest.mark.parametrize(
    "key, text", [("level", "4,05"), ("count", "4.5"), ("enabled", "yes")]
)
def test_a_value_of_the_wrong_type_is_refused_before_sending(qapp, key, text):
    panel = make_saved_panel()
    panel.select(key)
    panel.value_edit.setText(text)
    panel.apply()
    assert panel.client.calls == []
    assert panel.status.property("state") == "error"


def test_a_live_update_keeps_the_selection_and_an_unsent_edit(qapp):
    feed = FakeFeed()
    panel = make_saved_panel(feed=feed)
    panel.select("level")
    panel.value_edit.setText("3.1")
    panel.client.parameters[0].value = 3.05
    feed.queue_changed.emit({"saved_parameters_version": 7})
    assert panel.selected_key() == "level"
    assert panel.value_edit.text() == "3.1"


def test_a_group_header_cannot_be_made_current_and_keeps_an_unsent_edit(qapp):
    panel = make_saved_panel()
    panel.select("level")
    panel.value_edit.setText("3.1")
    panel.why_edit.setText("lifetime scan")
    panel.tree.setCurrentItem(panel.tree.topLevelItem(0))
    assert panel.selected_key() == "level"
    assert panel.tree.currentItem().text(0) == "level"
    assert panel.value_edit.text() == "3.1"
    assert panel.why_edit.text() == "lifetime scan"


@pytest.mark.parametrize(
    "value, shown",
    [([[1.0, 2.0]] * 64, "64 × 2 array"), ([1.0, 2.0], "2 array")],
)
def test_an_array_value_shows_its_shape(value, shown):
    assert display_value(value) == shown


def test_an_array_parameter_is_shown_but_not_editable(qapp):
    client = FakeSavedParameterClient()
    client.parameters.append(
        SavedParameter(
            key="trap_sites",
            value=[[1.0, 2.0]] * 3,
            updated_at=now(),
            updated_by="me@pc",
        )
    )
    panel = make_saved_panel(client=client)
    panel.select("trap_sites")
    assert panel.value_edit.text() == "3 × 2 array"
    assert not panel.value_edit.isEnabled()
    assert not panel.apply_button.isEnabled()
    assert panel.status.text() == "Arrays are set by accepting an optimiser's proposal"


def test_an_unreachable_manager_is_said_not_shown_as_current(qapp):
    client = FakeSavedParameterClient()
    client.unavailable = True
    panel = make_saved_panel(client=client)
    assert (
        panel.parameters_region.hint.text()
        == "Saved parameters: the Experiment Manager is not responding"
    )


def test_a_refresh_that_regroups_keys_keeps_the_selection_and_an_unsent_edit(qapp):
    feed = FakeFeed()
    panel = make_saved_panel(feed=feed)
    panel.select("enabled")
    panel.value_edit.setText("false")
    panel.why_edit.setText("trap off")
    level, count, _ = panel.client.parameters
    level.group = "EMCCD"
    count.group = "Camera"
    feed.queue_changed.emit({"saved_parameters_version": 8})
    assert panel.selected_key() == "enabled"
    assert panel.value_edit.text() == "false"
    assert panel.why_edit.text() == "trap off"


DEMO = "pytweezer.optimisers.demo"
STAGED = {**DemoStagedScan.schema(), "module": DEMO}
BAYESIAN = {**DemoBayesian.schema(), "module": DEMO}


def optimiser_schema(class_name, base=STAGED):
    return {**base, "class_name": class_name}


def run_file(rid, class_name):
    return f"2026/10/31/{rid:06d}_{class_name}.h5"


def finished_run(rid, status, class_name, **kwargs):
    return Task.model_validate(
        task(
            rid,
            status,
            experiment=DEMO,
            class_name=class_name,
            t_end="2026-10-31T10:41:00+00:00",
            h5_path=run_file(rid, class_name),
            **kwargs,
        )
    )


def staged_measurement(stages_done=2, proposed=None):
    proposed = (
        {"demo_resonance": 1.2, "demo_power": 0.9} if proposed is None else proposed
    )
    stage = np.repeat([0, 1], 3)[: 3 * stages_done]
    setting = np.array([0.0, 1.2, 2.4, 0.3, 0.6, 0.9])[: 3 * stages_done]
    return SimpleNamespace(
        status="completed",
        constants={
            **{f"proposed.{key}": value for key, value in proposed.items()},
            "stages_done": stages_done,
            "stages_total": 2,
        },
        results={
            "stage": stage,
            "setting": setting,
            "objective": np.linspace(100.0, 600.0, len(stage)),
        },
    )


def bayesian_measurement():
    return SimpleNamespace(
        status="completed",
        constants={
            "proposed.demo_resonance": 1.3,
            "proposed.demo_power": 1.0,
            "evaluations_done": 3,
            "evaluations_total": 3,
        },
        results={
            "objective": np.array([300.0, 900.0, 600.0]),
            "detuning": np.array([0.0, 1.3, 2.0]),
            "power": np.array([0.5, 1.0, 0.8]),
        },
    )


class FakeArchive:
    def __init__(self, files):
        self.files = files

    def load(self, path, results=None):
        found = self.files[path]
        if isinstance(found, Exception):
            raise found
        return found


class FakeOptimiserClient:
    def __init__(self, schemas, tasks, accepted_rids=()):
        self.calls = []
        self.refusal = None
        self.recipe_args = {}
        self.last_requests = {}
        self.schemas = schemas
        self.tasks = tasks
        self.changes = [
            SavedParameterChange(
                time=now(),
                who="me@pc",
                key="demo_resonance",
                old=1.0,
                new=1.1,
                reason=f"accepted from run {rid}",
                rid=rid,
            )
            for rid in accepted_rids
        ]
        self.parameters = [
            SavedParameter(key=key, value=value, updated_at=now(), updated_by="me@pc")
            for key, value in [("demo_resonance", 1.0), ("demo_power", 0.5)]
        ]

    def optimisers(self):
        return [
            {"module": DEMO, "classes": self.schemas, "warnings": [], "error": None}
        ]

    def history(self, before_rid=None, limit=50):
        return list(self.tasks)

    def recipes(self, experiment=None, class_name=None):
        return [
            Recipe(experiment=DEMO, class_name="DemoStagedScan", name=name, args=args)
            for name, args in self.recipe_args.items()
        ]

    def last_request(self, experiment, class_name):
        return self.last_requests.get(class_name)

    def save_recipe(self, recipe, overwrite=False):
        self.calls.append(("save_recipe", recipe.name, recipe.args, overwrite))
        self.recipe_args[recipe.name] = recipe.args

    def delete_recipe(self, experiment, class_name, name):
        self.calls.append(("delete_recipe", name))
        del self.recipe_args[name]

    def submit(self, request):
        self.calls.append(("submit", request.class_name, request.args))
        return 60

    def terminate(self, rid):
        self.calls.append(("terminate", rid))

    def saved_parameters(self):
        return list(self.parameters)

    def saved_parameter_history(self, key=None, *, rid=None, limit=None):
        return [change for change in self.changes if rid in (None, change.rid)]

    def set_saved_parameters(self, values, reason, who, *, rid=None, **kwargs):
        self.calls.append(("set_saved_parameters", values, reason, rid))
        self.set_options = kwargs
        if self.refusal:
            raise ManagerError(self.refusal)
        saved = {parameter.key: parameter for parameter in self.parameters}
        changes = [
            SavedParameterChange(
                time=now(),
                who=who,
                key=key,
                old=saved[key].value if key in saved else None,
                new=value,
                reason=reason,
                rid=rid,
            )
            for key, value in values.items()
        ]
        for key, value in values.items():
            if key in saved:
                saved[key].value = value
            else:
                self.parameters.append(
                    SavedParameter(
                        key=key, value=value, updated_at=now(), updated_by=who
                    )
                )
        self.changes = changes + self.changes
        return changes

    def close(self):
        pass


def make_optimisers_panel(
    schemas=None, tasks=None, files=None, accepted_rids=(), archive=None
):
    if schemas is None:
        schemas = [STAGED, BAYESIAN]
        tasks = [
            finished_run(41, "completed", "DemoStagedScan"),
            finished_run(40, "completed", "DemoBayesian"),
        ]
        files = {
            run_file(41, "DemoStagedScan"): staged_measurement(),
            run_file(40, "DemoBayesian"): bayesian_measurement(),
        }
    panel = OptimisersPanel(
        client=FakeOptimiserClient(schemas, tasks, accepted_rids),
        feed=FakeFeed(),
        archive=archive or FakeArchive(files),
    )
    panel.show()
    settle(QtCore.QCoreApplication.instance(), "Optimisers read")
    return panel


def selected(panel, class_name):
    panel.select(DEMO, class_name)
    settle(QtCore.QCoreApplication.instance(), "Optimisers read")


FIT = optimiser_schema("FindTrapSites", base={**FindTrapSites.schema(), "module": DEMO})
FIT_SITES = np.array([[10.0, 10.0], [10.0, 20.0], [20.0, 10.0]])


def fit_measurement():
    return SimpleNamespace(
        status="completed",
        constants={
            "proposed.trap_sites": FIT_SITES + [220, 110],
            "proposed.trap_threshold": np.float64(120.0),
            "proposed.trap_window_size": np.int64(5),
            "proposed.trap_feature_size": np.int64(10),
            "proposed.trap_geometry": np.zeros((3, 2)),
        },
        results={
            "calibration_image": np.zeros((1, 40, 40)),
            "roi_sites": FIT_SITES[None],
        },
    )


def make_fit_panel():
    panel = make_optimisers_panel(
        [FIT],
        [finished_run(42, "completed", "FindTrapSites")],
        {run_file(42, "FindTrapSites"): fit_measurement()},
    )
    panel.select(DEMO, "FindTrapSites")
    return panel


def proposal_texts(panel):
    return [label.text() for label in panel._proposal_widget.findChildren(QLabel)]


def last_run_text(panel, class_name):
    row = panel.rows[(DEMO, class_name)]
    return row.item.text(row.LAST_RUN)


def test_rows_show_each_run_state(qapp):
    names = ["Running", "Failed", "Partial", "Accepted", "Unaccepted"]
    tasks = [
        finished_run(2, "failed", "Failed"),
        finished_run(3, "terminated", "Partial"),
        finished_run(4, "completed", "Accepted"),
        finished_run(5, "completed", "Unaccepted"),
    ]
    files = {
        run_file(2, "Failed"): staged_measurement(stages_done=0, proposed={}),
        run_file(3, "Partial"): staged_measurement(
            stages_done=1, proposed={"demo_resonance": 1.2}
        ),
        run_file(4, "Accepted"): staged_measurement(),
        run_file(5, "Unaccepted"): staged_measurement(),
    }
    panel = make_optimisers_panel(
        [optimiser_schema(name) for name in names], tasks, files, accepted_rids=[4]
    )
    running = task(
        1,
        "running",
        experiment=DEMO,
        class_name="Running",
        points_done=31,
        points_total=80,
    )
    panel.feed.queue_changed.emit({"running": [running], "queue": [], "history": []})
    states = {name: panel.rows[(DEMO, name)].state for name in names}
    assert states == {
        "Running": "running",
        "Failed": "failed",
        "Partial": "partial",
        "Accepted": "accepted",
        "Unaccepted": "not accepted",
    }
    assert "stage 1 of 2 finished" in last_run_text(panel, "Partial")
    assert "31 of 80" in last_run_text(panel, "Running")


@pytest.mark.parametrize("status", ["queued", "running"])
def test_run_is_disabled_while_queued_or_running(qapp, status):
    panel = make_optimisers_panel()
    active = task(50, status, experiment=DEMO, class_name="DemoStagedScan")
    snapshot = {"running": [], "queue": [], "history": []}
    snapshot["running" if status == "running" else "queue"].append(active)
    panel.feed.queue_changed.emit(snapshot)
    panel.select(DEMO, "DemoStagedScan")
    assert not panel.run_button.isEnabled()
    panel.select(DEMO, "DemoBayesian")
    assert panel.run_button.isEnabled()

    finished = {**active, "status": "completed"}
    panel.feed.queue_changed.emit({"running": [], "queue": [], "history": [finished]})
    panel.select(DEMO, "DemoStagedScan")
    assert panel.run_button.isEnabled()


def test_an_array_proposal_shows_its_shape_and_unit_and_is_accepted_as_a_list(qapp):
    panel = make_fit_panel()
    assert "3 × 2 array px" in proposal_texts(panel)

    panel.accept()

    _, values, _, rid = panel.client.calls[-1]
    assert rid == 42
    assert values["trap_sites"] == (FIT_SITES + [220, 110]).tolist()
    assert type(values["trap_window_size"]) is int


def test_accept_creates_missing_keys_with_the_optimisers_units_and_group(qapp):
    panel = make_fit_panel()
    panel.accept()
    assert panel.client.set_options == {
        "create": True,
        "group": "Tweezer array",
        "units": FIT["optimiser"]["units"],
    }


def test_a_fit_run_shows_its_image_with_a_square_at_each_site(qapp):
    panel = make_fit_panel()
    image, squares = panel.plots.drawing.image, panel.plots.drawing.squares
    assert image.image.shape == (40, 40)
    centres = sorted((point.pos().y(), point.pos().x()) for point in squares.points())
    assert centres == sorted(map(tuple, FIT_SITES))
    assert {point.size() for point in squares.points()} == {5}


def test_a_staged_plot_shows_its_setting_from_the_reference_in_the_stages_unit(qapp):
    from pytweezer.GUI.views.optimiser_plots import _StagedPlots

    schema = {
        "optimiser": {
            "kind": "staged",
            "objective": "counts",
            "settings": ["v0"],
            "proposes": ["caf_laser_v0"],
            "setting_units": [["MHz", 1e-6]],
            "units": {"caf_laser_v0": "THz"},
        }
    }
    plots = _StagedPlots((1, "staged"), schema)
    plots.update(
        {
            "stage": np.zeros(3),
            "setting": np.array([494.431873, 494.431874, 494.431876]),
            "objective": np.array([1.0, 3.0, 2.0]),
            "reference": np.full(3, 494.431874),
        },
        {"proposed.caf_laser_v0": 494.431874},
    )
    stage = plots.stages[0]
    assert list(stage.shots.xData) == pytest.approx([-1.0, 0.0, 2.0])
    assert stage.line.value() == pytest.approx(0.0, abs=1e-6)
    assert "from 494.431874 THz" in stage.plot.getPlotItem().titleLabel.text


def test_a_live_fit_run_plots_nothing_until_its_file_is_read(qapp):
    from pytweezer.experiment.optimiser_curves import live_results
    from pytweezer.GUI.views.optimiser_plots import _FitPlots

    plots = _FitPlots((42, "fit"), FIT)
    live = live_results(
        [{"index": 0, "scalars": {"scale": 2.0}}], ["calibration_image", "roi_sites"]
    )
    assert plots.update(live, {}) is False
    assert len(plots.squares.points()) == 0


def test_a_fits_values_are_accepted_together(qapp):
    panel = make_fit_panel()
    boxes = panel.accept_rows.values()
    assert all(box.isChecked() and not box.isEnabled() for box in boxes)
    panel.accept()
    _, values, _, _ = panel.client.calls[-1]
    assert set(values) == set(FIT["optimiser"]["proposes"])


def test_a_search_creates_no_saved_parameter(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoStagedScan")
    panel.accept()
    assert panel.client.set_options["create"] is False


def test_a_fit_plans_one_fit(qapp):
    panel = make_fit_panel()
    assert panel.forms[(DEMO, "FindTrapSites")].planned() == "1 fit"


def test_accept_writes_only_ticked_rows_with_the_run(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoStagedScan")
    panel.accept_rows["demo_power"].setChecked(False)
    panel.accept()
    assert panel.client.calls[-1] == (
        "set_saved_parameters",
        {"demo_resonance": 1.2},
        "accepted from run 41",
        41,
    )


applied = []


class ApplyingStagedScan(DemoStagedScan):
    failure = None

    @classmethod
    def apply(cls, proposals):
        applied.append(proposals)
        if cls.failure:
            raise cls.failure


def make_applying_panel(monkeypatch, *other_tasks):
    applied.clear()
    monkeypatch.setitem(sys.modules, DEMO, sys.modules[__name__])
    panel = make_optimisers_panel(
        [
            {
                **ApplyingStagedScan.schema(),
                "module": DEMO,
                "reserves": ["CaF MotMaster", "CaF ThorCam"],
            }
        ],
        [finished_run(41, "completed", "ApplyingStagedScan"), *other_tasks],
        {run_file(41, "ApplyingStagedScan"): staged_measurement()},
    )
    panel.select(DEMO, "ApplyingStagedScan")
    return panel


@pytest.fixture
def applying_panel(qapp, monkeypatch):
    return make_applying_panel(monkeypatch)


def accept_and_wait(panel):
    panel.accept()
    settle(QtCore.QCoreApplication.instance(), "Optimisers apply")


def test_accepting_calls_apply_with_exactly_the_ticked_values(applying_panel):
    applying_panel.accept_rows["demo_power"].setChecked(False)
    accept_and_wait(applying_panel)
    assert applied == [{"demo_resonance": 1.2}]
    assert applying_panel.status.text().endswith("and applied")
    assert applying_panel.status.property("state") != "error"


def test_a_failing_apply_leaves_the_values_saved_and_says_so(
    applying_panel, monkeypatch
):
    monkeypatch.setattr(
        ApplyingStagedScan, "failure", RuntimeError("wavemeter lock lost")
    )
    accept_and_wait(applying_panel)
    saved = {p.key: p.value for p in applying_panel.client.parameters}
    assert saved["demo_resonance"] == 1.2
    assert saved["demo_power"] == 0.9
    assert applying_panel.rows[(DEMO, "ApplyingStagedScan")].state == "accepted"
    assert applying_panel.status.property("state") == "error"
    assert applying_panel.status.text() == (
        "Accepted run 41, but applying ApplyingStagedScan failed: wavemeter lock lost"
    )


@pytest.mark.parametrize(
    "devices, applies",
    [(["CaF MotMaster", "Rb MotMaster"], False), (["Rb MotMaster"], True)],
    ids=["shares-a-device", "shares-none"],
)
def test_accepting_does_not_apply_under_a_run_using_the_same_devices(
    qapp, monkeypatch, devices, applies
):
    running = Task.model_validate(
        task(57, "running", experiment=DEMO, class_name="Other", devices=devices)
    )
    panel = make_applying_panel(monkeypatch, running)
    accept_and_wait(panel)
    saved = {p.key: p.value for p in panel.client.parameters}
    assert saved["demo_resonance"] == 1.2
    if applies:
        assert applied == [{"demo_resonance": 1.2, "demo_power": 0.9}]
        assert panel.status.text().endswith("and applied")
    else:
        assert applied == []
        assert panel.status.property("state") == "error"
        assert panel.status.text() == (
            "Accepted: 2 values changed; not applied: run 57 is using CaF MotMaster"
        )


def test_an_optimiser_without_apply_is_accepted_without_importing_it(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoStagedScan")
    panel.accept()
    assert panel.status.text() == "Accepted: 2 values changed"
    assert panel.status.property("state") != "error"


def test_a_failed_run_offers_no_accept(qapp):
    panel = make_optimisers_panel(
        [STAGED],
        [finished_run(41, "failed", "DemoStagedScan")],
        {run_file(41, "DemoStagedScan"): staged_measurement(stages_done=1)},
    )
    panel.select(DEMO, "DemoStagedScan")
    assert panel.accept_rows == {}
    assert not panel.accept_button.isEnabled()
    panel.accept()
    assert panel.client.calls == []


def test_a_run_with_no_proposals_offers_no_accept(qapp):
    panel = make_optimisers_panel(
        [STAGED],
        [finished_run(41, "terminated", "DemoStagedScan")],
        {run_file(41, "DemoStagedScan"): staged_measurement(0, proposed={})},
    )
    panel.select(DEMO, "DemoStagedScan")
    assert panel.accept_rows == {}
    assert not panel.accept_button.isEnabled()


def test_a_refused_accept_changes_nothing_and_says_why(qapp):
    panel = make_optimisers_panel()
    panel.client.refusal = "no saved parameter 'demo_power'"
    panel.select(DEMO, "DemoStagedScan")
    panel.accept()
    assert len(panel.client.calls) == 1
    assert panel.status.property("state") == "error"
    assert "no saved parameter 'demo_power'" in panel.status.text()


@pytest.mark.parametrize(
    ("saved", "status"),
    [
        ({"demo_resonance": 1.2, "demo_power": 0.9}, "nothing changed"),
        ({"demo_resonance": 1.2, "demo_power": 0.5}, "1 value changed"),
    ],
)
def test_accepting_marks_the_run_accepted_and_counts_what_changed(qapp, saved, status):
    panel = make_optimisers_panel()
    for parameter in panel.client.parameters:
        parameter.value = saved[parameter.key]
    panel.refresh()
    panel.select(DEMO, "DemoStagedScan")
    panel.accept()
    assert panel.rows[(DEMO, "DemoStagedScan")].state == "accepted"
    assert status in panel.status.text()


class UnexpectedRemoteError(Exception):
    pass


def test_a_file_that_raises_anything_shows_as_unreadable(qapp):
    panel = make_optimisers_panel(
        [STAGED],
        [finished_run(41, "completed", "DemoStagedScan")],
        {run_file(41, "DemoStagedScan"): UnexpectedRemoteError("server fault")},
    )
    panel.select(DEMO, "DemoStagedScan")
    assert "its file cannot be read" in last_run_text(panel, "DemoStagedScan")
    assert panel.accept_rows == {}


@pytest.mark.parametrize(
    ("goal", "best_so_far"), [("max", [300, 900, 900]), ("min", [300, 300, 300])]
)
def test_the_evaluations_plot_follows_the_goal(qapp, goal, best_so_far):
    schema = {**BAYESIAN, "optimiser": {**BAYESIAN["optimiser"], "goal": goal}}
    panel = make_optimisers_panel(
        [schema],
        [finished_run(40, "completed", "DemoBayesian")],
        {run_file(40, "DemoBayesian"): bayesian_measurement()},
    )
    panel.select(DEMO, "DemoBayesian")
    plot = panel.plots.grid.itemAt(0).widget()
    _, best = plot.getPlotItem().listDataItems()
    assert list(best.yData) == best_so_far


def settings(panel):
    return panel.forms[panel._selected]


def test_run_submits_the_settings_shown(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoStagedScan")
    settings(panel).fields["detuning_points"].set_value(5)
    panel.run_button.click()
    (call,) = panel.client.calls
    assert call[:2] == ("submit", "DemoStagedScan")
    assert call[2]["detuning_points"] == 5
    assert call[2]["power_points"] == 10


def test_settings_start_from_the_last_run(qapp):
    panel = make_optimisers_panel()
    panel.client.last_requests["DemoStagedScan"] = TaskRequest(
        experiment=DEMO, class_name="DemoStagedScan", args={"repeats": 3}
    )
    panel.select(DEMO, "DemoStagedScan")
    assert settings(panel).values()["repeats"] == 3
    assert panel.preset.currentText() == "Last run"
    assert panel.run_count.text() == "93 points"


@pytest.mark.parametrize(("preset", "repeats"), [("quick", 4), ("Defaults", 1)])
def test_choosing_a_preset_loads_its_settings(qapp, preset, repeats):
    panel = make_optimisers_panel()
    panel.client.recipe_args = {"quick": {"repeats": 4}}
    panel.refresh()
    panel.select(DEMO, "DemoStagedScan")
    settings(panel).fields["repeats"].set_value(2)
    panel.preset.setCurrentText(preset)
    panel.preset.activated.emit(panel.preset.currentIndex())
    assert settings(panel).values()["repeats"] == repeats


def test_save_as_preset_stores_the_settings_shown_for_every_pc(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoStagedScan")
    settings(panel).fields["repeats"].set_value(2)
    panel.ask_preset_name = lambda default: "careful"
    panel.save_preset()
    name, args, overwrite = panel.client.calls[-1][1:]
    assert (name, args["repeats"], overwrite) == ("careful", 2, False)
    assert panel.preset.currentText() == "careful"


def test_a_resubmitted_optimiser_run_opens_in_the_optimisers_tab(qapp):
    panel = make_optimisers_panel()
    request = TaskRequest(
        experiment=DEMO, class_name="DemoBayesian", args={"n_calls": 12}
    )
    assert panel.load_request(request)
    assert panel._selected == (DEMO, "DemoBayesian")
    assert settings(panel).values()["n_calls"] == 12
    other = TaskRequest(experiment=DEMO, class_name="RabiDemo")
    assert not panel.load_request(other)


def live_point(index, objective, detuning, power):
    return {
        "index": index,
        "values": {},
        "scalars": {"objective": objective, "detuning": detuning, "power": power},
    }


def test_a_running_optimiser_is_plotted_point_by_point(qapp):
    panel = make_optimisers_panel()
    running = task(
        70,
        "running",
        experiment=DEMO,
        class_name="DemoBayesian",
        points_done=2,
        points_total=30,
    )
    panel.feed.rows[70] = [
        live_point(0, 300.0, 0.0, 0.5),
        live_point(1, 900.0, 1.3, 1.0),
    ]
    panel.feed.queue_changed.emit({"running": [running], "queue": [], "history": []})
    panel.select(DEMO, "DemoBayesian")
    progress = panel.plots.grid.itemAt(0).widget()
    shots, best = progress.getPlotItem().listDataItems()
    assert list(shots.yData) == [300.0, 900.0]

    point = {"rid": 70, **live_point(2, 600.0, 2.0, 0.8)}
    panel.feed.rows[70].append(point)
    panel.feed.point_received.emit(point)
    assert panel.plots.grid.itemAt(0).widget() is progress
    assert list(shots.yData) == [300.0, 900.0, 600.0]
    assert list(best.yData) == [300.0, 900.0, 900.0]
    assert panel.accept_rows == {}


def test_a_running_optimiser_can_be_terminated_once(qapp):
    panel = make_optimisers_panel()
    panel.select(DEMO, "DemoBayesian")
    assert not panel.terminate_button.isEnabled()

    running = task(70, "running", experiment=DEMO, class_name="DemoBayesian")
    panel.feed.queue_changed.emit({"running": [running], "queue": [], "history": []})
    assert panel.terminate_button.isEnabled()
    panel.terminate_button.click()
    assert panel.client.calls == [("terminate", 70)]
    assert not panel.terminate_button.isEnabled()

    stopping = {**running, "requested": "terminate"}
    panel.feed.queue_changed.emit({"running": [stopping], "queue": [], "history": []})
    assert not panel.terminate_button.isEnabled()
    assert "stopping after this point" in panel.run_region.hint.text()


def test_discarded_proposals_cannot_be_accepted(qapp, tmp_path):
    panel = make_optimisers_panel()
    panel._settings = QtCore.QSettings(
        str(tmp_path / "optimisers.ini"), QtCore.QSettings.Format.IniFormat
    )
    panel.select(DEMO, "DemoStagedScan")
    panel.discard()
    panel.accept()
    assert panel.accept_rows == {}
    assert panel.client.calls == []


class WindowsShown(QtCore.QObject):
    """Records every top-level window shown while installed on the application."""

    def __init__(self):
        super().__init__()
        self.windows = []

    def eventFilter(self, obj, event):
        if (
            event.type() == QtCore.QEvent.Type.Show
            and isinstance(obj, QWidget)
            and obj.isWindow()
        ):
            self.windows.append(obj)
        return False


def test_choosing_an_experiment_opens_no_stray_windows(qapp):
    editor = ArgumentEditor()
    editor.show()
    watcher = WindowsShown()
    qapp.installEventFilter(watcher)
    try:
        editor.set_experiment(RabiDemo.schema())
    finally:
        qapp.removeEventFilter(watcher)

    assert watcher.windows == []


def test_a_progress_update_redraws_a_full_queue_quickly(qapp):
    # Rebuilding every cell with the columns auto-sizing took ~0.4 s per point,
    # which froze the whole GUI while a measurement ran.
    view = QueueView()
    view.resize(1500, 600)
    view.show()
    history = [task(rid, "done", label=f"run {rid}") for rid in range(2, 52)]
    snapshot = {"running": [task(52, "running")], "queue": [], "history": history}
    view.set_snapshot(snapshot)
    qapp.processEvents()

    start = time.perf_counter()
    view.set_snapshot(snapshot)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.1
