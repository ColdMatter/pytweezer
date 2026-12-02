"""The Analysis tab: add, start, stop, configure and delete live analyses.

State comes from the Analysis Manager's snapshot, polled while the tab is
visible; the rows are updated in place.
"""

import ast
import os
import time

import zmq
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pytweezer.configuration.config import get_config
from pytweezer.configuration.paths import icon_path, live_analyses_path
from pytweezer.GUI.components import (
    RefreshingComboBox,
    Region,
    delete_button,
    icon_button,
    set_state,
)
from pytweezer.GUI.property_editor import PropEdit
from pytweezer.GUI.pytweezerQt import BWidget
from pytweezer.GUI.theme import apply_dot_style, apply_label_style
from pytweezer.logging_utils import get_logger
from pytweezer.servers.active_streams import active_path, active_streams

logger = get_logger("Analysis Manager UI")


class AnalysisManagerClient(QtCore.QObject):
    def __init__(self, endpoint: str, timeout_ms: int = 800):
        super().__init__()
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.context = zmq.Context.instance()
        self._socket = None
        self._poller = zmq.Poller()

    def _connect_socket(self):
        if self._socket is not None:
            self._poller.unregister(self._socket)
            self._socket.close()
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        self._socket = socket
        self._poller.register(socket, zmq.POLLIN)

    def _reset_socket(self):
        if self._socket is None:
            return
        try:
            self._poller.unregister(self._socket)
        except Exception:
            pass
        self._socket.close()
        self._socket = None

    def close(self):
        self._reset_socket()

    def request(
        self, payload: dict, retries: int = 2, retry_delay_s: float = 0.12
    ) -> dict:
        last_error = None
        attempts = max(1, int(retries) + 1)

        for attempt in range(attempts):
            if self._socket is None:
                self._connect_socket()
            try:
                self._socket.send_json(payload)
                events = dict(self._poller.poll(self.timeout_ms))
                if events.get(self._socket) == zmq.POLLIN:
                    return self._socket.recv_json()
                raise zmq.Again()
            except zmq.Again as error:
                last_error = error
                self._reset_socket()
                if attempt < attempts - 1:
                    QtCore.QThread.msleep(int(max(0, retry_delay_s) * 1000))
                    continue
                return {
                    "ok": False,
                    "error": (
                        f"Analysis Manager not responding at {self.endpoint} "
                        f"(timeout {self.timeout_ms} ms)"
                    ),
                }
            except Exception as error:
                last_error = error
                self._reset_socket()
                return {"ok": False, "error": str(error)}

        return {
            "ok": False,
            "error": str(last_error) if last_error else "unknown RPC error",
        }


_POLL_MS = 1000
_OUTAGE_GRACE_S = 5.0
# A running analysis's input counts as quiet after this long without data. The
# loggers refresh a stream's timestamp only once a minute, so keep it well above.
_QUIET_AFTER_S = 5 * 60
_NO_STREAM = "nostream"

# Column widths, shared by the header and every row so the columns line up.
# Name, script and input stream share the remaining width in these proportions.
_NAME_STRETCH, _SCRIPT_STRETCH, _STREAMS_STRETCH, _OUTPUTS_STRETCH = 3, 2, 3, 3
_STATUS_WIDTH = 14 + 6 + 80
_TOGGLE_WIDTH = 72
_ICON_WIDTH = 26
_CONTROL_WIDTH = _TOGGLE_WIDTH + 10 + _ICON_WIDTH + 10 + _ICON_WIDTH


def analysis_state(key, running, crashed):
    """The :data:`~pytweezer.GUI.theme.STATE_STYLE` state of one analysis."""
    if running.get(key):
        return "running"
    return "crashed" if key in crashed else "stopped"


def _duration(seconds):
    minutes = int(seconds // 60)
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"


def quiet_inputs(streams, stream_ages):
    """``{stream: note}`` for the input streams that have gone quiet.

    ``stream_ages`` maps each stream heard in the last day to the seconds since
    it last sent; a stream missing from it has not sent in that day.
    """
    quiet = {}
    for stream in streams:
        if stream == _NO_STREAM:
            continue
        age = stream_ages.get(stream)
        if age is None:
            quiet[stream] = "no data in the last day"
        elif age > _QUIET_AFTER_S:
            quiet[stream] = f"no data for {_duration(age)}"
    return quiet


def _row_layout(widget=None):
    layout = QHBoxLayout(widget) if widget is not None else QHBoxLayout()
    layout.setContentsMargins(10, 6, 10, 6)
    layout.setSpacing(10)
    return layout


def _stretching(label, stretch, layout):
    """Add a label that takes its share of the spare width, cut off when short
    of room rather than widening the row."""
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setMinimumWidth(40)
    layout.addWidget(label, stretch)


def _fixed(label, width, layout):
    label.setFixedWidth(width)
    layout.addWidget(label)


def _header():
    layout = _row_layout()
    # A tile's 4 px state edge and 1 px border sit left of its margin.
    layout.setContentsMargins(15, 0, 11, 0)
    labels = {}
    for text in (
        "Name",
        "Script",
        "Input stream",
        "Output stream",
        "Status",
        "Control",
    ):
        labels[text] = QLabel(text)
        labels[text].setProperty("role", "heading")
    _stretching(labels["Name"], _NAME_STRETCH, layout)
    _stretching(labels["Script"], _SCRIPT_STRETCH, layout)
    _stretching(labels["Input stream"], _STREAMS_STRETCH, layout)
    _stretching(labels["Output stream"], _OUTPUTS_STRETCH, layout)
    _fixed(labels["Status"], _STATUS_WIDTH, layout)
    _fixed(labels["Control"], _CONTROL_WIDTH, layout)
    return layout


class AnalysisRow(QFrame):
    """One analysis as a tile matching the Applets and Devices rows."""

    toggle = QtCore.pyqtSignal(str)
    configure = QtCore.pyqtSignal(str)
    delete = QtCore.pyqtSignal(str)

    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("ProcessTile")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        layout = _row_layout(self)

        self.name = QLabel()
        self.script = QLabel()
        self.streams = QLabel()
        self.outputs = QLabel()
        self.name.setProperty("role", "rowName")
        self.script.setProperty("role", "regionHint")
        self.streams.setObjectName("InputStreams")
        _stretching(self.name, _NAME_STRETCH, layout)
        _stretching(self.script, _SCRIPT_STRETCH, layout)
        _stretching(self.streams, _STREAMS_STRETCH, layout)
        _stretching(self.outputs, _OUTPUTS_STRETCH, layout)

        status = QHBoxLayout()
        status.setSpacing(6)
        self.dot = QLabel("●")
        self.dot.setFixedWidth(14)
        self.state_label = QLabel()
        self.state_label.setObjectName("StatusLabel")
        self.state_label.setFixedWidth(80)
        status.addWidget(self.dot)
        status.addWidget(self.state_label)
        layout.addLayout(status)

        self.toggle_button = QPushButton("Start")
        self.toggle_button.setObjectName("ToggleButton")
        self.toggle_button.setFixedWidth(_TOGGLE_WIDTH)
        self.toggle_button.clicked.connect(lambda: self.toggle.emit(self.key))
        self.configure_button = icon_button(
            "configure.svg", "Configure: edit this analysis's properties"
        )
        self.configure_button.setFixedWidth(_ICON_WIDTH)
        self.configure_button.clicked.connect(lambda: self.configure.emit(self.key))
        self.delete_button = delete_button(
            "Stop this analysis and remove it from the manager"
        )
        self.delete_button.setFixedWidth(_ICON_WIDTH)
        self.delete_button.clicked.connect(lambda: self.delete.emit(self.key))
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.configure_button)
        layout.addWidget(self.delete_button)

    def mouseDoubleClickEvent(self, event):
        self.configure.emit(self.key)

    def update_entry(self, entry, state, stream_ages, exit_code=None):
        """Show ``entry`` in ``state``; ``stream_ages`` as for :func:`quiet_inputs`."""
        self.name.setText(entry["name"])
        self.name.setToolTip(f"{entry['name']} ({entry['category']} analysis)")
        script = entry.get("script", "")
        self.script.setText(os.path.splitext(script)[0])
        self.script.setToolTip(script)

        streams = [s for s in entry.get("streams", []) if s != _NO_STREAM]
        quiet = quiet_inputs(streams, stream_ages) if state == "running" else {}
        self.streams.setText(
            ", ".join(f"{s} ({quiet[s]})" if s in quiet else s for s in streams) or "—"
        )
        self.streams.setToolTip(
            "\n".join(f"{s}: {quiet.get(s, 'sending')}" for s in streams)
            if quiet
            else ", ".join(streams) or "No input stream"
        )
        set_state(self.streams, "stale" if quiet else "")

        outputs = ", ".join(entry.get("outputs", []))
        self.outputs.setText(outputs or "—")
        self.outputs.setToolTip(
            outputs
            or "Not known yet: an analysis lists its outputs once it has sent one"
        )

        apply_dot_style(self.dot, state)
        apply_label_style(self.state_label, state)
        self.state_label.setToolTip(
            f"Exited with code {exit_code} after being started. Start it to retry."
            if state == "crashed"
            else ""
        )
        set_state(self, state)
        running = state == "running"
        self.toggle_button.setText("Stop" if running else "Start")
        self.toggle_button.setProperty("kind", "stop" if running else "start")
        self.toggle_button.style().unpolish(self.toggle_button)
        self.toggle_button.style().polish(self.toggle_button)


class AnalysisList(QWidget):
    """The analyses as rows under a column header, updated in place."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._header = QWidget()
        self._header.setObjectName("AnalysisHeader")
        self._header.setLayout(_header())
        layout.addWidget(self._header)
        self._empty = QLabel(
            "No analyses yet. Add one below: pick a script and the stream it reads."
        )
        self._empty.setProperty("role", "emptyState")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._empty)

        self._rows_widget = QWidget()
        self._rows_widget.setObjectName("AnalysisRows")
        self._rows = QVBoxLayout(self._rows_widget)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(6)
        self._rows.addStretch(1)
        scroll = QScrollArea()
        scroll.setObjectName("AnalysisRowsScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self._rows_widget)
        layout.addWidget(scroll, 1)

        self.rows = {}

    def update_analyses(self, filters, running, crashed, stream_ages, connect):
        """Show ``filters``; ``connect(row)`` wires up each newly made row.

        ``stream_ages`` maps a category ("Image", "Data") to its streams' ages,
        as for :func:`quiet_inputs`.
        """
        self._header.setVisible(bool(filters))
        self._empty.setVisible(not filters)
        keys = sorted(filters, key=str.casefold)
        for key in list(self.rows):
            if key not in filters:
                row = self.rows.pop(key)
                self._rows.removeWidget(row)
                row.deleteLater()
        for position, key in enumerate(keys):
            row = self.rows.get(key)
            if row is None:
                row = self.rows[key] = AnalysisRow(key)
                connect(row)
                self._rows.insertWidget(position, row)
            entry = filters[key]
            row.update_entry(
                entry,
                analysis_state(key, running, crashed),
                stream_ages.get(entry["category"], {}),
                crashed.get(key),
            )


class AddAnalysisSheet(Region):
    """The form that adds an analysis: name, input data type, script and stream."""

    added = QtCore.pyqtSignal(str, str, str, list)

    def __init__(self, analysisdir, stream_source, parent=None):
        super().__init__(
            "sheet",
            "Add an analysis",
            "runs a script from pytweezer/analyses/live on a live stream",
            parent,
        )
        self._stream_source = stream_source
        self._analysisdir = analysisdir

        self.name = QLineEdit()
        self.category = QComboBox()
        self.category.addItems(["Image", "Data"])
        self.script = RefreshingComboBox()
        self.script.opening.connect(self.update_scripts)
        self.stream = QComboBox()
        self.add_button = QPushButton("Add analysis")
        self.add_button.setObjectName("PrimaryButton")
        for widget, width in (
            (self.name, 240),
            (self.category, 110),
            (self.script, 240),
            (self.stream, 240),
        ):
            widget.setFixedWidth(width)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        for column, (text, widget) in enumerate(
            [
                ("Name", self.name),
                ("Input data type", self.category),
                ("Script", self.script),
                ("Input stream", self.stream),
            ]
        ):
            label = QLabel(text)
            label.setProperty("role", "regionHint")
            grid.addWidget(label, 0, column)
            grid.addWidget(widget, 1, column)
        grid.addWidget(self.add_button, 1, 4)
        grid.setColumnStretch(5, 1)
        self.description = QLabel()
        self.description.setProperty("role", "regionHint")
        self.description.setWordWrap(True)
        grid.addWidget(self.description, 2, 2, 1, 4)
        self.body.addLayout(grid)

        self.category.currentTextChanged.connect(self.update_scripts)
        self.category.currentTextChanged.connect(self.update_streams)
        self.script.currentIndexChanged.connect(self._script_chosen)
        self.name.textChanged.connect(self._update_enabled)
        self.name.returnPressed.connect(self._add)
        self.add_button.clicked.connect(self._add)
        self.update_scripts()
        self.update_streams()

    @staticmethod
    def _classify_script(path):
        """Guess a script's category from the streams PropertyAttribute it
        declares (or inherits from analysis_base.py's ImageAnalysis/
        DataAnalysis) -- the same 'imagestreams'/'datastreams' key the
        manager stores the analysis's input streams under. Scripts that
        declare neither (or, ambiguously, both -- e.g. analysis_base.py
        itself) are left uncategorized and don't appear in either list.
        """
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError:
            return None
        has_image = "imagestreams" in text or "ImageAnalysis" in text
        has_data = "datastreams" in text or "DataAnalysis" in text
        if has_image and not has_data:
            return "Image"
        if has_data and not has_image:
            return "Data"
        return None

    @classmethod
    def _scan_scripts(cls, analysisdir):
        by_category = {"Image": [], "Data": []}
        try:
            filenames = sorted(os.listdir(analysisdir))
        except OSError:
            return by_category
        for f in filenames:
            path = os.path.join(analysisdir, f)
            if not os.path.isfile(path) or f[0] == ".":
                continue
            if not f.endswith((".py", ".pyx")):
                continue
            category = cls._classify_script(path)
            if category is not None:
                by_category[category].append(f)
        return by_category

    @staticmethod
    def script_summary(path):
        """The first line of a script's module docstring, or ``""``."""
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                docstring = ast.get_docstring(ast.parse(f.read()))
        except (OSError, SyntaxError, ValueError):
            return ""
        return docstring.strip().splitlines()[0] if docstring else ""

    def update_scripts(self, _category=None):
        """Reread the script folder, keeping the chosen script if it is still there."""
        scripts = self._scan_scripts(self._analysisdir)[self.category.currentText()]
        current = self.script.currentData()
        if scripts != [self.script.itemData(i) for i in range(self.script.count())]:
            self.script.blockSignals(True)
            self.script.clear()
            for script in scripts:
                self.script.addItem(os.path.splitext(script)[0], script)
                summary = self.script_summary(os.path.join(self._analysisdir, script))
                self.script.setItemData(
                    self.script.count() - 1, summary, Qt.ItemDataRole.ToolTipRole
                )
            index = self.script.findData(current)
            self.script.setCurrentIndex(max(index, 0) if scripts else -1)
            self.script.blockSignals(False)
            self._script_chosen()
        self._update_enabled()

    def _script_chosen(self, _index=None):
        script = self.script.currentData()
        self.description.setText(
            self.script.currentData(Qt.ItemDataRole.ToolTipRole) or ""
        )
        self.name.setPlaceholderText(
            os.path.splitext(script)[0].replace("_", " ") if script else ""
        )
        self._update_enabled()

    def _name(self):
        """The name typed, or the script's name when none was."""
        return self.name.text().strip() or self.name.placeholderText()

    def update_streams(self, _category=None):
        """Offer the streams currently publishing, keeping the user's choice."""
        category = self.category.currentText()
        now = QtCore.QDateTime.currentSecsSinceEpoch()
        streams = {
            name: max(0, now - int(value["timestamp"]))
            for name, value in self._stream_source(category).items()
        }
        current = self.stream.currentData()
        if list(streams) != [
            self.stream.itemData(i) for i in range(self.stream.count())
        ]:
            self.stream.clear()
            for name in streams:
                self.stream.addItem(name, name)
            index = self.stream.findData(current)
            if index >= 0:
                self.stream.setCurrentIndex(index)
        for i in range(self.stream.count()):
            age = streams[self.stream.itemData(i)]
            self.stream.setItemText(
                i, self.stream.itemData(i) + (f"  ({age} s ago)" if age < 3600 else "")
            )
        self._update_enabled()

    def _update_enabled(self):
        self.add_button.setEnabled(bool(self._name()) and self.script.count() > 0)

    def _add(self):
        if not self.add_button.isEnabled():
            return
        stream = self.stream.currentData()
        self.added.emit(
            self.category.currentText(),
            self._name(),
            self.script.currentData(),
            [stream] if stream else ["nostream"],
        )

    def clear_name(self):
        self.name.clear()


class AnalysisManager(BWidget):
    """GUI client for the standalone analysis manager service."""

    def __init__(self, name="Analysis", parent=None):
        super().__init__(name, parent)
        self.conf = get_config()
        manager_conf = self.conf["Servers"]["Analysis Manager"]
        endpoint = f"tcp://{manager_conf['host']}:{manager_conf['port']}"
        self.rpc = AnalysisManagerClient(endpoint)
        self._unreachable_since = None
        self._outage_reported = False
        self._filters = {}
        self._running = {}
        self._crashed = {}
        self.init_gui()
        self.refresh_snapshot()

        self._poll = QtCore.QTimer(self)
        self._poll.timeout.connect(self._poll_tick)
        self._poll.start(_POLL_MS)

    def init_gui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)

        self.status = QLabel("Waiting for the Analysis Manager…")
        self.status.setObjectName("StatusLabel")
        layout.addWidget(self.status)

        self.analyses = AnalysisList()
        self.analyses_region = Region("well", "Analyses", "")
        self.analyses_region.body.addWidget(self.analyses, 1)
        layout.addWidget(self.analyses_region, 1)

        self.add_sheet = AddAnalysisSheet(live_analyses_path, self._active_streams)
        self.add_sheet.added.connect(self.add_analysis)
        layout.addWidget(self.add_sheet)

    def _connect_row(self, row):
        row.toggle.connect(self.toggle_analysis)
        row.configure.connect(self.configure_analysis)
        row.delete.connect(self.delete_analysis)

    def _active_streams(self, category):
        return active_streams(self._props.get(active_path(category), {}))

    def _stream_ages(self):
        now = time.time()
        return {
            category: {
                name: now - entry.get("timestamp", 0)
                for name, entry in self._active_streams(category).items()
            }
            for category in ("Image", "Data")
        }

    # -- state ---------------------------------------------------------------

    def _poll_tick(self):
        # Hidden behind another tab: skip, the manager may be across a network.
        if self.isVisible():
            self.refresh_snapshot()
            self.add_sheet.update_streams()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_snapshot()
        self.add_sheet.update_scripts()
        self.add_sheet.update_streams()

    def _show_status(self, text, state=""):
        self.status.setText(text)
        set_state(self.status, state)

    def refresh_snapshot(self):
        response = self.rpc.request({"command": "snapshot"}, retries=0, retry_delay_s=0)
        now = time.monotonic()
        if not response.get("ok"):
            if self._unreachable_since is None:
                self._unreachable_since = now
            # A lone missed poll (a network blip) is not an outage.
            if now - self._unreachable_since < _OUTAGE_GRACE_S:
                return
            error_text = str(response.get("error", "unknown error"))
            self._show_status(
                f"The Analysis Manager is not responding: {error_text}", "crashed"
            )
            if not self._outage_reported:
                logger.warning(f"Analysis Manager unreachable: {error_text}")
                self._outage_reported = True
            return

        if self._outage_reported:
            logger.info(
                f"Analysis Manager reachable again after "
                f"{now - self._unreachable_since:.0f} s"
            )
        self._unreachable_since = None
        self._outage_reported = False
        filters = response.get("filters", {})
        running = response.get("running", {})
        crashed = response.get("crashed", {})
        self.analyses.update_analyses(
            filters, running, crashed, self._stream_ages(), self._connect_row
        )
        self._filters = filters
        self._running = running
        self._crashed = crashed
        n_running = sum(bool(running.get(key)) for key in filters)
        n_crashed = sum(key in crashed for key in filters)
        summary = f"{n_running} running"
        if n_crashed:
            summary += f", {n_crashed} crashed"
        self.analyses_region.set_hint(summary if filters else "")
        self._show_status("Connected to the Analysis Manager", "running")

    # -- actions -------------------------------------------------------------

    def _request(self, what, payload):
        response = self.rpc.request(payload)
        if not response.get("ok"):
            error = response.get("error", "unknown error")
            logger.error(f"AnalysisManager {what} error: {error}")
            self._show_status(f"{what}: {error}", "crashed")
            return None
        return response

    def toggle_analysis(self, key):
        entry = self._filters.get(key)
        if entry is None:
            return
        active = not self._running.get(key, False)
        if self._request(
            "Starting" if active else "Stopping",
            {
                "command": "set_active",
                "category": entry["category"],
                "name": entry["name"],
                "active": active,
            },
        ):
            self.refresh_snapshot()

    def add_analysis(self, category, name, script, streams):
        if f"{category}/{name}" in self._filters:
            self._show_status(
                f"Adding: a {category} analysis called {name} already exists",
                "crashed",
            )
            return
        if self._request(
            "Adding",
            {
                "command": "add_filter",
                "category": category,
                "name": name,
                "script": script,
                "streams": streams,
            },
        ):
            self.add_sheet.clear_name()
            self.refresh_snapshot()

    def delete_analysis(self, key):
        entry = self._filters.get(key)
        if entry is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete analysis",
            f"Stop and delete the analysis {entry['name']}? Its properties are lost.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self._request(
            "Deleting",
            {
                "command": "delete_filter",
                "category": entry["category"],
                "name": entry["name"],
            },
        ):
            self.refresh_snapshot()

    def configure_analysis(self, key):
        entry = self._filters.get(key)
        if entry is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Configure {entry['name']}")
        dialog.resize(700, 600)
        layout = QVBoxLayout(dialog)
        layout.addWidget(PropEdit(f"/Analysis/{entry['category']}/{entry['name']}/"))
        dialog.exec()


def main():
    import sys

    app = QtWidgets.QApplication(sys.argv)
    icon = QtGui.QIcon()
    icon.addFile(icon_path + "pytweezer_analysis_manager_icon.svg")
    app.setWindowIcon(icon)

    window = AnalysisManager()
    window.show()
    app.exec()


if __name__ == "__main__":
    import sys

    if (sys.flags.interactive != 1) or not hasattr(QtCore, "PYQT_VERSION"):
        main()
