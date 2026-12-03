"""Analyses the Results tab offers for a measurement, beside its universal plot.

An experiment names its analyses in ``Experiment.analyses``; each file records
those names (root attr ``analyses``) when it is created, so the tab never
imports the experiment. This module holds the views' framework; the
calculations are in :mod:`pytweezer.analyses.default` (run by name through
its ``registry``), and the views with the registry mapping each name to its
view in :mod:`pytweezer.GUI.default_analyses`. A view sends its settings to an
analyser (:mod:`pytweezer.analyses.default.analyser`): the Results Analysis
server on the Experiment Manager's PC, or this process when simulating. It
gets back only the result to draw, off the GUI thread, so a large file never
stalls the tab.
"""

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PyQt6 import QtCore
from PyQt6.QtWidgets import QLabel, QWidget

from pytweezer.analyses.default.analyser import (
    AnalysisUnavailable,
    VersionMismatch,
    WrongFile,
    default_analyser,
)
from pytweezer.experiment.storage import Measurement
from pytweezer.logging_utils import get_logger

logger = get_logger("pytweezer.GUI.experiments.analyses")

_RECOMPUTE_DELAY_MS = 300
VERSION_MESSAGE = (
    "Can't show this analysis: this GUI and PH-BEAST have different versions "
    "of it. Update and restart this GUI, or update PH-BEAST."
)


def declared_analyses(measurement: Measurement) -> list[str]:
    """The analysis names ``measurement``'s file records; none for older files."""
    return json.loads(measurement.attrs.get("analyses", "[]"))


class AnalysisView(QWidget):
    """One analysis of the selected measurement."""

    def set_measurement(self, archive, path: str, measurement: Measurement) -> None:
        """Analyse the file at ``path``; ``measurement`` is its header, loaded without results.

        Called again with a newer header of the same file while it is being
        written.
        """
        raise NotImplementedError


class ComputedAnalysisView(AnalysisView):
    """An analysis computed by an analyser, drawn when its result arrives.

    One request runs at a time; a request made meanwhile waits, replaced by
    any newer one, and a result overtaken by a newer request is discarded.
    Failures are shown in :attr:`message`, never raised; so is a result this
    view cannot draw, which means the analyser runs another version of it.

    A subclass lays out its controls, its drawing and :attr:`message`, calls
    :meth:`recompute` (or :meth:`recompute_soon`, for a spin box) when a
    control changes, and implements:

    * :meth:`settings`: its controls' state, read on the GUI thread and sent
      with the request;
    * :meth:`show_result`: draw the result, or clear the drawing for ``None``;
    * :meth:`unavailable_reason`: why a file cannot be analysed, or ``None``.

    To refill controls that depend on the file, override
    :meth:`set_measurement` and call it from the override with the controls'
    signals blocked, keeping the current choices when :meth:`is_refresh`.

    Args:
        analysis: The analysis's name in ``Experiment.analyses``.
    """

    _result_ready = QtCore.pyqtSignal(int, object)

    def __init__(self, analysis: str, parent=None):
        super().__init__(parent)
        self.analysis = analysis
        self._archive = self._analyser = None
        self._path = self._measurement = None
        self._generation = 0
        #: ``(path, settings)`` of the newest request.
        self._asked = None
        # One request at a time; a request made meanwhile waits here, replaced
        # by any newer one.
        self._running = False
        self._pending = None
        self._result_ready.connect(self._show_result)
        self._recompute_timer = QtCore.QTimer(self)
        self._recompute_timer.setSingleShot(True)
        self._recompute_timer.setInterval(_RECOMPUTE_DELAY_MS)
        self._recompute_timer.timeout.connect(self.recompute)
        self.message = QLabel()
        self.message.setProperty("role", "regionHint")

    def settings(self) -> Any:
        """The controls' state, sent with the request."""
        raise NotImplementedError

    def show_result(self, result: Any) -> None:
        """Draw a result; ``None`` clears the drawing."""
        raise NotImplementedError

    def unavailable_reason(self, measurement: Measurement) -> str | None:
        """Why ``measurement`` cannot be analysed, or ``None`` if it can."""
        return None

    def is_refresh(self, path: str) -> bool:
        """Whether ``path`` is the file already shown, so its controls' choices stay."""
        return path == self._path

    def set_measurement(self, archive, path, measurement):
        if archive is not self._archive:
            if self._analyser is not None:
                self._analyser.close()
            self._archive, self._analyser = archive, default_analyser(archive)
        if path != self._path:
            self._draw(None)
        self._path, self._measurement = path, measurement
        reason = self.unavailable_reason(measurement)
        if reason is not None:
            self._generation += 1
            self._draw(None)
            self.message.setText(reason)
            return
        self.recompute()

    def recompute_soon(self) -> None:
        """:meth:`recompute` once the controls have been still for a moment."""
        self._recompute_timer.start()

    def recompute(self) -> None:
        """Analyse the current file again with the current settings."""
        measurement = self._measurement
        if measurement is None or self.unavailable_reason(measurement) is not None:
            return
        self._recompute_timer.stop()
        self._generation += 1
        self.message.setText("Analysing…")
        settings = self.settings()
        self._asked = (self._path, settings)
        request = (
            self._generation,
            self._analyser,
            self._path,
            int(measurement.attrs["rid"]),
            settings,
        )
        if self._running:
            self._pending = request
        else:
            self._start(request)

    def _start(self, request):
        self._running = True
        threading.Thread(target=self._analyse, args=request, daemon=True).start()

    def _analyse(self, generation, analyser, path, rid, settings):
        try:
            result = analyser.analyse(self.analysis, path, rid, settings)
        except Exception as error:
            result = error
        try:
            self._result_ready.emit(generation, ((path, settings), result))
        except RuntimeError:
            pass  # The view was closed while this ran: nothing to draw on.

    def _show_result(self, generation, reply):
        asked, result = reply
        self._running = False
        if self._pending is not None:
            request, self._pending = self._pending, None
            self._start(request)
        if generation != self._generation:
            # Overtaken only by a newer header of the same file (a running one,
            # refreshed faster than it is analysed): its points so far are still
            # worth drawing while the newer request runs.
            if asked == self._asked and not isinstance(result, Exception):
                self._draw(result)
            return
        if isinstance(result, Exception):
            self._draw(None)
            self.message.setText(_failure_text(result))
            return
        self.message.setText("")
        if not self._draw(result):
            self._draw(None)
            self.message.setText(VERSION_MESSAGE)

    def _draw(self, result) -> bool:
        """:meth:`show_result`, logging instead of raising; whether it drew."""
        try:
            self.show_result(result)
        except Exception:
            logger.exception(
                "Could not draw the %s result of %s", self.analysis, self._path
            )
            return False
        return True


def _failure_text(error: Exception) -> str:
    if isinstance(error, AnalysisUnavailable):
        return "Analysis server not reachable."
    if isinstance(error, VersionMismatch):
        return VERSION_MESSAGE
    if isinstance(error, WrongFile):
        return str(error)
    return f"Could not analyse: {error}"


@dataclass(frozen=True)
class AnalysisEntry:
    """How the Results tab lists an analysis and builds its view."""

    label: str
    view: Callable[[], AnalysisView]
