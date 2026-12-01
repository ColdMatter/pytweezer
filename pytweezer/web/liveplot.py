"""The web app's Live Plot: its settings, and the histories and curves it draws.

One Live Plot, independent of the desktop ones: its settings live in
``configuration/web_live_plot.json`` on the server PC (never in Properties)
and are shared by everyone using the web app. They are ``{"plots":
[{"datastreams", "fields", "experimentresults"}, ...], "history"}``, drawn as
the desktop Live Plot draws them (:mod:`pytweezer.GUI.viewers.live_plot`),
except that the histories start when the web app starts, not when the page
opens.
"""

import json
import os
import threading
from collections import deque

import numpy as np
from pydantic import BaseModel, Field

from pytweezer.configuration.paths import web_live_plot_filename
from pytweezer.experiment.point_history import (
    ARRIVAL_ORDER,
    MESSAGES_RECEIVED,
    ResultHistory,
    numeric_fields,
    rid_title,
)

#: Curves are thinned to this many points before going to a phone.
MAX_POINTS_SENT = 600


class PlotSettings(BaseModel):
    datastreams: list[str] = Field(default_factory=list)
    fields: list[str] = Field(default_factory=list)
    experimentresults: list[str] = Field(default_factory=list)


class LivePlotSettings(BaseModel):
    plots: list[PlotSettings] = Field(default_factory=lambda: [PlotSettings()])
    history: int = Field(10000, ge=2)
    rotated: bool = False


class LivePlot:
    """The settings, the data they ask for, and the curves to draw.

    Keeps a history only for the stream and header-field pairs the settings
    plot, and each plotted stream's newest array. Settings are saved to
    ``path`` whenever they change.
    """

    def __init__(self, path: str = web_live_plot_filename):
        self._path = path
        self._lock = threading.Lock()
        try:
            with open(path) as file:
                self._settings = LivePlotSettings.model_validate(json.load(file))
        except FileNotFoundError:
            self._settings = LivePlotSettings()
        self._field_history: dict[tuple[str, str], deque] = {}
        self._arrays: dict[str, np.ndarray] = {}
        self._results = ResultHistory()
        self._seen_fields: dict[str, set[str]] = {}
        self._update_wanted()

    @property
    def settings(self) -> LivePlotSettings:
        with self._lock:
            return self._settings

    def set_settings(self, settings: LivePlotSettings) -> None:
        with self._lock:
            self._settings = settings
            self._update_wanted()
            temporary = self._path + ".tmp"
            with open(temporary, "w") as file:
                file.write(settings.model_dump_json(indent=2))
            os.replace(temporary, self._path)

    def _update_wanted(self) -> None:
        plots = self._settings.plots
        self._streams = {s for p in plots for s in p.datastreams}
        self._pairs = {(s, f) for p in plots for s in p.datastreams for f in p.fields}

    def choices(self, active: dict) -> dict:
        """What the settings can name: data streams and their numeric fields, and results.

        ``active`` is the stream loggers' list of data streams sent in the last
        day; streams this process has seen itself are added to it.
        """
        with self._lock:
            fields = {s: set(entry.get("fields", [])) for s, entry in active.items()}
            for stream, seen in self._seen_fields.items():
                fields.setdefault(stream, set()).update(seen)
            return {
                "datastreams": sorted(fields),
                "fields": {s: sorted(f) for s, f in fields.items()},
                "experimentresults": sorted(self._results.result_names()),
            }

    def on_data(self, stream: str, header, array) -> None:
        """Take one message from the Data hub."""
        if not isinstance(header, dict):
            return
        values = numeric_fields(header)
        with self._lock:
            self._seen_fields.setdefault(stream, set()).update(values)
            if stream not in self._streams:
                return
            history = self._settings.history
            for field, value in values.items():
                if (stream, field) not in self._pairs:
                    continue
                points = self._field_history.get((stream, field))
                if points is None or points.maxlen != history:
                    points = deque(points or (), maxlen=history)
                    self._field_history[stream, field] = points
                points.append(value)
            if array is not None:
                self._arrays[stream] = array

    def on_points(self, held: dict[int, list[dict]]) -> None:
        """Take the experiment points the Experiment Manager holds, ``{rid: [point, ...]}``."""
        with self._lock:
            for rid, points in sorted(held.items()):
                for point in points:
                    self._results.add({"rid": rid, **point}, self._settings.history)

    def clear_history(self) -> None:
        with self._lock:
            self._field_history.clear()
            self._results.clear()

    def view(self) -> dict:
        """Every plot as ``{"title", "x_label", "curves"}``, each curve ``{"name", "x", "y", "markers"}``."""
        with self._lock:
            rotated = self._settings.rotated
            return {"plots": [self._plot(p, rotated) for p in self._settings.plots]}

    def _plot(self, plot: PlotSettings, rotated: bool) -> dict:
        curves = []
        if plot.fields:
            for stream in plot.datastreams:
                for field in plot.fields:
                    points = self._field_history.get((stream, field))
                    if points:
                        curves.append(_curve(f"{stream}: {field}", None, list(points)))
        else:
            for stream in plot.datastreams:
                array = self._arrays.get(stream)
                if array is None:
                    continue
                if array.ndim == 1:
                    array = np.vstack([np.arange(len(array)), array])
                if array.ndim != 2 or len(array) < 2:
                    continue
                x, y = (array[1], array[0]) if rotated else (array[0], array[1])
                curves.append(_curve(stream, x, y))
        argument = self._results.x_argument(plot.experimentresults)
        drawn = set()
        for name in plot.experimentresults:
            x, y, rids = self._results.curve(name, argument)
            if len(y):
                curves.append(_curve(name, x, y, markers=True))
            drawn |= rids
        if plot.experimentresults:
            x_label = argument or ARRIVAL_ORDER
        elif plot.fields:
            x_label = MESSAGES_RECEIVED
        else:
            x_label = ""
        return {"title": rid_title(drawn), "x_label": x_label, "curves": curves}


def _curve(name, x, y, markers=False) -> dict:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float) if x is None else np.asarray(x, dtype=float)
    step = max(1, -(-len(y) // MAX_POINTS_SENT))
    keep = np.arange(len(y) - 1, -1, -step)[::-1]
    return {
        "name": name,
        "x": _json_floats(x[keep]),
        "y": _json_floats(y[keep]),
        "markers": markers,
    }


def _json_floats(values: np.ndarray) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in values]
