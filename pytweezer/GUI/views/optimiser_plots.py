"""The plots of an optimiser run, drawn the same in the Optimisers and Results tabs.

A staged scan gets one plot per stage, a Bayesian run its objective per
evaluation and against each setting, and a fit the image it was made on. Each
plot is drawn from the run's results (the file's, or the feed's while it runs)
and its ``proposed.*`` constants.
"""

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore
from PyQt6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from pytweezer.experiment.optimiser_curves import (
    evaluation_curves,
    stage_titles,
    staged_curves,
)
from pytweezer.GUI.theme import PLOT_BACKGROUND, plot_title_style, style_plot
from pytweezer.GUI.views.context_menu import trim_context_menu

_ACCENT = "#5b8def"
_POINTS = "#9aa0b4"
_PLOT_COLUMNS = 2


class OptimiserPlots(QWidget):
    """A grid of one optimiser run's plots, with a line below saying why it is empty."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.grid_widget = QWidget()
        self.grid_widget.setObjectName("OptimiserPlots")
        self.grid = QGridLayout(self.grid_widget)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(16)
        self.message = QLabel()
        self.message.setProperty("role", "regionHint")
        self.message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.grid_widget, 1)
        layout.addWidget(self.message)
        #: The drawing of the run shown, or ``None``.
        self.drawing = None

    def show_run(self, key, schema=None, results=None, constants=None, error=None):
        """Draw the run ``key`` of an optimiser of ``schema``, updating in place while ``key`` is the same.

        Args:
            key: Identifies the run drawn; ``None`` clears the plots.
            schema: The optimiser's schema, as ``Experiment.schema()`` gives it.
            results: ``{name: one value per point}``, at least
                :func:`~pytweezer.experiment.optimiser_curves.plotted_names`.
            constants: The run's constants, for its ``proposed.*`` values.
            error: Why the run's file could not be read, shown instead of plots.
        """
        if error is not None:
            key = None
        if self.drawing is None or self.drawing.key != key:
            while self.grid.count():
                widget = self.grid.takeAt(0).widget()
                if widget is not None:
                    widget.deleteLater()
            self.drawing = None
            if key is not None:
                kind = {"staged": _StagedPlots, "fit": _FitPlots}.get(
                    schema["optimiser"]["kind"], _EvaluationPlots
                )
                self.drawing = kind(key, schema)
                for index, plot in enumerate(self.drawing.widgets):
                    self.grid.addWidget(
                        plot, index // _PLOT_COLUMNS, index % _PLOT_COLUMNS
                    )
        if error is not None:
            self.message.setText(f"Its file cannot be read: {error}")
        elif self.drawing is None:
            self.message.setText("")
        else:
            measured = self.drawing.update(results or {}, constants or {})
            self.message.setText("" if measured else "No points measured yet")


@dataclass
class _StagePlot:
    """One stage's plot and the items drawn on it."""

    title: str
    setting: str
    saved: str
    unit: str
    scale: float
    saved_unit: str
    plot: pg.PlotWidget
    shots: pg.PlotDataItem
    means: pg.PlotDataItem
    chosen: pg.PlotDataItem
    line: pg.InfiniteLine


class _StagedPlots:
    """One plot per stage: objective against its setting, and the value it chose.

    The setting is shown in its stage's unit, relative to the points'
    ``reference`` when they record one, which the title then gives in the
    saved parameter's unit.
    """

    def __init__(self, key, schema):
        self.key = key
        self.optimiser = schema["optimiser"]
        self.stages = []
        self.widgets = []
        for stage in stage_titles(self.optimiser):
            plot = _plot(stage["title"], stage["setting"], self.optimiser["objective"])
            plot.setLabel("bottom", stage["setting"], units=stage["unit"] or None)
            shots = plot.plot(
                [], [], pen=None, symbol="o", symbolSize=6, symbolBrush=_POINTS
            )
            means = plot.plot([], [], pen=pg.mkPen(_POINTS, width=1.5))
            chosen = plot.plot(
                [],
                [],
                pen=None,
                symbol="o",
                symbolSize=10,
                symbolBrush=_ACCENT,
                symbolPen=_ACCENT,
            )
            line = _chosen_line()
            plot.addItem(line)
            self.stages.append(
                _StagePlot(
                    stage["title"],
                    stage["setting"],
                    stage["saved"],
                    stage["unit"],
                    stage["scale"],
                    stage["saved_unit"],
                    plot,
                    shots,
                    means,
                    chosen,
                    line,
                )
            )
            self.widgets.append(plot)

    def update(self, results, constants) -> bool:
        curves = staged_curves(self.optimiser, results, constants)
        for stage, curve in zip(self.stages, curves, strict=True):
            self._show_reference(stage, curve["reference"])
            stage.shots.setData(curve["x"], curve["y"])
            stage.means.setData(curve["means_x"], curve["means_y"])
            if curve["chosen"] is None:
                stage.chosen.setData([], [])
                stage.line.setVisible(False)
                continue
            at_value = np.isclose(curve["means_x"], curve["chosen"])
            stage.chosen.setData(curve["means_x"][at_value], curve["means_y"][at_value])
            stage.line.setValue(curve["chosen"])
            stage.line.setVisible(True)
        return len(results.get("objective", [])) > 0

    @staticmethod
    def _show_reference(stage, reference):
        if reference is None:
            stage.plot.setTitle(stage.title, **plot_title_style())
            stage.plot.setLabel("bottom", stage.setting, units=stage.unit or None)
            return
        stage.plot.setTitle(
            f"{stage.title}<br>from {reference:.10g} {stage.saved_unit}".rstrip(),
            **plot_title_style(),
        )
        stage.plot.setLabel("bottom", f"Δ{stage.setting}", units=stage.unit or None)


class _EvaluationPlots:
    """The objective per evaluation with the best so far, and against each setting."""

    def __init__(self, key, schema):
        self.key = key
        optimiser = self.optimiser = schema["optimiser"]
        objective = optimiser["objective"]
        progress = _plot(
            f"Objective per evaluation; best so far ({optimiser['goal']})",
            "evaluation",
            objective,
        )
        self.shots = progress.plot(
            [], [], pen=None, symbol="o", symbolSize=6, symbolBrush=_POINTS
        )
        self.best = progress.plot([], [], pen=pg.mkPen(_ACCENT, width=2))
        self.widgets = [progress]
        self.per_setting = []
        for setting, saved in zip(
            optimiser["settings"], optimiser["proposes"], strict=True
        ):
            plot = _plot(f"{setting} → {saved}", setting, objective)
            shots = plot.plot(
                [], [], pen=None, symbol="o", symbolSize=6, symbolBrush=_POINTS
            )
            best = plot.plot(
                [],
                [],
                pen=None,
                symbol="o",
                symbolSize=10,
                symbolBrush=_ACCENT,
                symbolPen=_ACCENT,
            )
            self.per_setting.append((setting, shots, best))
            self.widgets.append(plot)

    def update(self, results, constants) -> bool:
        curves = evaluation_curves(self.optimiser, results)
        self.shots.setData(curves["number"], curves["objective"])
        if curves["best_so_far"] is None:
            self.best.setData([], [])
        else:
            number = curves["number"]
            self.best.setData(
                np.append(number, number[-1] + 1),
                curves["best_so_far"],
                stepMode="center",
            )
        for (_setting, shots, best), curve in zip(
            self.per_setting, curves["settings"], strict=True
        ):
            shots.setData(curve["x"], curve["y"])
            index = curve["best_index"]
            if index is None:
                best.setData([], [])
            else:
                best.setData([curve["x"][index]], [curve["y"][index]])
        return len(curves["objective"]) > 0


class _FitPlots:
    """The image a fit was made on, with a square the summing window's size at each site."""

    def __init__(self, key, schema):
        self.key = key
        plot = _plot("Fitted trap sites", "x (px)", "y (px)")
        plot.getViewBox().setAspectLocked(True)
        plot.getViewBox().invertY(True)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.squares = pg.ScatterPlotItem(
            symbol="s", pxMode=False, brush=None, pen=pg.mkPen(_ACCENT, width=1)
        )
        plot.addItem(self.image)
        plot.addItem(self.squares)
        self.widgets = [plot]

    def update(self, results, constants) -> bool:
        images = results.get("calibration_image")
        sites = results.get("roi_sites")
        # While the run is live these are the feed's per-point scalars (NaN),
        # not the recorded image and sites.
        if (
            images is None
            or sites is None
            or not len(images)
            or np.ndim(images[-1]) != 2
            or np.ndim(sites[-1]) != 2
        ):
            self.image.clear()
            self.squares.clear()
            return False
        image = np.asarray(images[-1], dtype=float)
        self.image.setImage(image)
        # Sites are in pixel-centre coordinates; an ImageItem puts centres at +0.5.
        height, width = image.shape
        self.image.setRect(QtCore.QRectF(-0.5, -0.5, width, height))
        size = float(constants.get("proposed.trap_window_size", 5))
        rows, columns = np.asarray(sites[-1], dtype=float).T
        self.squares.setData(x=columns, y=rows, size=size)
        return True


def _plot(title, x_label, objective):
    plot = pg.PlotWidget(background=PLOT_BACKGROUND)
    plot.setMinimumSize(280, 200)
    plot.setTitle(title, **plot_title_style())
    style_plot(plot)
    trim_context_menu(plot.getPlotItem())
    for axis in ("left", "bottom"):
        plot.getAxis(axis).enableAutoSIPrefix(False)
    plot.setLabel("bottom", x_label)
    plot.setLabel("left", objective or "objective")
    return plot


def _chosen_line():
    line = pg.InfiniteLine(
        0.0,
        angle=90,
        pen=pg.mkPen(_ACCENT, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
        label="{value:.4g}",
        labelOpts={"color": _ACCENT, "position": 0.92},
    )
    line.setVisible(False)
    return line
