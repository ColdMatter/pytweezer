"""The Results-tab view of the tweezer trap lifetime, and its ``ANALYSES`` entry.

:class:`TrapLifetimeView` draws the calculation in
:mod:`pytweezer.analyses.default.trap_lifetime`.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout

from pytweezer.analyses.default.cloud import scanned_arguments
from pytweezer.analyses.default.survival import (
    needed_results,
    recorded_survival_reason,
)
from pytweezer.analyses.default.trap_lifetime import (
    HOLD_ARGUMENT,
    exponential_decay,
    trap_lifetime,
)
from pytweezer.GUI.default_analyses.cloud import format_value, refill, themed_plot
from pytweezer.GUI.experiments.analyses import AnalysisEntry, ComputedAnalysisView
from pytweezer.GUI.theme import CURVE_COLORS, PLOT_LINE_WIDTH, PLOT_SYMBOL_SIZE

DATA_COLOUR = CURVE_COLORS[2]
FIT_PEN = pg.mkPen("#5b8def", width=PLOT_LINE_WIDTH)


class TrapLifetimeView(ComputedAnalysisView):
    """Survival against hold time, with the exponential decay fitted to it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hold_argument = QComboBox()
        self.hold_argument.setFixedWidth(200)
        self.hold_argument.setToolTip(
            "Scanned argument that is the hold time between the images, in seconds"
        )
        controls = QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(QLabel("Hold time argument"))
        controls.addWidget(self.hold_argument)
        controls.addStretch(1)
        self.hold_argument.currentIndexChanged.connect(self.recompute)

        self.plot = themed_plot()
        self.plot.setLabel("bottom", "hold time", units="s")
        self.plot.setLabel("left", "survival")
        for axis in ("left", "bottom"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.fit = self.plot.plot([], [], pen=FIT_PEN)
        self.points = self.plot.plot(
            [],
            [],
            pen=None,
            symbol="o",
            symbolSize=PLOT_SYMBOL_SIZE,
            symbolBrush=DATA_COLOUR,
        )
        self.errors = pg.ErrorBarItem(
            x=np.empty(0),
            y=np.empty(0),
            height=np.empty(0),
            pen=pg.mkPen(DATA_COLOUR, width=PLOT_LINE_WIDTH),
        )
        self.plot.addItem(self.errors)

        self.readout = QLabel()
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.readout.setFont(font)
        self.readout.setContentsMargins(10, 6, 10, 6)
        self.readout.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.readout)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.message)

    def set_measurement(self, archive, path, measurement):
        arguments = scanned_arguments(measurement)
        refill(self.hold_argument, [(name, name) for name in arguments])
        if HOLD_ARGUMENT in arguments:
            self.hold_argument.blockSignals(True)
            self.hold_argument.setCurrentIndex(
                self.hold_argument.findData(HOLD_ARGUMENT)
            )
            self.hold_argument.blockSignals(False)
        super().set_measurement(archive, path, measurement)

    def unavailable_reason(self, measurement):
        if not scanned_arguments(measurement):
            return "This file scanned no argument to use as the hold time."
        return recorded_survival_reason(measurement)

    def needed_results(self, measurement):
        return needed_results(measurement)

    def settings(self):
        return self.hold_argument.currentData()

    def compute(self, loaded, settings):
        return trap_lifetime(loaded, settings)

    def show_result(self, result):
        if result is None:
            self.readout.setText("")
            self.points.setData([], [])
            self.fit.setData([], [])
            self.errors.setData(x=np.empty(0), y=np.empty(0), height=np.empty(0))
            return
        self.points.setData(result.hold_time, result.survival)
        self.errors.setData(
            x=result.hold_time,
            y=result.survival,
            height=2 * np.nan_to_num(result.error),
        )
        if result.success:
            dense = np.linspace(0, result.hold_time.max(), 500)
            self.fit.setData(dense, exponential_decay(dense, *result.curve))
        else:
            self.fit.setData([], [])
        self.readout.setText(self._summary(result))

    @staticmethod
    def _summary(result):
        if not result.success:
            return result.message
        lifetime = format_value(result.lifetime_s, result.lifetime_err_s)
        amplitude = format_value(result.amplitude, result.amplitude_err)
        lines = [f"τ = {lifetime} s    (survival A exp(-t/τ), A = {amplitude})"]
        if result.message:
            lines.append(result.message)
        return "\n".join(lines)


ANALYSES = {
    "trap_lifetime": AnalysisEntry(
        "Trap lifetime (exponential decay)", TrapLifetimeView
    ),
}
