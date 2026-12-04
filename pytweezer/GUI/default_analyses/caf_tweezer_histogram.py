"""The Results-tab view of the CaF tweezer loading histogram, and its ``ANALYSES`` entries.

The calculation is :mod:`pytweezer.analyses.default.caf_tweezer_histogram`.
"""

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from pytweezer.analyses.default.caf_tweezer_histogram import CafHistogramSettings
from pytweezer.analyses.default.caf_tweezer_sites import (
    IMAGES,
    images,
    missing,
)
from pytweezer.analyses.default.tweezer_histogram import point_groups
from pytweezer.GUI.components import CompactDoubleSpinBox
from pytweezer.GUI.default_analyses.cloud import refill, refill_shots_from
from pytweezer.GUI.experiments.analyses import AnalysisEntry, ComputedAnalysisView
from pytweezer.GUI.views.tweezer_loading import TweezerLoadingPlots


class CafTweezerHistogramView(ComputedAnalysisView):
    """Each site's light shot by shot, histogrammed with its occupancy threshold, in ``unit``."""

    def __init__(self, unit="counts", parent=None):
        name = (
            "caf_tweezer_histogram"
            if unit == "counts"
            else "caf_tweezer_photon_histogram"
        )
        super().__init__(name, parent)
        self.unit = unit
        defaults = CafHistogramSettings()
        self.image = QComboBox()
        self.image.setToolTip("Which HamCam frame of each shot to histogram")
        self.image_label = QLabel("Image")
        self.shots_from = QComboBox()
        self.shots_from.setToolTip(
            "Every point, or one scan value with its repetitions pooled"
        )
        self.aperture = self._radius(
            defaults.aperture, "Radius of the disc summed at each site"
        )
        self.ring_inner = self._radius(
            defaults.ring_inner, "Inner radius of the background ring"
        )
        self.ring_outer = self._radius(
            defaults.ring_outer, "Outer radius of the background ring"
        )
        self.search_radius = QSpinBox()
        self.search_radius.setRange(0, 30)
        self.search_radius.setValue(defaults.search_radius)
        self.search_radius.setSuffix(" px")
        self.search_radius.setFixedWidth(110)
        self.search_radius.setToolTip(
            "Furthest the sites may be moved from the calibration to fit the mean frame"
        )
        self.search_radius.valueChanged.connect(self.recompute_soon)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(self.image_label)
        controls.addWidget(self.image)
        controls.addSpacing(12)
        self.shots_from.setFixedWidth(240)
        for text, widget in (
            ("Shots from", self.shots_from),
            ("Aperture", self.aperture),
            ("Ring from", self.ring_inner),
            ("to", self.ring_outer),
            ("Search", self.search_radius),
        ):
            if widget is not self.shots_from:
                controls.addSpacing(12)
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        controls.addStretch(1)
        self.image.currentIndexChanged.connect(self.recompute)
        self.shots_from.currentIndexChanged.connect(self.recompute)

        self.plots = TweezerLoadingPlots(show_site_labels=True)
        self.placement = QLabel()
        self.placement.setProperty("role", "regionHint")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.plots, 1)
        layout.addWidget(self.placement)
        layout.addWidget(self.message)

    def _radius(self, value: float, tooltip: str) -> CompactDoubleSpinBox:
        spin = CompactDoubleSpinBox()
        spin.setRange(0.5, 100)
        spin.setValue(value)
        spin.setSuffix(" px")
        spin.setToolTip(tooltip)
        spin.setFixedWidth(110)
        spin.valueChanged.connect(self.recompute_soon)
        return spin

    def set_measurement(self, archive, path, measurement):
        refresh = self.is_refresh(path)
        refill(
            self.image,
            [(IMAGES[name][0], name) for name in images(measurement)],
            keep=refresh,
        )
        several = self.image.count() > 1
        self.image.setVisible(several)
        self.image_label.setVisible(several)
        groups = (
            [label for label, _ in point_groups(measurement)]
            if missing(measurement) is None
            else []
        )
        refill_shots_from(self.shots_from, groups, keep=refresh)
        super().set_measurement(archive, path, measurement)

    def unavailable_reason(self, measurement):
        return missing(measurement)

    def settings(self):
        group = self.shots_from.currentIndex() - 1
        return CafHistogramSettings(
            image=self.image.currentData(),
            unit=self.unit,
            group=None if group < 0 else group,
            aperture=self.aperture.value(),
            ring_inner=self.ring_inner.value(),
            ring_outer=self.ring_outer.value(),
            search_radius=self.search_radius.value(),
        )

    def show_result(self, result):
        if result is None:
            self.plots.show_message("")
            self.placement.setText("")
            return
        head, values = result
        self.plots.show_result(head, values)
        if values is None:
            self.placement.setText("")
        elif head["offset"] is None:
            self.placement.setText(
                "Mean frame too faint to fit: sites at the calibration"
            )
        elif head["offset"] == [0, 0]:
            self.placement.setText(
                "Sites at the calibration, which fits the mean frame best"
            )
        else:
            dy, dx = head["offset"]
            self.placement.setText(
                f"Sites shifted by ({dy}, {dx}) px from the calibration"
            )


ANALYSES = {
    "caf_tweezer_histogram": AnalysisEntry(
        "CaF tweezer loading histogram (counts)",
        lambda: CafTweezerHistogramView(unit="counts"),
    ),
    "caf_tweezer_photon_histogram": AnalysisEntry(
        "CaF tweezer loading histogram (photons)",
        lambda: CafTweezerHistogramView(unit="photons"),
    ),
}
