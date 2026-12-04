"""Image Monitor with numbered ROIs, whose pixel sums ``roi_sums.py`` publishes.

Everything the Image Monitor does works here too. On top of it the window draws
``n_rois`` hand-movable ROIs labelled 1 to N. Their context-menu entries (right
click on the image):

*   **number of ROIs…** sets how many there are. Removing drops the highest
    numbers; their positions are kept, so bringing them back puts them where
    they were. A brand-new ROI appears to the right of the one before it.
*   **same size as ROI 1** gives every ROI ROI 1's size, keeping where each
    one is.

To see the sums live, run the ``roi_sums.py`` analysis on the same camera
stream with its ``monitor`` property set to this window's name, and plot its
``mean_sum`` or ``roi_<n>_sum`` in a Live Plot.

Properties:
    *   n_rois: (int) number of ROIs.
    *   everything :class:`pytweezer.GUI.image_applet.ImageApplet` lists.
"""

import pyqtgraph as pg
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QDialog, QSpinBox, QVBoxLayout

from pytweezer.GUI.applet import run_applet
from pytweezer.GUI.image_applet import CameraROI, ImageApplet
from pytweezer.GUI.theme import PLOT_LABEL_POINT_SIZE, PLOT_TEXT
from pytweezer.servers import PropertyAttribute


def roi_names(n: int) -> list[str]:
    return [str(k) for k in range(1, n + 1)]


class RoiMonitor(ImageApplet):
    """An Image Monitor whose ROIs are numbered ``"1"``…``"N"`` and can be added, removed and matched in size."""

    _n_rois = PropertyAttribute("n_rois", 1)

    def init_gui(self):
        # Kept here, not read back from Properties: a read can still give the
        # server's old names for a while after they are set.
        self.names = roi_names(max(1, int(self._n_rois)))
        self._roilist = self.names
        super().init_gui()
        self.roi_by_name = dict(zip(self.names, self.view.rois(), strict=True))
        self.labels: dict[str, pg.TextItem] = {}
        previous = None
        for name, roi in self.roi_by_name.items():
            self._place(roi, previous)
            self._label(name, roi)
            self.view.plot.addItem(self.labels[name])
            previous = roi
        self.view.add_menu_action("number of ROIs…", self.ask_roi_count)
        self.view.add_menu_action("same size as ROI 1", self.match_sizes)

    def set_roi_count(self, n: int) -> None:
        """Show ROIs ``1``…``n`` (at least one), adding or removing the highest numbers."""
        names = roi_names(max(1, int(n)))
        shown = self.names
        for name in shown[len(names) :]:
            self.view.remove_roi(self.roi_by_name[name])
            self.view.plot.removeItem(self.labels[name])
        for name in names[len(shown) :]:
            self.view.add_roi(self._roi(name))
            self.view.plot.addItem(self.labels[name])
        self.names = names
        self._n_rois = len(names)
        self._roilist = names

    def roi_regions(self) -> list[str]:
        return self.names

    def match_sizes(self) -> None:
        """Give every ROI the size of ROI 1, keeping each one's position."""
        size = self.roi_by_name["1"].size()
        for roi in self.view.rois():
            roi.setSize(size)

    def ask_roi_count(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Number of ROIs")
        count = QSpinBox()
        count.setRange(1, 99)
        count.setValue(len(self.names))
        count.valueChanged.connect(self.set_roi_count)
        layout = QVBoxLayout(dialog)
        layout.addWidget(count)
        dialog.exec()

    def _roi(self, name: str) -> CameraROI:
        """ROI ``name``: the one already made, or a new one at its saved position."""
        if name in self.roi_by_name:
            return self.roi_by_name[name]
        roi = CameraROI(f"{self.props_path}/ROI/{name}", self.view, invertible=True)
        roi.addScaleHandle((1, 1), center=(0, 0))
        self._place(roi, self.roi_by_name.get(str(int(name) - 1)))
        self._label(name, roi)
        self.roi_by_name[name] = roi
        return roi

    @staticmethod
    def _place(roi: pg.ROI, previous: pg.ROI | None) -> None:
        """Put a never-placed ``roi`` to the right of ``previous``, a quarter of its width away."""
        # A position of exactly (0, 0) is zmq_ROI's default: this ROI was never placed.
        if previous is not None and tuple(roi.pos()) == (0, 0):
            roi.setPos(previous.pos() + pg.Point(1.25 * previous.size().x(), 0))

    def _label(self, name: str, roi: pg.ROI) -> None:
        """Make ``roi``'s label ``name``, which follows its corner once it is on the plot."""
        label = pg.TextItem(name, anchor=(0, 1), color=PLOT_TEXT)
        font = QFont()
        font.setPointSize(PLOT_LABEL_POINT_SIZE)
        label.setFont(font)

        def follow(_roi=None):
            label.setPos(roi.pos())

        roi.sigRegionChanged.connect(follow)
        follow()
        self.labels[name] = label


def main(name):
    run_applet(RoiMonitor, default_name=name)


if __name__ == "__main__":
    run_applet(RoiMonitor, default_name="ROI Monitor")
