"""The right-click menu of the plots applets draw on."""

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore


def trim_context_menu(plot_item: pg.PlotItem) -> None:
    """Drop pyqtgraph's "X axis", "Y axis" and "Plot Options" entries.

    "View All", "Mouse Mode", "Export..." and the actions an applet adds stay.
    """
    plot_item.setMenuEnabled(False, enableViewBoxMenu=None)
    menu = plot_item.getViewBox().menu
    axis_titles = {
        f"{axis} {QtCore.QCoreApplication.translate('ViewBox', 'axis')}"
        for axis in "XY"
    }
    for action in menu.actions():
        if action.menu() is not None and action.text() in axis_titles:
            menu.removeAction(action)
