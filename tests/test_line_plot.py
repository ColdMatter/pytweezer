import numpy as np

from pytweezer.GUI.views.line_plot import LinePlot


def auto_scaling(plot):
    return all(plot.getViewBox().autoRangeEnabled())


def test_a_line_plot_scales_its_axes_to_the_data_by_default(qapp):
    plot = LinePlot()

    assert plot.autoscale_action.isChecked()
    assert auto_scaling(plot)


def test_dragging_or_zooming_turns_auto_scale_off(qapp):
    plot = LinePlot()
    view_box = plot.getViewBox()

    view_box.setRange(xRange=(0, 1), yRange=(0, 1))  # what a drag or zoom does
    view_box.sigRangeChangedManually.emit([True, True])

    assert not plot.autoscale_action.isChecked()
    assert not auto_scaling(plot)


def test_turning_auto_scale_back_on_fits_the_axes_to_the_data(qapp):
    plot = LinePlot()
    plot.curve("counts", "w")
    plot.set_curve("counts", np.arange(10), 1000 + np.arange(10))
    plot.getViewBox().setRange(xRange=(0, 1), yRange=(0, 1))
    plot.autoscale_action.setChecked(False)

    plot.autoscale_action.setChecked(True)
    plot.getViewBox().updateAutoRange()

    (x_low, x_high), (y_low, y_high) = plot.getViewBox().viewRange()
    assert x_low <= 0 and x_high >= 9
    assert y_low <= 1000 and y_high >= 1009
