import numpy as np
import pyqtgraph as pg
import pytest
from PyQt6 import QtCore, QtWidgets

from pytweezer.analysis.cloud_fit import fit_cloud
from pytweezer.analysis.roi import pixel_bounds
from pytweezer.GUI import applet, image_applet, zmq_roi
from pytweezer.GUI.image_applet import camera_roi, overlay_paths
from pytweezer.GUI.viewers import (
    data_sidebar,
    image_monitor,
    image_plot_monitor,
    roi_monitor,
)

HEAD = {"roi_x0": 100, "roi_y0": 40, "binning": 2}


def framed_roi(rows, cols, axis_order, shape=(64, 48)):
    """A frame placed as ImageDisplay places it, and an ROI over ``rows`` x ``cols`` of it."""
    plot = pg.PlotItem()
    image = pg.ImageItem(np.zeros(shape), axisOrder=axis_order)
    # ImageDisplay stretches the frame into a (cols, rows) rectangle whatever the axis order.
    image.setRect(QtCore.QRectF(0, 0, shape[1], shape[0]))
    plot.addItem(image)
    if axis_order == "col-major":
        corner, extent = (rows[0], cols[0]), (rows[1] - rows[0], cols[1] - cols[0])
    else:
        corner, extent = (cols[0], rows[0]), (cols[1] - cols[0], rows[1] - rows[0])
    roi = pg.ROI((0, 0))
    plot.addItem(roi)
    roi.setPos(image.mapToParent(QtCore.QPointF(*corner)))
    far = image.mapToParent(
        QtCore.QPointF(corner[0] + extent[0], corner[1] + extent[1])
    )
    roi.setSize(far - roi.pos())
    return plot, roi, image


@pytest.mark.parametrize("axis_order", ["col-major", "row-major"])
def test_the_camera_roi_reads_the_frame_pixels_under_the_roi(qapp, axis_order):
    _plot, roi, image = framed_roi(rows=(10, 30), cols=(5, 21), axis_order=axis_order)
    # Frame pixels are binned by 2 and start at sensor pixel (100, 40).
    assert camera_roi(roi, image, HEAD) == (110, 32, 60, 40)


def test_the_camera_roi_stops_at_the_frame_edge(qapp):
    _plot, roi, image = framed_roi(rows=(50, 90), cols=(-8, 10), axis_order="col-major")
    assert camera_roi(roi, image, {}) == (0, 10, 50, 14)


def test_an_roi_off_the_frame_has_no_camera_roi(qapp):
    _plot, roi, image = framed_roi(rows=(70, 90), cols=(5, 10), axis_order="col-major")
    assert camera_roi(roi, image, HEAD) is None


class FakeProps:
    def __init__(self, name=""):
        self.name = name
        self.values = {}

    def get(self, key, default=None):
        return self.values.setdefault(key, default)

    def set(self, key, value):
        self.values[key] = value

    def changes(self, includeparent=True):
        return []


class FakeStream:
    def __init__(self, name, **kwargs):
        self.queue = []

    def subscribe(self, channel):
        pass

    def unsubscribe(self, channel=None):
        pass

    def has_new_data(self, timeout_ms=1):
        return bool(self.queue)

    def recv(self, **kwargs):
        return self.queue.pop(0)


def fake_hubs(monkeypatch):
    for module, name, fake in [
        (applet, "Properties", FakeProps),
        (zmq_roi, "Properties", FakeProps),
        (image_applet, "ImageClient", FakeStream),
        (image_applet, "DataClient", FakeStream),
        (data_sidebar, "DataClient", FakeStream),
    ]:
        monkeypatch.setattr(module, name, fake)


@pytest.fixture
def monitor(qapp, monkeypatch):
    """An Image Monitor with no hubs or Properties server behind it."""
    fake_hubs(monkeypatch)
    return image_monitor.ImageDisplay("Test Monitor")


def synthetic_cloud(
    shape=(120, 160), x0=70.3, y0=50.7, major=14.0, minor=6.0, angle=0.5
):
    rows, cols = np.indices(shape, dtype=float)
    dx, dy = cols + 0.5 - x0, rows + 0.5 - y0
    along = np.cos(angle) * dx + np.sin(angle) * dy
    across = -np.sin(angle) * dx + np.cos(angle) * dy
    return 100.0 + 500.0 * np.exp(-0.5 * ((along / major) ** 2 + (across / minor) ** 2))


BINNED = {"_imgresolution": [1e-6, 3e-6], "_offset": [10, 20]}


def test_overlay_ellipse_centred_on_fit():
    fit = fit_cloud(synthetic_cloud(), resolution=(1e-6, 3e-6), origin=(10, 20))
    head = fit.as_dict() | BINNED | {"rid": 1, "index": 0}

    paths = overlay_paths(head, 5)

    assert len(paths) == 5
    for path in paths:
        centre = path[:, :-1].mean(axis=1)  # the outline closes on its first point
        assert centre == pytest.approx([fit.x0, fit.y0], rel=1e-9)


def test_failed_fit_clears_overlay():
    fit = fit_cloud(synthetic_cloud())
    assert overlay_paths(fit.as_dict() | {"success": False}, 8) == []
    assert overlay_paths({"success": False, "rid": 4, "index": 0}, 8) == []


def feed_frame(monitor, frame, head):
    monitor.imgstream.queue.append(("cam", dict(head), frame))
    monitor.poll()


@pytest.mark.parametrize(
    "head",
    [BINNED, {"_offset": [10, 20]}, {}],
    ids=["scaled and offset", "offset only", "bare"],
)
def test_frame_pixels_sit_at_their_physical_coordinates(monitor, head):
    feed_frame(monitor, np.zeros((64, 48)), head)
    res_x, res_y = head.get("_imgresolution", (1, 1))
    origin_x, origin_y = head.get("_offset", (0, 0))

    for row, col in [(0, 0), (63, 0), (0, 47), (30, 20)]:
        placed = monitor.view.image_item.mapToParent(
            QtCore.QPointF(col + 0.5, row + 0.5)
        )
        assert placed.x() == pytest.approx((origin_x + col + 0.5) * res_x)
        assert placed.y() == pytest.approx((origin_y + row + 0.5) * res_y)


def test_image_monitor_draws_row_zero_at_the_top_with_its_data_panel_on(monitor):
    assert monitor.view.plot.getViewBox().yInverted()
    assert monitor.view.image_item.axisOrder == "row-major"
    assert not monitor.sidebar.isHidden()


def test_saved_manual_levels_apply_to_the_first_frame(qapp, monkeypatch):
    fake_hubs(monkeypatch)

    class SeededProps(FakeProps):
        def __init__(self, name=""):
            super().__init__(name)
            self.values |= {"autoscale": False, "manual_levels": [10, 20]}

    monkeypatch.setattr(applet, "Properties", SeededProps)
    monitor = image_monitor.ImageDisplay("Test Monitor")

    feed_frame(monitor, np.arange(64.0 * 48).reshape(64, 48), {})

    assert monitor.view.levels() == (10, 20)


def test_the_data_panel_is_never_shown_as_a_window_while_the_monitor_builds(
    qapp, monkeypatch
):
    fake_hubs(monkeypatch)
    parents_when_shown = []
    set_visible = data_sidebar.DataSidebar.setVisible

    def recording_set_visible(sidebar, visible):
        parents_when_shown.append(sidebar.parent())
        set_visible(sidebar, visible)

    monkeypatch.setattr(data_sidebar.DataSidebar, "setVisible", recording_set_visible)
    image_monitor.ImageDisplay("Test Monitor")
    assert parents_when_shown
    assert all(parent is not None for parent in parents_when_shown)


def test_overlay_follows_the_cloud_tilt_in_the_plot(monitor):
    frame = synthetic_cloud(angle=0.5)
    feed_frame(monitor, frame, BINNED)
    fit = fit_cloud(frame, resolution=(1e-6, 3e-6), origin=(10, 20))
    monitor.overlayclient.queue.append(("cloud_fit", fit.as_dict() | BINNED))

    monitor.update_overlays()

    rows, cols = np.indices(frame.shape)
    weights = (frame - frame.min()).ravel()
    points = [
        monitor.view.image_item.mapToParent(QtCore.QPointF(c + 0.5, r + 0.5))
        for r, c in zip(rows.ravel(), cols.ravel())
    ]
    pixels = np.array([[p.x(), p.y()] for p in points])
    cloud_axis = major_axis_angle(pixels, weights)
    curves = [
        item for item in monitor.view.plot.items if isinstance(item, pg.PlotCurveItem)
    ]
    outline = np.array(curves[3].getData())
    assert major_axis_angle(outline.T, np.ones(outline.shape[1])) == pytest.approx(
        cloud_axis, abs=0.02
    )


def major_axis_angle(points, weights):
    """Angle of the principal axis of ``points`` (rows of x, y) from +x towards +y."""
    covariance = np.cov(points.T, aweights=weights)
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, np.argmax(values)]
    return float(np.arctan2(major[1], major[0]) % np.pi)


def test_sidebar_keeps_each_streams_latest_message(monitor):
    sidebar = monitor.sidebar
    sidebar.client.queue += [
        ("stats", {"mean": 1.0}),
        ("fit", {"x0": 5.0}),
        ("stats", {"mean": 2.0}),
    ]
    sidebar.update()
    assert sidebar.blocks["stats"].values["mean"].text() == "2"
    assert sidebar.blocks["fit"].values["x0"].text() == "5"

    sidebar.client.queue.append(("fit", {"x0": 6.0}))
    sidebar.update()
    assert sidebar.blocks["stats"].values["mean"].text() == "2"
    assert sidebar.blocks["fit"].values["x0"].text() == "6"


def test_a_roi_over_pixels_is_cropped_from_the_same_pixels_by_roi_slice(monitor):
    shape = (64, 48)
    feed_frame(monitor, np.zeros(shape), BINNED)
    # Rows 10-29 and columns 5-20, inset so the pixel edges are not on a rounding boundary.
    top_left = monitor.view.image_item.mapToParent(QtCore.QPointF(5.2, 10.2))
    bottom_right = monitor.view.image_item.mapToParent(QtCore.QPointF(20.8, 29.8))
    bounds = pixel_bounds(
        (top_left.x(), top_left.y()),
        (bottom_right.x() - top_left.x(), bottom_right.y() - top_left.y()),
        BINNED["_offset"],
        BINNED["_imgresolution"],
        shape,
    )
    assert bounds == (10, 30, 5, 21)


def projection_message(stream, coords, sums, fit):
    head = {"center": 0.0, "sigma": 1.0, "amplitude": 1.0, "offset": 0.0}
    head["success"] = bool(np.isfinite(fit).all())
    return (stream, head, np.vstack([coords, sums, fit]))


@pytest.fixture
def projection_monitor(qapp, monkeypatch):
    """A projections monitor on ``cloud``'s ``_x`` and ``_y`` profiles, with no hubs behind it."""
    fake_hubs(monkeypatch)
    monkeypatch.setattr(image_plot_monitor, "DataClient", FakeStream)

    class SeededProps(FakeProps):
        def __init__(self, name=""):
            super().__init__(name)
            self.values["projectionstreams"] = ["cloud"]

    monkeypatch.setattr(applet, "Properties", SeededProps)
    return image_plot_monitor.ImageProjectionDisplay("Test Projections")


def test_saved_projection_streams_subscribe_at_start(projection_monitor):
    assert set(projection_monitor.projection_curves) == {"cloud_x", "cloud_y"}


def test_projection_monitor_builds_and_draws_both_profiles(projection_monitor):
    monitor = projection_monitor
    x = np.arange(48) * 1e-6
    y = np.arange(64) * 3e-6
    bump_x = np.exp(-0.5 * ((x - 20e-6) / 5e-6) ** 2)
    bump_y = np.exp(-0.5 * ((y - 90e-6) / 12e-6) ** 2)
    monitor.projectionclient.queue += [
        projection_message("cloud_x", x, 100 * bump_x, 100 * bump_x),
        projection_message("cloud_y", y, 200 * bump_y, 200 * bump_y),
    ]

    monitor.poll()

    top_data, top_fit = monitor.projection_curves["cloud_x"]
    left_data, left_fit = monitor.projection_curves["cloud_y"]
    assert top_data in monitor.top_plot.listDataItems()
    assert top_fit in monitor.top_plot.listDataItems()
    assert left_data in monitor.left_plot.listDataItems()
    assert left_fit in monitor.left_plot.listDataItems()
    for curve, expected in [
        (top_data, (x, 100 * bump_x)),
        (top_fit, (x, 100 * bump_x)),
        # the left plot runs its values along x and the coordinate up the shared y-axis
        (left_data, (200 * bump_y, y)),
        (left_fit, (200 * bump_y, y)),
    ]:
        np.testing.assert_allclose(curve.getData(), expected)


def test_projection_plots_share_the_images_axes(projection_monitor):
    monitor = projection_monitor
    assert monitor.top_plot.getViewBox().linkedView(pg.ViewBox.XAxis) is (
        monitor.view.plot.getViewBox()
    )
    assert monitor.left_plot.getViewBox().linkedView(pg.ViewBox.YAxis) is (
        monitor.view.plot.getViewBox()
    )
    assert monitor.left_plot.getViewBox().yInverted()


def test_an_untrusted_fit_draws_no_fit_curve(projection_monitor):
    monitor = projection_monitor
    x = np.arange(48.0)
    trusted = np.exp(-0.5 * ((x - 20) / 5) ** 2)
    monitor.projectionclient.queue.append(
        projection_message("cloud_x", x, trusted, trusted)
    )
    monitor.poll()
    monitor.projectionclient.queue.append(
        projection_message("cloud_x", x, trusted, np.full(x.shape, np.nan))
    )
    monitor.poll()

    data, fit = monitor.projection_curves["cloud_x"]
    assert data.getData()[1] == pytest.approx(trusted)
    assert fit.getData()[0] is None or len(fit.getData()[0]) == 0


def test_the_view_follows_the_frames_without_a_mask_stream(qapp, monkeypatch):
    fake_hubs(monkeypatch)

    class NoRoiProps(FakeProps):
        def __init__(self, name=""):
            super().__init__(name)
            self.values["ROIs"] = []

    monkeypatch.setattr(applet, "Properties", NoRoiProps)
    monitor = image_monitor.ImageDisplay("Test Monitor")
    monitor.resize(600, 500)
    monitor.show()
    feed_frame(monitor, np.zeros((64, 48)), BINNED)
    QtWidgets.QApplication.processEvents()

    x_range, y_range = monitor.view.plot.getViewBox().viewRange()

    assert x_range[1] < 1e-3
    assert y_range[1] < 1e-3


@pytest.mark.parametrize(
    ("head", "units"), [(BINNED, "m"), ({"_offset": [10, 20]}, "px"), ({}, "px")]
)
def test_axes_are_labelled_in_the_units_the_frame_is_placed_in(monitor, head, units):
    feed_frame(monitor, np.zeros((64, 48)), BINNED)
    feed_frame(monitor, np.zeros((64, 48)), head)

    assert monitor.view.plot.getAxis("bottom").labelUnits == units
    assert monitor.view.plot.getAxis("left").labelUnits == units


@pytest.fixture
def background_monitor(qapp, monkeypatch):
    from pytweezer.GUI.viewers.background_monitor import BackgroundMonitor

    fake_hubs(monkeypatch)
    return BackgroundMonitor("Test Background Monitor")


def shown(monitor):
    return monitor.view.image_item.image


def test_stored_background_is_subtracted_from_later_frames(background_monitor):
    feed_frame(background_monitor, np.full((4, 5), 20, np.uint16), {})
    background_monitor.store_background()
    np.testing.assert_array_equal(shown(background_monitor), np.zeros((4, 5)))

    feed_frame(background_monitor, np.full((4, 5), 15, np.uint16), {})

    np.testing.assert_array_equal(shown(background_monitor), np.full((4, 5), -5.0))


def test_clearing_the_background_shows_the_raw_frame_again(background_monitor):
    feed_frame(background_monitor, np.full((4, 5), 20.0), {})
    background_monitor.store_background()
    feed_frame(background_monitor, np.full((4, 5), 30.0), {})

    background_monitor.clear_background()

    np.testing.assert_array_equal(shown(background_monitor), np.full((4, 5), 30.0))


def test_a_frame_of_another_shape_is_shown_raw_and_says_so(background_monitor):
    feed_frame(background_monitor, np.full((4, 5), 20.0), {})
    background_monitor.store_background()

    feed_frame(background_monitor, np.full((6, 6), 7.0), {})

    np.testing.assert_array_equal(shown(background_monitor), np.full((6, 6), 7.0))
    assert "raw frame" in background_monitor.status.toPlainText()


def roi_monitor_with(monkeypatch, n_rois):
    """An ROI Monitor that opens with ``n_rois`` ROIs, with no hubs behind it."""
    fake_hubs(monkeypatch)

    class SeededProps(FakeProps):
        def __init__(self, name=""):
            super().__init__(name)
            self.values["n_rois"] = n_rois

    monkeypatch.setattr(applet, "Properties", SeededProps)
    return roi_monitor.RoiMonitor("Test ROIs")


def on_plot(monitor, kind):
    return [item for item in monitor.view.plot.items if isinstance(item, kind)]


def labels_on_plot(monitor):
    return [label.textItem.toPlainText() for label in on_plot(monitor, pg.TextItem)]


def test_the_roi_monitor_draws_n_rois_numbered_from_one(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 3)

    assert len(monitor.view.rois()) == 3
    assert labels_on_plot(monitor) == ["1", "2", "3"]
    assert monitor._roilist == ["1", "2", "3"]


def test_set_roi_count_removes_the_highest_numbers_and_brings_them_back(
    qapp, monkeypatch
):
    monitor = roi_monitor_with(monkeypatch, 3)
    monitor.view.rois()[1].setPos((40, 50))

    monitor.set_roi_count(1)
    assert len(on_plot(monitor, pg.ROI)) == 1
    assert labels_on_plot(monitor) == ["1"]
    assert monitor._roilist == ["1"]

    monitor.set_roi_count(2)
    assert monitor._roilist == ["1", "2"]
    assert labels_on_plot(monitor) == ["1", "2"]
    assert tuple(monitor.view.rois()[1].pos()) == (40, 50)


def test_a_new_roi_does_not_sit_on_roi_one(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 1)

    monitor.set_roi_count(2)

    first, second = monitor.view.rois()
    assert tuple(second.pos()) != tuple(first.pos())


def test_match_sizes_copies_roi_ones_size_and_keeps_positions(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 2)
    first, second = monitor.view.rois()
    first.setSize((12, 7))
    second.setPos((40, 40))
    second.setSize((3, 3))

    monitor.match_sizes()

    assert tuple(second.size()) == (12, 7)
    assert tuple(second.pos()) == (40, 40)


def test_set_roi_count_never_goes_below_one(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 2)

    monitor.set_roi_count(0)

    assert len(monitor.view.rois()) == 1


def test_rois_opened_for_the_first_time_do_not_sit_on_each_other(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 3)

    positions = {tuple(roi.pos()) for roi in monitor.view.rois()}

    assert len(positions) == 3


def test_a_label_follows_its_roi(qapp, monkeypatch):
    monitor = roi_monitor_with(monkeypatch, 1)

    monitor.view.rois()[0].setPos((20, 30))

    position = monitor.labels["1"].pos()
    assert (position.x(), position.y()) == (20, 30)


def test_roi_monitor_numbers_its_rois_while_the_server_still_holds_old_names(
    qapp, monkeypatch
):
    fake_hubs(monkeypatch)

    class LaggingProps(FakeProps):
        """The server has not yet taken this window's ROI names: reads still give the old ones."""

        def __init__(self, name=""):
            super().__init__(name)
            self.values["n_rois"] = 3
            self.values["ROIs"] = ["slice"]

        def set(self, key, value):
            if key != "ROIs":
                super().set(key, value)

    monkeypatch.setattr(applet, "Properties", LaggingProps)
    monitor = roi_monitor.RoiMonitor("Test ROIs")

    assert labels_on_plot(monitor) == ["1", "2", "3"]
    assert [roi.name.rsplit("/", 1)[1] for roi in monitor.view.rois()] == [
        "1",
        "2",
        "3",
    ]
