"""Sum of the pixels inside each ROI of an ROI Monitor, and their mean.

The ROIs are the numbered boxes drawn by hand in the ROI Monitor applet named in
``monitor`` (``pytweezer/GUI/viewers/roi_monitor.py``). Their positions are read
from Properties on every frame, so moving a box reaches the sums within the
ROI's ~1 s property publish interval. Each sum covers exactly the pixels the
viewer draws with their centres inside the box (:func:`pytweezer.analysis.roi.pixel_bounds`); a box
partly off the frame sums the part on it. Counts are raw pixel values, with no
offset subtraction or conversion to photons.

To watch them live, subscribe a Live Plot to this analysis's stream and pick
``mean_sum`` or an ``roi_<n>_sum`` under *data fields*.

Input:
    One image stream: the camera the ROI Monitor shows.

Output:
    A data message (no array) per accepted frame, published on ``<name>``,
    carrying ``roi_<n>_sum`` and ``roi_<n>_pixels`` for each ROI ``n``,
    ``mean_sum`` (the mean of the ROIs' sums), and the input's ``index``,
    ``timestamp`` and ``rid`` when it has them. An ROI wholly off the frame
    sums to NaN with 0 pixels and is left out of ``mean_sum``, which is NaN
    when no ROI is on the frame. When the monitor has no ROIs, ``error`` says
    so.

Properties:
    *   imagestreams: ([str]) input image streams.
    *   monitor: (str) name of the ROI Monitor whose ROIs are summed.
    *   image_index: (int) which frame of a shot to sum, by its ``index``
        header; negative sums every frame.
"""

import math

import numpy as np

from pytweezer.analysis.analysis_base import ImageAnalysis, run_analysis
from pytweezer.analysis.roi import pixel_bounds
from pytweezer.servers import DataClient, PropertyAttribute

#: Where applets keep their Properties (``pytweezer.GUI.applet.PROPERTIES_ROOT``).
APPLETS_ROOT = "/Applets"


class RoiSums(ImageAnalysis):
    _monitor = PropertyAttribute("monitor", "ROI Monitor")
    _image_index = PropertyAttribute("image_index", -1)

    def __init__(self, name):
        super().__init__(name)
        self.dataq = DataClient(name.split("/")[-1])

    def process(self, head, data):
        if data is None or data.ndim != 2:
            return
        image_index = int(self._image_index)
        if image_index >= 0 and head.get("index") != image_index:
            return

        monitor = f"{APPLETS_ROOT}/{self._monitor}"
        offset = head.get("_offset", [0, 0])
        resolution = head.get("_imgresolution", [1, 1])
        out = {key: head[key] for key in ("index", "timestamp", "rid") if key in head}

        rois = self._props.get(f"{monitor}/ROIs", [])
        sums = []
        for roi in rois:
            pos = self._props.get(f"{monitor}/ROI/{roi}/pos", [0, 0])
            # zmq_ROI's own default: reading a key creates it, maybe before the ROI does.
            size = self._props.get(f"{monitor}/ROI/{roi}/size", [30, 30])
            bounds = pixel_bounds(pos, size, offset, resolution, data.shape)
            if bounds is None:
                total, pixels = math.nan, 0
            else:
                i0, i1, j0, j1 = bounds
                total = float(data[i0:i1, j0:j1].sum(dtype=np.float64))
                pixels = (i1 - i0) * (j1 - j0)
                sums.append(total)
            out[f"roi_{roi}_sum"] = total
            out[f"roi_{roi}_pixels"] = pixels

        out["mean_sum"] = sum(sums) / len(sums) if sums else math.nan
        if not rois:
            out["error"] = f"No ROIs under {monitor}: open an ROI Monitor of that name"
        self.dataq.send(out, None)
        return


if __name__ == "__main__":
    run_analysis(RoiSums)
