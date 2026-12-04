"""Background-subtracted counts in the array's ROI, and the background counts outside it.

Like ``tweezer_counts.py``, but the array is whatever ROI (or ROIs) you drew
in an image viewer, not the saved ``trap_sites``: nothing is read from the
Experiment Manager.

Input:
    One image stream: the tweezer camera.

Output:
    A data message (no array) per accepted frame, published on ``<name>``,
    carrying ``atom_counts`` (the ROI's summed counts less the background
    level times the ROI's pixel number), ``roi_counts`` (the raw ROI sum),
    ``background_counts`` (summed over every pixel outside the ROI),
    ``background_level`` (their mean per pixel), the pixel numbers
    ``roi_pixels`` and ``background_pixels``, and the input's ``index``,
    ``timestamp`` and ``rid`` when it has them. With no ROI on the frame the
    counts are NaN and ``error`` says why.

Properties:
    *   imagestreams: ([str]) input image streams.
    *   roipaths: ([str]) absolute Property paths of the ROIs that make up the
        array, as for ``roi_slice.py``, e.g. ``/Image Monitor/ROI/array``;
        ``--None--`` entries are ignored. Overlapping ROIs count each pixel once.
    *   image_index: (int) which frame of a shot to count, by its ``index``
        header; negative counts every frame.

Each ROI's ``pos`` (x, y) and ``size`` (width, height) are in full-sensor
pixels, as the Image Monitor shows them for a camera frame without a pixel
size. They are placed in the frame by its ``roi_x0``/``roi_y0`` and ``binning``
headers (0 and 1 when missing), rounded outwards to whole frame pixels and cut
at the frame's edge. Counts are raw pixel values, with no conversion to photons.
"""

import numpy as np

from pytweezer.analysis.analysis_base import ImageAnalysis, run_analysis
from pytweezer.servers import DataClient, PropertyAttribute

NO_ROI = "No ROI from roipaths lies on the frame"


def sensor_box_in_frame(pos, size, roi_x0, roi_y0, binning, shape):
    """Frame ``(i0, i1, j0, j1)`` row/column bounds of a full-sensor box, or ``None`` off the frame."""
    (x0, y0), (width, height) = pos, size
    j0, j1 = sorted(((x0 - roi_x0) / binning, (x0 + width - roi_x0) / binning))
    i0, i1 = sorted(((y0 - roi_y0) / binning, (y0 + height - roi_y0) / binning))
    j0, j1 = (int(np.clip(v, 0, shape[1])) for v in (np.floor(j0), np.ceil(j1)))
    i0, i1 = (int(np.clip(v, 0, shape[0])) for v in (np.floor(i0), np.ceil(i1)))
    if j1 <= j0 or i1 <= i0:
        return None
    return i0, i1, j0, j1


def roi_mask(shape, bounds):
    """Boolean mask of ``shape``, true inside every ``(i0, i1, j0, j1)`` of ``bounds``."""
    mask = np.zeros(shape, dtype=bool)
    for i0, i1, j0, j1 in bounds:
        mask[i0:i1, j0:j1] = True
    return mask


def roi_background_counts(frame, mask):
    """Return ``(roi_counts, background_counts, atom_counts)`` of ``frame`` for the ROI ``mask``.

    ``atom_counts`` is the ROI's sum less the mean level outside it times the
    ROI's pixel number; everything is NaN for an empty mask, and the background
    level is taken as zero when the ROI fills the frame.
    """
    frame = np.asarray(frame, dtype=np.float64)
    roi_pixels = int(mask.sum())
    if roi_pixels == 0:
        return np.nan, np.nan, np.nan
    background_pixels = mask.size - roi_pixels
    roi_counts = float(frame[mask].sum())
    background_counts = float(frame[~mask].sum())
    level = background_counts / background_pixels if background_pixels else 0.0
    return roi_counts, background_counts, roi_counts - level * roi_pixels


class RoiCounts(ImageAnalysis):
    _roipaths = PropertyAttribute("roipaths", ["--None--"])
    _image_index = PropertyAttribute("image_index", 0)

    def __init__(self, name):
        super().__init__(name)
        # Scalars, not a frame, so they go out on the Data hub.
        self.dataq = DataClient(name.split("/")[-1])

    def _roi_bounds(self, head, shape):
        origin = (head.get("roi_x0", 0), head.get("roi_y0", 0))
        binning = head.get("binning", 1)
        bounds = []
        for path in self._roipaths:
            if not path or path == "--None--":
                continue
            base = path.rstrip("/")
            pos = self._props.get(base + "/pos", [0, 0])
            size = self._props.get(base + "/size", [0, 0])
            roi = sensor_box_in_frame(pos, size, *origin, binning, shape)
            if roi is not None:
                bounds.append(roi)
        return bounds

    def process(self, head, data):
        image_index = int(self._image_index)
        if data is None or data.ndim != 2:
            return
        if image_index >= 0 and head.get("index", image_index) != image_index:
            return

        out_head = {
            key: head[key] for key in ("index", "timestamp", "rid") if key in head
        }
        bounds = self._roi_bounds(head, data.shape)
        if not bounds:
            self.dataq.send(
                out_head
                | dict.fromkeys(
                    ("atom_counts", "roi_counts", "background_counts"), np.nan
                )
                | {"error": NO_ROI},
                None,
            )
            return

        mask = roi_mask(data.shape, bounds)
        roi_pixels = int(mask.sum())
        roi_counts, background_counts, atom_counts = roi_background_counts(data, mask)
        background_pixels = mask.size - roi_pixels
        self.dataq.send(
            out_head
            | {
                "atom_counts": atom_counts,
                "roi_counts": roi_counts,
                "background_counts": background_counts,
                "background_level": (
                    background_counts / background_pixels if background_pixels else 0.0
                ),
                "roi_pixels": roi_pixels,
                "background_pixels": background_pixels,
            },
            None,
        )


if __name__ == "__main__":
    run_analysis(RoiCounts)
