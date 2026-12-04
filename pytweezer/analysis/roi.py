"""The pixels of a frame under an ROI drawn in an image viewer."""

import numpy as np


def pixel_bounds(pos, size, offset, resolution, shape):
    """Convert one ROI's plot-coordinate ``(pos, size)`` to the clipped bounds of the pixels whose centres it holds.

    ``pos`` and ``size`` are in the coordinates the viewer draws the frame in:
    metres when the frame's header has ``_imgresolution``, pixels otherwise.
    ``offset`` is the header's ``_offset`` (the frame's pixel origin) and
    ``resolution`` its ``_imgresolution`` (``[1, 1]`` when absent).

    Returns:
        ``(i0, i1, j0, j1)`` row/column slice bounds, or ``None`` if the ROI does
        not overlap the image. ``x`` maps to columns (axis 1) and ``y`` to rows
        (axis 0), matching the viewer's ``setRect`` convention.
    """
    h, w = shape[0], shape[1]
    res_x, res_y = float(resolution[0]) or 1.0, float(resolution[1]) or 1.0
    off_x, off_y = float(offset[0]), float(offset[1])

    # physical = (pixel + offset) * resolution  ->  pixel = physical/res - offset
    x0 = pos[0] / res_x - off_x
    x1 = (pos[0] + size[0]) / res_x - off_x
    y0 = pos[1] / res_y - off_y
    y1 = (pos[1] + size[1]) / res_y - off_y

    # ROIs can be dragged inverted (negative size); normalise.
    j0, j1 = sorted((x0, x1))
    i0, i1 = sorted((y0, y1))

    # Pixel c's centre is at c + 0.5: counting by centre makes a box n pixels
    # wide hold n pixels wherever it sits.
    j0 = int(np.clip(np.ceil(j0 - 0.5), 0, w))
    j1 = int(np.clip(np.ceil(j1 - 0.5), 0, w))
    i0 = int(np.clip(np.ceil(i0 - 0.5), 0, h))
    i1 = int(np.clip(np.ceil(i1 - 0.5), 0, h))

    if j1 <= j0 or i1 <= i0:
        return None
    return i0, i1, j0, j1
