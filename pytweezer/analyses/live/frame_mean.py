"""Mean of every N consecutive frames of an image stream.

Input:
    One or more image streams; each is averaged separately.

Output:
    An image stream ``<name>_`` carrying the ``float64`` mean of each block of
    ``n_frames`` frames, with the last frame's header plus ``n_frames``.

Properties:
    *   imagestreams: ([str]) input image streams.
    *   n_frames: (int) number of frames in each mean.
    *   reset_on_new_rid: (bool) start a new block when a frame's ``rid``
        differs from the frames being summed, so a mean never mixes two tasks.

Blocks do not overlap: after publishing, the next mean starts from the next
frame. A frame whose shape differs from the frames being summed discards them
and starts a new block, so a mean never mixes two ROIs. Changing ``n_frames``
takes effect from the frame after the change; a block already longer than the
new value is published at once.
"""

from types import MappingProxyType

import numpy as np

from pytweezer.analysis.analysis_base import ImageAnalysis, run_analysis
from pytweezer.servers import PropertyAttribute


class FrameMean(ImageAnalysis):
    _n_frames = PropertyAttribute("n_frames", 10)
    _reset_on_new_rid = PropertyAttribute("reset_on_new_rid", True)

    # stream -> (rid of the last frame, sum of frames, count); replaced on each change.
    _held = MappingProxyType({})

    def process(self, head, data):
        if data is None or data.ndim != 2:
            return None
        n_frames = max(1, int(self._n_frames))
        stream = self.current_stream
        rid = head.get("rid")
        frame = np.asarray(data, dtype=np.float64)

        held = self._held.get(stream)
        if (
            held is not None
            and held[1].shape == frame.shape
            and not (self._reset_on_new_rid and held[0] != rid)
        ):
            total, count = held[1] + frame, held[2] + 1
        else:
            total, count = frame, 1

        if count < n_frames:
            self._held = {**self._held, stream: (rid, total, count)}
            return None

        self._held = {k: v for k, v in self._held.items() if k != stream}
        out_head = dict(head)
        out_head["n_frames"] = count
        return out_head, total / count


if __name__ == "__main__":
    run_analysis(FrameMean)
