"""Subtract one frame of a run from another of the same run.

Input:
    One or more image streams.

Output:
    ``float64(signal) - float64(background)`` with the signal frame's header,
    once per shot, on ``output_stream``; with several input streams, on
    ``<output_stream>_<input stream>`` for each.

Properties:
    *   imagestreams: ([str]) input image streams.
    *   signal_index: (int) ``index`` of the signal frame within a shot.
    *   background_index: (int) ``index`` of the background frame within a shot.
    *   output_stream: (str) where to publish; empty means this analysis's name,
        so two instances on the same stream never collide.

Only frames an experiment's shot tagged (``Camera.start_shot``, which adds the
``rid`` and numbers ``index`` from 0 within the shot) are used; untagged live
frames number ``index`` from the start of acquisition and are ignored. A frame
whose ``index`` does not exceed the previous one's, or whose ``rid`` differs,
starts a new shot and discards whatever was held from the last. Frames at any
other ``index`` are ignored.

Subscriptions match stream-name prefixes, so an output that starts with one of
the input streams' names (``HamCam bg`` for ``HamCam``) would reach every
subscriber of that input, this process included. Such an output is not sent;
the analysis logs an error instead.
"""

from types import MappingProxyType

import numpy as np

from pytweezer.analysis.analysis_base import ImageAnalysis, run_analysis
from pytweezer.logging_utils import get_logger
from pytweezer.servers import ImageClient, PropertyAttribute

logger = get_logger(__name__)


def output_stream(base, input_stream, input_streams):
    """Where the result for ``input_stream`` is published, or ``None`` if that
    name would be heard by subscribers of one of ``input_streams``."""
    stream = base if len(input_streams) <= 1 else f"{base}_{input_stream}"
    if any(stream.startswith(name) for name in input_streams):
        return None
    return stream


class BgSubtract(ImageAnalysis):
    _signal_index = PropertyAttribute("signal_index", 0)
    _background_index = PropertyAttribute("background_index", 1)
    _output_stream = PropertyAttribute("output_stream", "")

    # stream -> (rid, index of the last frame, {index: (head, frame)});
    # replaced on each change.
    _held = MappingProxyType({})

    def __init__(self, name):
        super().__init__(name)
        self._output_clients = {}
        self._refused = set()

    def process(self, head, data):
        if data is None or data.ndim != 2:
            return None
        signal_index = int(self._signal_index)
        background_index = int(self._background_index)
        stream = self.current_stream
        rid = head.get("rid")
        if rid is None:
            return None
        index = int(head["index"])

        held = self._held.get(stream)
        if held is None or held[0] != rid or index <= held[1]:
            frames = {}
        else:
            frames = held[2]
        if index in (signal_index, background_index):
            frames = {**frames, index: (head, np.asarray(data, dtype=np.float64))}
        self._held = {**self._held, stream: (rid, index, frames)}

        if index in (signal_index, background_index) and len(frames) == len(
            {signal_index, background_index}
        ):
            signal_head, signal = frames[signal_index]
            _, background = frames[background_index]
            if signal.shape != background.shape:
                return None
            return dict(signal_head), signal - background
        return None

    def send_result(self, head, data):
        inputs = list(self._streams)
        base = str(self._output_stream) or self.name.split("/")[-1]
        output = output_stream(base, self.current_stream, inputs)
        if output is None:
            if base not in self._refused:
                logger.error(
                    f"{self.name}: not publishing on {base!r}, which starts with "
                    f"an input stream's name ({', '.join(inputs)}) and so would "
                    "reach that stream's subscribers. Rename the analysis or set "
                    "its output_stream."
                )
                self._refused.add(base)
            return
        if output not in self._output_clients:
            self._output_clients[output] = ImageClient(output)
        self._output_clients[output].send(head, data)


if __name__ == "__main__":
    run_analysis(BgSubtract)
