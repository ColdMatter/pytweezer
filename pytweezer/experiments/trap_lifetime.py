"""Measure the tweezers' trap lifetime from survival against the hold time between two images."""

from __future__ import annotations

import numpy as np

from pytweezer.experiment.arguments import Number
from pytweezer.experiment.motmaster import MOTMASTER_TICK_S
from pytweezer.experiments.load_tweezers import LoadTweezers


class TrapLifetimeScan(LoadTweezers):
    """Image the tweezers twice, ``hold_time`` apart, with the tweezers on throughout.

    Scan ``hold_time`` (typically 50 ms to 5 s) and fit the decay of
    ``survival`` for the trap lifetime. No background drop is made, and the
    hold is sent as ``tDelay2`` in MOTMaster ticks. The pattern is lengthened
    by however much the hold exceeds the script's own ``tDelay2``, from the
    script's own ``PatternLength``. The ticks sent are recorded per point as
    ``hold_ticks`` and ``pattern_length``.
    """

    analyses = ("trap_lifetime", *LoadTweezers.analyses)

    hold_time = Number(
        50e-3,
        unit="ms",
        scale=1e-3,
        min=0,
        group="Hold",
        tooltip="time between the two images, with the tweezers on",
    )

    def run_point(self) -> None:
        hold_ticks = round(self.hold_time / MOTMASTER_TICK_S)
        pattern_length = self.pattern_length_for(hold_ticks)
        self.record("hold_ticks", hold_ticks)
        self.record("pattern_length", pattern_length)
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_motmaster_sequence(
            BackgroundDrop=0, tDelay2=hold_ticks, PatternLength=pattern_length
        )
        self.record_data(np.asarray(self.hamcam.wait_frames(mark, 2)))

    def pattern_length_for(self, hold_ticks: int) -> int:
        """The script's ``PatternLength`` stretched to fit a ``tDelay2`` of ``hold_ticks``."""
        extra_ticks = max(0, hold_ticks - self.script_default("tDelay2"))
        return int(self.script_default("PatternLength")) + extra_ticks
