"""The CaF MOT as a pattern, imaged on the CaFMOT Cam at chosen wavemeter-lock set points."""

from typing import Any

import numpy as np

from pytweezer.drivers.orca_fusion import ORCAFusionCamera
from pytweezer.experiment import Device, Integer, Number
from pytweezer.experiments.caf_mot import CaFMOTMeasurement
from pytweezer.experiments.caf_sequence import CaFSequence


class CaFMOTSequenced(CaFMOTMeasurement, CaFSequence):
    """The CaF MOT of ``0. MOT.cs``, measured as :class:`CaFMOTMeasurement` says.

    The source fires and the slowing light is chirped as every CaF pattern
    does; the MOT light, field and shims are on from the Q-switch until the
    coils switch off at ``mot_coils_switch_off``. The camera is triggered at
    ``frame_0_trigger``. Each shot runs the pattern ``iterations`` times.
    """

    cafmot_cam: ORCAFusionCamera = Device("CaFMOT Cam")
    wavemeter = Device("CaF Wavemeter Lock")

    iterations = Integer(
        1,
        min=1,
        group="Camera",
        scannable=False,
        tooltip="Patterns run per shot, with one CaFMOT Cam frame read for each",
    )

    pattern_length = Integer(50000, min=1, unit="ticks", group="Timing")
    slowing_repump_aom_off_start = Integer(0, unit="ticks", group="Slowing")
    bx_aom_1_att = Number(saved="bx_aom_1_att", unit="V", group="Slowing")
    bx_aom_2_att = Number(saved="bx_aom_2_att", unit="V", group="Slowing")
    slowing_repump_attenuation = Number(6.2, unit="V", group="Slowing")
    slowing_coils_current = Number(
        saved="slowing_coils_current", unit="V", group="Slowing"
    )
    bx_attenuation = Number(0.91, unit="V", group="TCool")

    mot_coils_current = Number(saved="mot_coils_current", unit="V", group="MOT")
    mot_coils_switch_off = Integer(
        saved="mot_coils_switch_off", unit="ticks", group="MOT"
    )
    # 0. MOT.cs's own values, not the saved ones.
    x_shim_load_current = Number(-1.85, unit="V", group="Shims")
    y_shim_load_current = Number(-3.0, unit="V", group="Shims")
    z_shim_load_current = Number(0.22, unit="V", group="Shims")
    mot_freq_dds_1 = Number(114.07, unit="MHz", group="MOT light")
    mot_freq_dds_2 = Number(156.17, unit="MHz", group="MOT light")
    mot_freq_dds_3 = Number(188.04, unit="MHz", group="MOT light")
    mot_freq_dds_4 = Number(175.44, unit="MHz", group="MOT light")
    mot_amp_dds_1 = Number(0.25, group="MOT light")
    mot_amp_dds_2 = Number(0.6, group="MOT light")
    mot_amp_dds_3 = Number(0.35, group="MOT light")
    mot_amp_dds_4 = Number(0.1, group="MOT light")

    frame_0_trigger = Integer(4000, unit="ticks", group="Camera")
    frame_0_trigger_duration = Integer(
        saved="frame_0_trigger_duration", min=1, unit="ticks", group="Camera"
    )

    def pattern(self, p):
        p.pattern_length = self.pattern_length
        pattern_start = -self.tcl_block_start
        self.load_molecule_mot(p)
        self.mot_light(p, 0)
        self.slowing(p)
        self.mot_field(p)

        # 0. MOT.cs also sets 5.15 V at t = 0, which MOTMaster overwrote with
        # this; the translation keeps the value that ran.
        p.add_analog_value("TCoolSidebandVCO", 0, -3.461)
        p.add_analog_value("BXAttenuation", 0, self.bx_attenuation)

        p.pulse("cameraTrigger", self.frame_0_trigger, self.frame_0_trigger_duration)
        p.pulse("tofTrigger", 2000, 10)
        # Timed from the start of the pattern, not the Q-switch, as in the script.
        p.add_edge("QCLShutter", pattern_start, True)
        p.add_edge("TweezerChamberRbMOTAOMs", pattern_start + 1000, True)
        p.add_edge("TweezerChamberRbMOTAOMs", pattern_start + 10000, False)
        # Nothing sets these, but they are driven at 0 V for the whole shot.
        for channel in ("ODT90att", "ODT70att"):
            p.add_channel(channel)
        self.hold_before_q_switch(p)

    def slowing(self, p):
        chirp_start = self.slowing_chirp_start_time
        chirp_end = chirp_start + self.slowing_chirp_duration
        p.pulse(
            "bXLockBlock", chirp_start - 100, 2 * self.slowing_chirp_duration + 20000
        )
        p.pulse("bXSlowingAOM", chirp_start - 100, self.slowing_chirp_duration + 100)
        p.pulse("v10SlowingAOM", 0, chirp_end - self.slowing_repump_aom_off_start)
        p.pulse(
            "bXSlowingShutter", chirp_end, self.mot_coils_switch_off - (chirp_end + 200)
        )
        p.add_analog_value("BXAOM1att", 0, self.bx_aom_1_att)
        p.add_analog_value("BXAOM2att", 0, self.bx_aom_2_att)
        p.add_analog_value("BXAOM1att", chirp_end, 10.0)
        p.add_analog_value("BXAOM2att", chirp_end, 10.0)
        p.add_analog_value(
            "SlowingRepumpAttenuation", 0, self.slowing_repump_attenuation
        )
        p.add_analog_value("slowingCoilsCurrent", 0, self.slowing_coils_current)
        p.add_analog_value("slowingCoilsCurrent", chirp_end, 0.0)

    def mot_field(self, p):
        p.add_analog_value("MOTCoilsCurrent", 0, self.mot_coils_current)
        p.add_analog_value("MOTCoilsCurrent", self.mot_coils_switch_off, 0.0)
        p.add_analog_value("xShimCoilCurrent", 0, self.x_shim_load_current)
        p.add_analog_value("yShimCoilCurrent", 0, self.y_shim_load_current)
        p.add_analog_value("zShimCoilCurrent", 0, self.z_shim_load_current)

    def take_shot(self, **overrides: Any) -> np.ndarray:
        """Run the pattern ``iterations`` times with ``overrides`` and return the ``(iterations, H, W)`` frames."""
        mark = self.cafmot_cam.start_shot({"rid": self.rid})
        for _ in range(self.iterations):
            self.run_pattern(**overrides)
        return np.asarray(self.cafmot_cam.wait_frames(mark, self.iterations))
