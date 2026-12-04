"""CaF into the tweezers as one pattern on the CaF and Rb PCs, imaged on the HamCam and the CaFMOT Cam."""

import math

from pytweezer.experiment import Device, Integer, Number
from pytweezer.experiments.caf_sequence import CaFSequence
from pytweezer.experiments.merge_caf_tweezer import CaFTweezerImaging
from pytweezer.experiments.slm_tweezer_array import SlmArray


def hyperbolic_ramp_duration(
    initial_field: float, final_field: float, speed: float, pattern_length: int
) -> int:
    """Ticks a hyperbolic ramp from ``initial_field`` takes to reach ``final_field``.

    The ramp is ``B(t) = B0 / (1 - speed * B0 * t)``; the duration is one tick
    more than the time it takes, rounded up, so its last tick is exactly
    ``final_field``.

    Raises:
        ValueError: If the fields are zero or of different signs, ``speed`` is
            zero or of the other sign, or the ramp is longer than the pattern.
    """
    if (
        initial_field == 0
        or final_field == 0
        or math.copysign(1, initial_field) != math.copysign(1, final_field)
    ):
        raise ValueError(
            "The hyperbolic blue-MOT ramp needs blue_mot_initial_field and "
            "blue_mot_field non-zero and of the same sign (got "
            f"{initial_field} -> {final_field})"
        )
    if speed == 0 or math.copysign(1, speed) != math.copysign(1, final_field):
        raise ValueError(
            f"blue_mot_hyperbolic_ramp_speed ({speed}) must be non-zero and of the "
            "same sign as the fields"
        )
    ticks = (1 / initial_field - 1 / final_field) / speed
    if ticks < 0:
        raise ValueError(
            f"With blue_mot_hyperbolic_ramp_speed {speed} the ramp moves away from "
            f"blue_mot_field ({initial_field} -> {final_field}) and never reaches it"
        )
    if ticks > pattern_length:
        raise ValueError(
            f"The hyperbolic blue-MOT ramp would take {round(ticks)} ticks, longer "
            f"than pattern_length ({pattern_length})"
        )
    return math.ceil(ticks) + 1


class MergeCaFTweezerSequenced(CaFTweezerImaging, SlmArray, CaFSequence):
    """Put the tweezer array on the SLM, run MERGE.CaFTweezer as a pattern, and image each shot.

    One pattern drives both PCs: the CaF Sequencer is the master and starts
    the Rb Sequencer and the DDS. t = 0 is the Q-switch. The molecules are
    loaded into the MOT, compressed, Λ-cooled, put in a blue MOT on a
    hyperbolic field ramp, Λ-cooled again, optically pumped and caught in the
    magnetic trap; the transport coils carry them to the tweezer chamber, where
    the tweezer MOT coils take over for a blue MOT, Λ loading, free fall and
    an image. The camera pulses that end at Λ loading each take a frame,
    recorded as :class:`CaFTweezerImaging` says.

    Arguments prefixed ``t_`` are the tweezer chamber's.
    """

    rb = Device("Rb Sequencer")

    pattern_length = Integer(395000, min=1, unit="ticks", group="Timing")
    slowing_chirp_start_time = Integer(300, unit="ticks", group="Slowing")
    slowing_chirp_duration = Integer(1250, min=1, unit="ticks", group="Slowing")
    slowing_repump_aom_on_start = Integer(
        saved="slowing_repump_aom_on_start", unit="ticks", group="Slowing"
    )
    magtrap_duration = Integer(
        saved="magtrap_duration",
        unit="ticks",
        group="Slowing",
        tooltip="Sets how long the slowing shutter stays open, with 21000 ticks",
    )
    bx_aom_1_att = Number(saved="bx_aom_1_att", unit="V", group="Slowing")
    bx_aom_2_att = Number(saved="bx_aom_2_att", unit="V", group="Slowing")
    slowing_repump_attenuation = Number(
        saved="slowing_repump_attenuation", unit="V", group="Slowing"
    )
    slowing_coils_current = Number(
        saved="slowing_coils_current", unit="V", group="Slowing"
    )

    x_shim_load_current = Number(-3.20, unit="V", group="Shims")
    y_shim_load_current = Number(-1.35, unit="V", group="Shims")
    z_shim_load_current = Number(0.22, unit="V", group="Shims")

    mot_coils_current = Number(saved="mot_coils_current", unit="V", group="MOT")
    compress_ramp_down_start_time = Integer(
        saved="compress_ramp_down_start_time", unit="ticks", group="MOT"
    )
    compress_ramp_down_duration = Integer(
        saved="compress_ramp_down_duration", min=1, unit="ticks", group="MOT"
    )
    compress_ramp_down_hold_duration = Integer(
        saved="compress_ramp_down_hold_duration", unit="ticks", group="MOT"
    )
    mot_coils_compression = Number(saved="mot_coils_compression", unit="V", group="MOT")
    mot_coils_off = Number(saved="mot_coils_off", unit="V", group="MOT")
    ramp_amplitude_dds_1 = Number(
        saved="ramp_amplitude_dds_1", unit="/tick", group="MOT light"
    )
    ramp_amplitude_dds_2 = Number(
        saved="ramp_amplitude_dds_2", unit="/tick", group="MOT light"
    )
    ramp_amplitude_dds_3 = Number(
        saved="ramp_amplitude_dds_3", unit="/tick", group="MOT light"
    )
    ramp_amplitude_dds_4 = Number(
        saved="ramp_amplitude_dds_4", unit="/tick", group="MOT light"
    )
    ramp_end_amp_dds_1 = Number(saved="ramp_end_amp_dds_1", group="MOT light")
    ramp_end_amp_dds_2 = Number(saved="ramp_end_amp_dds_2", group="MOT light")
    ramp_end_amp_dds_3 = Number(saved="ramp_end_amp_dds_3", group="MOT light")
    ramp_end_amp_dds_4 = Number(saved="ramp_end_amp_dds_4", group="MOT light")

    lambda_cooling_duration = Integer(300, unit="ticks", group="Λ cooling")
    lambda_cooling_2_duration = Integer(300, unit="ticks", group="Λ cooling")
    lambda_f1_minus = Number(saved="lambda_f1_minus", unit="MHz", group="Λ cooling")
    lambda_f1_plus = Number(saved="lambda_f1_plus", unit="MHz", group="Λ cooling")
    lambda_1_amp = Number(saved="lambda_1_amp", group="Λ cooling")
    lambda_2_amp = Number(saved="lambda_2_amp", group="Λ cooling")
    light_off_dds_1 = Number(saved="light_off_dds_1", group="Λ cooling")
    light_off_dds_2 = Number(saved="light_off_dds_2", group="Λ cooling")
    light_off_dds_3 = Number(saved="light_off_dds_3", group="Λ cooling")

    blue_mot_initial_field = Number(0.1, unit="V", group="Blue MOT")
    blue_mot_hyperbolic_ramp_speed = Number(
        0.002,
        unit="/V/tick",
        group="Blue MOT",
        tooltip="a in B(t) = B0 / (1 - a B0 t); the ramp lasts until B reaches "
        "blue_mot_field",
    )
    blue_mot_field = Number(saved="blue_mot_field", unit="V", group="Blue MOT")
    blue_mot_duration = Integer(1000, unit="ticks", group="Blue MOT")
    freq_cvb_1 = Number(saved="freq_cvb_1", unit="MHz", group="Blue MOT")
    freq_cvb_2 = Number(saved="freq_cvb_2", unit="MHz", group="Blue MOT")
    freq_cvb_3 = Number(saved="freq_cvb_3", unit="MHz", group="Blue MOT")
    freq_cvb_4 = Number(saved="freq_cvb_4", unit="MHz", group="Blue MOT")
    bmot_amp_dds_1 = Number(saved="bmot_amp_dds_1", group="Blue MOT")
    bmot_amp_dds_2 = Number(saved="bmot_amp_dds_2", group="Blue MOT")
    bmot_amp_dds_3 = Number(saved="bmot_amp_dds_3", group="Blue MOT")
    bmot_amp_dds_4 = Number(saved="bmot_amp_dds_4", group="Blue MOT")

    optical_pumping_duration = Integer(100, min=1, unit="ticks", group="Magtrap")
    magtrap_1_duration = Integer(1000, unit="ticks", group="Magtrap")
    mag_trap_field = Number(1.6, unit="V", group="Magtrap")
    resonance_dds_1 = Number(saved="resonance_dds_1", unit="MHz", group="Magtrap")
    resonance_dds_2 = Number(saved="resonance_dds_2", unit="MHz", group="Magtrap")
    resonance_dds_3 = Number(saved="resonance_dds_3", unit="MHz", group="Magtrap")
    resonance_dds_4 = Number(saved="resonance_dds_4", unit="MHz", group="Magtrap")

    handover_duration = Integer(10000, min=1, unit="ticks", group="Transport")
    move_duration = Integer(154000, unit="ticks", group="Transport")

    t_mag_trap_field = Number(1.0, unit="V", group="Tweezer chamber")
    t_magtrap_duration = Integer(1, unit="ticks", group="Tweezer chamber")
    t_coil_off_duration = Integer(1, unit="ticks", group="Tweezer chamber")
    t_blue_mot_ramp_duration = Integer(
        saved="blue_mot_ramp_duration", min=1, unit="ticks", group="Tweezer chamber"
    )
    t_blue_mot_field = Number(0.7, unit="V", group="Tweezer chamber")
    t_blue_mot_duration = Integer(4000, unit="ticks", group="Tweezer chamber")
    t_lambda_loading_duration = Integer(3000, unit="ticks", group="Tweezer chamber")
    t_free_fall_duration = Integer(3500, unit="ticks", group="Tweezer chamber")
    t_image_exposure = Integer(4000, unit="ticks", group="Tweezer chamber")
    t_mot_coil_switch_off = Number(
        saved="t_mot_coil_switch_off", unit="V", group="Tweezer chamber"
    )
    t_blue_mot_shim_x = Number(10.0, unit="V", group="Tweezer chamber")
    t_blue_mot_shim_y = Number(0.0, unit="V", group="Tweezer chamber")
    t_blue_mot_shim_z = Number(-1.13, unit="V", group="Tweezer chamber")
    t_molasses_shim_x = Number(3.0, unit="V", group="Tweezer chamber")
    t_molasses_shim_y = Number(3.8, unit="V", group="Tweezer chamber")
    t_molasses_shim_z = Number(0.3, unit="V", group="Tweezer chamber")

    thorcam_exposure = Integer(250, min=1, unit="ticks", group="Camera")
    orca_exposure = Integer(4000, min=1, unit="ticks", group="Camera")

    def run_point(self) -> None:
        self.update_slm_array(self.slm_settle_time)
        hamcam_mark = self.hamcam.start_shot({"rid": self.rid})
        cafmot_mark = self.cafmot_cam.start_shot({"rid": self.rid})
        self.run_pattern()
        self.record_frame("hamcam", self.hamcam.wait_frames(hamcam_mark, 1))
        self.record_frame("cafmot", self.cafmot_cam.wait_frames(cafmot_mark, 1))

    def pattern(self, p):
        p.pattern_length = self.pattern_length
        pattern_start = -self.tcl_block_start
        compress_start = self.compress_ramp_down_start_time
        compress_end = compress_start + self.compress_ramp_down_duration
        lambda_cooling_start = compress_end + self.compress_ramp_down_hold_duration
        blue_mot_ramp_start = lambda_cooling_start + self.lambda_cooling_duration
        blue_mot_ramp_duration = hyperbolic_ramp_duration(
            self.blue_mot_initial_field,
            self.blue_mot_field,
            self.blue_mot_hyperbolic_ramp_speed,
            self.pattern_length,
        )
        blue_mot_ramp_end = blue_mot_ramp_start + blue_mot_ramp_duration
        blue_mot_end = blue_mot_ramp_end + self.blue_mot_duration
        lambda_cooling_2_end = blue_mot_end + self.lambda_cooling_2_duration
        optical_pumping_start = lambda_cooling_2_end + 100
        magtrap_1_start = optical_pumping_start + self.optical_pumping_duration
        handover_1_start = magtrap_1_start + self.magtrap_1_duration
        move_1_start = handover_1_start + self.handover_duration
        t_handover_1_start = move_1_start + self.move_duration
        t_magtrap_start = t_handover_1_start + self.handover_duration
        t_coils_off = t_magtrap_start + self.t_magtrap_duration
        t_blue_mot_ramp_start = t_coils_off + self.t_coil_off_duration
        t_blue_mot_ramp_end = t_blue_mot_ramp_start + self.t_blue_mot_ramp_duration
        t_lambda_loading_start = t_blue_mot_ramp_end + self.t_blue_mot_duration
        t_free_fall_start = t_lambda_loading_start + self.t_lambda_loading_duration
        t_tweezer_image = t_free_fall_start + self.t_free_fall_duration
        move_2_start = t_tweezer_image + self.t_image_exposure + 10000

        self.load_molecule_mot(p)
        for channel in (
            "TCoolSidebandVCO",
            "BXAttenuation",
            "xShimCoilCurrent",
            "yShimCoilCurrent",
            "zShimCoilCurrent",
            "SlowingRepumpAttenuation",
            "BXAOM1att",
            "BXAOM2att",
            "ODT90att",
            "ODT70att",
            "transferCoils",
            "tMOTcc",
            "tShimXcc",
            "tShimYcc",
            "tShimZcc",
            "tMOTccSwitch",
        ):
            p.add_channel(channel)

        # On the Rb PC, so the secondary has an event on its master card.
        p.pulse("tScopeTest", pattern_start, 100)
        p.add_edge("QCLShutter", pattern_start, True)
        p.pulse("tofTrigger", 2000, 10)
        self.cameras(p, blue_mot_end, t_lambda_loading_start)
        self.slowing(p)
        self.shutters(p, lambda_cooling_2_end, t_blue_mot_ramp_end, move_2_start)
        p.down_pulse("QCLShutter", optical_pumping_start, self.optical_pumping_duration)
        p.add_edge("transportTrack", pattern_start, True)
        p.add_edge("transportTrack", move_1_start, False)
        p.add_edge("transportTrack", move_2_start, True)

        self.caf_shims(p)
        self.tweezer_chamber_shims(p, t_lambda_loading_start)
        p.add_analog_value("TCoolSidebandVCO", 0, -3.461)
        p.add_analog_value("tMOTccSwitch", 0, 0.0)
        p.add_analog_value(
            "tMOTccSwitch", t_lambda_loading_start, self.t_mot_coil_switch_off
        )
        self.mot_to_magtrap_field(
            p,
            compress_start,
            lambda_cooling_start,
            blue_mot_ramp_start,
            blue_mot_ramp_duration,
            blue_mot_end,
            magtrap_1_start,
        )
        self.transport_field(p, handover_1_start, t_handover_1_start)
        self.tweezer_chamber_field(
            p, t_coils_off, t_blue_mot_ramp_start, t_lambda_loading_start
        )

        self.mot_light(p, 0)
        self.compression_light(p, compress_start, compress_end)
        self.lambda_light(p, lambda_cooling_start)
        self.blue_mot_light(p, blue_mot_ramp_start)
        self.lambda_light(p, blue_mot_end)
        self.light_off(p, lambda_cooling_2_end)
        self.blue_mot_light(p, t_blue_mot_ramp_start)
        self.lambda_light(p, t_lambda_loading_start)
        self.light_off(p, t_free_fall_start)
        self.lambda_light(p, t_tweezer_image)

        self.hold_before_q_switch(p)

    def cameras(self, p, blue_mot_end, t_lambda_loading_start):
        p.pulse(
            "cameraTrigger",
            blue_mot_end - self.thorcam_exposure,
            self.thorcam_exposure,
        )
        orca_start = t_lambda_loading_start - self.orca_exposure
        p.pulse("tMOTCamTrig", orca_start, self.orca_exposure)
        p.pulse("tHamCamTrig", orca_start, self.orca_exposure)

    def slowing(self, p):
        chirp_start = self.slowing_chirp_start_time
        chirp_end = chirp_start + self.slowing_chirp_duration
        p.pulse("bXLockBlock", chirp_start, 2 * self.slowing_chirp_duration + 20000)
        p.pulse("bXSlowingAOM", chirp_start - 100, self.slowing_chirp_duration + 100)
        p.pulse(
            "v10SlowingAOM",
            self.slowing_repump_aom_on_start,
            chirp_end - self.slowing_repump_aom_on_start,
        )
        p.pulse("bXSlowingShutter", chirp_end + 200, self.magtrap_duration + 21000)
        p.add_analog_value("BXAOM1att", 0, self.bx_aom_1_att)
        p.add_analog_value("BXAOM2att", 0, self.bx_aom_2_att)
        p.add_analog_value("BXAOM1att", chirp_end, 10.0)
        p.add_analog_value("BXAOM2att", chirp_end, 10.0)
        p.add_analog_value(
            "SlowingRepumpAttenuation", 0, self.slowing_repump_attenuation
        )
        p.add_analog_value("slowingCoilsCurrent", 0, self.slowing_coils_current)
        p.add_analog_value("slowingCoilsCurrent", chirp_end, 0.0)

    def shutters(self, p, lambda_cooling_2_end, t_blue_mot_ramp_end, move_2_start):
        # MERGE.CaFTweezer.cs closes them on the CaF blue MOT's duration, not the
        # tweezer chamber's.
        mot_shutters_close = t_blue_mot_ramp_end + self.blue_mot_duration + 2000
        for shutter in ("MOT1Shutter", "MOT2Shutter", "MOT3Shutter"):
            p.add_edge(shutter, lambda_cooling_2_end, True)
            p.add_edge(shutter, mot_shutters_close, False)
        p.add_edge("TweezerChamberMOTShutter", t_blue_mot_ramp_end - 20000, True)
        p.add_edge("TweezerChamberMOTShutter", move_2_start, False)

    def caf_shims(self, p):
        p.add_analog_value("xShimCoilCurrent", 0, self.x_shim_load_current)
        p.add_analog_value("yShimCoilCurrent", 0, self.y_shim_load_current)
        p.add_analog_value("zShimCoilCurrent", 0, self.z_shim_load_current)

    def tweezer_chamber_shims(self, p, t_lambda_loading_start):
        p.add_analog_value("tShimXcc", 0, self.t_blue_mot_shim_x)
        p.add_analog_value("tShimYcc", 0, self.t_blue_mot_shim_y)
        p.add_analog_value("tShimZcc", 0, self.t_blue_mot_shim_z)
        p.add_analog_value("tShimXcc", t_lambda_loading_start, self.t_molasses_shim_x)
        p.add_analog_value("tShimYcc", t_lambda_loading_start, self.t_molasses_shim_y)
        p.add_analog_value("tShimZcc", t_lambda_loading_start, self.t_molasses_shim_z)

    def mot_to_magtrap_field(
        self,
        p,
        compress_start,
        lambda_cooling_start,
        blue_mot_ramp_start,
        blue_mot_ramp_duration,
        blue_mot_end,
        magtrap_1_start,
    ):
        p.add_analog_value("MOTCoilsCurrent", 0, self.mot_coils_current)
        p.add_analog_value("transferCoils", 0, -0.1)
        p.add_linear_ramp(
            "MOTCoilsCurrent",
            compress_start,
            self.compress_ramp_down_duration,
            self.mot_coils_compression,
        )
        p.add_analog_value("MOTCoilsCurrent", lambda_cooling_start, self.mot_coils_off)
        self.add_hyperbolic_ramp(
            p,
            "MOTCoilsCurrent",
            blue_mot_ramp_start,
            blue_mot_ramp_duration,
            self.blue_mot_initial_field,
            self.blue_mot_field,
            self.blue_mot_hyperbolic_ramp_speed,
        )
        p.add_analog_value("MOTCoilsCurrent", blue_mot_end, self.mot_coils_off)
        p.add_analog_value("MOTCoilsCurrent", magtrap_1_start, self.mag_trap_field)

    def transport_field(self, p, handover_1_start, t_handover_1_start):
        p.add_linear_ramp(
            "MOTCoilsCurrent", handover_1_start, self.handover_duration, 0.0
        )
        p.add_linear_ramp(
            "transferCoils", handover_1_start, self.handover_duration, 10.0
        )
        p.add_linear_ramp(
            "transferCoils", t_handover_1_start, self.handover_duration, -0.1
        )
        p.add_linear_ramp(
            "tMOTcc", t_handover_1_start, self.handover_duration, self.t_mag_trap_field
        )

    def tweezer_chamber_field(
        self, p, t_coils_off, t_blue_mot_ramp_start, t_lambda_loading_start
    ):
        p.add_analog_value("tMOTcc", t_coils_off, 0.0)
        p.add_linear_ramp(
            "tMOTcc",
            t_blue_mot_ramp_start,
            self.t_blue_mot_ramp_duration,
            self.t_blue_mot_field,
        )
        p.add_analog_value("tMOTcc", t_lambda_loading_start, 0.0)

    @staticmethod
    def add_hyperbolic_ramp(p, channel, start, steps, initial, final, speed):
        """``initial / (1 - speed * initial * i)`` on tick ``start + i``, and ``final`` on its last tick."""
        for i in range(steps - 1):
            p.add_analog_value(channel, start + i, initial / (1 - speed * initial * i))
        p.add_analog_value(channel, start + steps - 1, final)

    def compression_light(self, p, compress_start, compress_end):
        """The MOT light's amplitudes ramp down from ``compress_start``, then step to their end values."""
        for n in (1, 2, 3, 4):
            freq = getattr(self, f"mot_freq_dds_{n}")
            p.add_dds_value(
                f"DDS{n}",
                compress_start,
                freq,
                getattr(self, f"mot_amp_dds_{n}"),
                amp_slope=getattr(self, f"ramp_amplitude_dds_{n}"),
            )
            p.add_dds_value(
                f"DDS{n}", compress_end, freq, getattr(self, f"ramp_end_amp_dds_{n}")
            )

    def lambda_light(self, p, t):
        self.dds_tones(
            p,
            t,
            (
                self.lambda_f1_minus,
                self.mot_freq_dds_2,
                self.mot_freq_dds_3,
                self.lambda_f1_plus,
            ),
            (
                self.lambda_1_amp,
                self.light_off_dds_2,
                self.light_off_dds_3,
                self.lambda_2_amp,
            ),
        )

    def blue_mot_light(self, p, t):
        self.dds_tones(
            p,
            t,
            (self.freq_cvb_1, self.freq_cvb_2, self.freq_cvb_3, self.freq_cvb_4),
            (
                self.bmot_amp_dds_1,
                self.bmot_amp_dds_2,
                self.bmot_amp_dds_3,
                self.bmot_amp_dds_4,
            ),
        )

    def light_off(self, p, t):
        """Every DDS on resonance at ``light_off_dds_1``'s amplitude, as the script has it."""
        self.dds_tones(
            p,
            t,
            (
                self.resonance_dds_1,
                self.resonance_dds_2,
                self.resonance_dds_3,
                self.resonance_dds_4,
            ),
            (self.light_off_dds_1,) * 4,
        )

    @staticmethod
    def dds_tones(p, t, freqs, amps):
        for n, (freq, amp) in enumerate(zip(freqs, amps), start=1):
            p.add_dds_value(f"DDS{n}", t, freq, amp)
