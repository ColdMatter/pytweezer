"""The Rb tweezer-loading sequence as a pattern, for every Rb tweezer experiment to inherit."""

from pytweezer.experiment import Bool, Device, Integer, Number, PatternExperiment


class RbTweezerSequence(PatternExperiment):
    """The Rb tweezer-loading sequence: MOT, compression, molasses, two images.

    Times are 10 µs ticks from the start of the pattern. The MOT loads from
    ``mot_loading_start`` for ``mot_loading_duration``, then comes the
    compression and the molasses. The light is off for ``delay_1`` before the
    first image and ``delay_2`` after it; each image pulses the cooling and
    repump light and the HamCam trigger, and the first also the MOT camera's.
    The tweezer VCO goes to its imaging value at the first image and the tweezer
    power ramps to ``tweezer_set_vva_1`` over the 2500 ticks before the second.
    With ``background_drop`` the tweezers are off for ``drop_duration`` after the
    first image, and with ``tweezer_modulation`` modulated for
    ``tweezer_modulation_duration``. The light, shims and tweezer power are back
    at their MOT values 100 ticks before the pattern ends.
    """

    rb = Device("Rb Sequencer")

    pattern_length = Integer(60000, min=1, unit="ticks", group="Timing")
    mot_loading_start = Integer(10, min=1, unit="ticks", group="Timing")
    mot_loading_duration = Integer(30000, unit="ticks", group="Timing")
    mot_compression_duration = Integer(1, min=1, unit="ticks", group="Timing")
    molasses_duration = Integer(10000, min=1, unit="ticks", group="Timing")
    delay_1 = Integer(1000, unit="ticks", group="Timing")
    delay_2 = Integer(800, unit="ticks", group="Timing")
    mot_exposure = Integer(1, min=1, unit="ticks", group="Imaging")
    tweezer_exposure_1 = Integer(5000, min=1, unit="ticks", group="Imaging")
    tweezer_exposure_2 = Integer(5000, min=1, unit="ticks", group="Imaging")
    tweezer_modulation_duration = Integer(2000, min=1, unit="ticks", group="Tweezer")
    drop_duration = Integer(800, min=1, unit="ticks", group="Tweezer")

    background_drop = Bool(False, group="Tweezer")
    tweezer_modulation = Bool(False, group="Tweezer")

    offset_voltage_rep = Number(1.675, unit="V", group="Offset lock")
    offset_voltage_cool = Number(3.3, unit="V", group="Offset lock")

    mot_coil_current = Number(0.48, unit="V", group="MOT coils")
    compression_coil_current = Number(0.0, unit="V", group="MOT coils")
    mot_coil_switch_off = Number(5.5, unit="V", group="MOT coils")

    mot_shim_x = Number(saved="rb_mot_shim_x", unit="V", group="Shim coils")
    mot_shim_y = Number(saved="rb_mot_shim_y", unit="V", group="Shim coils")
    mot_shim_z = Number(saved="rb_mot_shim_z", unit="V", group="Shim coils")
    molasses_shim_x = Number(saved="rb_molasses_shim_x", unit="V", group="Shim coils")
    molasses_shim_y = Number(saved="rb_molasses_shim_y", unit="V", group="Shim coils")
    molasses_shim_z = Number(saved="rb_molasses_shim_z", unit="V", group="Shim coils")

    mot_load_cool_vco = Number(saved="rb_mot_load_cool_vco", unit="V", group="MOT")
    mot_load_rep_vco = Number(saved="rb_mot_load_rep_vco", unit="V", group="MOT")
    mot_load_cool_vva = Number(saved="rb_mot_load_cool_vva", unit="V", group="MOT")
    mot_load_rep_vva = Number(saved="rb_mot_load_rep_vva", unit="V", group="MOT")

    compression_cool_vco = Number(4.0, unit="V", group="Compression")
    compression_rep_vco = Number(3.0, unit="V", group="Compression")
    compression_cool_vva = Number(1.0, unit="V", group="Compression")
    compression_rep_vva = Number(1.0, unit="V", group="Compression")

    molasses_cool_vco_1 = Number(
        saved="rb_molasses_cool_vco_1", unit="V", group="Molasses"
    )
    molasses_rep_vco_1 = Number(
        saved="rb_molasses_rep_vco_1", unit="V", group="Molasses"
    )
    molasses_cool_vva_1 = Number(
        saved="rb_molasses_cool_vva_1", unit="V", group="Molasses"
    )
    molasses_rep_vva_1 = Number(
        saved="rb_molasses_rep_vva_1", unit="V", group="Molasses"
    )
    molasses_cool_vco_2 = Number(
        saved="rb_molasses_cool_vco_2", unit="V", group="Molasses"
    )
    molasses_rep_vco_2 = Number(
        saved="rb_molasses_rep_vco_2", unit="V", group="Molasses"
    )
    molasses_cool_vva_2 = Number(
        saved="rb_molasses_cool_vva_2", unit="V", group="Molasses"
    )
    molasses_rep_vva_2 = Number(
        saved="rb_molasses_rep_vva_2", unit="V", group="Molasses"
    )

    image_cool_vco_1 = Number(saved="rb_image_cool_vco", unit="V", group="Imaging")
    image_rep_vco_1 = Number(3.0, unit="V", group="Imaging")
    image_cool_vva_1 = Number(saved="rb_image_cool_vva", unit="V", group="Imaging")
    image_rep_vva_1 = Number(1.0, unit="V", group="Imaging")
    image_cool_vco_2 = Number(saved="rb_image_cool_vco", unit="V", group="Imaging")
    image_rep_vco_2 = Number(3.0, unit="V", group="Imaging")
    image_cool_vva_2 = Number(saved="rb_image_cool_vva", unit="V", group="Imaging")
    image_rep_vva_2 = Number(1.0, unit="V", group="Imaging")

    tweezer_set_vco = Number(9.0, unit="V", group="Tweezer")
    tweezer_load_vco = Number(9.0, unit="V", group="Tweezer")
    tweezer_image_vco = Number(9.0, unit="V", group="Tweezer")
    tweezer_set_vva_0 = Number(0.0, unit="V", group="Tweezer")
    tweezer_set_vva_1 = Number(0.0, unit="V", group="Tweezer")
    tweezer_modulation_vcf = Number(10.0, unit="V", group="Tweezer")

    def pattern(self, p):
        p.pattern_length = self.pattern_length
        load = self.mot_loading_start
        compression = load + self.mot_loading_duration
        molasses = compression + self.mot_compression_duration + 1
        delay_1_start = molasses + self.molasses_duration
        image_1 = delay_1_start + self.delay_1
        delay_2_start = image_1 + self.tweezer_exposure_1
        image_2 = delay_2_start + self.delay_2
        end = p.pattern_length - 100

        # Nothing sets these, but they are driven at 0 V for the whole shot.
        for channel in ("tRbD1VCO", "tRbD1VVA", "tD1SidebandControl"):
            p.add_channel(channel)

        self.load_mot(p, load)
        self.compress_mot(p, compression)
        self.molasses(p, molasses)
        self.image_1(p, image_1)
        self.image_2(p, image_2)
        self.tweezer_imaging_power(p, image_1, image_2)
        if self.tweezer_modulation:
            p.down_pulse(
                "tTweezerModSwitch", delay_2_start, self.tweezer_modulation_duration
            )
        if self.background_drop:
            p.pulse("tTweezerSwitch", delay_2_start, self.drop_duration)
        self.back_to_mot(p, end)

    def load_mot(self, p, t):
        p.add_edge("tVerticalShutter", t, True)
        p.add_edge("tD1AOMSwitch", t, True)
        p.add_edge("tCoolSwitch", t, True)
        p.add_edge("tRepSwitch", t, True)
        p.add_edge("tTweezerModSwitch", t, True)
        p.add_edge("tTweezerSwitch", t, True)
        p.add_analog_value("tRbD2RepOffset", t, self.offset_voltage_rep)
        p.add_analog_value("tRbD2CoolOffset", t, self.offset_voltage_cool)
        p.add_analog_value("tMOTccSwitch", t, 0.0)
        p.add_analog_value("tMOTcc", t, self.mot_coil_current)
        p.add_analog_value("tShimXcc", t, self.mot_shim_x)
        p.add_analog_value("tShimYcc", t, self.mot_shim_y)
        p.add_analog_value("tShimZcc", t, self.mot_shim_z)
        self.d2_light(
            p,
            t,
            self.mot_load_cool_vco,
            self.mot_load_rep_vco,
            self.mot_load_cool_vva,
            self.mot_load_rep_vva,
        )
        p.add_analog_value("tTweezerModVCF", t, self.tweezer_modulation_vcf)
        p.add_analog_value("tTweezerVCO", t, self.tweezer_set_vco)
        p.add_analog_value("tTweezerVCA", t, self.tweezer_set_vva_0)

    def compress_mot(self, p, t):
        duration = self.mot_compression_duration
        p.add_edge("tTweezerSwitch", t, False)
        p.add_linear_ramp("tMOTcc", t, duration, self.compression_coil_current)
        p.add_analog_value("tMOTcc", t + duration, 0.0)
        p.add_linear_ramp("tRbCoolVCO", t, duration, self.compression_cool_vco)
        p.add_linear_ramp("tRbRepVCO", t, duration, self.compression_rep_vco)
        p.add_linear_ramp("tRbD2CoolVVA", t, duration, self.compression_cool_vva)
        p.add_linear_ramp("tRbD2RepVVA", t, duration, self.compression_rep_vva)
        p.add_analog_value("tTweezerVCO", t, self.tweezer_load_vco)

    def molasses(self, p, t):
        duration = self.molasses_duration
        p.add_analog_value("tMOTccSwitch", t, self.mot_coil_switch_off)
        p.add_analog_value("tShimXcc", t, self.molasses_shim_x)
        p.add_analog_value("tShimYcc", t, self.molasses_shim_y)
        p.add_analog_value("tShimZcc", t, self.molasses_shim_z)
        self.d2_light(
            p,
            t - 1,
            self.molasses_cool_vco_1,
            self.molasses_rep_vco_1,
            self.molasses_cool_vva_1,
            self.molasses_rep_vva_1,
        )
        p.add_linear_ramp("tRbCoolVCO", t, duration, self.molasses_cool_vco_2)
        p.add_linear_ramp("tRbRepVCO", t, duration, self.molasses_rep_vco_2)
        p.add_linear_ramp("tRbD2CoolVVA", t, duration, self.molasses_cool_vva_2)
        p.add_linear_ramp("tRbD2RepVVA", t, duration, self.molasses_rep_vva_2)
        p.add_edge("tCoolSwitch", t + duration, False)
        p.add_edge("tRepSwitch", t + duration - 100, False)

    def image_1(self, p, t):
        self.expose(p, t, self.tweezer_exposure_1)
        p.pulse("tMOTCamTrig", t, self.mot_exposure)
        self.d2_light(
            p,
            t,
            self.image_cool_vco_1,
            self.image_rep_vco_1,
            self.image_cool_vva_1,
            self.image_rep_vva_1,
        )

    def image_2(self, p, t):
        self.expose(p, t, self.tweezer_exposure_2)
        self.d2_light(
            p,
            t,
            self.image_cool_vco_2,
            self.image_rep_vco_2,
            self.image_cool_vva_2,
            self.image_rep_vva_2,
        )

    def expose(self, p, t, exposure):
        p.pulse("tCoolSwitch", t, exposure)
        p.pulse("tRepSwitch", t, exposure)
        p.pulse("tHamCamTrig", t, exposure)

    def tweezer_imaging_power(self, p, image_1, image_2):
        p.add_analog_value("tTweezerVCO", image_1, self.tweezer_image_vco)
        p.add_linear_ramp("tTweezerVCA", image_2 - 2500, 2500, self.tweezer_set_vva_1)

    def back_to_mot(self, p, t):
        p.add_edge("tCoolSwitch", t, True)
        p.add_edge("tRepSwitch", t, True)
        p.add_edge("tD1AOMSwitch", t, False)
        p.add_analog_value("tShimXcc", t, self.mot_shim_x)
        p.add_analog_value("tShimYcc", t, self.mot_shim_y)
        p.add_analog_value("tShimZcc", t, self.mot_shim_z)
        p.add_analog_value("tTweezerVCA", t, self.tweezer_set_vva_0)
        self.d2_light(
            p,
            t,
            self.mot_load_cool_vco,
            self.mot_load_rep_vco,
            self.mot_load_cool_vva,
            self.mot_load_rep_vva,
        )

    def d2_light(self, p, t, cool_vco, rep_vco, cool_vva, rep_vva):
        p.add_analog_value("tRbCoolVCO", t, cool_vco)
        p.add_analog_value("tRbRepVCO", t, rep_vco)
        p.add_analog_value("tRbD2CoolVVA", t, cool_vva)
        p.add_analog_value("tRbD2RepVVA", t, rep_vva)
