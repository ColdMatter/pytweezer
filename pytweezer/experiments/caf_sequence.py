"""The shared stages of CaF patterns, for every CaF experiment to inherit."""

from pytweezer.experiment import Bool, Device, Integer, Number, PatternExperiment


class CaFSequence(PatternExperiment):
    """Shared CaF stages. t = 0 is the Q-switch.

    The pattern starts ``tcl_block_start`` ticks before the Q-switch, so the
    pre-Q-switch part of the shot is at negative times; a pattern ends with
    :meth:`hold_before_q_switch`. The shared values are
    saved-backed arguments; an experiment that wants others declares them with
    its own defaults.
    """

    caf = Device("CaF Sequencer")
    dds = Device("CaF DDS")

    tcl_block_start = Integer(
        saved="tcl_block_start", min=0, unit="ticks", group="Source"
    )
    flash_to_q = Integer(saved="flash_to_q", unit="ticks", group="Source")
    q_switch_pulse_duration = Integer(
        saved="q_switch_pulse_duration", min=1, unit="ticks", group="Source"
    )
    fire_q_switch = Bool(True, group="Source")
    helium_shutter_to_q = Integer(
        saved="helium_shutter_to_q", unit="ticks", group="Source"
    )
    helium_shutter_duration = Integer(
        saved="helium_shutter_duration", min=1, unit="ticks", group="Source"
    )

    slowing_chirp_start_time = Integer(
        saved="slowing_chirp_start_time", unit="ticks", group="Slowing"
    )
    slowing_chirp_duration = Integer(
        saved="slowing_chirp_duration", min=1, unit="ticks", group="Slowing"
    )
    slowing_chirp_start_value = Number(
        saved="slowing_chirp_start_value", unit="V", group="Slowing"
    )
    slowing_chirp_end_value = Number(
        saved="slowing_chirp_end_value", unit="V", group="Slowing"
    )

    mot_freq_dds_1 = Number(saved="mot_freq_dds_1", unit="MHz", group="MOT light")
    mot_freq_dds_2 = Number(saved="mot_freq_dds_2", unit="MHz", group="MOT light")
    mot_freq_dds_3 = Number(saved="mot_freq_dds_3", unit="MHz", group="MOT light")
    mot_freq_dds_4 = Number(saved="mot_freq_dds_4", unit="MHz", group="MOT light")
    mot_amp_dds_1 = Number(saved="mot_amp_dds_1", group="MOT light")
    mot_amp_dds_2 = Number(saved="mot_amp_dds_2", group="MOT light")
    mot_amp_dds_3 = Number(saved="mot_amp_dds_3", group="MOT light")
    mot_amp_dds_4 = Number(saved="mot_amp_dds_4", group="MOT light")

    def load_molecule_mot(self, p):
        """Fire the source and chirp the slowing light (``LoadMoleculeMOTNoSlowingEdge``).

        Sets ``p.time_zero``; ``p.pattern_length`` must be set first.
        """
        p.time_zero = self.tcl_block_start
        p.pulse("flowEnable", -self.tcl_block_start, p.pattern_length - 100)
        p.pulse("flashLamp", -self.flash_to_q, self.q_switch_pulse_duration)
        if self.fire_q_switch:
            p.pulse("qSwitch", 0, self.q_switch_pulse_duration)
        p.pulse("rbPushBeam", -self.helium_shutter_to_q, self.helium_shutter_duration)

        for channel in ("slowingChirp", "slowingCoilsCurrent", "MOTCoilsCurrent"):
            p.add_channel(channel)
        chirp_end = self.slowing_chirp_start_time + self.slowing_chirp_duration
        p.add_analog_value("slowingChirp", 0, self.slowing_chirp_start_value)
        p.add_polynomial_ramp(
            "slowingChirp",
            self.slowing_chirp_start_time,
            chirp_end,
            self.slowing_chirp_end_value,
            upper=1.0,
            lower=-1.5,
            weights=(1.0, -0.5, 1 / 6, -1 / 24),
        )
        p.add_linear_ramp(
            "slowingChirp",
            chirp_end + 10000,
            self.slowing_chirp_duration,
            self.slowing_chirp_start_value,
        )

    def mot_light(self, p, t):
        """Set the four DDS outputs to the MOT light's frequencies and amplitudes from ``t``."""
        for n in (1, 2, 3, 4):
            p.add_dds_value(
                f"DDS{n}",
                t,
                getattr(self, f"mot_freq_dds_{n}"),
                getattr(self, f"mot_amp_dds_{n}"),
            )

    def hold_before_q_switch(self, p):
        """Hold every analogue output from the start of the pattern at what it held before the Q-switch.

        MOTMaster started the analogue cards at the Q-switch, so until then
        each output kept the previous shot's last value, or its safe value if
        it has one. Call after every other analogue event of the shot.
        """
        for alias, volts in p.analogue_end_values("CaF Sequencer").items():
            safe_volts = p.channels[alias].safe_volts
            held = volts if safe_volts is None else safe_volts
            p.add_analog_value(alias, -self.tcl_block_start, held)
