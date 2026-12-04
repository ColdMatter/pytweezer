"""Checking DDS steps against the Spectrum M4i.9622 and queueing them on it.

The timing model was measured on the card (EDMSuite ``spectrum-dds`` skill):
parameters in a command block go live at the trigger that ends the block, and
the engine then waits for the next trigger using those now-live registers. So
block k carries the trigger source and timer that govern the wait for step
k+1, and the last block hands the trigger back to the card's input, ready for
the next shot's ``DDS_Analog_Trg``.
"""

from dataclasses import dataclass
from itertools import pairwise

from pytweezer.pattern.dds_compile import DDSStep

TIMER_MIN_S = 83.2e-9
TIMER_MAX_S = 27.487790730


@dataclass(frozen=True)
class DDSCapabilities:
    """What the card's ``SPC_DDS_AVAIL_*`` registers say it can do, in SI units."""

    num_cores: int
    queue_cmd_max: int
    freq_min: float
    freq_max: float
    amp_min: float
    amp_max: float
    freq_slope_min: float
    freq_slope_max: float
    amp_slope_min: float
    amp_slope_max: float


M4I_9622 = DDSCapabilities(
    num_cores=50,
    queue_cmd_max=4098,
    freq_min=0.0,
    freq_max=625e6,
    amp_min=-1.0,
    amp_max=1.0,
    freq_slope_min=-1.90735e14,
    freq_slope_max=1.90735e14,
    amp_slope_min=-305175.0,
    amp_slope_max=305175.0,
)
"""The values the CaF card reports, for the simulated device."""


def from_trigger(steps: list[DDSStep]) -> list[DDSStep]:
    """``steps`` with a hold step at the trigger if the first one comes later.

    The card runs its first block at ``DDS_Analog_Trg``, at the hardware's
    start. A hold step writes no channel, so every output keeps what it had
    (the previous shot's last step) until the first real step, as it does
    under MOTMaster until its later DDS trigger.
    """
    if steps and steps[0].time_s > 0:
        return [DDSStep(0.0, channels=[]), *steps]
    return steps


def command_count(steps: list[DDSStep]) -> int:
    """Queue slots: four per channel written, the trigger source, a timer in all but the last."""
    return sum(4 * len(step.channels) + 1 for step in steps) + max(len(steps) - 1, 0)


def validate(
    steps: list[DDSStep], caps: DDSCapabilities, max_amplitudes: list[float]
) -> list[str]:
    """What stops ``steps`` programming the card; empty if nothing does.

    Each channel is checked at the start of every step and, while it ramps, at
    the end, where the next step takes over. A ramp on the last step is
    refused: nothing would stop it, so the output would carry on changing
    after the pattern, into the next shot.

    Args:
        steps: The card's blocks, the first at the trigger.
        caps: The card's limits.
        max_amplitudes: Safety clamp on ``|amp|`` for ``DDS1`` to ``DDS4``.
    """
    if not steps:
        return ["the DDS pattern is empty"]
    problems = []
    for before, after in pairwise(steps):
        gap_s = after.time_s - before.time_s
        if not TIMER_MIN_S <= gap_s <= TIMER_MAX_S:
            problems.append(
                f"the gap from {before.time_s:.6g} s to {after.time_s:.6g} s is "
                f"outside the card's {TIMER_MIN_S:.4g} to {TIMER_MAX_S:.4g} s timer"
            )
        for number, state in enumerate(before.channels, start=1):
            if state.freq_slope or state.amp_slope:
                problems.extend(
                    _level_problems(
                        f"DDS{number} ramping until {after.time_s:.6g} s",
                        state.freq + state.freq_slope * gap_s,
                        state.amp + state.amp_slope * gap_s,
                        caps,
                        max_amplitudes[number - 1],
                    )
                )
    for step in steps:
        for number, state in enumerate(step.channels, start=1):
            problems.extend(
                channel_problems(
                    f"DDS{number} at {step.time_s:.6g} s",
                    state.freq,
                    state.amp,
                    state.freq_slope,
                    state.amp_slope,
                    caps,
                    max_amplitudes[number - 1],
                )
            )
    for number, state in enumerate(steps[-1].channels, start=1):
        if state.freq_slope or state.amp_slope:
            problems.append(
                f"DDS{number} at {steps[-1].time_s:.6g} s: the last step ramps, so "
                "the output would carry on changing after the pattern; end the "
                "ramp with a step that has no slope"
            )
    if (needed := command_count(steps)) > caps.queue_cmd_max:
        problems.append(
            f"the pattern needs {needed} commands but the card's queue holds "
            f"{caps.queue_cmd_max}"
        )
    return problems


def channel_problems(
    where: str,
    freq: float,
    amp: float,
    freq_slope: float,
    amp_slope: float,
    caps: DDSCapabilities,
    max_amplitude: float,
) -> list[str]:
    """What is out of range in one channel's settings (Hz, 0 to 1, Hz/s, 1/s)."""
    problems = _level_problems(where, freq, amp, caps, max_amplitude)
    if not caps.freq_slope_min <= freq_slope <= caps.freq_slope_max:
        problems.append(
            f"{where}: frequency slope {freq_slope:.6g} Hz/s is outside the card's range"
        )
    if not caps.amp_slope_min <= amp_slope <= caps.amp_slope_max:
        problems.append(
            f"{where}: amplitude slope {amp_slope:.6g} /s is outside the card's range"
        )
    return problems


def _level_problems(
    where: str, freq: float, amp: float, caps: DDSCapabilities, max_amplitude: float
) -> list[str]:
    problems = []
    if not caps.freq_min <= freq <= caps.freq_max:
        problems.append(
            f"{where}: frequency {freq / 1e6:.6g} MHz is outside the card's "
            f"{caps.freq_min / 1e6:.4g} to {caps.freq_max / 1e6:.6g} MHz"
        )
    if abs(amp) > max_amplitude:
        problems.append(
            f"{where}: amplitude {amp:.4g} exceeds its {max_amplitude:.4g} safety clamp"
        )
    return problems


def compile_to_card(card, steps: list[DDSStep], core_for_channel: list[int]) -> None:
    """Queue ``steps`` on a started, primed card, one block each; does not flush.

    Args:
        card: An open ``DDSCard``.
        steps: Validated blocks, the first at the trigger.
        core_for_channel: DDS core of ``DDS1`` to ``DDS4``.
    """
    regs = card.regs
    for k, step in enumerate(steps):
        for channel, state in enumerate(step.channels):
            core = core_for_channel[channel]
            card.set_d(regs.SPC_DDS_CORE0_FREQ + core, state.freq)
            card.set_d(regs.SPC_DDS_CORE0_AMP + core, state.amp)
            card.set_d(regs.SPC_DDS_CORE0_FREQ_SLOPE + core, state.freq_slope)
            card.set_d(regs.SPC_DDS_CORE0_AMP_SLOPE + core, state.amp_slope)
        if k + 1 < len(steps):
            card.set_i(regs.SPC_DDS_TRG_SRC, regs.SPCM_DDS_TRG_SRC_TIMER)
            card.set_d(regs.SPC_DDS_TRG_TIMER, steps[k + 1].time_s - step.time_s)
        else:
            card.set_i(regs.SPC_DDS_TRG_SRC, regs.SPCM_DDS_TRG_SRC_CARD)
        card.exec_at_trg()
