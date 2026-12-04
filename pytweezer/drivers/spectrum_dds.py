"""The CaF DDS: the Spectrum M4i.9622 card driving the cafmot AOMs.

Four RF outputs, ``DDS1`` to ``DDS4``. The CaF sequencer's ``DDS_Analog_Trg``
pulse at the hardware's start runs the first step of a pattern; the card's own
timer steps through the rest. Ported from EDMSuite's Python prototype
(``dds_python/spectrum_dds.py``) and its C# driver (``SpectrumDDS/``), on the
low-level ``spcm_core`` API that mirrors the C one. The card contradicts its
manual in several places; EDMSuite's ``spectrum-dds`` skill lists them, and
this module follows the skill, not the PDF.

Only one process can hold the card, so this device cannot run while
``SpectrumDDSController`` does.

Config entry shape (``CONFIG["Devices"][name]``)::

    {
        "class": "pytweezer.drivers.spectrum_dds:SpectrumDDSDevice",
        "sim_class": "pytweezer.drivers.spectrum_dds:SimulatedSpectrumDDSDevice",
        "device_path": "/dev/spcm0",
        "max_amplitudes": [0.25, 0.25, 0.25, 0.25],
        "output_level_mv": 500,
        "trigger_level_mv": 1500,
        "teardown": "abort",
        ...
    }
"""

import ctypes
import hashlib
import json
import time
from collections import OrderedDict
from contextlib import contextmanager

from pytweezer.drivers.spectrum_dds_pattern import (
    M4I_9622,
    DDSCapabilities,
    channel_problems,
    compile_to_card,
    from_trigger,
    validate,
)
from pytweezer.logging_utils import get_logger
from pytweezer.pattern.channels import Channel, ChannelMap, PatternError
from pytweezer.pattern.dds_compile import N_CHANNELS, DDSStep, dds_steps
from pytweezer.servers.simulated_device import simulate

logger = get_logger("pytweezer.drivers.spectrum_dds")

# Forced by the hardware: channel 0 takes 47 or 50 cores and nothing else,
# channels 1-3 exactly core 47, 48 and 49. Illegal masks are silently snapped,
# so routing is read back. Cores 1-46 are summed onto channel 0 too, so every
# core is silenced, not just the four in use.
CH0_CORES = (1 << 47) - 1
ROUTING_FOUR_CHANNEL = [CH0_CORES, 1 << 47, 1 << 48, 1 << 49]
CORE_FOR_CHANNEL = [0, 47, 48, 49]

ARM_TIMEOUT_S = 1.0
POLL_S = 0.001


class SpcmError(RuntimeError):
    """The Spectrum driver refused a call."""


@contextmanager
def _timed(timings: dict[str, float], stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.0) + time.perf_counter() - start


class DDSCard:
    """One open handle to the card, every call checked.

    The card rejects out-of-range writes rather than clamping them and leaves
    the old value in place, so an unchecked call runs on stale settings.
    """

    def __init__(self, device_path: str):
        self.device_path = device_path
        self.handle = None
        self.regs = None
        self._spcm = None

    def open(self) -> None:
        from spcm_core import pyspcm, regs

        self._spcm, self.regs = pyspcm, regs
        self.handle = pyspcm.spcm_hOpen(
            ctypes.create_string_buffer(self.device_path.encode())
        )
        if not self.handle:
            raise SpcmError(
                f"Could not open {self.device_path}: is SpectrumDDSController "
                "or another process holding the card?"
            )

    def close(self) -> None:
        if self.handle:
            self._spcm.spcm_vClose(self.handle)
            self.handle = None

    def _check(self, error: int, what: str) -> None:
        if error:
            text = ctypes.create_string_buffer(self.regs.ERRORTEXTLEN)
            self._spcm.spcm_dwGetErrorInfo_i32(self.handle, None, None, text)
            raise SpcmError(
                f"{what} failed (error {error}): "
                f"{text.value.decode(errors='replace').strip()}"
            )

    def set_i(self, register: int, value: int) -> None:
        self._check(
            self._spcm.spcm_dwSetParam_i64(self.handle, register, int(value)),
            f"set_i({register})",
        )

    def set_d(self, register: int, value: float) -> None:
        self._check(
            self._spcm.spcm_dwSetParam_d64(self.handle, register, float(value)),
            f"set_d({register})",
        )

    def get_i32(self, register: int) -> int:
        value = ctypes.c_int32(0)
        self._check(
            self._spcm.spcm_dwGetParam_i32(self.handle, register, ctypes.byref(value)),
            f"get_i32({register})",
        )
        return value.value

    def get_i(self, register: int) -> int:
        value = ctypes.c_int64(0)
        self._check(
            self._spcm.spcm_dwGetParam_i64(self.handle, register, ctypes.byref(value)),
            f"get_i({register})",
        )
        return value.value

    def get_d(self, register: int) -> float:
        value = ctypes.c_double(0)
        self._check(
            self._spcm.spcm_dwGetParam_d64(self.handle, register, ctypes.byref(value)),
            f"get_d({register})",
        )
        return value.value

    def configure_dds(self, output_level_mv: int, trigger_level_mv: int) -> None:
        """DDS mode, all four channels on with their output stages off, Trg0 armed.

        Only valid on a stopped card: ``WRITESETUP`` is refused once started.
        """
        r = self.regs
        self.set_i(r.SPC_CARDMODE, r.SPC_REP_STD_DDS)
        self.set_i(r.SPC_CHENABLE, 0xF)
        self.set_i(r.SPC_CLOCKMODE, r.SPC_CM_INTPLL)
        for channel in range(N_CHANNELS):
            self.set_i(self._channel_register("SPC_ENABLEOUT", channel), 0)
            self.set_i(self._channel_register("SPC_AMP", channel), output_level_mv)
            self.set_i(self._channel_register("SPC_FILTER", channel), 0)
        self.configure_card_trigger(trigger_level_mv)
        self.set_i(r.SPC_M2CMD, r.M2CMD_CARD_WRITESETUP)

    def configure_card_trigger(self, level_mv: int) -> None:
        """A rising edge on Trg0, where ``DDS_Analog_Trg`` lands.

        ``SPC_TRIG_ORMASK`` defaults to none on this card, not to software as
        the manual says, so without this the engine never advances. A software
        mask would fire the instant the card starts.
        """
        r = self.regs
        self.set_i(r.SPC_TRIG_EXT0_MODE, r.SPC_TM_POS)
        self.set_i(r.SPC_TRIG_EXT0_LEVEL0, level_mv)
        self.set_i(r.SPC_TRIG_TERM, 0)
        self.set_i(r.SPC_TRIG_ORMASK, r.SPC_TMASK_EXT0)
        self.set_i(r.SPC_TRIG_ANDMASK, r.SPC_TMASK_NONE)

    def set_output_enabled(self, channel: int, enabled: bool) -> None:
        """Switch one output stage; a started card needs no ``WRITESETUP`` for it."""
        self.set_i(self._channel_register("SPC_ENABLEOUT", channel), int(enabled))

    def _channel_register(self, prefix: str, channel: int) -> int:
        first = getattr(self.regs, f"{prefix}0")
        return first + channel * (getattr(self.regs, f"{prefix}1") - first)

    def route_four_channels(self) -> None:
        r = self.regs
        registers = [
            r.SPC_DDS_CORES_ON_CH0,
            r.SPC_DDS_CORES_ON_CH1,
            r.SPC_DDS_CORES_ON_CH2,
            r.SPC_DDS_CORES_ON_CH3,
        ]
        for register, mask in zip(registers, ROUTING_FOUR_CHANNEL):
            self.set_i(register, mask)
        if (got := [self.get_i(register) for register in registers]) != (
            ROUTING_FOUR_CHANNEL
        ):
            raise SpcmError(
                "The driver snapped the core routing: asked for "
                f"{[hex(m) for m in ROUTING_FOUR_CHANNEL]}, got {[hex(m) for m in got]}"
            )

    def start(self) -> None:
        self.set_i(
            self.regs.SPC_M2CMD,
            self.regs.M2CMD_CARD_START | self.regs.M2CMD_CARD_ENABLETRIGGER,
        )

    def stop(self) -> None:
        self.set_i(self.regs.SPC_M2CMD, self.regs.M2CMD_CARD_STOP)

    def force_trigger(self) -> None:
        self.set_i(self.regs.SPC_M2CMD, self.regs.M2CMD_CARD_FORCETRIGGER)

    def reset_dds(self) -> None:
        """Empty the command queue; also zeroes ``SPC_DDS_TRG_COUNT``."""
        self.set_i(self.regs.SPC_DDS_CMD, self.regs.SPCM_DDS_CMD_RESET)

    def exec_now(self) -> None:
        self.set_i(self.regs.SPC_DDS_CMD, self.regs.SPCM_DDS_CMD_EXEC_NOW)

    def exec_at_trg(self) -> None:
        self.set_i(self.regs.SPC_DDS_CMD, self.regs.SPCM_DDS_CMD_EXEC_AT_TRG)

    def write_to_card(self) -> None:
        self.set_i(self.regs.SPC_DDS_CMD, self.regs.SPCM_DDS_CMD_WRITE_TO_CARD)

    def prime(self) -> None:
        """Flush one silenced ``EXEC_AT_TRG`` block and force it live.

        ``EXEC_NOW`` is refused (error 267) until such a block has been
        flushed after starting. Forcing it also clears the shadow registers:
        left there, the shot's trigger would run this block instead of step 0
        and the whole pattern would slip by one step.
        """
        self.silence_all_cores()
        self.set_i(self.regs.SPC_DDS_TRG_SRC, self.regs.SPCM_DDS_TRG_SRC_CARD)
        self.exec_at_trg()
        self.write_to_card()
        self.force_trigger()

    def set_core(self, core: int, freq: float, amp: float) -> None:
        r = self.regs
        self.set_d(r.SPC_DDS_CORE0_FREQ + core, freq)
        self.set_d(r.SPC_DDS_CORE0_AMP + core, amp)
        self.set_d(r.SPC_DDS_CORE0_FREQ_SLOPE + core, 0.0)
        self.set_d(r.SPC_DDS_CORE0_AMP_SLOPE + core, 0.0)

    def silence_all_cores(self) -> None:
        r = self.regs
        for core in range(self.get_i32(r.SPC_DDS_NUM_CORES)):
            self.set_d(r.SPC_DDS_CORE0_AMP + core, 0.0)
            self.set_d(r.SPC_DDS_CORE0_AMP_SLOPE + core, 0.0)
            self.set_d(r.SPC_DDS_CORE0_FREQ_SLOPE + core, 0.0)

    def has_dds50(self) -> bool:
        r = self.regs
        return bool(self.get_i32(r.SPC_PCIEXTFEATURES) & r.SPCM_FEAT_EXTFW_DDS50)

    def capabilities(self) -> DDSCapabilities:
        r = self.regs
        return DDSCapabilities(
            num_cores=self.get_i32(r.SPC_DDS_NUM_CORES),
            queue_cmd_max=self.get_i32(r.SPC_DDS_QUEUE_CMD_MAX),
            freq_min=self.get_d(r.SPC_DDS_AVAIL_FREQ_MIN),
            freq_max=self.get_d(r.SPC_DDS_AVAIL_FREQ_MAX),
            amp_min=self.get_d(r.SPC_DDS_AVAIL_AMP_MIN),
            amp_max=self.get_d(r.SPC_DDS_AVAIL_AMP_MAX),
            freq_slope_min=self.get_d(r.SPC_DDS_AVAIL_FREQ_SLOPE_MIN),
            freq_slope_max=self.get_d(r.SPC_DDS_AVAIL_FREQ_SLOPE_MAX),
            amp_slope_min=self.get_d(r.SPC_DDS_AVAIL_AMP_SLOPE_MIN),
            amp_slope_max=self.get_d(r.SPC_DDS_AVAIL_AMP_SLOPE_MAX),
        )

    def trg_count(self) -> int:
        """Triggers processed. Reads one low after a reset: compare differences only."""
        return self.get_i32(self.regs.SPC_DDS_TRG_COUNT)

    def waiting_for_trigger(self) -> bool:
        """True when a flushed block is parked on its trigger.

        Tracks the queue, not the trigger engine, and glitches low at every
        trigger boundary: meaningful only just after a ``WRITE_TO_CARD``.
        """
        r = self.regs
        return bool(self.get_i32(r.SPC_DDS_STATUS) & r.SPCM_DDS_STAT_WAITING_FOR_TRG)


class SpectrumDDSDevice:
    """Arm the CaF DDS card with one shot's share of a pattern.

    The card is opened, set up and primed when the device is built, with
    every core silenced and the four output stages on.

    Args:
        name: This device's CONFIG name, given by the device server; every
            channel it describes names it.
        device_path: The card, as ``spcm_hOpen`` names it.
        max_amplitudes: Safety clamp on ``|amp|`` for ``DDS1`` to ``DDS4``;
            patterns and tones above it are refused.
        output_level_mv: Full-scale output of every channel, in mV.
        trigger_level_mv: Trg0 comparator level, in mV.
        cache_entries: Compiled patterns kept for repeated shares.
    """

    def __init__(
        self,
        name: str,
        device_path: str,
        max_amplitudes: list[float],
        output_level_mv: int,
        trigger_level_mv: int,
        cache_entries: int = 1024,
    ):
        if len(max_amplitudes) != N_CHANNELS or not all(
            0.0 <= clamp <= 1.0 for clamp in max_amplitudes
        ):
            raise ValueError("max_amplitudes needs four clamps, each from 0 to 1")
        self._channels = ChannelMap(
            Channel(f"DDS{n + 1}", name, "dds", "", n, None) for n in range(N_CHANNELS)
        )
        self._max_amplitudes = list(max_amplitudes)
        self._device_path = device_path
        self._output_level_mv = output_level_mv
        self._trigger_level_mv = trigger_level_mv
        self._cache: OrderedDict[str, list[DDSStep]] = OrderedDict()
        self._cache_entries = cache_entries
        self._steps: list[DDSStep] | None = None
        self._baseline = 0
        self._armed_at: float | None = None
        self._timings: dict[str, float] = {}
        self._capabilities = self._open()

    def describe(self) -> dict:
        """What a pattern builder needs: the four channels (the card has no clock)."""
        return {
            "channels": self._channels.to_list(),
            "clock_hz": None,
            "device_triggers": {},
            "external_start": False,
        }

    def arm(self, share: dict, clock_hz: int) -> None:
        """Compile and check ``share``, queue it on the card and wait until it is armed.

        Nothing is written to the card unless every step is within its
        limits. On any error the card is cleared (``abort``) before it is raised.

        Args:
            share: This device's entry of ``PatternBuilder.split()``.
            clock_hz: Ticks per second of the pattern.

        Raises:
            PatternError: If the pattern breaks the card's limits or a clamp.
        """
        if self._steps is not None:
            raise RuntimeError("Already armed: wait_done or abort first")
        self._timings = {}
        steps = self._compiled(share, clock_hz)
        self._steps = steps
        try:
            with _timed(self._timings, "queue"):
                self._queue(steps)
            with _timed(self._timings, "wait_armed"):
                if not self._wait_until_armed(ARM_TIMEOUT_S):
                    raise RuntimeError(
                        f"The DDS card did not report armed within {ARM_TIMEOUT_S} s"
                    )
        except BaseException:
            self.abort()
            raise
        self._armed_at = time.perf_counter()

    def wait_done(self, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for the shot's last step to go live.

        Returns:
            True once ``SPC_DDS_TRG_COUNT`` has advanced by the number of steps
            since arming: the shot is over and the card ready for the next
            ``arm``. False if not yet; nothing is changed, and the caller asks
            again (or calls ``abort``).
        """
        if self._steps is None:
            raise RuntimeError("Not armed")
        deadline = time.monotonic() + timeout_s
        try:
            while not self._shot_over(len(self._steps)):
                if time.monotonic() >= deadline:
                    return False
                time.sleep(POLL_S)
        except BaseException:
            self.abort()
            raise
        self._timings["run"] = time.perf_counter() - self._armed_at
        self._end_shot("done")
        return True

    def abort(self) -> None:
        """Throw away the armed shot, leaving every output silenced; never raises.

        Only a reset clears the card's queue, and it needs the card stopped
        and primed again, so the RF goes to zero.
        """
        if self._steps is None:
            return
        try:
            self._discard_queued_shots()
        except Exception:
            logger.exception("Could not clear the DDS card after aborting")
        self._end_shot("aborted")

    def running(self) -> bool:
        """True from ``arm`` until ``wait_done`` or ``abort`` ends the shot."""
        return self._steps is not None

    def last_timings(self) -> dict[str, float]:
        """Seconds spent in each stage of the last shot."""
        return dict(self._timings)

    def set_tone(self, channel: str, freq: float, amp: float) -> None:
        """Set one channel to a steady tone now, leaving the others as they are.

        Args:
            channel: ``"DDS1"`` to ``"DDS4"``.
            freq: Frequency in MHz, as in ``add_dds_value``.
            amp: Fraction of the output level, within the channel's clamp.
        """
        if self._steps is not None:
            raise RuntimeError("Armed for a shot: wait_done or abort first")
        index = self._channels[channel].index
        if problems := channel_problems(
            channel,
            freq * 1e6,
            amp,
            0.0,
            0.0,
            self._capabilities,
            self._max_amplitudes[index],
        ):
            raise PatternError("; ".join(problems))
        self._set_tone_now(index, freq * 1e6, amp)

    def _compiled(self, share: dict, clock_hz: int) -> list[DDSStep]:
        key = hashlib.sha256(
            json.dumps({"share": share, "clock_hz": clock_hz}, sort_keys=True).encode()
        ).hexdigest()
        if (steps := self._cache.get(key)) is not None:
            with _timed(self._timings, "cache_hit"):
                self._cache.move_to_end(key)
            return steps
        with _timed(self._timings, "compile"):
            steps = from_trigger(dds_steps(share, clock_hz))
            if problems := validate(steps, self._capabilities, self._max_amplitudes):
                raise PatternError(
                    "The DDS pattern was rejected:\n  " + "\n  ".join(problems)
                )
            self._cache[key] = steps
            while len(self._cache) > self._cache_entries:
                self._cache.popitem(last=False)
        return steps

    def _end_shot(self, outcome: str) -> None:
        logger.info(
            "DDS shot %s; timings (s): %s",
            outcome,
            ", ".join(
                f"{stage} {seconds:.4f}" for stage, seconds in self._timings.items()
            ),
        )
        self._steps, self._armed_at = None, None

    def _open(self) -> DDSCapabilities:
        self._card = DDSCard(self._device_path)
        self._card.open()
        if not self._card.has_dds50():
            raise SpcmError(f"{self._device_path} has no DDS50 firmware")
        self._card.configure_dds(self._output_level_mv, self._trigger_level_mv)
        capabilities = self._card.capabilities()
        # A TRG_SRC = TIMER left live by an earlier session would drain each
        # block as fast as it is queued.
        self._card.reset_dds()
        self._card.route_four_channels()
        self._card.start()
        self._card.prime()
        for channel in range(N_CHANNELS):
            self._card.set_output_enabled(channel, True)
        return capabilities

    def _queue(self, steps: list[DDSStep]) -> None:
        compile_to_card(self._card, steps, CORE_FOR_CHANNEL)
        self._card.write_to_card()
        # Taken while the card is quiescent: sampled after the trigger, the
        # counter's lag loses a count about half the time.
        self._baseline = self._card.trg_count()

    def _wait_until_armed(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while not self._card.waiting_for_trigger():
            if time.monotonic() >= deadline:
                return False
            time.sleep(POLL_S)
        return True

    def _shot_over(self, n_steps: int) -> bool:
        return self._card.trg_count() - self._baseline >= n_steps

    def _discard_queued_shots(self) -> None:
        card = self._card
        card.stop()
        card.configure_card_trigger(self._trigger_level_mv)
        card.set_i(card.regs.SPC_M2CMD, card.regs.M2CMD_CARD_WRITESETUP)
        card.reset_dds()
        card.route_four_channels()
        card.start()
        card.prime()

    def _set_tone_now(self, channel: int, freq_hz: float, amp: float) -> None:
        self._card.set_core(CORE_FOR_CHANNEL[channel], freq_hz, amp)
        self._card.exec_now()
        self._card.write_to_card()


@simulate(SpectrumDDSDevice)
class SimulatedSpectrumDDSDevice(SpectrumDDSDevice):
    """``SpectrumDDSDevice`` without the card: it compiles, checks and caches.

    Checks against the limits the CaF card reports. ``wait_done`` returns
    True on its first call.
    """

    def _open(self) -> DDSCapabilities:
        return M4I_9622

    def _queue(self, steps: list[DDSStep]) -> None:
        pass

    def _wait_until_armed(self, timeout_s: float) -> bool:
        return True

    def _shot_over(self, n_steps: int) -> bool:
        return True

    def _discard_queued_shots(self) -> None:
        pass

    def _set_tone_now(self, channel: int, freq_hz: float, amp: float) -> None:
        logger.info(
            "Simulated tone on DDS%d: %.6g MHz, amplitude %.4g",
            channel + 1,
            freq_hz / 1e6,
            amp,
        )
