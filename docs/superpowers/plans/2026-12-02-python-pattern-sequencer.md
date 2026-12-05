# Python Pattern Sequencer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Experiments write their NI and DDS patterns in a `pattern()` method and pytweezer builds and fires them, replacing MOTMaster.

**Architecture:** A `PatternBuilder` (`p`) in the experiment worker records events against aliases read from the card PCs; `run_pattern()` splits them by device and sends each its share over RPC. A `Sequencer` device on each card PC turns its share into dense per-card buffers and runs them with `nidaqmx`; a `CaF DDS` device turns its share into card steps and arms the Spectrum card. The worker arms every triggered device, fires the master and waits for all.

**Tech Stack:** Python 3, numpy, `nidaqmx`, Spectrum `spcm_core`, sipyco RPC (pytweezer device server), h5py, pytest.

**Spec:** `docs/superpowers/specs/2026-12-02-python-pattern-sequencer-design.md`

## How it will look: examples for users

These are real experiments translated by hand, cut down to show the shape of
the code. Names marked *(Sequenced)* carry that suffix only while the old and
new versions run side by side; at cut-over the old class is deleted and the
suffix dropped.

### Rb: the tweezer-loading sequence and `LoadTweezers`

Today `LoadTweezers` names a MOTMaster script (`RbTweezerBasic2026_2.cs`, 293
lines) and maps saved parameters onto its parameters. After the change the
sequence is a base class every Rb tweezer experiment inherits, and its
parameters are ordinary arguments.

```python
# pytweezer/experiments/rb_tweezer_sequence.py
class RbTweezerSequence(PatternExperiment):
    """The Rb tweezer-loading sequence: MOT, compression, molasses, two images.

    Times are 10 µs ticks from the start of the pattern.
    """

    rb = Device("Rb Sequencer")

    mot_loading_duration = Integer(saved="mot_loading_duration", unit="ticks", group="Timing")
    molasses_duration = Integer(10000, unit="ticks", group="Timing")
    delay_1 = Integer(1000, unit="ticks", group="Timing")
    tweezer_exposure_1 = Integer(5000, unit="ticks", group="Imaging")
    ...
    mot_coil_current = Number(0.48, unit="V", group="MOT")
    mot_load_cool_vco = Number(saved="mot_load_cool_vco", unit="V", group="MOT")
    molasses_cool_vco_1 = Number(saved="molasses_cool_vco_1", unit="V", group="Molasses")
    molasses_cool_vco_2 = Number(saved="molasses_cool_vco_2", unit="V", group="Molasses")
    image_cool_vco = Number(saved="image_cool_vco", unit="V", group="Imaging")
    ...
    background_drop = Bool(False, group="Imaging")

    def pattern(self, p):
        p.pattern_length = 60000
        load = 10
        compression = load + self.mot_loading_duration
        molasses = compression + self.mot_compression_duration + 1
        image_1 = molasses + self.molasses_duration + self.delay_1
        image_2 = image_1 + self.tweezer_exposure_1 + self.delay_2
        end = p.pattern_length - 100

        self.load_mot(p, load)
        self.compress_mot(p, compression)
        self.molasses(p, molasses)
        self.image(p, image_1, self.tweezer_exposure_1, mot_camera=True)
        self.image(p, image_2, self.tweezer_exposure_2)
        if self.background_drop:
            p.pulse("tTweezerSwitch", image_2 - self.delay_2, self.drop_duration)
        self.back_to_mot(p, end)

    def load_mot(self, p, t):
        p.add_edge("tVerticalShutter", t, True)
        p.add_edge("tCoolSwitch", t, True)
        p.add_edge("tRepSwitch", t, True)
        p.add_analog_value("tMOTcc", t, self.mot_coil_current)
        p.add_analog_value("tShimXcc", t, self.mot_shim_x)
        p.add_analog_value("tRbCoolVCO", t, self.mot_load_cool_vco)
        ...

    def molasses(self, p, t):
        p.add_analog_value("tMOTccSwitch", t, self.mot_coil_switch_off)
        p.add_analog_value("tRbCoolVCO", t - 1, self.molasses_cool_vco_1)
        p.add_linear_ramp("tRbCoolVCO", t, self.molasses_duration, self.molasses_cool_vco_2)
        ...

    def image(self, p, t, exposure, mot_camera=False):
        p.pulse("tCoolSwitch", t, exposure)
        p.pulse("tRepSwitch", t, exposure)
        p.pulse("tHamCamTrig", t, exposure)
        if mot_camera:
            p.pulse("tMOTCamTrig", t, self.mot_exposure)
        p.add_analog_value("tRbCoolVCO", t, self.image_cool_vco)
        ...
```

What changed from the C#: no `p.Pulse(0, 0, 10, "aoTrigger")` (the
compiler adds trigger pulses), no `AddChannel` for channels the pattern sets,
no `(int)Parameters["..."]` casts, digital and analogue lines side by side,
and each stage a method of its own.

The experiment itself barely changes; it loses its MOTMaster declaration and
calls `run_pattern()`:

```python
# pytweezer/experiments/load_tweezers_sequenced.py
class LoadTweezersSequenced(TweezerCamera, RbTweezerSequence):  # (Sequenced)
    """Run the Rb tweezer-loading sequence and image the tweezers twice per point."""

    analyses = ("tweezer_histogram", "tweezer_photon_histogram")

    hamcam = Device("Rb HamCam")
    rig = Device("Rb Rearrangement Rig")
    hamcam_gain = Number(600, min=0, group="Camera", scannable=False)
    ...

    def prepare(self):
        self.set_up_hamcam()
        self.read_trap_sites()

    def run_point(self):
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_pattern()
        frames = np.asarray(self.hamcam.wait_frames(mark, 2))
        self.record_data(frames)
```

A one-shot change is an override of an argument for that shot, as
`run_motmaster_sequence(BackgroundDrop=0)` is today:

```python
self.run_pattern(background_drop=False)
```

### CaF: the shared loading stage and the basic MOT

CaF times are written from the Q-switch, t = 0, with the pre-Q-switch part at
negative times. The shared stage (today the C# snippet
`LoadMoleculeMOTNoSlowingEdge`, used by about 74 scripts) becomes a method on
a CaF base class:

```python
# pytweezer/experiments/caf_sequence.py
class CaFSequence(PatternExperiment):
    """Shared CaF stages. t = 0 is the Q-switch."""

    caf = Device("CaF Sequencer")
    dds = Device("CaF DDS")

    tcl_block_start = Integer(saved="tcl_block_start", unit="ticks", group="Source")
    flash_to_q = Integer(saved="flash_to_q", unit="ticks", group="Source")
    q_switch_pulse_duration = Integer(saved="q_switch_pulse_duration", unit="ticks", group="Source")
    fire_q_switch = Bool(True, group="Source")
    slowing_chirp_start_time = Integer(saved="slowing_chirp_start_time", unit="ticks", group="Slowing")
    slowing_chirp_duration = Integer(saved="slowing_chirp_duration", unit="ticks", group="Slowing")
    slowing_chirp_end_value = Number(saved="slowing_chirp_end_value", unit="V", group="Slowing")
    ...

    def load_molecule_mot(self, p):
        p.time_zero = self.tcl_block_start
        p.pulse("flowEnable", -self.tcl_block_start, p.pattern_length - 100)
        p.pulse("flashLamp", -self.flash_to_q, self.q_switch_pulse_duration)
        if self.fire_q_switch:
            p.pulse("qSwitch", 0, self.q_switch_pulse_duration)
        p.pulse("rbPushBeam", -self.helium_shutter_to_q, self.helium_shutter_duration)

        chirp_end = self.slowing_chirp_start_time + self.slowing_chirp_duration
        p.add_analog_value("slowingChirp", 0, self.slowing_chirp_start_value)
        p.add_polynomial_ramp(
            "slowingChirp", self.slowing_chirp_start_time, chirp_end,
            self.slowing_chirp_end_value, upper=1.0, lower=-1.5,
            weights=(1.0, -0.5, 1 / 6, -1 / 24),
        )
        p.add_linear_ramp(
            "slowingChirp", chirp_end + 10000, self.slowing_chirp_duration,
            self.slowing_chirp_start_value,
        )

    def mot_light(self, p, t):
        for n in (1, 2, 3, 4):
            p.add_dds_value(
                f"DDS{n}", t,
                getattr(self, f"mot_freq_dds_{n}"), getattr(self, f"mot_amp_dds_{n}"),
            )
```

Gone from the C#: the `slavePatternCardTrigger`, `aoPatternTrigger` and
`DDS_Analog_Trg` pulses (the compiler fires them at the hardware's start),
and `patternStartBeforeQ` threaded through every `Pulse` (`p.time_zero` does
it once).

The basic MOT (`0. MOT.cs`) then reads:

```python
# pytweezer/experiments/caf_mot_sequenced.py
class CaFMOTSequenced(CaFSequence):  # (Sequenced)
    """The CaF MOT on the CaFMOT Cam (ORCA-Fusion)."""

    cafmot_cam = Device("CaFMOT Cam")
    wavemeter = Device("CaF Wavemeter Lock")

    frame_0_trigger = Integer(4000, unit="ticks", group="Camera")
    frame_0_trigger_duration = Integer(saved="frame_0_trigger_duration", unit="ticks", group="Camera")
    mot_coils_current = Number(saved="mot_coils_current", unit="V", group="MOT")
    mot_coils_switch_off = Integer(saved="mot_coils_switch_off", unit="ticks", group="MOT")
    x_shim_load_current = Number(-1.85, unit="V", group="Shims")  # not the saved -2.21
    ...

    def pattern(self, p):
        p.pattern_length = 50000
        self.load_molecule_mot(p)
        self.mot_light(p, 0)

        p.pulse("bXSlowingAOM", self.slowing_chirp_start_time - 100, self.slowing_chirp_duration + 100)
        p.pulse("cameraTrigger", self.frame_0_trigger, self.frame_0_trigger_duration)
        p.pulse("tofTrigger", 2000, 10)

        p.add_analog_value("MOTCoilsCurrent", 0, self.mot_coils_current)
        p.add_analog_value("MOTCoilsCurrent", self.mot_coils_switch_off, 0.0)
        p.add_analog_value("xShimCoilCurrent", 0, self.x_shim_load_current)
        ...
        p.add_channel("ODT70att")  # held at 0 V for the shot, as before

    def run_point(self):
        for name, value in self.measure().items():
            self.record(name, value)

    def take_shot(self):
        mark = self.cafmot_cam.start_shot({"rid": self.rid})
        for _ in range(self.iterations):
            self.run_pattern()
        return np.asarray(self.cafmot_cam.wait_frames(mark, self.iterations))
```

`x_shim_load_current` shows the new defaults: most experiments take
`x_shim_load_current` from the saved parameter, and this one declares its own
default, as `0. MOT.cs` overrides the global value today.

Translating `0. MOT.cs` also turns up something MOTMaster let pass: it sets
`TCoolSidebandVCO` at t = 0 twice (5.15 V, then −3.461 V), and MOTMaster
silently kept the second. The new builder refuses the pattern and names both
calls, so whoever translates it decides which was meant.

## Global Constraints

- Ticks are 10 µs (`clock_hz = 100_000` on every PC); every time passed to `p` is an `int` number of ticks.
- Python style throughout: snake_case methods, attributes, arguments and saved-parameter keys; UK English; Google-style docstrings; `get_logger(name)` from `pytweezer/logging_utils.py`.
- No hardware in tests: tests use simulated devices and fake `nidaqmx`/`spcm_core` edges only. Anything that drives the NI cards, the DDS outputs or fires the experiment is done by the user at a time of their choosing; tasks list those steps as **user steps**.
- Run only the test files a task names (`uv run pytest tests/test_x.py -q`), never the whole suite.
- The originals stay untouched while both paths run: new experiments are new classes (suffix `Sequenced`), and MOTMaster, `MotMasterExperiment` and their experiments keep working.
- No MOTMaster device on the new path; `NICards` is not extended (it only holds its boards while a pattern runs).
- Saved parameters for the new path are **copied** to new snake_case keys; old keys are not renamed or deleted until cut-over. Writing the lab's saved parameters is a user step.
- Ruff check and format on every changed Python file before committing; never `--no-verify`.

## Review Focus

1. Two calls on one channel at the same tick from different methods (a base stage and the experiment both set a value at t = 0) → the builder raises, naming the channel, the tick and both calls; MOTMaster silently kept the second. *(Task 2.)*
2. A ramp written before the value it starts from (code order differs from time order) → the ramp starts from the value held at its start tick once every call is in. *(Task 2.)*
3. A scan point whose pattern differs from a cached one in a single value → the cache misses and the new buffers run; a stale pattern never reaches the cards. *(Task 5.)*
4. A shot that fails part-way (a DAQ error, the DDS never arming) → every device that was armed is aborted, so the next shot starts cleanly; the error reaches the experiment. *(Task 9.)*
5. A DDS channel ramping across another channel's step → it carries on ramping from where it had got to; it does not jump back to its last set value. *(Task 4.)*

---

## Phase 1: pattern builder and compiler (no hardware, runs on CI)

### Task 1: Channels from the hardware file

**Files:**
- Create: `pytweezer/pattern/__init__.py`, `pytweezer/pattern/channels.py`
- Test: `tests/test_pattern.py`

**Interfaces:**
- Consumes: `read_hardware_file` / `parse_hardware_file` and `HardwareFile`, `Alias` from `pytweezer/drivers/ni_hardware_file.py` (an alias's `physical` is `"<device>/port<P>/line<L>"` or `"<device>/ao<N>"`).
- Produces:
  - `PatternError(ValueError)`.
  - `@dataclass(frozen=True) class Channel: alias: str; device: str; kind: Literal["do", "ao", "dds"]; board: str; index: int; ao_range: tuple[float, float] | None` — `device` is the CONFIG name of the device that drives it, `board` the NI device name (`""` for the DDS), `index` the bit in the card's 32-bit word (`8 * port + line`), the AO channel number, or the DDS channel 0–3.
  - `def sequencer_channels(hardware: HardwareFile, device: str, boards: Iterable[str], excluded: Iterable[str]) -> list[Channel]` — the `do`/`ao` aliases on `boards`, minus `excluded`.
  - `class ChannelMap` with `ChannelMap(channels: Iterable[Channel])`, `__getitem__(alias) -> Channel`, `devices() -> set[str]`, and `to_list() -> list[dict]` / `from_list(items) -> ChannelMap` for RPC.

- [ ] **Step 1: Write the failing tests** — `test_channels_from_hardware_file` parses a short inline C# source with two digital aliases on `port1/line6` and `port0/line2` and one AO alias on `ao29` and asserts `index` 14, 2 and 29; `test_excluded_alias_is_unknown` asserts `ChannelMap(...)["tRbD1Lock"]` raises `PatternError` when it was excluded; `test_unknown_alias_suggests_close_name` asserts the message for `"tMOTc"` contains `"tMOTcc"`.
- [ ] **Step 2: Run** `uv run pytest tests/test_pattern.py -q` — expected FAIL (module missing).
- [ ] **Step 3: Implement** `channels.py` with the interfaces above; suggestions via `difflib.get_close_matches`.
- [ ] **Step 4: Run** the same command — expected PASS.
- [ ] **Step 5: Commit** `pytweezer/pattern/ tests/test_pattern.py` — "Pattern channels from the MOTMaster hardware file".

### Task 2: The pattern builder

**Files:**
- Create: `pytweezer/pattern/builder.py`
- Test: `tests/test_pattern.py`

**Interfaces:**
- Consumes: `Channel`, `ChannelMap`, `PatternError` (Task 1).
- Produces `class PatternBuilder(channels: ChannelMap)` with:
  - attributes `pattern_length: int | None = None`, `time_zero: int = 0`;
  - `add_edge(channel: str, t: int, high: bool)`, `pulse(channel, start, duration)`, `down_pulse(channel, start, duration)`;
  - `add_analog_value(channel, t, volts: float)`, `add_linear_ramp(channel, start, steps, final)`, `add_polynomial_ramp(channel, start, stop, final, *, upper, lower, weights: tuple[float, float, float, float])`, `add_channel(channel)`, `switch_off_at_end_of_pattern(channel)`, `switch_all_off_at_end_of_pattern()`;
  - `add_dds_value(channel, t, freq, amp, freq_slope=0.0, amp_slope=0.0)` — `freq` in MHz, `amp` 0–1, slopes in MHz per tick and per tick (the units scripts pass to `addDDSPattern` today);
  - `events() -> list[dict]` — every event, sorted by time per channel, times relative to t = 0, each `{"kind", "alias", "t", ...}`; it runs the checks below and raises `PatternError` on the first problem;
  - `split() -> dict[str, dict]` — `{device: {"pattern_length", "time_zero", "events": [...], "driven": [aliases]}}`, JSON-able, for RPC;
  - `to_record() -> dict` — `pattern_length`, `time_zero` and every event, for the measurement file.
- Calls only record. The checks run in `events()`, on events sorted by time per channel. MOTMaster's rules are in the spec under "The calls on `p`":
  - two events on one channel at one tick, including a value inside a ramp;
  - an edge to the state a line is already in;
  - an event before `-time_zero` or at or after `pattern_length - time_zero`;
  - a digital call on an analogue alias, or the reverse;
  - a non-`int` tick, which raises `TypeError` at the call itself.
- A ramp's start value is the value held at its start tick once all events are sorted.
- `add_polynomial_ramp` reproduces `AnalogPatternBuilderSingleBoard.AddPolynomialRamp`'s formula (EDMSuite `DAQ/`), clamping included.

- [ ] **Step 1: Write the failing tests**:
  - `test_same_tick_clash_names_both_calls`: `add_analog_value("tMOTcc", 0, 1.0)` then `add_analog_value("tMOTcc", 0, 2.0)`; `events()` raises `PatternError` whose message contains `"tMOTcc"` and `"0"`.
  - `test_ramp_starts_from_value_written_after_it`: ramp `("tMOTcc", 100, 10, 2.0)` is called before `add_analog_value("tMOTcc", 50, 1.0)`; the ramp's first step is 1.1.
  - `test_float_tick_is_refused`: `pulse("tHamCamTrig", 10.5, 5)` raises `TypeError`.
  - `test_time_zero_allows_negative_times`: with `time_zero = 4000`, an event at −4000 is accepted and one at −4001 raises.
  - `test_redundant_edge_is_refused`: two overlapping `pulse` calls on one line raise.
  - `test_add_channel_marks_driven_without_events`: the alias is in `split()[device]["driven"]`.
  - `test_polynomial_ramp_matches_motmaster`: start 0, stop 1250, final −0.30, upper 1.0, lower −1.5, weights (1, −0.5, 1/6, −1/24); values at steps 0, 625 and 1249 equal the C# formula evaluated by hand in the test.
- [ ] **Step 2: Run** `uv run pytest tests/test_pattern.py -q` — expected FAIL.
- [ ] **Step 3: Implement** `builder.py`.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "PatternBuilder: MOTMaster's calls in Python style, order-free".

### Task 3: NI card buffers

**Files:**
- Create: `pytweezer/pattern/ni_compile.py`
- Test: `tests/test_pattern.py`

**Interfaces:**
- Consumes: the `split()` share for one sequencer (Task 2), and that sequencer's channels.
- Produces:
  - `@dataclass class CardBuffer: board: str; kind: Literal["do", "ao"]; channels: list[int]; data: np.ndarray` — `do`: `uint32`, shape `(n,)`; `ao`: `float64`, shape `(len(channels), n)`.
  - `def card_buffers(share: dict, channels: ChannelMap, trigger_lines: Sequence[str], start_offset: int = 0) -> list[CardBuffer]`.
- Rules:
  - `n = pattern_length - start_offset`, and hardware tick = `t + time_zero - start_offset`; `start_offset` is the secondary's delay in linked runs.
  - Each alias in `trigger_lines` gets a 10-tick pulse at hardware tick 0, added here (a line the share already drives there is a `PatternError`).
  - Digital lines start low and hold.
  - Only `driven` AO channels are in `channels`. They start at 0 V and hold; linear ramps step as in `AddLinearRamp` (value `start + (i + 1) * (final - start) / steps` at tick `start + i`).
  - A card with no driven channel gets no buffer.

- [ ] **Step 1: Write the failing tests**:
  - `test_digital_word_bits`: a pulse on bit 14 from 10 to 20 and an edge on bit 2 at 15 give the expected words at ticks 9, 10, 15 and 20.
  - `test_time_zero_shifts_every_card`: with `time_zero = 100`, an event at t = 0 lands at index 100 on both the digital and the AO buffer.
  - `test_trigger_line_pulsed_at_hardware_start`: `"aoTrigger"` is high for indices 0–9 and low at 10.
  - `test_linear_ramp_steps_like_motmaster`: ramp from 1.0 to 2.0 over 4 ticks gives 1.25, 1.5, 1.75, 2.0.
  - `test_undriven_ao_channel_not_in_buffer`: only driven AO indices appear.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement** `ni_compile.py` with numpy (fill held values with `np.repeat` over event intervals, not per-tick Python loops).
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "Compile a sequencer's share into per-card buffers".

### Task 4: DDS steps

**Files:**
- Create: `pytweezer/pattern/dds_compile.py`
- Test: `tests/test_pattern.py`

**Interfaces:**
- Consumes: the `split()` share for `"CaF DDS"` (Task 2).
- Produces `def dds_steps(share: dict, clock_hz: int) -> list[DDSStep]`, where `@dataclass class DDSStep: time_s: float; channels: list[ChannelState]` and `ChannelState` is SI (Hz, 0–1, Hz/s, 1/s), the same fields as `ChannelState` in EDMSuite `dds_python/pattern.py`.
- Rules:
  - One step per tick that has any event, with `time_s = (t + time_zero) / clock_hz`.
  - A channel with no event at a step carries its state forward, its ramp included: frequency `f0 + slope * Δt` and amplitude likewise.
  - Unit conversion: MHz → Hz; per-tick slopes → per second (× `clock_hz`).

- [ ] **Step 1: Write the failing tests**:
  - `test_steps_merge_channels_at_one_tick`: two channels at t = 0 make one step.
  - `test_ramping_channel_carries_on_across_other_step`: `DDS1` at 100 MHz with 0.001 MHz/tick from t = 0, and `DDS2` set at t = 1000; at the second step `DDS1` is 101 MHz with the same slope.
  - `test_time_zero_offsets_steps`: with `time_zero = 4000`, an event at t = 0 has `time_s = 0.04`.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "Compile DDS events into card steps".

## Phase 2: devices

### Task 5: The Sequencer device (Rb first)

**Files:**
- Create: `pytweezer/drivers/sequencer.py`
- Modify: `pytweezer/configuration/config.py` (add `"Rb Sequencer"`)
- Test: `tests/test_sequencer.py`

**Interfaces:**
- Consumes: `read_hardware_file`, `sequencer_channels`, `card_buffers`.
- Produces `class Sequencer` and `class SimulatedSequencer` (same methods, buffers built, no `nidaqmx`), with RPC methods:
  - `describe() -> dict`: `{"channels": ChannelMap.to_list(), "clock_hz", "device_triggers": {device: alias}, "external_start": bool}`;
  - `arm(share: dict, secondary: bool = False) -> None` — build buffers, configure finite tasks, write, start every card except the master; when `secondary`, start the master too, waiting on `external_start`;
  - `fire() -> None` — start the master;
  - `wait_done(timeout_s: float) -> None` — wait for the master to finish, stop and release every task, then set `safe_state` aliases;
  - `abort() -> None` — stop and release every task without raising; it does nothing if none are open;
  - `running() -> bool`.
- Constructor keys, which come from CONFIG:
  - `hardware_file: str`, `clock_hz: int`;
  - `cards: list[dict]`, each `{"board", "kind", "master": bool, "clock": str | None, "export_clock": str | None, "start_trigger": str | None}`;
  - `trigger_lines: list[str]`, `device_triggers: dict[str, str]`, `external_start: str | None`, `external_start_delay: int` (ticks, today's `SecondaryTriggerDelay`), `excluded: list[str]`, `safe_state: bool`.
- Configure the tasks the way EDMSuite `DAQ/DAQMxPatternGenerator.cs` (`configure_PG`) and `DAQ/DAQmxAnalogPatternGenerator.cs` (`configure_AO`) do: finite samples, no regeneration, buffer sized to the pattern, digital as one 32-bit port group.
- Caching (spec, "Caching"): `arm` looks up the share's sha256 (canonical JSON, sorted keys) in an LRU cache of `list[CardBuffer]` bounded by `cache_bytes` (constructor key, default `512 * 2**20`) before compiling. Every stage of a shot (compile or cache hit, configure, write, run) is timed and logged through `get_logger`, and `last_timings() -> dict[str, float]` returns the last shot's.
- Rb CONFIG, reproducing today's arrangement (`RbTweezerHardware.cs` lines 71–73 and 460–468):
  - master `PXI1Slot5` `do` on its internal clock;
  - `PXI1Slot4` `ao` started on `/PXI1Slot5/do/StartTrigger`;
  - `trigger_lines=["aoTrigger"]`, `external_start="/PXI1Slot5/PFI5"`, `excluded=["tRbD1Lock"]`, `clock_hz=100_000`;
  - host IC-CZC221CCHS, `simulate: SIMULATING`, `teardown: "abort"`.

- [ ] **Step 1: Write the failing tests** with a fake `nidaqmx` module injected at the import edge, recording calls:
  - `test_master_started_last`: after `arm(share)` and `fire()`, the AO task's `start` was recorded before the digital master's.
  - `test_ao_task_holds_only_driven_channels`: only the driven `ao` channel names are added.
  - `test_abort_after_failed_write_releases_tasks`: a fake write that raises leaves no open tasks after `abort()`.
  - `test_identical_share_compiles_once`: arming the same share three times calls `card_buffers` once.
  - `test_one_value_changed_misses_cache`: two shares differing only in one `add_analog_value` volt write different AO data.
  - `test_cache_evicts_to_its_byte_bound`: with `cache_bytes` set to just over one share's buffers, arming a second share evicts the first.
- [ ] **Step 2: Run** `uv run pytest tests/test_sequencer.py -q` — expected FAIL.
- [ ] **Step 3: Implement** `sequencer.py` and the CONFIG entry.
- [ ] **Step 4: Run** — expected PASS. Also run `uv run pytest tests/test_servers.py -q` (CONFIG shape).
- [ ] **Step 5: Commit** — "Sequencer device: build and run NI pattern buffers".

### Task 6: NI Cards holds its pattern boards while the Sequencer runs

**Files:**
- Modify: `pytweezer/drivers/ni_cards.py`, `pytweezer/drivers/ni_cards_sources.py`, the `NI Cards` CONFIG entries (`"sequencer": "Rb Sequencer"`)
- Test: `tests/test_ni_cards_motmaster.py`

**Interfaces:**
- Consumes: `Sequencer.running()`.
- Produces: a `SequencerStatus` source alongside `RemotingMotMasterStatus`, satisfying the existing `MotMasterStatus` protocol. While either source reports running, `NICards` refuses static writes to pattern boards, exactly as it does for MOTMaster now.

- [ ] **Step 1: Write the failing test** `test_static_write_refused_while_sequencer_runs`, mirroring the existing MOTMaster hold test.
- [ ] **Step 2: Run** `uv run pytest tests/test_ni_cards_motmaster.py -q` — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "NI Cards holds pattern boards while the Sequencer runs".

### Task 7: The CaF DDS device

**Files:**
- Create:
  - `pytweezer/drivers/spectrum_dds.py`: from EDMSuite `dds_python/spectrum_dds.py`, plus the device class;
  - `pytweezer/drivers/spectrum_dds_pattern.py`: from `dds_python/pattern.py`.
- Modify: `config.py` (add `"CaF DDS"` on ph-bonesaw), `pyproject.toml` (`spcm` on Windows only, as for other hardware packages).
- Test: `tests/test_spectrum_dds.py`

**Interfaces:**
- Consumes: `dds_steps` (Task 4).
- Produces `class SpectrumDDSDevice` and `class SimulatedSpectrumDDSDevice`, with:
  - `describe() -> dict`: the channels `DDS1`…`DDS4`, kind `dds`, device `"CaF DDS"`;
  - `arm(share: dict, clock_hz: int) -> None`: compile, validate against the card's capabilities, queue, then wait until armed;
  - `wait_done(timeout_s: float) -> None`: `TRG_COUNT` advanced by the number of steps since arming;
  - `abort() -> None`;
  - `set_tone(channel: str, freq: float, amp: float) -> None`.
- Before writing it, diff the prototype against the C# driver (`SpectrumDDS/SpectrumDDSDriver.cs`, `DDSPatternCompiler.cs`) and carry over what the C# added. At least `WaitUntilArmed` and the `TRG_COUNT` baseline taken at arming time; the full list of what must hold is in EDMSuite `.claude/skills/spectrum-dds/SKILL.md`.
- Keep the low-level `spcm_core` API, as the prototype does.
- Cache compiled steps by the share's sha256, as the Sequencer does; queue them on every `arm`.

- [ ] **Step 1: Write the failing tests** against a fake `spcm_core` edge recording register writes:
  - `test_priming_force_trigger_before_pattern`: a `FORCETRIGGER` is recorded before the first pattern `WRITE_TO_CARD`.
  - `test_block_carries_timer_for_next_wait`: in a 3-step pattern, the timer written in block k equals `t[k+1] - t[k]`, and the last block sets `TRG_SRC = CARD`.
  - `test_done_counts_from_arming_baseline`: `wait_done` returns once the fake `TRG_COUNT` has risen by the number of steps from its value at `arm`.
- [ ] **Step 2: Run** `uv run pytest tests/test_spectrum_dds.py -q` — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "CaF DDS device from the Python DDS prototype".

### Task 8: CaF Sequencer configuration

**Files:**
- Modify: `config.py` (add `"CaF Sequencer"`)
- Test: `tests/test_sequencer.py`

- [ ] **Step 1: Find the arrangement MOTMaster actually uses.** Read `MoleculeMOTHardware.cs` lines 400–460. It has two branches choosing which 6535/6534 is the pattern master, with different `PGClockLine`/`PGTriggerLine`/slave lines, so find which one is live. Then cross-check against `Controller.cs` and `DAQMxPatternGenerator.cs`. Write the CONFIG from the live branch:
  - the master `do` card and the slave `do` card (`Dev1`) with their clock and trigger lines;
  - the `PXI1Slot2` and `PXI1Slot7` `ao` cards, each started on its `PFI4`;
  - `trigger_lines=["slavePatternCardTrigger", "aoPatternTrigger", "DDS_Analog_Trg"]`, `device_triggers={"Rb Sequencer": "rbTrigger"}`, `safe_state=True`.
- [ ] **Step 2: Write the test** `test_caf_trigger_lines_fired_at_start`: the simulated CaF sequencer's digital buffers have all three trigger lines high at index 0.
- [ ] **Step 3: Run** `uv run pytest tests/test_sequencer.py -q` — expected PASS.
- [ ] **Step 4: User step.** Check the CONFIG against the wiring: which physical line reaches each `PFI`. Run a read-only NI-DAQmx query of each card's terminals over SSH.
- [ ] **Step 5: Commit** — "CaF Sequencer configuration".

## Phase 3: experiments

### Task 9: `PatternExperiment` and `run_pattern()`

**Files:**
- Create: `pytweezer/experiment/pattern.py`
- Modify: `pytweezer/experiment/__init__.py` (export `PatternExperiment`), `pytweezer/experiment/storage.py` (`record_pattern_run`, `read_pattern_sequence`, `Dataset.pattern_runs`)
- Test: `tests/test_pattern_experiment.py`

**Interfaces:**
- Consumes: `PatternBuilder`, `ChannelMap.from_list`; the devices' `describe`, `arm`, `fire`, `wait_done` and `abort`.
- Produces:
  - `class PatternExperiment(Experiment)` with `pattern(self, p: PatternBuilder) -> None` (abstract) and `run_pattern(self, **overrides: Any) -> None`;
  - on the writer, `record_pattern_run(record: dict) -> str`, stored like `record_motmaster_run`: `/pattern/sequences/<sha256>` gzipped JSON once, and a `/pattern/runs` table with `point`, `sequence` and `t`;
  - `read_pattern_sequence(path, digest) -> dict`, `Dataset.pattern_runs`.
- `run_pattern`:
  1. Check that each override key is an argument of the experiment (`TypeError` otherwise) and set it for this shot only.
  2. Build `p` from the `describe()` of every device the experiment declares that has one (cached for the task).
  3. Call `self.pattern(p)`, then `p.split()`.
  4. When more than one sequencer takes part, the master is the one whose `device_triggers` name the others; its share gets those trigger lines.
  5. `arm` each other device (the DDS, with the master's `clock_hz` from its `describe()`, and a secondary sequencer with `secondary=True`), then `arm` and `fire` the master.
  6. `wait_done` on all of them, with a timeout of `pattern_length / clock_hz + 5 s`.
  7. On any exception, `abort` every device it armed and re-raise.
  8. Restore the overrides, and record `p.to_record()` with the override values and each device's `describe()` hash.

- [ ] **Step 1: Write the failing tests** using `run_local` and `fake_devices`, with fakes that have `describe()`:
  - `test_triggered_devices_armed_before_master_fires`: the call log shows `CaF DDS.arm` and `Rb Sequencer.arm(secondary=True)` before `CaF Sequencer.fire`.
  - `test_failed_arm_aborts_every_armed_device`: a fake DDS whose `arm` raises; the experiment's error is the DDS's, and `abort` was called on everything armed.
  - `test_override_applies_to_one_shot`: `run_pattern(background_drop=False)` on an experiment whose default is `True`; the attribute is `True` again afterwards and the recorded pattern used `False`.
  - `test_unknown_override_is_refused`: `run_pattern(nonexistent=1)` raises `TypeError`.
  - `test_pattern_record_reads_back`: after a run, `read_pattern_sequence` returns the events that were sent.
- [ ] **Step 2: Run** `uv run pytest tests/test_pattern_experiment.py -q` — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS. Also run `uv run pytest tests/test_experiment_storage.py tests/test_experiment_dataset.py -q`.
- [ ] **Step 5: Commit** — "PatternExperiment: run_pattern arms, fires and records".

### Task 10: Compare with MOTMaster's record

**Files:**
- Create: `pytweezer/pattern/compare.py`
- Test: `tests/test_pattern.py`

**Interfaces:**
- Produces:
  - `def motmaster_buffers(record: dict, channels: ChannelMap) -> list[CardBuffer]`: per-card buffers on hardware time, from a `GoCachedRecording` record (format: `SequenceRecord.cs` in `/home/twalker/RbCaF/EDMSuite-motmaster-sequence-recording/MOTMaster/`; fixture shape in `tests/helpers.py::motmaster_record`).
  - `def compare_buffers(a: list[CardBuffer], b: list[CardBuffer]) -> list[str]`: the differences as readable lines (channel, first differing tick, both values); an empty list means identical.
- MOTMaster's CaF analogue and DDS times start at the trigger at `TCLBlockStart`. Shift them onto hardware time.

- [ ] **Step 1: Write the failing test** `test_identical_patterns_compare_clean`: a hand-built record and an equivalent builder pattern compare with no differences; changing one value gives a single line naming that channel and tick.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** — "Compare a pattern with MOTMaster's record of the same shot".

### Task 11: Rb: `RbTweezerSequence` and `LoadTweezersSequenced`

**Files:**
- Create:
  - `pytweezer/experiments/tweezer_camera.py`: `TweezerCamera` mixin;
  - `pytweezer/experiments/rb_tweezer_sequence.py`;
  - `pytweezer/experiments/load_tweezers_sequenced.py`;
  - `bin/copy_saved_parameters.py`.
- Modify: `pytweezer/experiments/load_tweezers.py` (`LoadTweezers` takes `TweezerCamera`'s methods by inheritance; its behaviour is unchanged)
- Test: `tests/test_tweezer_array.py` (existing `LoadTweezers` tests pass unchanged), `tests/test_pattern_experiment.py`

**Interfaces:**
- `TweezerCamera`: `set_up_hamcam`, `read_trap_sites`, `record_data` and `get_trap_site_positions`, moved verbatim from `LoadTweezers`.
- `RbTweezerSequence(PatternExperiment)`: `RbTweezerBasic2026_2.cs` translated line by line, as in the example above, with every `Parameters[...]` an argument. Values bound to saved parameters in `LoadTweezers.rb.saved` become `saved="<snake_case>"` arguments.
- `bin/copy_saved_parameters.py`: `copy_saved_parameters(mapping: dict[str, str], dry_run: bool = True) -> dict[str, Any]` copies each old key's value to its new key through `set_saved_parameters`. The Rb mapping lives in the module: `tMOTLoadRepVCO` → `mot_load_rep_vco` and so on, plus `tImgCoolVCO` → `image_cool_vco`.

- [ ] **Step 1: Extract `TweezerCamera`.** Run `uv run pytest tests/test_tweezer_array.py tests/test_slm_tweezer_array.py -q`; expected PASS, unchanged.
- [ ] **Step 2: Write the failing test** `test_load_tweezers_sequenced_matches_script`: compile `LoadTweezersSequenced`'s pattern at its defaults and compare it with `motmaster_buffers` of a recorded `RbTweezerBasic2026_2` run. Check the record into `tests/data/` (fetching it is Step 5's user step; until then the test is skipped with that reason).
- [ ] **Step 3: Implement** `RbTweezerSequence` and `LoadTweezersSequenced`.
- [ ] **Step 4: Run** `uv run pytest tests/test_pattern_experiment.py -q` — expected PASS (or skip until Step 5).
- [ ] **Step 5: User steps.**
  - Record one `RbTweezerBasic2026_2` run with `GoCachedRecording` and put it in `tests/data/`.
  - Run `copy_saved_parameters` with `dry_run=True`, check the list, then run it for real.
  - On the rig, between runs: swap MOTMaster out, run `LoadTweezersSequenced` with a scope on `tHamCamTrig` and `tMOTcc`, compare with a MOTMaster run, then swap MOTMaster back.
  - In the same session, run a 5-point scan with 3 repetitions. Read `last_timings()` for a cache miss and a hit, and compare shot-to-shot time with MOTMaster's on the same scan. Whether tasks should stay configured between identical shots is decided from these numbers, not before.
- [ ] **Step 6: Commit** — "Rb tweezer sequence as a pattern; LoadTweezersSequenced".

### Task 12: CaF: `CaFSequence`, the wavemeter lock and `CaFMOTSequenced`

**Files:**
- Create:
  - `pytweezer/drivers/wavemeter_lock.py`: the `laser_set_points_wml`, `set_laser_set_point_wml` and `ramp_laser_set_point_wml` calls of `MotMasterInterface`, moved to a device of their own over the same remoting URL;
  - `pytweezer/experiments/caf_sequence.py`, `pytweezer/experiments/caf_mot_sequenced.py`.
- Modify: `config.py` (`"CaF Wavemeter Lock"`), `bin/copy_saved_parameters.py` (CaF mapping)
- Test: `tests/test_pattern_experiment.py`, `tests/test_optimise_caf_mot.py` (unchanged, still passes)

**Interfaces:**
- `CaFSequence(PatternExperiment)`: `load_molecule_mot(p)` (from `LoadMoleculeMOTNoSlowingEdge`) and `mot_light(p, t)`, as in the example; `p.time_zero = self.tcl_block_start`.
- `CaFMOTSequenced(CaFSequence)`: `0. MOT.cs` translated, with `CaFMOT`'s `measure`, `take_shot` and laser methods using `self.wavemeter` instead of `self.caf`.
- The CaF mapping imports the 98 values of `globalParameters.json` (four groups) under snake_case keys. The DDS names become `mot_freq_dds_1` … `mot_amp_dds_4`.

- [ ] **Step 1: Write the failing test** `test_caf_mot_sequenced_matches_script`, as in Task 11 with a recorded `0. MOT` run. The `TCoolSidebandVCO` double set at t = 0 is kept as the later value, `-3.461`, with a comment that the translation chose it.
- [ ] **Step 2: Run** — expected FAIL (or skip until the user steps).
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** `uv run pytest tests/test_pattern_experiment.py tests/test_optimise_caf_mot.py -q` — expected PASS.
- [ ] **Step 5: User steps.**
  - Record a `0. MOT` run.
  - Run the CaF parameter copy, dry run first.
  - On the rig, between runs: swap MOTMaster and SpectrumDDSController out, run `CaFMOTSequenced`, compare the MOT image and a scope trace of `qSwitch`, `slowingChirp` and a DDS output with a MOTMaster run, then swap back.
- [ ] **Step 6: Commit** — "CaF sequence and MOT as patterns; wavemeter lock device".

### Task 13: One pattern across CaF and Rb

**Files:**
- Create: `pytweezer/experiments/merge_caf_tweezer_sequenced.py`
- Test: `tests/test_pattern_experiment.py`

**Interfaces:**
- `MergeCaFTweezerSequenced(CaFSequence, RbTweezerSequence)`: `MERGE.CaFTweezer.cs` translated as one `pattern()`, using the aliases of both PCs.
- `external_start_delay` on `"Rb Sequencer"` carries today's `SecondaryTriggerDelay` (0 in `globalParameters.json`).

- [ ] **Step 1: Write the failing test** `test_linked_pattern_split_and_shifted`. A pattern with one CaF event and one Rb event at t = 100 and `time_zero = 4000`: the Rb share's event is at Rb hardware tick 4100 − `external_start_delay`, the CaF share has `rbTrigger` at 0, and Rb is armed with `secondary=True`.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: User step.** On the rig, compare with a linked MOTMaster run (scope on `rbTrigger` and one line on each PC).
- [ ] **Step 6: Commit** — "Linked CaF and Rb patterns".

### Task 14: Docs and skills

- [ ] **Step 1:** Add the `pytweezer.pattern` modules to the Sphinx API build (automatic through `sphinx-apidoc`), then run `cd docs && uv run make html` and expect no new warnings.
- [ ] **Step 2: Ask the user first** (a new skill and significant skill changes need a go-ahead). Propose:
  - a `write-patterns` skill: the calls on `p`, `time_zero`, translating a MOTMaster script, comparing with a record;
  - updates to `add-experiment`, `pytweezer-device-framework` and `tweezer-array` for `PatternExperiment`.
- [ ] **Step 3: Commit** whatever the user agrees to.

## Cut-over (after the user is satisfied on the rig; not part of this plan's tasks)

- Delete the old classes, then drop the `Sequenced` suffixes.
- Delete the old saved-parameter keys.
- Remove `MotMasterExperiment` and the MOTMaster CONFIG entries.
- Retire MOTMaster, `SpectrumDDSController` and `MOTMasterWatchdog`. A replacement watchdog is separate work and must exist before this step.
