---
name: write-patterns
description: Write, change or translate the pattern of a PatternExperiment — the Python replacement for a MOTMaster script, built in `pattern(self, p)` with the calls on `p` (a PatternBuilder) and run by `run_pattern()` on the Rb Sequencer, CaF Sequencer and CaF DDS. Use whenever the user wants to write or change a sequence's timings, edges, pulses, analogue values, ramps or DDS tones, translate a MOTMaster script (.cs) into Python, work on the `…Sequenced` experiments, `RbTweezerSequence`, `CaFSequence`, `pytweezer/pattern/`, `time_zero` or the Q-switch time, name saved parameters for a pattern, or compare a pattern with MOTMaster's record of a shot (GoCachedRecording, compare.py) — even if they only say "move the camera trigger 1 ms later" or "port this script". For experiment mechanics (arguments, devices, record, cameras) use add-experiment; for the sequencer and DDS devices themselves use pytweezer-device-framework.
---

# Patterns

A `PatternExperiment` (`pytweezer/experiment/pattern.py`) builds each shot in
Python instead of asking MOTMaster to run a script. `run_pattern(**overrides)`
makes a `PatternBuilder` `p` over the channels of every declared sequencer and
DDS, calls `pattern(self, p)` with the point's argument values set, sends each
device its share, arms them, fires the master and waits for all of them. A
failure anywhere aborts every armed device before it reaches the experiment.
Each shot is recorded under `/pattern` (add-experiment).

```python
class TofImaging(PatternExperiment):  # or a shared-stage base, below
    rb = Device("Rb Sequencer")
    hamcam = Device("Rb HamCam")
    tof = Integer(100, unit="ticks", group="Timing")

    def run_point(self):
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_pattern()  # run_pattern(tof=200): that value for this shot only
        self.record("image", self.hamcam.wait_frames(mark, 1)[0])

    def pattern(self, p):
        p.pattern_length = 50000
        p.pulse("tHamCamTrig", 40000 + self.tof, 5)
```

`run_pattern(name=value)` sets an **argument** for that shot only (unknown
names are a `TypeError`); the record shows the values used. There are no
script parameters: everything a pattern depends on is an argument.

**While both paths run**, the pattern version of an experiment is a new class
named `<Original>Sequenced`; the MOTMaster original, `MotMasterExperiment` and
its saved keys stay untouched until the cut-over. Don't edit the original when
translating it.

## The calls on `p`

Every time is an **`int` number of 10 µs ticks** (`clock_hz = 100_000`); a
float, including for `pattern_length` and `time_zero`, is a `TypeError`. Make
time arguments `Integer(..., unit="ticks")`. Channels are the aliases of the
PC's MOTMaster hardware file (`MoleculeMOTHardware.cs`, `RbTweezerHardware.cs`);
an unknown one gets a "did you mean".

| Call | Does |
|---|---|
| `p.pattern_length = n` | ticks from the hardware's start to the end of the shot |
| `p.time_zero = n` | ticks from the hardware's start to t = 0 (default 0); times run from `-time_zero` |
| `add_edge(ch, t, high)` | digital line high/low from `t` |
| `pulse(ch, start, duration)` / `down_pulse(...)` | high (low) for `duration`, then back |
| `add_analog_value(ch, t, volts)` | hold `volts` from `t` |
| `add_linear_ramp(ch, start, steps, final)` | ramp from the value held at `start`, reaching `final` on tick `start + steps - 1` |
| `add_polynomial_ramp(ch, start, stop, final, *, upper, lower, weights)` | MOTMaster's polynomial ramp (the CaF slowing chirp), clamped |
| `add_channel(ch)` | drive an analogue channel for the whole shot, at 0 V unless set |
| `switch_off_at_end_of_pattern(ch)` / `switch_all_off_at_end_of_pattern()` | 0 V on the last tick |
| `add_dds_value(ch, t, freq, amp, freq_slope=0, amp_slope=0)` | DDS tone from `t`: MHz, amplitude 0–1, slopes per tick until the channel's next event |

- **Order never matters.** Calls only record; each channel's events are
  sorted before anything is checked, so a shared stage may add events before
  or after the experiment's own. `p.events()` / `p.split()` raise
  `PatternError` naming the channel, tick and both calls for: two events at
  one tick or inside a ramp, an edge to the state the line is already in (a
  pulse overlapping another), an event before `-time_zero` or at/after the end,
  a call on the wrong kind of channel, and a value outside the alias's range.
  `pulse`/`down_pulse` refuse a duration under one tick at the call.
- **A ramp starts from whatever the channel holds at its start tick**, decided
  after every call is in: the previous value or ramp end, or 0 V if nothing
  came before.
- **Which analogue channels a shot drives:** those with events and those named
  with `add_channel`. Every other channel on the card is left alone, at its
  static value. Use `add_channel` only for a channel MOTMaster drove at 0 V
  through `AddChannel` without setting it (Rb's `tRbD1VCO`, `tRbD1VVA`,
  `tD1SidebandControl`); a channel the pattern sets needs no `add_channel`.
- Digital lines start low; everything holds its last value to the end. A
  sequencer with `"safe_state": True` in CONFIG (CaF only) sets the hardware
  file's `DAQMxAnalogSafeState` aliases to their safe values after every shot.
- A sequencer's CONFIG `excluded` keeps patterns off those aliases, but it
  protects analogue aliases only: every digital line of a card the shot drives
  is written each tick, low unless the pattern sets it.
- `p.channels[alias]` gives the `Channel` (`kind`, `board`, `ao_range`,
  `safe_volts`); `p.analogue_end_values(device)` what each driven analogue
  channel of a device holds at the end.

## Devices, triggers and the master

Declare every sequencer and DDS the pattern uses with `Device(...)`: `"Rb
Sequencer"`, `"CaF Sequencer"`, `"CaF DDS"`. A device **takes part** in a shot
only if the shot gives one of its channels an event or `add_channel`.

- The **master** is the sequencer whose `device_triggers` (CONFIG) name every
  other device taking part; `run_pattern` finds it and fires it. Any other
  sequencer is a **secondary**, armed with `secondary=True` to start on its
  `external_start` edge, its buffers shifted by `external_start_delay` ticks
  (0 on Rb). So the CaF Sequencer is the master of a linked CaF+Rb shot
  (`rbTrigger`), and a shot that uses the CaF DDS must use the CaF Sequencer
  (`DDS_Analog_Trg`).
- **Never pulse a trigger line in a pattern.** The compiler pulses each
  sequencer's `trigger_lines` and the master's `device_triggers` for the
  devices taking part, high for 10 ticks from hardware tick 0, from CONFIG;
  a pattern that drives one in that window is refused. CaF:
  `slavePatternCardTrigger`, `aoPatternTrigger`, `DDS_Analog_Trg`,
  `rbTrigger`; Rb: `aoTrigger`.
- Every card and the DDS start at the hardware's start, and the compiler
  shifts each device's events by `time_zero`, so t = 0 is the same moment on
  every device.
- DDS amplitudes above the CaF DDS's `max_amplitudes` clamp (CONFIG) are
  refused at `arm`, at the start of every step and, while a channel ramps, at
  its end. A ramp on the last DDS step is refused, as nothing would stop it:
  end it with a step at no slope.
- CaF experiments move the lasers with `Device("CaF Wavemeter Lock")`
  (`drivers/wavemeter_lock.py`), not through a MotMaster.

## The shared stages

**Rb** — `RbTweezerSequence` (`experiments/rb_tweezer_sequence.py`):
`RbTweezerBasic2026_2` as a pattern. Times from the hardware's start
(`time_zero` 0); stages `load_mot`, `compress_mot`, `molasses`, `image_1`,
`image_2`, `tweezer_imaging_power`, `back_to_mot`, `d2_light`.
`LoadTweezersSequenced` (`load_tweezers_sequenced.py`) adds the HamCam through
the `RbTweezerImaging` mixin (tweezer-array).

**CaF** — `CaFSequence` (`experiments/caf_sequence.py`): **t = 0 is the
Q-switch**, the pre-Q part of the shot at negative times.
`load_molecule_mot(p)` (LoadMoleculeMOTNoSlowingEdge: source, flow, slowing
chirp) sets `p.time_zero = self.tcl_block_start`, so set `p.pattern_length`
before calling it. `mot_light(p, t)` sets DDS1–4 to the MOT tones. The shared
values are saved-backed arguments; an experiment wanting its own declares the
argument again with a default.
`CaFMOTSequenced` (`caf_mot_sequenced.py`) is `0. MOT.cs` on it, measured by
the `CaFMOTMeasurement` mixin it shares with the MOTMaster `CaFMOT`
(`caf_mot.py`).

- **`self.hold_before_q_switch(p)` must be the last call of every CaF
  `pattern()`.** MOTMaster started the analogue cards at the Q-switch, so
  before it each output still held the previous shot's last value (or its
  safe value); this holds each driven CaF analogue output from the start of
  the pattern at its safe value, else its value at the end of this shot. It
  reads the shot's other events, so anything added after it is missed.
- **Pitfall:** a channel whose first event after the Q-switch is a *ramp* now
  ramps from that held value, where MOTMaster's ramp started from 0 V. Set
  the start value explicitly at t = 0 if the ramp must start from 0 V.
- Times a script wrote from the start of the pattern rather than from the
  Q-switch are `pattern_start + t` with `pattern_start = -self.tcl_block_start`.

**Linked CaF+Rb** — `MergeCaFTweezerSequenced`
(`merge_caf_tweezer_sequenced.py`) is MERGE.CaFTweezer as one pattern on both
PCs: a `CaFSequence` that also declares `rb = Device("Rb Sequencer")` and uses
Rb aliases directly. It does not inherit `RbTweezerSequence`, since MERGE uses
none of its stages.

## Translating a MOTMaster script

Go line by line, keeping the script's structure as stage methods so the
Python reads against the C#.

1. **Every `Parameters["X"]` becomes an argument** (snake_case,
   `Integer(..., unit="ticks")` for times, `Number(..., unit="V")` for volts),
   with the script's value as default, or `saved="<key>"` where MOTMaster read
   it from a saved parameter or `globalParameters.json`. Times the script
   computed from parameters stay computed in `pattern()`.
2. **Calls** (C# → Python):

   | MOTMaster | Pattern |
   |---|---|
   | `p.Pulse(start, delay, duration, "ch")` | `p.pulse("ch", start + delay, duration)` |
   | CaF `p.Pulse(patternStartBeforeQ, t, d, "ch")` | `p.pulse("ch", t, d)` (`time_zero` does the offset) |
   | `p.AddEdge("ch", t, high)` | `p.add_edge("ch", t, high)` |
   | `p.AddAnalogValue("ch", t, v)`, `AddLinearRamp` | same arguments, snake_case (CaF analogue times were already from the Q-switch) |
   | `p.AddPolynomialRamp("ch", start, stop, final, upper, lower, w1, w2, w3, w4)` | `p.add_polynomial_ramp("ch", start, stop, final, upper=upper, lower=lower, weights=(w1, w2, w3, w4))` |
   | `p.AddChannel("ch")` | `p.add_channel("ch")` only if nothing else sets it |
   | `GetDDSPattern` / `addDDSPattern` | one `add_dds_value` per DDS channel; MOTMaster's amplitude ramp is `amp_slope` |
   | a pulse on a trigger line | drop it (above) |

   Check the DDS channel numbering per script: `0. MOT.cs`'s `MOTFreqDDS0`–`3`
   drive `DDS1`–`4`, MERGE's `MOTFreqDDS1`–`4` the same `DDS1`–`4`.
3. Where MOTMaster silently let a later call overwrite an earlier one at the
   same tick, the builder refuses: keep the value that actually ran and say so
   in a one-line comment (see `CaFMOTSequenced`'s `TCoolSidebandVCO`).
4. CaF: end with `self.hold_before_q_switch(p)` and check every first-ramp
   channel against the pitfall above.
5. Add a matches-script test (below) and a compile test on the real hardware
   file in `tests/data/`.

Worked translations: `rb_tweezer_sequence.py` + `load_tweezers_sequenced.py`
(RbTweezerBasic2026_2), `caf_sequence.py` + `caf_mot_sequenced.py`
(`0. MOT.cs`), `merge_caf_tweezer_sequenced.py` (MERGE.CaFTweezer, linked).
The scripts are in EDMSuite (`RbTweezerMasterScripts/`,
`MoleculeMOTMasterScripts/`); the bay3 plugin says where EDMSuite is.

## Saved-parameter keys

New keys are snake_case. In old MOTMaster names a leading `t` + capital
means "tweezer chamber"; for the new keys:

- Rb experiments' keys take `rb_` (`tMOTShimXccValue` → `rb_mot_shim_x`);
- tweezer-chamber keys in CaF and linked experiments take `t_`
  (`t_mot_coil_switch_off`), and so do their arguments;
- everything else is unprefixed (CaF globals: `BXAOM1att` → `bx_aom_1_att`).

`bin/copy_saved_parameters.py` copies old keys to new ones
(`RB_SAVED_PARAMETERS`) and imports CaF's `globalParameters.json`
(`CAF_GLOBAL_PARAMETERS`, `--caf`). It is a dry run unless given `--apply`
(`dry_run=True` from Python); old keys are never renamed or deleted. Writing
the lab's saved parameters is the user's step: tell them the command, don't
run it. A new saved-backed argument needs its key added to the mapping;
`test_rb_sequence_binds_the_keys_the_copier_writes` checks Rb's.

## Comparing with MOTMaster

`pytweezer/pattern/compare.py` checks a translation against MOTMaster's
`GoCachedRecording` record of the same shot, on the NI cards:

```python
ours = card_buffers(p.split()["Rb Sequencer"], channels, CONFIG["Devices"]["Rb Sequencer"]["trigger_lines"])
theirs = motmaster_buffers(record, channels, analogue_start=0)  # CaF: TCLBlockStart
assert compare_buffers(ours, theirs, channels, ignore=["aoTrigger"]) == []
```

- Get the record by running the MOTMaster original and saving
  `Dataset(rid).motmaster_sequence(point)` as JSON in
  `tests/data/<script>.record.json`; the matches-script tests skip until it
  exists. Recording a shot on the rig is the user's step.
- The test seeds **every** argument from the record's `parameters` with
  `arguments_from_record(parameters, SCRIPT_PARAMETERS)` (argument → script
  parameter; a helper in `tests/test_pattern_experiment.py`), not only the saved-backed ones, so a record made after someone
  edited the script still matches; `test_matches_script_tests_seed_every_pattern_argument`
  keeps the mapping complete.
- `analogue_start`: CaF's analogue record times start at the Q-switch, so pass
  `TCLBlockStart`; before it `motmaster_buffers` holds each channel at its safe
  value or the record's last. `ignore` the trigger lines the script pulsed
  itself. CaF's analogue cards ran `PatternLength` from the Q-switch, past the
  digital end, so their length differs (an expected line).
- The DDS is not compared; its record has no counterpart in the buffers.

Examples: `test_load_tweezers_sequenced_matches_script`,
`test_caf_mot_sequenced_matches_script` in `tests/test_pattern_experiment.py`.

## Trying a pattern without hardware

Build `p` on the real channels as the tests do (the helpers `rb_channels()`
and `caf_channels()` in `tests/test_pattern_experiment.py`, which read
`tests/data/*Hardware.cs`) and look at `p.events()` or
the `card_buffers`; or `run_local(Class, simulate=True)` with the simulated
sequencers and DDS. Running on the cards, the DDS or the rig is always the
user's step, between runs.

Tests: `tests/test_pattern.py` (builder, compilers, compare),
`test_pattern_experiment.py` (run_pattern, translations), `test_sequencer.py`,
`test_spectrum_dds.py`, `test_saved_parameters.py`.
