# Python pattern sequencer — design

## Intent

Move the building and firing of hardware-timed NI patterns from MOTMaster (C#,
EDMSuite) into pytweezer, so the experiment's control is in Python end to end.
pytweezer already does MOTMaster's other jobs (saving, parameters, scans,
cameras); only pattern building and firing are to come across.

The pattern should feel like part of the experiment, not a separate script the
experiment calls: an `Experiment` defines its own pattern in a `pattern()`
method, using the same calls a MOTMaster script uses, so someone who knows
MOTMaster can write one straight away.

This document is the result of an investigation; nothing is built yet. If it is
taken forward, it is built and tested on the `python-pattern-sequencer` branch.

## Goals

- An experiment writes its pattern in a `pattern(self, p)` method. `p` offers
  MOTMaster's calls in 10 µs ticks, under their names in Python style:
  `pulse`, `down_pulse`, `add_edge`, `add_analog_value`, `add_linear_ramp`,
  plus `pattern_length`. The whole thing is idiomatic Python (snake_case
  methods, attributes and arguments).
- MOTMaster's quirks are tidied: every call takes its arguments in the same
  order (channel, then times, then values), and calls may come in any order;
  the compiler sorts them by time.
- Times are written from the experiment's own time zero (for the molecules,
  the Q-switch), with events before it at negative times, whenever the
  hardware actually starts.
- The CaF Spectrum DDS is a pytweezer device of its own, with a Python driver;
  its events are written in the same `pattern()` as the NI channels.
- Both experiments, Rb and CaF, are in scope, and so are patterns spanning
  both.
- **One pattern.** Digital and analogue calls go to the same builder; the
  compiler works out, from the PC's MOTMaster hardware file, which card and
  kind each alias is.
- Script parameters become ordinary experiment arguments (`self.tof`), so
  scanning, saved parameters and the Experiments form work as for any other
  argument.
- Fire the compiled pattern on the cards with the same clocking and triggering
  MOTMaster uses today, so a translated script produces the same output.
- A pattern spanning the CaF and Rb PCs (today's linked mode) is one
  `pattern()` using both machines' aliases.
- What ran is recorded in the measurement file.
- Errors (a bad alias, an event past the end of the pattern, a card error)
  raise in the experiment, never a dialog on a lab PC.

## Non-goals

- MOTMaster's saving (zips, `ExternalFilesPath`, ToF files), its GUI, pattern
  viewer and parameter window.
- MOTMaster's dead paths: camera/ImageMaster, static analogue boards,
  calibrations, the "integrated" 6229-type pattern generator, `AddAnalogPulse`,
  `GetValue`. (`AddPolynomialRamp` is not dead: CaF's MOT-loading snippet
  uses it for the slowing chirp.)
- Running C# scripts. Scripts are translated by hand when the experiment that
  uses them is moved over; there is no interpreter or automatic converter.
- Changing the physical wiring as part of the first version.
- Replacing pycaf's use of MOTMaster from the CaF notebooks (see Transition).
- A watchdog that makes the outputs safe if the sequencer process dies
  mid-shot. CaF has one for MOTMaster (`MOTMasterWatchdog`); something like it
  is needed for the sequencer, but it is a separate piece of work.

## Anti-goals

- A new sequence language users have to learn. If a MOTMaster user has to look
  up how to do something MOTMaster already did, beyond its name in Python
  style, the design has failed.
- A second control framework (labscript's BLACS/runmanager, ARTIQ) alongside
  pytweezer's Experiment Manager.
- A translated script that runs but does not produce the same output as the
  C# one.

## Constraints: what the hardware and MOTMaster do today

Read from EDMSuite at `feature/linked-motmaster` (b8527bef, as on ph-bonesaw)
and confirmed by a read-only NI-DAQmx query on both PCs.

| | Rb (IC-CZC221CCHS) | CaF (ph-bonesaw) |
|---|---|---|
| Digital | PXIe-6535 `PXI1Slot5`, 32 lines | PXIe-6535 `PXI1Slot4` (master), PCI-6534 `Dev1` (slave) |
| Analogue | PXIe-6738 `PXI1Slot4` | PXIe-6738 `PXI1Slot2`, `PXI1Slot7` |
| Clock | 100 kHz everywhere (MOTMaster default, not overridden) | same |
| Digital sync | one card | master exports its sample clock on PFI4; slave clocked from `/Dev1/PFI2`, started by a `slavePatternCardTrigger` pulse at tick 0 (wired to `/Dev1/PFI6`) |
| Analogue sync | own onboard clock, started by `PXI1Slot5/do/StartTrigger` | each card on its own onboard clock, started on its PFI4 by a pulse the **script places** (`aoPatternTrigger` / `DDS_Analog_Trg`) |
| Linked mode | secondary, armed on `PXI1Slot5/PFI5` | primary, fires `rbTrigger` (port 1 line 6) |
| Extras | — | Spectrum DDS armed before each shot; coils (`MOTCoilsCurrent`, `transferCoils`, `TweezerCoils`) to 0 V after each run |

How the cards are clocked is fixed by the hardware and the wiring, not by this
design. Analogue and digital share a start trigger but not a sample clock
today. `RbTweezerHardware.cs` has an external analogue clock line
(`AOClockLine`) commented out, so a shared clock was tried or considered and
dropped; why is unknown. Per shot MOTMaster configures every task, writes dense
buffers (one `uint32` per tick per digital card, one `double` per channel per
tick per analogue card), starts the slaves and analogue cards, starts the
master, waits for it to finish and disposes every task.

Aliases do not clash between the two hardware files (131 CaF, 32 Rb), so one
pattern can name both machines' channels without qualification.

MOTMaster's builders today (`DAQ/PatternBuilder32*.cs`,
`DAQ/AnalogPatternBuilder*.cs`), which a translation starts from:

- `AddEdge(name, t, sense)`. `Pulse(start, delay, duration, name)` puts a
  rising edge at `start + delay` and a falling edge at
  `start + delay + duration`, and returns `delay + duration` (no script uses
  the return value); `DownPulse` is the inverse. The channel comes **last**
  here and first everywhere else. `delay` is 0 in 822 of the ~900 `Pulse`
  calls in the Rb scripts.
- Edges on a channel must be added in increasing time order
  (`TimeOrderException`), and an edge that sets a line to the state it is
  already in fails at build ("Edge conflict").
- Analogue channels start at 0 V and hold their last value.
  `AddAnalogValue(name, t, v)` overwrites any value at `t`.
  `AddLinearRamp(name, start, steps, final)` writes every tick of the ramp,
  starting from the value held at `start` **at the moment of the call**, so a
  value added afterwards at an earlier time does not change the ramp.
  Analogue channels must be declared with `AddChannel`.
- `PatternLength` is in ticks; an event past it is an error.

## Approaches

1. **Straight port.** A `MOTMasterScript`-like class with `GetDigitalPattern`
   and `GetAnalogPattern`, separate builders, today's triggering. Least change
   for users, but keeps the digital/analogue split and the CaF quirk that
   analogue time zero sits wherever the script fires the trigger pulse.
2. **MOTMaster's calls on one builder, compiled per card** *(chosen)*. One
   builder; the compiler sorts aliases by card and PC and writes each card's
   buffer at that card's own rate and start offset, with clocking and
   triggering read from configuration (today's, to begin with). The pattern is
   a method of the experiment.
3. **Option 2 with sparse (change-only) clocking**, as labscript does. Much
   smaller buffers, but a harder compiler and per-card checks of variable-clock
   support. Held in reserve in case dense 100 kHz buffers prove too slow.

labscript was considered as a library and rejected: it is built around its own
runner (BLACS) and front end, which duplicate pytweezer's Experiment Manager,
and it would replace MOTMaster's calls with a different API. A decorator in the
style of ARTIQ's `@kernel` was rejected in favour of a plain method: `@kernel`
exists because that code is compiled for another processor and restricted to a
Python subset, whereas `pattern()` is ordinary Python producing an event list.

## Design

### What an experiment looks like

```python
class TofImaging(LoadTweezers):
    rb = Device("Rb Sequencer")
    tof = Integer(100, unit="ms/100")
    exposure = Integer(5, unit="ms/100")
    cmot_current = Number(saved="cmot_current")

    def run_point(self):
        mark = self.hamcam.start_shot({"rid": self.rid})
        self.run_pattern()
        self.record("image", self.hamcam.wait_frames(mark, 1)[0])

    def pattern(self, p):
        p.pattern_length = 50000
        self.load_mot(p)                         # shared stage, from the base class
        p.add_linear_ramp("tMOTcc", self.compression_start, 200, self.cmot_current)
        p.pulse("tHamCamTrig", self.img_start + self.tof, self.exposure)
```

- `pattern(self, p)` is called by `run_pattern()` once per shot, with the
  point's argument values already set, so it can read any argument or
  attribute. Variants of one pattern (a background shot, today's
  `run_motmaster_sequence(BackgroundDrop=0)`) are an argument overridden for
  one shot: `run_pattern(background_drop=False)` sets that argument for this
  shot only, and the record shows the value used.
- Shared stages are methods on a base experiment (`load_mot(p)` above), as the
  CaF snippet classes (`LoadMoleculeMOT*`) and the common Rb loading block are
  today.
- There are no script parameters any more, only experiment arguments (see
  Arguments and saved parameters).
- `Device("<CONFIG name>")` declares the sequencer (and the DDS) like any
  other device, so it is reserved for the task. A pattern using aliases from a PC
  whose sequencer the experiment does not declare is an error.
- Calls on `p` are MOTMaster's, renamed to Python style (`AddLinearRamp` →
  `add_linear_ramp`), so the body still reads like the C# it replaces.

**Which analogue channels a shot drives.** In MOTMaster an analogue card's
task holds exactly the channels the script declared with `AddChannel`: a
declared channel with no events is held at 0 V for the whole shot, and an
undeclared one is not touched and keeps its static value. Scripts rely on
both. 34 of 64 Rb scripts declare channels they never set
(`RbTweezerBasic2026_2`: `tD1SidebandControl`, `tRbD1VCO`, `tRbD1VVA`), and
the Wavemeter Lock's servo output `tRbD1Lock` is on the Rb pattern card and
must never be driven. So a shot drives a channel if it has an event **or** was
named with `add_channel`, which keeps its MOTMaster meaning: hold at 0 V unless
set. Every other channel on the card is left alone. *(My call: it reproduces
MOTMaster's output exactly and removes only the need to `add_channel` a channel
the pattern sets.)*

### Arguments and saved parameters

Today saved parameters partly patch over MOTMaster: values written over a
script's own parameters (`MotMaster(saved=...)`). With the pattern inside the
experiment that split goes, and the model is:

- Everything a pattern depends on is an **experiment argument**, with a
  default.
- An argument's default may come from a **saved parameter**, which acts as a
  global default shared by every experiment that uses it:
  `t_image_cool = Integer(saved="t_image_cool")`. Several experiments can
  have a `t_image_cool` argument, all defaulting to the one saved value.
- An experiment that wants something else declares the argument with its own
  default (`t_image_cool = Integer(250)`), and a value set in the form, or
  scanned, beats either default.

This is what saved-backed arguments (`saved="<key>"`,
`pytweezer/experiment/arguments.py`) already do, so no new mechanism is
needed; `MotMaster(saved=...)` and its bindings go.

Arguments and saved parameters take Python names (`t_image_cool`), not
MOTMaster's (`tImgCoolVCO`); the old name of each is recorded once, where it
is imported. The Rb saved parameters already named after MOTMaster parameters
are renamed the same way.

**CaF's shared parameters** (98 values in four groups in MOTMaster's
`globalParameters.json`, loaded by `LoadGlobalParameters()` in 37 scripts) are
imported once into saved parameters, and the CaF base experiment declares them
as saved-backed arguments. After that the file is not read or kept in step:
MOTMaster is being retired, so drift from it does not matter.

### The calls on `p`

Every call takes the channel first, then times (ticks), then values:

| Call | Does | Change from MOTMaster, beyond the name |
|---|---|---|
| `add_edge(channel, t, high)` | line high or low from `t` | none |
| `pulse(channel, start, duration)` | high from `start` for `duration` | channel first; `delay` dropped (add it to `start`); returns nothing |
| `down_pulse(channel, start, duration)` | low from `start` for `duration` | as `pulse` |
| `add_analog_value(channel, t, volts)` | hold `volts` from `t` | none |
| `add_linear_ramp(channel, start, steps, final)` | ramp from the value held at `start` to `final` over `steps` ticks | start value taken after all calls are placed |
| `add_polynomial_ramp(channel, start, stop, final, *, upper, lower, weights)` | MOTMaster's polynomial ramp, clamped to `upper`/`lower` (the CaF slowing chirp) | keyword arguments for the clamps and the four weights |
| `switch_off_at_end_of_pattern(channel)`, `switch_all_off_at_end_of_pattern()` | 0 V on the last tick | none |

Dropping `delay` and the return value is my call. In Rb scripts `delay` is
almost always 0; in CaF scripts it carries the time zero
(`p.Pulse(patternStartBeforeQ, t_after_Q, ...)`), which `time_zero` now does
for every call (below).

### Time zero

The molecules convention is that t = 0 is when the Q-switch fires, with the
pre-Q-switch part of the shot at negative times. MOTMaster reproduces it by
hand: digital calls pass `patternStartBeforeQ` (`TCLBlockStart`) as `start`
and the time after the Q-switch as `delay`, and the analogue cards and DDS are
triggered at that moment, so their times are relative to it.

The builder does this itself. `p.time_zero` is the number of ticks from the
hardware's start to t = 0, default 0. Every time passed to `p` is relative to
t = 0, from `-time_zero` upwards. The CaF base experiment sets
`p.time_zero = self.tcl_block_start`, so a CaF pattern reads in the times people
already use. Rb leaves it at 0, so Rb times are as today. `pattern_length`
keeps its MOTMaster meaning: ticks from the hardware's start.

The physical triggers do not have to fire at t = 0 any more. Every card and
the DDS are started at the hardware's start, and the compiler shifts each
device's events by `time_zero`, so what is written as t = 0 happens at the same
moment on every device. *(The name `time_zero` is my call.)*

**Order does not matter.** Calls only record events; the compiler sorts each
channel's events by time before building anything. So a ramp starts from the
value held at its start tick once every call is in, whichever order they were
made in, and a shared stage can add events before or after the experiment's
own. What is an error is decided on the sorted events, with the channel and
both ticks in the message:

- two events on one channel at the same tick (two edges, two values, or a value
  inside a ramp);
- an edge that sets a line to the state it is already in (kept from MOTMaster:
  it catches a `pulse` overlapping another on the same line);
- an event past `pattern_length`, or an alias not in the PC's hardware file, or
  a digital call on an analogue alias and vice versa.

A `pulse` translated without reordering its arguments
(`p.pulse(t, 0, d, "tHamCamTrig")`) fails at once, since the channel must be a
string alias.

### From `pattern()` to the cards

1. **Build (experiment worker, on the server PC).** `p` collects a sparse list
   of events: `(tick, alias, kind, value)` for edges and set points, and
   `(start, steps, alias, final)` for ramps. It checks aliases against the
   hardware files, MOTMaster's digital rule (no edge to the current state) and
   `pattern_length`, so mistakes raise here, before anything is sent.
2. **Send.** The events for each PC go over pytweezer's usual TCP RPC to that
   PC's sequencer device. They are small (thousands of events); dense buffers
   are never sent (a long CaF shot's analogue buffers are tens of MB).
3. **Compile (sequencer device, on the card PC).** Turn the events into dense
   per-card buffers with numpy: one `uint32` word per tick per digital card;
   one value per channel per tick per analogue card, holding values between
   events and filling ramps. Each card's buffer is shifted by its start offset
   (see Clocking).
4. **Fire.** Configure finite tasks with `nidaqmx`, write the buffers, start
   every slave and triggered card, start the master, wait for it to finish,
   release the tasks, then apply the safe state. The RPC call returns when the
   shot is over, as `Go` does today.

### Clocking and triggering

Each PC's sequencer configuration says, per card, where its sample clock and
start trigger come from, using MOTMaster's `Info` keys from the hardware file
where they exist (`PGClockLine`, `PGTriggerLine`, `AOPatternTrigger`,
`AOClockLine`, the analogue boards' trigger lines) and pytweezer CONFIG for
anything else. The first version reproduces today's arrangement exactly.

One difference is deliberate: **a trigger pulse a card or the DDS needs is
placed by the compiler, not the script.** On CaF the analogue cards and the
DDS start on `DDS_Analog_Trg` / `aoPatternTrigger`, which scripts fire at the
Q-switch, and the slave digital card on `slavePatternCardTrigger`. In the new
design the configuration names the line that triggers each device, and the
compiler puts that pulse at the hardware's start (master tick 0) and writes
each device's buffer or step list from there, so every time in `pattern()` is
on the one time base set by `time_zero`.

One consequence on CaF: the analogue cards now run from the hardware's start,
not from the Q-switch, so in the pre-Q-switch stretch every channel the shot
drives holds 0 V (or what the pattern sets there). Under MOTMaster those
channels kept whatever static value they had until the Q-switch trigger. A
translation that needs the old pre-Q-switch value sets it explicitly at
`-time_zero`.

The first version reproduces MOTMaster's timing, latencies included (CaF's
slave digital card starts a tick or so after the master because it is
triggered by a pulse at master tick 0). It does not correct for them, so its
buffers can be compared directly with MOTMaster's. *(My call.)*

A shared sample clock, or locking the PXI cards to the chassis reference clock
(PXI_Clk10 / PXIe_Clk100), would remove analogue-to-digital drift. Neither is
assumed: whether each card can export or accept these is a hardware question,
to be checked per PC before anyone changes the configuration.

### The sequencer device

MOTMaster is a C# interface to a PC's NI hardware; the sequencer is its Python
replacement, a new device per card PC, in CONFIG like any other device
(`"Rb Sequencer"` on IC-CZC221CCHS, `"CaF Sequencer"` on ph-bonesaw), with a
simulated class that compiles but does not touch hardware. On the new path
there is no MOTMaster device: an experiment talks to the sequencer, and the
sequencer to the cards.

It is not built on the `NI Cards` device (`pytweezer/drivers/ni_cards.py`),
which exists to set and read individual channels alongside MOTMaster and was
not designed to run patterns. Its code is a starting point:
`pytweezer/drivers/ni_hardware_file.py` already parses the hardware file's
boards, aliases, pattern boards and analogue safe states, and `ni_cards.py`
already opens these cards with `nidaqmx`.

The NI Cards tab holds a PC's pattern boards while MOTMaster runs, so a static
write never lands mid-shot. It must do the same while the sequencer runs a
pattern; how the sequencer tells it is left to the builder.

### The Spectrum DDS

The CaF DDS (Spectrum M4i.9622: four RF outputs, one external trigger per
shot, then stepped by its own timer) becomes a pytweezer device of its own,
`"CaF DDS"` on ph-bonesaw, with a Python driver. It is not part of the
sequencer.

The driver reuses the Python prototype EDMSuite already has, written to prove
the command sequence before the C# driver was built: `dds_python/spectrum_dds.py`
(`DDSCard`: checked low-level `spcm_core` calls, the four-channel routing,
the core amplitude clamp) and `dds_python/pattern.py` (`Pattern`,
`ChannelState`, `Event`, `compile_to_card`: the twin of the C# `DDSPattern` /
`DDSPatternCompiler`, in SI units). It stays on the low-level `spcm_core` API,
as EDMSuite's bench notes advise, because that mirrors the C API the C# driver
uses. The C# driver (`SpectrumDDS/`) was finished after the prototype, so
whatever it added must be carried over too; the builder diffs the two. The
EDMSuite `spectrum-dds` skill lists what has to hold: the forced
core-to-channel routing, the timing model (block k carries the timer for the
wait before event k+1), the priming `FORCETRIGGER`, `WaitUntilArmed`,
end-of-shot detection by `TRG_COUNT`, and the nine places the card contradicts
its manual. Only one process can hold the card, so the device also takes over
`SpectrumDDSController`'s manual tone setting; a GUI for that is later work.

DDS events go in the same `pattern()`:

| Call | Does |
|---|---|
| `add_dds_value(channel, t, freq, amp, freq_slope=0, amp_slope=0)` | from `t`, the channel (`DDS1`…`DDS4`) runs at `freq`/`amp`, changing at the given slopes until its next event |

The compiler gathers the four channels' events, makes one card step for each
tick that has any event (a channel without one keeps its values), turns the
gaps between steps into timer intervals, and checks the step count and the
card's limits before anything is sent. MOTMaster scripts set all four channels
at once through a script-level `addDDSPattern` helper; a base experiment can
keep such a helper on top of `add_dds_value`. *(The call's name and units are
my call: MOTMaster has no DDS API of its own to match.)*

### Firing several devices

A pattern may use any of the sequencers and the DDS. `run_pattern()` in the
experiment worker coordinates them:

1. splits the events by device and sends each its share;
2. arms every device that waits on a trigger (the DDS, a linked Rb sequencer:
   its tasks start, waiting on its trigger line, today `PXI1Slot5/PFI5`) and
   waits for each to report armed;
3. fires the master sequencer (CaF's, when CaF takes part), whose pattern
   includes every trigger pulse the others wait on (`DDS_Analog_Trg`,
   `rbTrigger`), added by the compiler;
4. waits for every device to finish.

The experiment declares every device its pattern uses.

`SecondaryTriggerDelay` becomes a configuration value (the fixed cable and
card latency between the two PCs), not a script parameter: the pattern's times
are on one time base and the compiler subtracts the delay when placing Rb's
events. *(My call: today it is a script parameter.)*

### Caching

Repeated shots must stay fast, as MOTMaster's `GoCached` keeps them today.
MOTMaster's cache skips recompiling the C# script (about 0.16 s a shot); the
new path has no such step, since `pattern()` is ordinary Python. Its costs are
on the card PC: filling dense buffers, configuring the DAQmx tasks, writing
the buffers, and queuing the DDS steps.

- Each sequencer caches the buffers it compiled, keyed by the sha256 of the
  share it was sent (every event, `pattern_length`, `time_zero`, the trigger
  lines and whether it runs as a secondary), least recently used first out,
  bounded by `cache_bytes` in its CONFIG (default 512 MB). A scan of 20 points
  with 10 repetitions compiles 20 times, not 200, whichever way it repeats, as
  long as the 20 patterns fit.
- The DDS device caches its compiled steps the same way; it still queues them
  every shot, since the card consumes its queue.
- A share that differs in anything never hits another share's entry: the key
  is the whole share, never a summary of it.
- Each stage of a shot is timed and logged. Keeping tasks configured and
  written between identical shots, and only restarting them, is a later step
  taken only if those timings show writing dominates: it would hold the
  boards against the NI Cards tab between shots and conflict with setting the
  safe state.

*(Design of the cache is my call; that repeated shots must be fast is the
user's.)*

### Recording

The event list `pattern()` produced, plus each card's clock rate, start offset
and the hardware file's hash, goes into the measurement file. It replaces the
MOTMaster sequence record (`/motmaster`, `Dataset.motmaster_sequence`) for
experiments on the new path. `pattern()`'s source can be recorded too, as
MOTMaster records the script text; experiments are already versioned with the
code.

### Safe state and end of pattern

After every shot the sequencer sets the hardware file's
`DAQMxAnalogSafeState` aliases to their safe values, as MOTMaster does on CaF.
Digital lines and other analogue channels end at whatever the pattern left
them at, as today; `switch_off_at_end_of_pattern` /
`switch_all_off_at_end_of_pattern` do what MOTMaster's
`SwitchOffAtEndOfPattern` / `SwitchAllOffAtEndOfPattern` do.

## Transition

- The sequencer replaces MOTMaster; it does not run beside it as an equal.
  While it is being tested on the branch, MOTMaster and the sequencer take
  turns on a PC's cards, swapped by hand between runs. MOTMaster releases its
  tasks after each run, so the cards should be free between runs.
  *Unverified:* that nothing MOTMaster holds between runs blocks `nidaqmx`
  from opening them.
- Experiments are translated one at a time, from `MotMasterExperiment` with a
  script to `pattern()`.
- Rb first: two cards, no DDS, one PC, and most pytweezer experiments. CaF
  follows, then patterns spanning both PCs.
- CaF needs the DDS device before any CaF experiment can move, since 37 of
  its scripts use `GetDDSPattern`. The DDS device and `SpectrumDDSController`
  cannot both hold the card, so during testing they take turns like MOTMaster
  and the sequencer.
- CaF experiments reach the wavemeter lock through the MOTMaster device today
  (`MotMasterInterface.ramp_laser_set_point_wml`); on the new path that is a
  small `CaF Wavemeter Lock` device over the same remoting URL.
- MOTMaster is retired once the move is done. CaF notebooks drive MOTMaster
  through pycaf and are not moved by this work, so they need a path of their
  own before MOTMaster goes; until then nothing keeps their parameters in step
  with pytweezer's.

## Verification

- **Against MOTMaster, without hardware.** MOTMaster's `GoCachedRecording`
  records every event of a run. For each translated script, compile the
  Python pattern and compare its per-card buffers with those built from
  MOTMaster's record for the same parameters, on hardware time (MOTMaster's
  CaF analogue and DDS times start at the Q-switch trigger, the new ones at
  the hardware's start). This is the main check that a translation is
  faithful. `GoCachedRecording` is on EDMSuite's unmerged
  `motmaster-sequence-recording` branch, not at b8527bef, and some scripts
  pytweezer runs (e.g. `RbTweezerBasic2026_multiple_images`) are only on the
  lab PCs; check what each PC's MOTMaster has, read-only, before planning
  this step.
- **Compiler tests** in `tests/` (pure numpy, run on CI): edge and ramp
  semantics, the no-redundant-edge rule, hold between events, start offsets,
  trigger-pulse placement, splitting a two-PC pattern.
- **On the rig**, between runs and with the user's go-ahead: one TTL and one
  analogue channel on a scope, run through MOTMaster and then through the
  sequencer, compared; then a real experiment on each path.

## Left to the builder

- The event-list and record format, and the RPC calls on the sequencer.
- How the sequencer tells NI Cards it is running a pattern.
- Buffer writing details (scaled `float64` against raw `int16` writes for the
  6738) if 100 kHz dense writes are slow; measure first.
- Which existing experiments to translate first, on Rb.

## Open questions

- Can the PXIe-6535 and PXIe-6738 share a sample clock or the chassis reference
  clock on each PC, and why was `AOClockLine` commented out on Rb?
- What is the measured `SecondaryTriggerDelay` in today's linked runs, and is it
  fixed?
- Does the PCI-6534 slave on CaF need anything beyond its current PFI cabling?
