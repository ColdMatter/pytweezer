# ARTIQ kernels in pytweezer experiments — design

Date: 2026-12-05, revised 2026-12-06. Status: design. The decisions below were
made in conversation; where kernels compile is still open and is settled by
phase 0. Not yet planned.

## Intent

Sinara hardware (a Kasli core device and its EEM cards) is coming to the lab.
At first it handles only the timing-critical parts of a shot: **Rydberg
excitation and microwave pulses**. The NI hardware, through MOTMaster today or
the Python sequencer of draft PR #98, keeps running the rest (loading,
cooling, imaging). ARTIQ may one day control the whole experiment, but that is
possibly years away and does not steer this design.

We want to write ARTIQ kernels as methods of ordinary pytweezer experiments,
as one would in an ARTIQ experiment, and run them shot by shot, with the
Experiment Manager, arguments, scans, saved parameters and measurement files
working as they do for everything else.

Two things are easily confused and only one is in scope:

- **Gateware and firmware**: the Kasli's FPGA bitstream and the runtime on its
  soft CPU, built once for the exact set of EEMs and flashed with
  `artiq_flash`/`artiq_coremgmt`. pytweezer never builds or flashes them. They
  fix which ARTIQ version the host must run, and the device database is
  generated from the same system description.
- **Kernels**: `@kernel` methods, compiled on the host when called and sent over
  Ethernet to the core device's CPU. This design is about kernels.

## Decisions

1. **Kernels are `@kernel` methods of the pytweezer experiment.** They read the
   experiment's arguments directly and call `self.record()`. There is no
   separate kernel file, kernel class or parameter declaration.
2. **No ARTIQ master.** A kernel needs only a `core` attribute: ARTIQ's
   `@kernel` calls `self.core.run(...)`, which compiles and runs it over the
   core device's kernel port. `artiq_run` already works this way, with a
   `DeviceManager` over the device database and no master. The Experiment
   Manager stays the only scheduler; pytweezer's arguments, h5 files and
   applets replace ARTIQ's arguments, datasets and applets. Experiments do not
   subclass `EnvExperiment`/`HasEnvironment`.
3. **The kernel compiles in the same process as the experiment** (the task's
   worker), because ARTIQ compiles a kernel by inspecting the live object it
   belongs to. Which Python that worker runs under is open (see Where kernels
   compile).
4. **The NI pattern triggers the Kasli.** The Kasli never starts the shot in
   this version. Reasons:
   - The Kasli is still the brain *within its window*: once triggered, the
     kernel owns the Rydberg and microwave sequence and can respond to inputs
     (gate a counter, branch on counts, repeat a pulse). Being master would add
     only the choice of when the shot starts; the NI side is prep-and-fire and
     could not follow a decision mid-pattern anyway.
   - The ARTIQ window is late in the shot, after loading and cooling. A trigger
     placed just before it means the two clocks only have to agree over
     milliseconds; with the Kasli starting the shot they would have to agree
     over seconds (tens of µs of drift at 50 ppm) without a shared reference.
   - It fits the existing experiments: the sequence gains one trigger pulse.
   - The Kasli reports when it is armed, so the pattern fires only once the
     kernel is waiting, and a trigger that never arrives ends in a timeout.
     MOTMaster offers no armed signal, so it could not safely be the follower.

   Revisit when the shot start must be synchronised to something external
   (mains, a loading signal) or when ARTIQ takes over most of the shot; then
   the sequencer path gains a way to fire through a kernel
   (`run_pattern(fire=...)`). Nothing here blocks that.
5. **`with self.armed(kernel):` coordinates a shot.** The sequence-running
   calls (`run_motmaster_sequence`, `run_pattern`) know nothing of ARTIQ.

## Goals

- Kernels written in the experiment, like an ARTIQ experiment, using ARTIQ's
  own language and drivers.
- Kernel results (counts, timestamps, ADC traces) recorded like any result.
- The file says what ran: the kernel is in the experiment's source, already
  stored in `/source`; the ARTIQ and gateware versions and the device database
  are recorded too.
- Device reservations give one task at a time the Kasli.
- Experiments that use the Kasli still list, simulate and test on PCs and CI
  without ARTIQ hardware.

## Non-goals

- `artiq_master`, its scheduler, datasets, applets and dashboard as a control
  framework (PR #98's spec already makes "a second control framework …
  ARTIQ" an anti-goal).
- The Kasli starting the shot (decision 4).
- Building or flashing gateware; DRTIO satellites.
- Kernel-side scan loops (one compile per task, points fetched over RPC).
  Revisit only if compile time per shot proves too slow.
- A pytweezer moninj panel. ARTIQ's standalone `aqctl_moninj_proxy` and
  `artiq_coreanalyzer` can be used beside pytweezer; whether to build a panel
  is decided later.

## Anti-goals (would make this a failure even if it "works")

- An experiment that needs a kernel written somewhere other than the
  experiment, or a parameter declared twice.
- A task that hangs because a trigger never arrived. Every wait has a bound.
- A measurement file that doesn't say which gateware/firmware and ARTIQ
  version produced it.
- ARTIQ machinery in sequence-running code (`run_motmaster_sequence`,
  `run_pattern`).

## Constraints

What is checked was read from ARTIQ's `release-9` and `master` branches and
the NAC3 repository on 2026-12-06.

- **Versions.** ARTIQ-9 is the current stable release and uses the legacy
  compiler. ARTIQ-10, which brings the new compiler NAC3, is unreleased (beta
  channel only). M-Labs support the beta, stable and legacy releases; ARTIQ-9
  becomes legacy when 10 is released and unsupported at 11. The host's ARTIQ
  version must match the Kasli's gateware/firmware.
- **ARTIQ-9's compiler** is pure Python on an unpinned, stock llvmlite (its Nix
  build uses nixpkgs' llvmlite) plus an external `ld.lld` (lld 20 in its
  flake), targeting `riscv32-unknown-linux`. ARTIQ is not on PyPI; M-Labs
  support installing it only through Nix (Linux) or MSYS2 (Windows). ARTIQ-9
  supports Python 3.11–3.13, the same range as pytweezer.
- **numba is no obstacle.** pytweezer's code never uses numba; it is listed
  because pylablib's Thorlabs camera module imports it. It locks llvmlite
  0.50.0 (LLVM 22), which in pytweezer's venv creates a `riscv32` target
  machine. *Unverified:* an actual kernel compiled with it running correctly
  on the Kasli (M-Labs test against nixpkgs' llvmlite and lld 20), and the
  Windows llvmlite wheel.
- **NAC3** is a compiled Rust extension (`nac3artiq`, pyo3, built per Python
  version), distributed through Nix and MSYS2. M-Labs' FAQ expects it to
  compile 6–30× faster than the legacy compiler.
- **Kernel attributes are constants.** A kernel reads the values of host
  attributes when it compiles. New argument values for a point mean a new
  compile, which happens anyway: ARTIQ compiles on every call of a `@kernel`
  method.
- **The core device runs one kernel connection at a time.** Reservations
  protect queued tasks; a notebook's `run_local()` is not covered, as for every
  other device.
- **Trigger latency.** A kernel waiting on a TTL input learns of the edge a few
  microseconds after it happened. Outputs can be timed relative to the edge's
  exact timestamp, but not earlier than that latency after it.
- **Cross-system timing** through a trigger is good only to MOTMaster's 10 µs
  tick. Any channel whose timing matters relative to the Rydberg or microwave
  pulses (e.g. tweezer gating during excitation) belongs on the Kasli.

## Where kernels compile (open; settled by phase 0)

The experiment code is the same either way.

- **A. ARTIQ in pytweezer's venv.** ARTIQ-9 from its git tag via uv, without
  the dependencies only its GUI and master need, plus `ld.lld` on every PC
  that runs tasks or notebooks using the Kasli. No new processes. CI can
  compile every kernel without hardware (ARTIQ has a dummy kernel
  connection). For ARTIQ-10, NAC3 must be built for python.org Python on
  Windows, which M-Labs don't support and nobody has tried here.
- **B. Workers for Kasli tasks run under ARTIQ's own Python.** The Experiment
  Manager starts a fresh worker per task already; for a task reserving the
  Kasli it would start it with ARTIQ's MSYS2/Nix interpreter. Supported ARTIQ
  installs for 9 and 10. That environment must also hold the worker's own
  dependencies (at least numpy, scipy, h5py, pydantic, pyzmq, sipyco;
  unchecked which exist as MSYS2 packages), and an experiment importing
  anything missing there cannot use the Kasli. The GUI and the manager's
  catalogue still import experiment modules in pytweezer's Python, so
  experiments import the kernel language through a pytweezer module that
  re-exports ARTIQ's names where ARTIQ is installed and stand-ins elsewhere
  (`from pytweezer.experiment.artiq import kernel, delay, parallel`). The
  names must stay exactly `kernel` etc.: ARTIQ's import cache needs the
  decorators in the module's global namespace.

Phase 0 decides: if a kernel compiled in pytweezer's venv runs correctly on
the Kasli, A for ARTIQ-9; then A continues into ARTIQ-10 only if NAC3 builds
for python.org Python on Windows, otherwise B at that move.

## Design

### What an experiment looks like

```python
from pytweezer.experiment import Number
from pytweezer.experiment.artiq import ArtiqDevice, delay, kernel, parallel


class RydbergAfterLoad(LoadTweezers):
    rydberg_aom = ArtiqDevice("rydberg_aom")   # device database names (aliases)
    pmt = ArtiqDevice("pmt_counter")
    rydberg_delay = Number(50e-6, unit="us", scale=1e-6)
    rydberg_duration = Number(1e-6, unit="us", scale=1e-6)

    def run_point(self):
        mark = self.hamcam.start_shot({"rid": self.rid})
        with self.armed(self.rydberg):
            self.run_motmaster_sequence()        # the sequence pulses the Kasli's trigger input
        self.record("image", self.hamcam.wait_frames(mark, 1)[0])

    @kernel
    def rydberg(self):
        self.wait_for_trigger()
        delay(self.rydberg_delay)
        with parallel:
            self.pmt.gate_rising(self.rydberg_duration)
            self.rydberg_aom.pulse(self.rydberg_duration)
        self.record("rydberg_counts", self.pmt.fetch_count())
```

- **Arguments are ordinary pytweezer arguments.** Scanning, saved parameters
  and the form work unchanged; kernels read them as compile-time constants.
- **`ArtiqDevice(name)`** declares a device from the device database. Declaring
  any reserves the Kasli (one CONFIG entry; below). In `prepare()` the
  framework builds a `DeviceManager` over the device database and sets
  `self.core` and each declared device; it closes them after `finish()`, also
  after a failure.
- A standalone experiment (no NI pattern) may make `run_point` itself a
  `@kernel`.
- An experiment may have several kernels (e.g. one for Rydberg excitation and
  one for a microwave sequence); one runs per `armed` block.

### The Kasli in CONFIG

One `CONFIG["Devices"]` entry, `"Kasli"`, holding the device database's path,
the core device address (also in the device database) and the trigger input's
device-database name. It is what a task reserves and what reservations show.
It has no server process: the worker talks to the Kasli itself. How a device
entry without a process appears in the Devices tab and Device Status is left
to the builder.

### `armed`

`with self.armed(kernel):`

- on entry, runs the kernel in a background thread and waits until the kernel
  reports it is waiting for its trigger (the first thing `wait_for_trigger()`
  does is an RPC saying so). The wait allows for compile time and fails with a
  clear message if the report never comes;
- on exit, waits for the kernel to finish and re-raises its exception (an RTIO
  underflow, no trigger within the timeout) with ARTIQ's kernel backtrace;
- if the block raises, ends the kernel rather than leaving it waiting.

It works around `run_motmaster_sequence()` today and around PR #98's
`run_pattern()` later, where the compiler places the Kasli's trigger pulse
like the DDS's.

### Kernel helpers

On the base the framework provides (a mixin of `Experiment`):

- `wait_for_trigger()` (kernel): waits for a rising edge on the trigger input
  within `artiq_trigger_timeout_s`, raising if none comes, and sets the
  timeline to the edge. The first output must come at least the trigger
  latency after it. On the sequencer path it can instead set the timeline to
  the pattern's `time_zero`. Calling it again waits for a later edge and
  re-anchors the timeline.
- `record(name, value)`: the experiment's own `record()`, marked as an async
  RPC so calling it from a kernel doesn't stall the timeline.

### Getting data out

- From a kernel, data reaches the host through RPCs (`self.record(...)`),
  through attributes written back when the kernel ends, or as a scalar return
  value. Lists and arrays go through RPCs: a kernel must not return ones it
  created.
- Kernel lists are fixed-size: preallocate (e.g. a Sampler trace of
  `n_samples × 8`) and send it with one `record` per shot, not one per sample.
- A sampling loop is limited by the Kasli's CPU: too short an interval
  underflows. The fastest reliable rate is measured on the rig.
- Record raw ADC values and the gain; conversion to volts is a function in
  `analysis/`.

### Compile cost

ARTIQ compiles every call. The first version caches compiled kernels by the
values of the attributes they read within a task (repetitions, revisited
points), using the compiler's precompile support. Each point records
`artiq_compile_s`, which decides whether anything more is needed.

### Recording

- The kernel is part of the experiment's module, so `/source` already holds
  it.
- Constants: ARTIQ version, the core device's gateware/firmware identifier,
  the device database's source and hash.
- Per point: `artiq_compile_s` and whatever kernels record.

### Failure and abort

- Any kernel exception fails the task with ARTIQ's message and kernel
  backtrace.
- `artiq_trigger_timeout_s` bounds every wait for a trigger.
- *Unverified:* that the core device ends a running kernel when the host's
  connection closes; until checked, the trigger timeout is the guaranteed
  bound, including after a worker is killed mid-shot.

### Simulation and tests

- On a simulating PC there is no Kasli. Kernels run as plain Python with
  simulated devices and time, using ARTIQ's `artiq.sim` (present in ARTIQ-9
  and on master) where ARTIQ is installed, and the stand-ins otherwise.
- CI: the `armed` ordering and failure handling, reservations, recording and
  reading back. With option A, also compiling every kernel in
  `pytweezer/experiments/` without hardware.

## Phases

0. **Decide where kernels compile.** On a lab PC, with the user's go-ahead:
   compile and run a pulse kernel on the Kasli from pytweezer's venv (ARTIQ-9);
   try building `nac3artiq` for pytweezer's Python 3.11 on Windows; check
   which of the worker's dependencies MSYS2 packages.
1. **Standalone kernels**: `ArtiqDevice`, the Kasli CONFIG entry, the
   `DeviceManager` set-up, `record` from kernels, recording, simulation, and a
   new skill for writing kernels (to be agreed). On the rig: a TTL pulse on a
   scope.
2. **MOTMaster triggers the Kasli**: `armed`, `wait_for_trigger`. On the rig:
   the trigger latency and the delay from a MOTMaster tick to a kernel output.
3. **Sequencer path**, once PR #98 has merged: `armed` around `run_pattern()`,
   with the compiler placing the Kasli's trigger.

## Verification on the rig

Between runs and with the user's go-ahead: a kernel's TTL pulse on a scope,
standalone and triggered by a MOTMaster line; the minimum delay after the
trigger that does not underflow; compile time per shot for a realistic
Rydberg or microwave kernel; Sampler rates if one is fitted; whether closing
the host connection ends a waiting kernel.

## Open questions

1. Which PC talks to the Kasli? With A or B, every PC whose workers or
   notebooks use it needs a route to it (PH-BEAST at least).
2. Which ARTIQ version will the gateware be built for? ARTIQ-9 is stable now;
   ARTIQ-10 is beta.
3. Which EEMs are coming for the Rydberg and microwave work (DDS for the AOMs
   and microwave source, TTL, Sampler)?
4. Which NI line will trigger the Kasli, and on which Kasli TTL input?
5. Does the core device end a running kernel when its host connection closes?
6. A pytweezer moninj panel, or ARTIQ's own tools beside pytweezer?
