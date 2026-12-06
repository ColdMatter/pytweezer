# ARTIQ kernels in pytweezer experiments — design

Date: 2026-12-05. Status: design. ARTIQ running as a process pytweezer
launches, outside pytweezer's environment, was agreed in conversation, but the
reasons first given for it were wrong and it is being reconsidered: see Why a
separate process. The open questions at the end are unanswered. Not yet
planned.

## Intent

Sinara hardware (a Kasli core device and its EEM cards) is coming to the lab.
We want experiments to run ARTIQ kernels on it, shot by shot, alongside the
NI patterns that MOTMaster (today) or the Python sequencer (draft PR #98)
fires, with the Experiment Manager, saved parameters, scans and measurement
files working as they do for every other device.

Two things are easily confused and only one of them is in scope:

- **Gateware and firmware**: the Kasli's FPGA bitstream and the runtime on its
  soft CPU, built once for the exact set of EEMs (by M-Labs, the vendor, or
  us with Vivado) and flashed with `artiq_flash`/`artiq_coremgmt`. pytweezer
  never builds or flashes them. They constrain this design in two ways only:
  the host's ARTIQ version must match the gateware/firmware version, and the
  device database is generated from the same system description the gateware
  was built from.
- **Kernels**: `@kernel` methods, compiled on the host every time they run
  (or once and reused) and sent over Ethernet to the core device's CPU. This
  design is about kernels.

## Goals

- An experiment declares a kernel and its parameters the way it declares a
  MOTMaster and its script parameters; parameters are ordinary arguments, so
  scans, saved parameters, recipes and the Experiments form work unchanged.
- Kernels are compiled and run by **an ARTIQ process that pytweezer launches
  but which runs under ARTIQ's own Python**, not pytweezer's venv. To
  pytweezer it is a device like any other: a `CONFIG["Devices"]` entry, a
  process tile, a reservation, a simulated twin.
- A kernel can be triggered by the NI pattern (MOTMaster or the sequencer), or,
  on the sequencer path, trigger it.
- What ran is recorded in the measurement file: the kernel's source as
  compiled, its parameter values, and the ARTIQ and gateware versions.
- Kernel results (counts, timestamps, ADC samples) come back into the
  experiment and are recorded like any other result.
- Everything except the hardware runs and is tested on CI and on any PC in
  simulation.

## Non-goals

- **artiq_master, its scheduler, datasets, applets and dashboard** as a
  control framework. The Experiment Manager stays the only scheduler; PR #98's
  spec already lists "a second control framework (… ARTIQ) alongside
  pytweezer's Experiment Manager" as an anti-goal.
- Building or flashing gateware, and DRTIO satellites.
- Kernel-side scan loops (one compile per task, points fetched over RPC). Left
  for later; see Compile cost below.
- The NAC3 compiler (ARTIQ-10). Kernels are written so the move is small
  (see Kernels), but this design targets whichever ARTIQ the gateware is
  built for, and the first version targets one compiler only.
- Several kernels per task, and several core devices.
- Kasli-as-master on the MOTMaster path (see Who triggers whom).
- A pytweezer moninj panel. Live monitoring and injection of TTL, DDS and DAC
  channels is ARTIQ's moninj; whether we run an idle `artiq_master` and
  `artiq_dashboard` just for it, or build a panel later, is decided later.

## Anti-goals (would make this a failure even if it "works")

- A task that hangs because a trigger never arrived. Every wait has a bound.
- A measurement file that doesn't say which kernel source and which
  gateware/firmware version produced it.
- Kernel files that import pytweezer framework code beyond the kernel base
  class, so that running one needs pytweezer's dependencies.
- A kernel edit that only takes effect after someone restarts the ARTIQ
  process.

## Constraints

- **What compiling a kernel needs (ARTIQ-9, read from its `release-9`
  branch).** The legacy compiler is pure Python on an **unpinned, stock
  llvmlite** (`setup.py` asks for `llvmlite`; the flake uses nixpkgs 26.11's),
  plus an external `ld.lld` binary (the flake ships lld 20), targeting
  `riscv32-unknown-linux` on the Kasli. ARTIQ is not on PyPI; M-Labs supports
  installing it only through Nix (Linux) or MSYS2 (Windows). The host's ARTIQ
  version must match the Kasli's gateware/firmware, which for a Python install
  is simply a version pin.
- **pytweezer's own llvmlite can target the Kasli.** numba 0.68.1 locks
  llvmlite 0.50.0 (LLVM 22) in `uv.lock`; in pytweezer's venv on Linux,
  `llvm.Target.from_triple("riscv32-unknown-linux")` and a target machine for
  it build fine. So numba and ARTIQ-9 are not inherently incompatible.
  *Unverified:* an actual kernel compile with that llvmlite (M-Labs test
  ARTIQ-9 against nixpkgs' llvmlite and lld 20, not LLVM 22), and the Windows
  llvmlite wheel.
- **ARTIQ-10's compiler, NAC3, is different**: a compiled Rust extension
  (`nac3artiq`), distributed through Nix and MSYS2 and documented as not
  working with python.org or Anaconda Python. Using it from pytweezer's venv
  would mean building it ourselves for that Python.
- **The core device runs one kernel at a time**, for one host connection.
  One pytweezer device therefore owns the Kasli; reserving it gives a task
  exclusive use.
- **Kernel attributes are fixed at compile time** in the legacy compiler: a
  host attribute a kernel reads is embedded when it compiles. A changed
  parameter means a recompile (or an RPC from the kernel, which is the
  on-core-scan route this version does not take).
- **Trigger latency.** A kernel waiting on a TTL input learns of the edge a
  few microseconds after it happened (the CPU reads the RTIO input timestamp).
  Outputs can be scheduled relative to the edge's exact timestamp, but not
  earlier than that latency after it, or they underflow.
- **Clocks.** The Kasli and the NI cards run from different oscillators unless
  given a common reference. At 50 ppm, events late in a 1 s pattern drift by
  50 µs relative to each other. PR #98's spec leaves shared clocking of the NI
  cards as an open hardware question; the Kasli joins that question.
- **MOTMaster gives no "armed" signal.** In triggered mode its `Go()` blocks
  until the trigger arrives, and nothing says when it is ready for it (today's
  `run_parallel` example waits a guessed 50 ms). The sequencer in PR #98 does
  report armed.
- **Long-lived device servers keep the code they imported** (CLAUDE.md). The
  ARTIQ process is one.
- **What `device_server.py` imports.** Importing it imports the
  `pytweezer.servers` package, which pulls in numpy, pyzmq and sipyco as well
  as the standard library. ARTIQ's environment has numpy and sipyco; pyzmq
  must be added to it (a Nix or MSYS2 package).

## Why a separate process, and the alternative

Gateware is **not** a reason: it is built and flashed outside pytweezer either
way, and only fixes which ARTIQ version the host runs. Nor is numba (see
Constraints). The real choice is between:

- **Compile in pytweezer's venv.** ARTIQ-9 installed from its git tag with
  `uv`, leaving out the dependencies only its GUI and master need, plus
  `ld.lld` on every PC that compiles. Kernels could then be `@kernel`
  methods of the experiment class itself, reading its arguments directly, as
  in ARTIQ. No runner process, no `interpreter` key, no separate kernel
  package and no `ast`-based simulation. Costs: an install M-Labs don't
  support or test, an `ld.lld` to provide, and a harder move to ARTIQ-10 if
  NAC3 cannot be built for python.org Python.
- **Compile in a separate ARTIQ process** (what the rest of this document
  describes). Costs: a second environment to install and keep in step, kernels
  in their own package reached by name, an RPC hop, and the simulated runner.
  Gains: the install M-Labs support, and the same arrangement for ARTIQ-9 and
  ARTIQ-10.

Which ARTIQ version the gateware is built for (open question 2) largely
decides this: for ARTIQ-9 the in-venv route is viable if a kernel compiled
with pytweezer's llvmlite runs correctly on the Kasli; for ARTIQ-10 it depends
on building NAC3 for python.org Python.

## Design

### Where things live

| Path | Runs under | What |
|---|---|---|
| `pytweezer/artiq_bridge/runner.py` | ARTIQ's Python | `KernelRunner`, the device's backend: device database, compiling, running, results |
| `pytweezer/artiq_bridge/kernel.py` | ARTIQ's Python | `PytweezerKernel`, the base class kernels subclass |
| `pytweezer/artiq_bridge/simulated.py` | pytweezer's venv | `SimulatedKernelRunner`, the device's `sim_class` |
| `pytweezer/experiment/artiq.py` | pytweezer's venv | `ArtiqKernel`, `ArtiqNumber`/`ArtiqInteger`/`ArtiqBool`, `ArtiqExperiment`, the MOTMaster mixin |
| `pytweezer/kernels/` | ARTIQ's Python | the lab's kernels (plural package: edited day to day) |
| `pytweezer/configuration/artiq/` | — | the system description JSON the gateware was built from, and the `device_db.py` generated from it with `artiq_ddb_template` |

The package is `artiq_bridge`, not `artiq`, so that `pytweezer.artiq` is never
mistaken for the `artiq` package. *(My call.)*

### The ARTIQ device

```python
"Kasli": {
    "class": "pytweezer.artiq_bridge.runner:KernelRunner",
    "sim_class": "pytweezer.artiq_bridge.simulated:SimulatedKernelRunner",
    "interpreter": ARTIQ_INTERPRETER,  # command that starts ARTIQ's Python on that PC
    "device_db": "kasli_device_db.py",
    "trigger_input": "pattern_trigger_in",    # device_db name of the TTL the pattern fires
    "trigger_output": "sequencer_start_out",  # TTL that starts the sequencers when Kasli is master
    "teardown": "close",
    "host": MACHINES[...]["address"],
    "port": get_next_port(),
    "simulate": SIMULATING,
}
```

- **Launching.** A new optional key, `"interpreter"`, is the command (a list)
  that starts a Python: `["C:/msys64/clang64/bin/python.exe"]` under MSYS2, or
  a wrapper script that enters the Nix environment. `ManagedRow.startProcess`
  (`bin/managed_panel.py`, today the only place a device process is started)
  runs `interpreter + [device_server.py, name]` instead of
  `[sys.executable, device_server.py, name]`, with the checkout on
  `PYTHONPATH`, since ARTIQ's Python has no editable install of pytweezer.
  When the entry is simulated it uses `sys.executable` as now: the simulated
  runner needs no ARTIQ. Because the command line still ends in
  `device_server.py <name>`, `find_device_processes` and `pytweezer-kill-stale`
  keep finding it; a wrapper that leaves a parent process (Nix) must still be
  stopped by them, which the builder checks.
- **The same launcher.** The ARTIQ process runs the ordinary
  `device_server.py`, so logging, status, teardown and RPC behave as for every
  device. A test pins `device_server.py`'s import closure to the standard
  library plus numpy, pyzmq and sipyco, so a future import doesn't silently
  break the ARTIQ process. *(My call: one launcher rather than a separate
  ARTIQ-only server script.)*
- **The runner** builds a `DeviceManager` over the device database as
  `artiq_run` does, and owns the core device connection. Its RPC methods
  follow PR #98's pattern-device verbs so `run_pattern()` can drive it:
  - `describe()`: the parameters a kernel class takes (name, type, default),
    the trigger input/output, the ARTIQ version and the core device's
    gateware/firmware identifier;
  - `arm(share)`: load the kernel class (re-importing it, below), set its
    parameters, compile (or reuse a compiled kernel with the same parameter
    values), start it, and return once the kernel reports it is waiting for
    its trigger (an RPC from the kernel) or, as master, once it is compiled and
    ready to start;
  - `fire()`: master only: start the compiled kernel;
  - `wait_done(timeout)`: whether the kernel has finished; on finishing,
    re-raise any kernel exception (RTIO underflow, a trigger timeout) with
    ARTIQ's message and kernel backtrace;
  - `results()`: what the kernel recorded during the shot;
  - `abort()`: end a waiting kernel (see Failure and abort);
  - `run_kernel(kernel, parameters)`: arm, fire, wait and return results in
    one call, for notebooks and standalone experiments.
- **Kernel modules are re-imported for every task**: the runner evicts
  `pytweezer.kernels.*` from `sys.modules` before loading a kernel, so an
  edited kernel takes effect on the next task without restarting the process.
  The runner, the kernel base class and the device database still need a
  restart, like any device server's code.
- **The kernel runs in a thread of the runner**, so `arm()` can return while
  the kernel waits for its trigger and later RPCs (`wait_done`, `abort`) are
  served.

### Kernels

```python
# pytweezer/kernels/probe.py
from artiq.experiment import delay, kernel, parallel

from pytweezer.artiq_bridge.kernel import PytweezerKernel


class ProbePulse(PytweezerKernel):
    """Pulse the probe AOM after the pattern's trigger and count PMT photons."""

    probe_delay: float = 50e-6
    probe_duration: float = 10e-6

    def build(self):
        super().build()
        self.setattr_device("probe_aom")    # device_db aliases, so kernels read physically
        self.setattr_device("pmt_counter")

    @kernel
    def run_shot(self):
        self.wait_for_trigger()             # the timeline is now at the experiment's t = 0
        delay(self.probe_delay)
        with parallel:
            self.pmt_counter.gate_rising(self.probe_duration)
            self.probe_aom.pulse(self.probe_duration)
        self.record("probe_counts", self.pmt_counter.fetch_count())
```

- A kernel is a `PytweezerKernel` subclass with one `@kernel` method,
  `run_shot`, run once per shot.
- **Parameters are annotated class attributes with defaults** (`probe_delay:
  float = 50e-6`), in SI units like ARTIQ's own `delay()`. The annotation is
  what NAC3 will require anyway, so the move to ARTIQ-10 changes the kernel
  base and the runner, not every kernel's parameters. *(My call.)*
- `wait_for_trigger()` waits for a rising edge on the configured trigger
  input within `trigger_timeout_s`, raising if none comes, and sets the
  timeline to the experiment's t = 0: the edge plus the offset the experiment
  passed (on the sequencer path, `time_zero` less the tick the compiler put
  the trigger at). It may be called again later in the shot to wait for a
  second edge and re-anchor the timeline, which bounds clock drift when no
  common reference is wired.
- `trigger_sequencers()` (Kasli as master) pulses the trigger output at the
  current time; the pattern's hardware start is that moment.
- `record(name, value)` is an async RPC: it collects the value for the shot's
  results without stalling the timeline.
- Device names are the device database's, with aliases for physical meaning
  (`probe_aom` → `ttl4`), so kernels survive re-cabling.

### Experiments

```python
class ProbeAfterLoad(ArtiqFollower, LoadTweezers):
    kasli = ArtiqKernel("Kasli", kernel="pytweezer.kernels.probe:ProbePulse")
    probe_duration = ArtiqNumber(10e-6, unit="us", scale=1e-6)
    probe_delay = ArtiqNumber(50e-6, unit="us", scale=1e-6)
```

- `ArtiqKernel(device_name, kernel="module:Class", trigger_timeout_s=...)` is
  a `Device` (so it reserves the Kasli) naming the kernel class. One per
  experiment, like `MotMaster`.
- `ArtiqNumber`/`ArtiqInteger`/`ArtiqBool` are arguments that set the kernel
  attribute of the same name (or `parameter=`), with `saved=` and scanning as
  for any argument. Kernel parameters the experiment doesn't declare keep the
  kernel's defaults. Unlike MOTMaster script parameters, undeclared kernel
  parameters are **not** settable by name from the form: an experiment can
  already have a MOTMaster claiming every undeclared identifier. *(My call.)*
- `prepare()` asks the device to `describe()` the kernel and refuses an
  unknown parameter or a wrong type, with a "did you mean" hint, before any
  shot.
- **Standalone** (no pattern): `ArtiqExperiment`, whose default `run_point` is
  `self.run_kernel()`.
- **MOTMaster path**: the `ArtiqFollower` mixin wraps
  `run_motmaster_sequence()`: arm the kernel, run the MOTMaster sequence as
  now, wait for the kernel, record its results. An existing MOTMaster
  experiment gains a kernel by mixing it in and declaring the kernel; its
  `run_point` is unchanged. The MOTMaster script must pulse the line wired to
  the Kasli's trigger input.
- **Sequencer path** (after PR #98 merges): a declared `ArtiqKernel` is one
  more pattern device. `run_pattern()` arms it with the others and, as for the
  DDS, the compiler places its trigger pulse at the hardware's start, so the
  kernel's t = 0 is the pattern's `time_zero`.
- Kernel results are recorded under their own names after every shot; a name
  that clashes with something the experiment records itself fails the task.
  Each point also records `artiq_compile_s`, the compile time of that shot
  (0 when reused), which is what decides whether on-core scans are needed.

### Who triggers whom

- **The pattern triggers the Kasli** (MOTMaster path and sequencer path): the
  Kasli is armed first and reports when its kernel is waiting, so the pattern
  is fired only once the kernel is ready, and a pattern that never fires ends
  in the kernel's trigger timeout, not a hang. This is the default and the only
  direction on the MOTMaster path.
- **The Kasli triggers the sequencers** (sequencer path only): every sequencer
  is armed as a secondary and reports armed, then the Kasli is fired. This
  needs `run_pattern()`'s master selection, today "the sequencer that triggers
  every other device", to accept the Kasli as master, describing the
  sequencers it starts through `trigger_output`. Use it when the kernel must
  decide in real time what the pattern does next, or own the timing.
- **Not supported: the Kasli triggering MOTMaster.** Without an armed signal
  it rests on a guessed delay, and a kernel failure before the trigger leaves
  `Go()` blocked. *(My call; reconsider only if the sequencer path stalls.)*

### Compile cost

The first version compiles per shot and reuses a compiled kernel when a shot's
parameters equal an earlier one's in the same task (repetitions, revisited
scan points). Legacy-compiler compile times for small kernels are typically
under a second; `artiq_compile_s` measures ours. If compile time dominates
shots, the next step is a kernel that runs the whole task's points, fetching
values over RPC, as ndscan does; that is its own design.

### Recording

- A `/artiq` group beside `/motmaster` and `/pattern`, one entry per kernel
  run: the kernel class, the parameter values sent (declared and defaulted),
  the source hash, the compile time; the kernel module's source text stored
  once per distinct hash. The source recorded is what the runner compiled,
  from the ARTIQ PC's checkout. If the worker's checkout holds a different
  version of that file, the task logs a warning: the two PCs are out of step.
- Constants: ARTIQ host version, the core device's gateware/firmware
  identifier, and the device database's hash.
- `Dataset.artiq_run(point, run=0)` reads it back. The format follows
  `/motmaster`'s compact storage; its details are left to the builder.

### Failure and abort

- Any kernel exception fails the task with ARTIQ's message and kernel
  backtrace; the pattern devices are aborted as `run_pattern()` already does.
- `trigger_timeout_s` bounds every wait for a trigger.
- `abort()` closes the core device connection to end a waiting kernel.
  *Unverified:* that the core device ends a running kernel when its host
  connection closes. Until checked, the trigger timeout is the guaranteed
  bound.
- A worker killed mid-shot leaves a kernel waiting: like PR #98's devices,
  the first shot of a task aborts the Kasli before arming it.

### Simulation and tests

- `SimulatedKernelRunner` runs in pytweezer's venv. It reads a kernel module's
  parameters by parsing it with `ast` (it cannot import `artiq`), so parameter
  validation works in simulation; `arm`/`fire`/`wait_done` succeed at once,
  and `record` calls in `run_shot` are found by `ast` and answered with
  placeholder values (zeros of the recorded name's kind).
- CI: parameter validation, the MOTMaster mixin's arm → `Go` → wait order and
  abort on failure, recording and `Dataset` reading, the launcher's
  `interpreter` handling, and `device_server.py`'s import closure.
- On the ARTIQ PC, not on CI: a test that compiles every kernel in
  `pytweezer/kernels/` to an ELF without hardware (as `artiq_compile` does),
  skipped where `artiq` is not importable.

## Phases

1. **ARTIQ process and standalone kernels.** Install ARTIQ (matching the
   gateware) and pyzmq on the chosen PC; the `interpreter` key; the runner,
   kernel base and simulated runner; `ArtiqExperiment`; recording; a new skill
   for writing kernels (to be agreed). On the rig: a TTL pulse kernel on a
   scope.
2. **MOTMaster triggers the Kasli.** `ArtiqFollower`; on the rig: measure the
   trigger latency and the delay from a MOTMaster tick to a kernel output.
3. **Sequencer path**, once PR #98 has merged: the Kasli as a pattern
   device, in both directions.
4. **On-core scans**, only if `artiq_compile_s` shows they are needed.

## Verification on the rig

All between runs and with the user's go-ahead:

- a kernel's TTL pulse on a scope, standalone and triggered by a MOTMaster
  line, and the minimum delay after the trigger that does not underflow;
- the drift between a Kasli output and an NI output at the end of a long
  pattern, with and without a common reference;
- compile time per shot for a realistic kernel;
- whether closing the host connection ends a waiting kernel.

## Open questions

1. Which PC runs ARTIQ, and on which OS (Nix on Linux, or MSYS2 on Windows)?
2. Which ARTIQ version are the gateware and firmware built for: 9 (legacy
   compiler) or 10 (NAC3)? With it: compile in pytweezer's venv or in a
   separate ARTIQ process (see Why a separate process)?
3. Which EEMs are coming, and what are they for? That decides whether the
   Kasli-as-master direction is needed early.
4. Can the Kasli and the NI cards share a 10 MHz reference (PR #98's clocking
   question, extended to the Kasli)?
5. Which NI line will trigger the Kasli, and which Kasli TTL starts the
   sequencers?
6. Does the core device end a running kernel when its host connection closes?
7. Is an idle `artiq_master` and `artiq_dashboard`, used only for moninj,
   acceptable, or should monitoring be a pytweezer panel?
