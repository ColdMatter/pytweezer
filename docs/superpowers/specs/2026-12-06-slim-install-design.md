# Slim install for PCs that run no devices — design

## Intent

A PC that only watches and steers the experiment (the client GUI, or notebooks
that submit and read measurements) should not have to install the hardware
stack: CUDA, the .NET bridge, NI-DAQmx, camera SDK wrappers. Today every
install gets all of it. The web dashboard (`2026-12-06-web-dashboard-design.md`)
covers people who want nothing installed; this covers people who still want
Python on their PC.

## Goals

- Three install profiles from one clone:
  - **Full** (lab PCs, CI, cloud sessions): `uv sync`, exactly as today.
  - **Desktop GUI, no devices**: `uv sync --no-default-groups --group gui`.
  - **Notebooks only**: `uv sync --no-default-groups`.
- A CI job that keeps the slim profiles working.

## Non-goals

- Installing without a clone (`pip install "pytweezer @ git+…"`): the root
  `configuration/` directory and paths relative to the checkout would need to
  move first.
- Reaching the lab from off-site: a client connects to PH-BEAST's lab
  address, so a laptop off-site needs the lab subnet routed over Tailscale.
  Unchanged here.
- Making every device-free code path work slim (see "What still needs the
  devices group").

## Anti-goals

- **A plain `uv sync` on a lab PC must never remove a driver's packages.**
  `uv sync` is exact: whatever is not selected is uninstalled. Anyone running
  it by hand, and `pytweezer-machines update`, must keep getting the full
  install without passing a flag.

## Measured (2026-12-06, Linux venv, 1.2 GB site-packages)

- Installed size of the device packages: llvmlite + numba 189 MB, cupy
  180 MB, pylablib 12 MB, nidaqmx 6 MB, lap 3 MB, pythonnet, pyvisa-py,
  pyserial, pyusb ~1 MB each: about 395 MB. PyQt6 is a further 261 MB, which
  the notebooks-only profile also drops.
- Importing these loads no device package: `pytweezer.experiment` (and
  `.client`, `.dataset`, `.optimisers`), `servers.device_client`,
  `analysis`, `analyses.default.registry`, `bin.gui`, and every desktop
  panel and applet module (Experiments, Results, Optimisers, Saved
  parameters, Analysis Manager, NI Cards, Applet Launcher, the viewers).
- The experiment catalogue is built by the Experiment Manager, importing each
  module in a subprocess (`experiment/introspect.py`) on PH-BEAST, so a
  client GUI never imports experiment modules to list them.
- `DeviceStatusClient` (Qt) lives in `servers/device_status.py`, so anything
  importing that module's constants, the web server included, loads PyQt6.
- The C++ extensions already build as optional (`setup.py`), so a PC without
  a compiler is no obstacle.
- uv 0.11: `[tool.uv] default-groups` selects the groups a plain `uv sync`
  installs; `--no-default-groups --group gui` installs only that group and
  uninstalls the others (checked in a scratch project).

## Design

### Dependency groups, not extras

Device and GUI packages move from `[project] dependencies` into dependency
groups, and `[tool.uv] default-groups` lists every group but `docs`, so plain
`uv sync` installs what it does today.

Extras were the alternative. They are installable with pip, but uv installs no
extras unless asked, so a lab PC synced without `--all-extras` would lose its
drivers. That breaks the anti-goal, and pytweezer is never installed with
pip.

```toml
[dependency-groups]
gui = ["PyQt6", "PyQt6-Qt6", "pyqtgraph"]
devices = ["pylablib-lightweight", "numba", "pyusb", "pythonnet", "pyvisa-py",
           "nidaqmx", "pyserial", "cupy-cuda13x; sys_platform != 'darwin'", "lap"]
web = ["fastapi", "uvicorn", "websockets"]
dev = [...]   # as now
docs = [...]  # as now

[tool.uv]
default-groups = ["dev", "gui", "devices", "web"]
```

Everything else stays in `dependencies`: numpy/scipy/pandas/matplotlib,
h5py, pyzmq, sipyco, pydantic, psutil, rich, pybase64, pillow, tifffile,
imageio, scikit-learn and scikit-optimize (imported by the analysis and
optimiser framework that Results and Optimisers use), psycopg and ipykernel.

### Import fix

`DeviceStatusClient` moves from `servers/device_status.py` to `GUI/`, so the
server module and the web server are Qt-free. (Shared with the dashboard
spec; whichever lands first does it.)

### What still needs the devices group

- **Importing an experiment class** whose module imports a driver class at
  module level: e.g. `CaFMOT` → `drivers/orca_fusion` → `drivers/hamamatsu`
  → pylablib, numba, pyvisa, pyserial, pyusb. Submitting by name from a
  notebook does not import it.
- **Accepting an optimiser in the desktop Optimisers tab**, which imports the
  optimiser's module (`GUI/optimisers.py`, `apply`) and through it its
  experiment.

Both can fail on a slim install with `ModuleNotFoundError`. See Open
questions.

### Keeping it working

A CI job alongside the suite: `uv sync --no-default-groups --group gui`, then
an import check that builds the client GUI offscreen and imports the
notebook-facing API (`experiment.client`, `experiment.dataset`), failing if
any `devices`-group package is in `sys.modules`. A second step does the same
without `gui` for the notebook profile. The full suite keeps running on the
full install.

### Docs

`docs/getting-started.md` gets the three profiles; CLAUDE.md's `uv sync` line
stays true as is.

## Decided by twalker

- Do this alongside the web dashboard, not instead of it.

## Claude's calls (correct if wrong)

- Dependency groups with `default-groups`, not extras.
- scikit-learn, scikit-optimize, psycopg and ipykernel stay in the core: small
  next to what is removed, and needed by Results, Optimisers and notebooks.
- `lap` and `cupy` go with `devices`: only the SLM hologram helpers and the
  coordinators use them.

## Open questions

- Should the two remaining paths work slim? Options: experiments declare
  device types by name instead of importing driver classes, or drivers
  import their SDK wrappers inside the methods that use them (most already
  do; `hamamatsu` is the one found so far). Without either, the slim GUI
  says plainly that accepting this optimiser needs the full install.
- Is off-site use of the desktop client wanted? If so, document routing the
  lab subnet over Tailscale; otherwise the web dashboard is the off-site
  route.

## Build order

1. `DeviceStatusClient` move (if the dashboard has not done it).
2. Groups and `default-groups` in `pyproject.toml`; relock; check that a plain
   `uv sync` installs the same packages as before.
3. CI slim-import job.
4. Getting-started docs.
5. Whatever is agreed for the open questions.

## Docs and skills

- `pytweezer-architecture`: one line on the install profiles (minor).
