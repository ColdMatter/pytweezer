# Slim install for PCs that run no devices — design

## Intent

A PC that only watches and steers the experiment (the client GUI, or notebooks
that submit and read measurements) should not have to install the hardware
stack: CUDA, the .NET bridge, NI-DAQmx, camera SDK wrappers. Today every
install gets all of it, including the notebook venvs that install pytweezer
as a dependency. The web dashboard (`2026-12-06-web-dashboard-design.md`)
covers people who want nothing installed; this covers people who still want
Python on their PC.

## Goals

- Install profiles:
  - **Full** (lab PCs, CI, cloud sessions): `uv sync` in a clone, exactly as
    today.
  - **Desktop GUI, no devices**: `uv sync --no-default-groups --group gui` in
    a clone.
  - **Notebooks only**: `uv sync --no-default-groups` in a clone.
  - **As a dependency** (the notebook venvs, e.g. `caftweeznb` on
    ph-bonesaw, which install pytweezer by a git pin): slim automatically,
    with no change to those venvs' own configuration.
- Everything a device-free PC does works slim, including importing an
  experiment class and accepting an optimiser in the desktop tab.
- The desktop client works off-site, over Tailscale with the lab subnet
  routed.
- A CI job that keeps the slim profiles working.

## Anti-goals

- **A plain `uv sync` on a lab PC must never remove a driver's packages.**
  `uv sync` is exact: whatever is not selected is uninstalled. Anyone running
  it by hand, and `pytweezer-machines update`, must keep getting the full
  install without passing a flag.

## Measured (2026-12-06, Linux venv, 1.2 GB site-packages)

- Installed size of the device packages: llvmlite + numba 189 MB, cupy
  180 MB, pylablib 12 MB, nidaqmx 6 MB, lap 3 MB, pythonnet, pyvisa-py,
  pyserial, pyusb ~1 MB each: about 395 MB. PyQt6 is a further 261 MB, which
  the notebook profiles also drop.
- Importing these loads no device package: `pytweezer.experiment` (and
  `.client`, `.dataset`, `.optimisers`), `pytweezer.notebook` (and
  `PycafCamera`), `servers.device_client`, `analysis`,
  `analyses.default.registry`, `bin.gui`, and every desktop panel and applet
  module (Experiments, Results, Optimisers, Saved parameters, Analysis
  Manager, NI Cards, Applet Launcher, the viewers). `pytweezer.notebook` and
  `Dataset` load no Qt either.
- The experiment catalogue is built by the Experiment Manager, importing each
  module in a subprocess (`experiment/introspect.py`) on PH-BEAST, so a
  client GUI never imports experiment modules to list them.
- Experiments import camera driver classes only to annotate devices
  (`cafmot_cam: ORCAFusionCamera = Device("CaFMOT Cam")`); `Device` resolves
  by name and nothing evaluates the annotation. The imports still load the
  SDK wrappers: `CaFMOT` → `drivers/orca_fusion` → `drivers/hamamatsu` →
  pylablib, numba, pyvisa, pyserial, pyusb. So importing such an experiment,
  or an optimiser built on one (the desktop Optimisers tab does, to apply an
  accepted proposal), needs the device packages today. Affected:
  `caf_mot.py`, `merge_caf_tweezer.py`, `camera_software_trigger.py` (no
  `from __future__ import annotations`), `load_tweezers.py`;
  `load_tweezers.py` and `slm_tweezer_array.py` already import other names
  under `TYPE_CHECKING`.
- `DeviceStatusClient` (Qt) lives in `servers/device_status.py`, so anything
  importing that module's constants, the web server included, loads PyQt6.
- The C++ extensions already build as optional (`setup.py`), so a PC without
  a compiler is no obstacle.
- uv 0.11: `[tool.uv] default-groups` selects the groups a plain `uv sync`
  installs; `--no-default-groups --group gui` installs only that group and
  uninstalls the others (checked in a scratch project). Dependency groups are
  not package metadata, so an install of pytweezer as a dependency gets
  `[project] dependencies` alone.
- A client (not simulating) connects to PH-BEAST's lab address
  (`MACHINES["PH-BEAST"]["address"]`, 10.59.3.1) and to devices on the
  client PCs' lab addresses.

## Design

### Dependency groups, not extras

Device and GUI packages move from `[project] dependencies` into dependency
groups, and `[tool.uv] default-groups` lists every group but `docs`, so plain
`uv sync` installs what it does today.

Extras were the alternative. They are installable with pip, but uv installs no
extras unless asked, so a lab PC synced without `--all-extras` would lose its
drivers. That breaks the anti-goal. Groups also make a git-pinned install slim
with nothing to change in the notebook venvs.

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

A git-pinned install cannot ask for a group. If a pinned environment ever
needs the device or GUI packages, add an extra mirroring that group then.

### Driver classes imported for the type checker only

Experiments import driver classes under `if TYPE_CHECKING:`, with
`from __future__ import annotations`, so the annotation keeps editor
completion and type checks but nothing is imported at runtime. The four files
above change; drivers are untouched. The `add-experiment` skill gets one line
on it, and the CI check below catches a new top-level driver import.

### Import fix

`DeviceStatusClient` moves from `servers/device_status.py` to `GUI/`, so the
server module and the web server are Qt-free. (Shared with the dashboard
spec; whichever lands first does it.)

### Off-site: the lab subnet over Tailscale

A Tailscale **subnet router** on a lab PC advertises the lab subnet, so a
tailnet device off-site reaches the lab addresses CONFIG already uses, and
the desktop client works unchanged.

- On the router PC: `tailscale set --advertise-routes=<lab subnet>`, then
  approve the route in the Tailscale admin console. Windows and macOS clients
  use advertised routes by default; Linux needs `tailscale set
  --accept-routes`.
- **Tailnet ACLs restrict the route** to the logins allowed into the web
  app and to the lab PCs' addresses, since a route otherwise exposes every
  host on the subnet to the whole tailnet.
- Raw camera frames reach a client uncompressed over the hubs, so image
  applets off-site cost real bandwidth; the web dashboard's JPEGs are the
  better off-site view of images.
- Documented in `docs/getting-started.md`, next to the profiles.

### Keeping it working

A CI job alongside the suite: `uv sync --no-default-groups --group gui`, then
an import check that builds the client GUI offscreen and imports
`experiment.client`, `experiment.dataset`, `pytweezer.notebook`, and every
module under `experiments/` and `optimisers/`, failing if any
`devices`-group package is in `sys.modules`. A second step does the same
without `gui`, minus the GUI. The full suite keeps running on the full
install.

### Docs

`docs/getting-started.md` gets the profiles and the off-site set-up; CLAUDE.md's
`uv sync` line stays true as is.

## Decided by twalker

- Do this alongside the web dashboard, not instead of it.
- Driver classes in experiments are imported under `TYPE_CHECKING` (not
  lazy SDK imports in drivers, nor dropping the annotations).
- The desktop client should work off-site; document subnet routing.

## Claude's calls (correct if wrong)

- Dependency groups with `default-groups`, not extras.
- scikit-learn, scikit-optimize, psycopg and ipykernel stay in the core: small
  next to what is removed, and needed by Results, Optimisers and notebooks.
- `lap` and `cupy` go with `devices`: only the SLM hologram helpers and the
  coordinators use them.
- The subnet route is limited by ACLs to the web app's allowed logins.

## Open questions

- Which lab PC runs the subnet router (PH-BEAST is always on), and does the
  department's network policy allow it?
- Does the tailnet already route the lab subnet? The `pytweezer-web` skill's
  note on Grafana links suggests it may not.

## Build order

1. `DeviceStatusClient` move (if the dashboard has not done it).
2. `TYPE_CHECKING` imports in the four experiments.
3. Groups and `default-groups` in `pyproject.toml`; relock; check that a plain
   `uv sync` installs the same packages as before.
4. CI slim-import job.
5. Subnet router, ACLs and getting-started docs.

## Docs and skills

- `pytweezer-architecture`: one line on the install profiles (minor).
- `add-experiment`: one line on importing driver classes under
  `TYPE_CHECKING` (minor).
