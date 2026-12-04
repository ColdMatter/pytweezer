---
name: pytweezer-architecture
description: How the pytweezer system fits together — the one server PC and its arbitrarily many client PCs, CONFIG as the single source of truth for what runs where, the launch protocol every process shares, and the ZMQ messaging fabric. Use when working out which PC a process runs on or binds to, editing pytweezer/configuration/config.py or paths.py, adding or changing an entry under CONFIG["Servers"]/["Devices"]/["Loggers"]/["GUI"] (including the Experiment Manager's ports and data/copy roots), changing how the GUIs and managed processes are launched (start_*.bat, bin/launch.py), writing or changing a server script's main(), tracing a pub/sub stream from publisher to subscriber, keeping a script's log records off the lab's, finding a MOTMaster's scripts, or getting oriented in an unfamiliar corner of the codebase.
---

# How pytweezer fits together

Control software for an atom-tweezer experiment. Four ideas carry most of it:
one server and many clients, one config file, one launch protocol, one pub/sub
fabric.

## One server, many clients

There is a **single server PC** (`PH-BEAST`) running the long-lived shared
processes — the ZMQ hubs, the stream loggers, Analysis Manager, Device Status,
the Experiment Manager —
and **arbitrarily many client PCs**, each running whatever devices are plugged
into it plus its own applets and GUI. Clients are not a fixed pair or a fixed
list: a new lab PC is just another `MACHINES` entry with devices pointed at it.

What runs where is decided **per config entry**, not per machine. A device's
`"host"` is what determines which PC its server runs on — independent of where
the GUI that shows it was launched. The server GUI spawns every `Servers` and
`Loggers` entry; a client GUI only displays them. Devices are spawned by
whichever GUI runs on their `host` (`DevicesPanel.check_host`); a device
elsewhere a GUI can still start and stop, by asking the GUI on that device's
host to do it (see the `pytweezer-gui-internals` skill).

## `CONFIG` is the single source of truth

`pytweezer/configuration/config.py`:

- `MACHINES` — hostname → `{"address", "user", "repo", "os", "launcher"}`, one
  per lab PC; a `"host"` entry is `MACHINES[name]["address"]`. `machine_name(address)`
  is the reverse lookup, `this_pc_address()` this PC's address, `LOCALHOST` the
  loopback. `SERVER_PC` names the server PC. `SERVER_HOST` is the real
  `PH-BEAST` unless `SIMULATING`, which binds everything to localhost.
  `SIMULATING` is set by `PYTWEEZER_SIMULATION=1` (the tests set it; set it to
  simulate on `PH-BEAST`) or by the server role below.
- **`pytweezer-server` simulates anywhere but `SERVER_PC`.** Its entry point
  (`bin/launch.py`) sets `PYTWEEZER_ROLE=server` before anything imports the
  config; `config.py` then sets `SIMULATING` when the hostname isn't
  `SERVER_PC` (`ON_SERVER_PC`). Every process the GUI starts inherits the
  variable, so hubs, device servers and the Experiment Manager all simulate
  together. Clients and standalone device servers on lab PCs are unaffected.
  Because `pytweezer/__init__` imports `pytweezer.servers` (and so the config),
  nothing may import `pytweezer` before that variable is set.
- `CONFIG["Servers"]` — hubs (`Imagehub`/`Commandhub`/`Datahub`/`Messagehub`),
  the `Properties` server, the stream loggers, `Analysis Manager`,
  `Device Status`, `Experiment Manager` (queue + h5 measurement storage; see
  `add-experiment`), and `Web`, the phone web app (`pytweezer/web/`), which
  listens on loopback only at the fixed `WEB_PORT` and is reached through
  `tailscale serve`. The manager's entry carries three ports: `port` (ZMQ
  REQ/REP commands from GUIs, notebooks and workers), `sync_port` (its
  `sync_struct` state) and `results_port` (the measurement files, served over
  sipyco RPC so no PC needs a share of its disk); plus `simulate`, `data_root`
  (`PYTWEEZER_DATA_DIR` overrides it), `copy_root` (where each finished file is
  copied — the router's `g` share — by `pytweezer/experiment/copier.py`) and
  `orphan_timeout`. `Results Analysis` (`pytweezer/servers/results_analysis.py`,
  sipyco RPC on `port`) computes the Results tab's analyses for GUIs on other
  PCs; it reads the data root directly, so it runs on the manager's PC.
- `CONFIG["Devices"]` — one entry per physical device, each with its own `host`.
  An entry that depends on another device names it by its key
  (`"motmaster": "CaF MotMaster"` and `"sequencer": "Rb Sequencer"` on the NI
  Cards entries, `"linked_partner"` on a linked MotMaster).
- `"run_at_startup"` (Servers, Devices, Loggers) only says whether the GUI starts
  the entry when it opens. It is not whether it is running, and the lab
  changes it freely from one day to the next, so no code or design decision may
  depend on the value checked in.
- `CONFIG["Loggers"]` — database loggers (Postgres + TimescaleDB on the server
  PC; connection string in `DATABASE["dsn"]`).
- `CONFIG["GUI"]` — standalone GUI tools (StreamMonitor, Applet Launcher, …).

Every category names its `"script"` explicitly **except Devices and Loggers**:
every device runs `device_server.py` and every logger `logger_server.py`,
differentiated by `"class"`, so each launcher path lives once in
`CATEGORY_SCRIPTS` (`pytweezer/configuration/paths.py`) and spawn sites
(`DevicesPanel`, `ControlPanel`, `process_cleanup`) look it up there.

**Adding a port-owning entry renumbers every port after it.** Ports come from
`get_next_port()` in declaration order across the whole literal, and `Servers`
is declared before `Devices`, so a new server shifts every device port. That is
accepted: put the entry where it belongs, then update and restart every PC
together, since a PC still on the old config dials the old ports.

`get_config()` — defined next to `CONFIG` itself — is the accessor everything
uses. Tests monkeypatch it **per importing module** to inject a fake config, so
call it at use time rather than binding `CONFIG` at import time.

Filesystem layout lives separately in `pytweezer/configuration/paths.py`
(`tweezerpath`, `configpath`, `icon_path`, `propertyfilename`,
`propertydefaultsfilename`, `DEVICE_SERVER_SCRIPT`, `load_properties()`); `tweezerpath`/`icon_path` are also
re-exported from `pytweezer.servers`.

**Two different things called "configuration".** The **root** `configuration/`
directory holds JSON data files (`properties/properties.json`, the Properties
startup state: per-PC and gitignored, seeded from the committed
`properties/properties.default.json`) — not the Python `CONFIG` dict.

## Launch protocol: `python <script> <name>`

`start_servers.bat` / `start_client.bat` run `uv run python -m bin.launch`
(`client` for the client GUI), not the `pytweezer-*` console scripts: Smart App
Control blocks uv's unsigned `.exe` launchers, while the signed `python.exe`
runs the same entry points.

One GUI, server or client, runs per PC: before building anything it takes
localhost port `config.GUI_LOCK_PORT` (7277, just below the range
`get_next_port()` hands out; the lock is `bin/single_instance.py`), and a
second launch is refused and asks the running window to come to the front with
a `raise` request. A client may instead send `quit`, which closes that GUI as
if its window were closed (`pytweezer-machines stop` does this).

`bin/managed_panel.py`'s `ManagedRow` starts every managed process the same way:
`subprocess.Popen([sys.executable, script, name])`, where `name` is the CONFIG
key. Use `sys.executable`, never a bare `python3`: uv's `.venv` has no
`python3.exe` on Windows, so PATH lookup finds some other interpreter. A process
the GUI started that exits without being asked to is logged with its exit code
(a native crash's NTSTATUS in hex), since a vendor SDK that fails fast leaves no
Python traceback.

Every server/device/logger script's `main()` therefore takes that `name` as a
positional/optional CLI arg and, when given, looks itself up under
`CONFIG[category][name]` instead of reading `--host`/`--port` flags. **Preserve
this dual mode** when writing or editing a `main()`: config-driven when launched
from a GUI tile, flag-driven for manual CLI use.

## Messaging fabric

`pytweezer/servers/xsub_xpub.py` runs the XSUB/XPUB hub processes that fan out
pub/sub traffic, so publishers and subscribers only ever address a hub, never
each other. Because the hub fans a stream out to every subscriber, any number of
applets and analyses on any number of PCs can watch the same stream at once —
and unlike a device, whose PC is pinned by its config `host`, an applet runs
wherever an operator launched it.

- `pytweezer/servers/clients.py` — `GenericClient` and its subclasses
  `DataClient`, `ImageClient`, `CommandClient`: the publish/subscribe helpers
  used throughout drivers, servers, analyses and applets. A caller already
  paced by a Qt timer polls with `has_new_data(timeout_ms=0)`: on Windows any
  wait lasts a whole timer tick (~16 ms), which holds the GUI thread.
- `pytweezer/servers/properties.py` — `Properties(name)`, the shared key-value
  tree (applet catalogues, stream subscriptions, per-viewer settings). It is
  **shared, always**: every `set()` is sent to the Properties server and
  broadcast to all clients, with no local-only write, so anything per-operator
  belongs in local `QSettings` instead. Its top level is `Servers` (stream
  lists, ROI list), `Analysis/<category>/<name>` (each live analysis),
  `Applets/<name>` (each applet's settings), `Applet Launcher/Applets` (the
  applet catalogue) and `Camera ROI presets`; a new process's settings go
  under one of these, not at the root.

## Shared state: sipyco `sync_struct`

State that many processes must agree on is not sent over the hubs. One process
owns it in a sipyco `Notifier` and serves it with `SyncServer`
(`pytweezer/servers/sync.py`); every reader holds a `SyncMirror`, which gets the
whole structure on connect and then each change, in order, on one TCP stream,
and reconnects with a fresh snapshot. Both run sipyco's asyncio on a daemon
thread, so they work from threaded and Qt code; mutate a notifier only through
`SyncServer.call()` (or from an RPC method, which already runs on its loop).

- **Properties** — `pytweezer/servers/property_server.py` owns the tree
  (notifier `"properties"` on `port`, edits over `pc_rpc` on `rpc_port`) and
  saves `configuration/properties/properties.json` atomically, starting from
  `properties.default.json` on a PC that has none yet. Every
  `Properties` in a process shares one mirror; reads are local, writes apply
  locally then go to the server. While the server is unreachable, writes stay
  local and are dropped, and the server's tree replaces them on reconnect. The
  tree rules (addressing, option properties) are in `property_tree.py`.
- **Experiment Manager** — runs queued tasks, one worker process each (one at
  a time per pipeline, in parallel across pipelines unless they reserve a
  common device), and publishes the queue and the running tasks' points as
  notifier `"experiment"` on `sync_port`. Its `SyncServer` also serves the
  results archive as an RPC target on `results_port`; see `add-experiment`.

## MOTMaster scripts and EDMSuite

A MOTMaster's scripts are in the `script_root_path` of its `config_file`
(`rb_mm_config.json`, `caf_mm_config.json`), on the PC that hosts it. Script
time parameters are ticks of the 100 kHz pattern clock (`MOTMASTER_TICK_S`).
With no local EDMSuite clone, read the lab PCs' copy over SSH (`pytweezer-machines`;
where EDMSuite is on them: `bay3:lab-map`).

## Logging

`pytweezer/logging_utils.py`'s `get_logger(name)` is the standard factory
everywhere (not bare `logging.getLogger`) — it adds structured JSONL output
under `logs/` (or `$PYTWEEZER_LOG_DIR`) alongside console output, and publishes
each record on the Message hub's `Logs` topic unless `PYTWEEZER_LOG_PUBLISH=0`.
`tests/conftest.py` sets both, so the suite never touches a running lab's logs;
set `PYTWEEZER_LOG_PUBLISH=0` before importing `pytweezer` in any one-off script
run beside a live lab (the skills' check scripts do).

Do not confuse the pub/sub stream loggers (`datalogger`/`imagelogger`, which
keep the list of streams sent in the last 24 h, with their numeric header
fields, at `/Servers/<Category>Stream/active` in Properties; every stream
picker reads it through `pytweezer/servers/active_streams.py`) with **database** metric logging
(`pytweezer.database`), which is entirely opt-in and separate. Streams are never
auto-forwarded to the database. The Experiment Manager does write a `runs` row
per run and a `points` row per scan point there, so readings can be joined to
runs; see `docs/notes/database.md`.

## Singular is framework, plural is what you edit

In the package tree a singular folder is framework and shared maths, and a
plural one is what people edit day to day. `experiment/` (framework) and
`experiments/`; `analysis/` (framework, shared maths, no Qt) and `analyses/`
(`live/` Analysis Manager scripts, `default/` Results-tab calculations);
`optimisers/`; and in the GUI, `viewers/` (applets) and `default_analyses/`
(Results-tab views). `GUI/views/` is the exception: it is framework, the shared
base drawings those applets and views are built on. The Analysis Manager reads
`paths.live_analyses_path`, i.e. `pytweezer/analyses/live/`.

## Where to go next

| Task | Go to |
| --- | --- |
| Device server/client internals, composites, coordinators | `pytweezer-device-framework` skill |
| GUI shell, panels, tabs, teardown | `pytweezer-gui-internals` skill |
| Add a driver for new hardware | `add-device-driver` skill |
| Add a live viewer window | `add-applet` skill |
| Add a streaming (live) or Results-tab (default) analysis | `add-analysis-script` skill |
| Record a value in the database | `add-logger` skill |
| Writing experiments, the Experiment Manager's internals | `add-experiment` skill |
| Running and queuing experiments, reading results, saved parameters | `run-experiments` skill |
| Run/screenshot the GUI | `run-pytweezer` skill |

Each of those skills is self-contained — the conventions and constraints that
are not readable off the code live in them, not in a separate document.
