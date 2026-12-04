# Results-tab analyses: live, computed on the server PC

## Intent

The Results tab's analyses (tweezer histograms, cloud fit and temperature,
trap frequency, trap lifetime, CaF tweezer sites) should work while a
measurement is still running, updating as points arrive, instead of only once
it finishes. The work of computing them should move off the client PCs: a
service on the server PC (PH-BEAST, generally the more powerful machine, and
the one holding the data) loads the file and runs the analysis, and the GUI
receives only the result to draw.

The main reason for moving the computation is that **clients should not do the
work**: today a client analysing a frames-based histogram or a cloud fit pulls
the raw frames/images from PH-BEAST over RPC and crunches them itself. Sharing
one computation between several viewers is not a goal.

## Goals

- Every declared analysis is selectable for a running measurement and redraws
  as new points are written.
- Analyses (running and finished alike) are computed in a process on the
  Experiment Manager's PC; the GUI sends "analysis, file, settings" and gets
  back a small result. In simulation (`SIMULATING`) the same computation runs
  in the GUI's own process instead.
- An edit to an analysis's computation, once it is in PH-BEAST's checkout,
  takes effect on the next request without restarting anything.
- Each viewer keeps its own controls (selectors such as Image / Shots from /
  Camera, and parameters such as Detection step / Aperture).

## Non-goals

- Pushing results to subscribers (computing after every point whether or not
  anyone is watching). Considered and rejected, see Approaches.
- Changing what experiments record or what the Experiment Manager's feed
  publishes.
- The live stream analyses in `pytweezer/analyses/live/` and the Analysis
  Manager: unrelated, untouched.

## Anti-goals

- The Experiment Manager slowed down by analysis work: the service must not run
  inside the manager process (whose RPC also serves the archive and whose
  responsiveness the queue depends on).
- A fast scan stacking up reloads: a viewer must never have more than one
  request in flight, and must not ask more often than the throttle allows.
- A fallback: outside simulation the GUI never computes locally. If the service
  is unreachable the view says so, as it does today for an unreachable archive.

## Constraints and facts this rests on

- Running files are readable: `MeasurementWriter` flushes after every point and
  readers open with `locking=False`; `storage._read` returns only the first
  `n_done` rows (`storage.py:52-56`, `:636-666`). The Results-tab docstring that
  says otherwise is wrong and gets corrected.
- Today `results.py:584-586` disables declared analyses while a measurement is
  running, and `ComputedAnalysisView` caches its loaded file by path only, so it
  would never see later points.
- Every view's `compute` is already (nearly) a call into the Qt-free functions
  in `pytweezer/analyses/default/`; results are dataclasses of numpy arrays,
  floats, strings, tuples and nested dataclasses (`DipFit` inside
  `TrapFrequencyFit`), or tuples of those (`tweezer_histogram`).
- The archive's RPC target (`ArchiveTarget`) is served from inside the
  Experiment Manager process (`experiment_manager.py:179`).
- Every managed process follows the `python <script> <name>` launch protocol
  and finds itself in `CONFIG`.

## Approaches

- **A. Client computes, refreshes on new points.** Smallest change (enable the
  dropdown entries, invalidate the view's cache when `n_done` grows), but each
  client still pulls raw data over the network and does the maths. Rejected:
  defeats the reason for the change.
- **B. Server computes on request (chosen).** A new process on the manager's PC
  answers `analyse(name, path, settings)` with the result. Each GUI re-requests
  (throttled) when a point arrives. Keeps every viewer's own controls; costs a
  wire format for settings and results.
- **C. Server computes after every point and publishes.** One computation shared
  by all viewers, but parameters (spin boxes) cannot be enumerated, so viewers
  would get defaults or shared settings, and it computes for nobody when no one
  watches. A hybrid (stream defaults, fall back to B when a parameter is
  touched) would fix the controls at the cost of building both. Rejected
  because sharing is not a goal.

## Design (decided)

### The service

- New process `pytweezer/servers/results_analysis.py`, a sipyco RPC server,
  with a `CONFIG["Servers"]` entry (`"Results Analysis"`: `script`, `host` =
  the Experiment Manager's host, `port` from `get_next_port()`,
  `run_at_startup: True`). It must run where the data root is, since it reads
  files directly through `ResultsArchive(data_root())`.
- One RPC method, `analyse(name, path, settings_wire) -> result_wire`. It
  loads the file's results (only those the analysis needs), runs the analysis,
  and returns the encoded result. A per-file analysis that needs one point's
  large result (the cloud fit's mean image) reads it locally on the server.
- It caches the last few loaded files keyed by `(path, n_done, needed
  results)`, so changing a control, or two viewers on one file, does not reload
  it; a new point (higher `n_done`) misses the cache and reloads.
- **Picks up edits automatically**, as the Experiment Manager does by running
  each task in a fresh worker: when the analysis code in the checkout has
  changed since the code that would answer a request was imported, the request
  is answered by freshly imported code. Losing the file cache on such a change
  is acceptable. How (e.g. a worker subprocess replaced when the source of
  `pytweezer/analyses/default/` changes) is the builder's call; the
  requirement is that no stale analysis is ever served after the checkout
  changes, and that the long-lived RPC process itself never needs a restart
  for an analysis edit.
- **Guards against the wrong file**: each request carries the rid the GUI
  expects (from the header it read); the service refuses a file whose rid
  differs ("This file is not the one on PH-BEAST at that path"). This covers a
  non-simulating PC with `PYTWEEZER_DATA_DIR` pointing at its own files, whose
  relative paths would otherwise name a different file on PH-BEAST.
- Errors: a file or analysis error is returned to the caller as an error the
  view shows in its message line ("Could not analyse: …"), like today.

### Qt-free analysis registry

- `pytweezer/analyses/default/` gains a registry, by analysis name, of
  `(needed_results(measurement), compute(measurement, settings, point_result))`.
  The bits of each view's `compute` that are not already in
  `analyses/default/` (notably the cloud-fit view's axis scaling and point
  image) move there. The tweezer histogram's counts/photons variants stay
  distinguished by their settings (`unit`), as now.
- The GUI's `ANALYSES` registry keeps labels and views; the views no longer
  implement `needed_results` or `compute`.

### Wire format

- Settings and results travel as plain dicts/lists/tuples/numpy arrays that
  sipyco's pyon carries. A small codec in `pytweezer/analyses/default/`
  encodes dataclasses (by a registered type name plus fields, recursively) and
  decodes them back into the same classes; only registered types decode.
  Object-dtype arrays are not used by these results; if one appears, encode it
  as the archive already does for text.

### The GUI

- `ComputedAnalysisView` sends `(name, path, settings)` to the service from a
  worker thread instead of loading and computing itself, keeping its existing
  "one in flight, newest pending request replaces older ones, stale results
  discarded" behaviour. `settings` / `show_result` / `unavailable_reason` stay
  as they are in each view.
- Client for the service: a `RemoteAnalyser` shaped like `RemoteArchive`
  (connect on first use, reconnect after failure, its own connection per view,
  a distinct `AnalysisUnavailable` error shown as "Analysis server not
  reachable."). The GUI on PH-BEAST uses it too, over localhost.
- **Simulated vs not** is the only split: when `SIMULATING`, the view uses a
  local analyser with the same interface that runs the same registry and codec
  in-process against the tab's archive (so a simulating laptop analyses its own
  simulated files, and an edited analysis can be tried there before it reaches
  PH-BEAST). Otherwise it always uses `RemoteAnalyser`. The computing code is
  the same in both; only the transport differs, as with
  `ResultsArchive`/`RemoteArchive`. The service process is not needed in
  simulation.
- **Version skew is expected, not an error to prevent.** With edits picked up
  on PH-BEAST at once, its computation and a client's view code (the GUI side,
  `GUI/default_analyses/`, which updates only when that GUI restarts) will
  sometimes disagree: the service doesn't know the analysis name, can't decode
  the settings it is sent, the client can't decode the result, or `show_result`
  fails on it. All of these show one message in the view, something like
  "Can't show this analysis: this GUI and PH-BEAST have different versions of
  it. Update and restart this GUI, or update PH-BEAST.", never a traceback
  dialog or a crash. `show_result` is called inside that guard.
- Running measurements: the dropdown enables their declared analyses (tooltip
  "Updates as points are measured"). When the feed reports a point for the
  selected running measurement, the open analysis view re-reads the file's
  header (no results; cheap) so its controls and `unavailable_reason` reflect
  the points so far (new "Shots from" groups appear), then re-requests the
  analysis, at most once every 2 s per view. When the task finishes, the tab's
  existing reload gives a final request.
- Controls keep their values across refreshes; a newly appeared option does not
  change the current selection. Several views' `set_measurement` currently
  reset controls when given a file (trap frequency's argument, cloud fit's
  Point, temperature's time argument), so a refresh of the same file must be
  told apart from selecting a new one.
- An analysis that needs more points than have run shows its existing message
  (e.g. too few hold times to fit) until it has them.

### Docs and skills

- Fix the Results tab module docstring (`results.py` lines 3-5, 12-15) and the
  `analyses.py` docstrings to describe server-side computation and live updates.
- `add-experiment` skill, "Results-tab analyses": currently says views compute
  through `needed_results`/`settings`/`compute`/`show_result`/
  `unavailable_reason` and that analyses are disabled until the measurement
  finishes. It changes to: the computation is registered in
  `analyses/default/`, the view supplies settings and draws the result, the
  service runs it on the manager's PC (in-process when simulating), analyses
  update while running, a computation edit is live on PH-BEAST at once while a
  view edit needs each GUI restarted, and an edited analysis is tried out in a
  simulating GUI. This is a significant skill change; approving this design
  approves it.
- `pytweezer-architecture` skill: add the new server entry (minor).

### Tests

Following the `write-tests` skill, two focused tests:

- The service analysing a file that is still being written picks up points
  written after its first request (the core behaviour, and the cache key).
- The codec round-trips every registered result and settings type, so a new
  analysis that returns an unregistered type fails in CI rather than in the
  lab.

Existing GUI view tests that hand views a `ResultsArchive(tmp_path)` run with
`PYTWEEZER_SIMULATION=1` (the suite sets it), so they exercise the in-process
analyser; adjust them to the new view interface rather than adding hooks.

## Rollout

The new `Results Analysis` entry takes a `get_next_port()` slot before `Web`
and every `CONFIG["Devices"]` entry, so every later port moves, device
servers' included. PCs on different versions then disagree about every device
port, not just this one. So every lab PC updates together, between runs (ask
first, per CLAUDE.md): pull everywhere, restart the device servers and the
server GUI on PH-BEAST (which starts Results Analysis), then the clients.
Check that PH-BEAST's firewall lets the clients reach the new port; if it
doesn't, they show "Analysis server not reachable." for every analysis,
finished runs included. Mention all of this in the PR.

## Left to the builder

- Concurrency inside the service and the mechanism for picking up edits,
  provided one slow request does not hold up others indefinitely, the cache
  stays effective between edits, and no stale code is served.
- The trailing-edge throttle, RPC timeout, and handling of a transient read
  error on a running file.
- Cache size (a few files; frames files are large).
- Exact module/function names beyond those above.
