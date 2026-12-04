# Server-side, live Results-tab analyses: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Results tab's analyses are computed by a service on the server PC (in-process when simulating) and update while a measurement is still running.

**Architecture:** A Qt-free registry maps each analysis name to `needed_results` + `compute`; one function, `analyse_file`, loads a file (cached by `n_done`), checks its rid, runs the computation and returns a wire-encoded reply. A new `Results Analysis` sipyco RPC process on the Experiment Manager's PC runs `analyse_file` in a process pool that is replaced whenever the analysis code on disk changes; GUIs call it through `RemoteAnalyser`, or call `analyse_file` directly through `LocalAnalyser` when `SIMULATING`. `ComputedAnalysisView` sends settings and draws the reply; the Results tab enables analyses for running files and refreshes the open one at most every 2 s as points arrive.

**Tech Stack:** Python 3.11, PyQt6, sipyco `pc_rpc` + pyon, h5py, `concurrent.futures.ProcessPoolExecutor`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-server-side-results-analyses-design.md`

## Global Constraints

- Branch `server-side-results-analyses` (already exists, holds the spec). Commit per task; follow CLAUDE.md's ruff/pre-commit steps; never `--no-verify`.
- Run only the affected test files (`uv run pytest tests/<file>.py -q`), never the whole suite. GUI tests need `QT_QPA_PLATFORM=offscreen` in a non-interactive shell.
- The service never runs inside the Experiment Manager process.
- Outside simulation the GUI never computes locally; inside simulation it always does (`SIMULATING` from `pytweezer.configuration.config`).
- Refresh throttle for a running measurement's open analysis: at most once every 2 s per view, one request in flight.
- Messages (exact copy):
  - unreachable: `Analysis server not reachable.`
  - version skew: `Can't show this analysis: this GUI and PH-BEAST have different versions of it. Update and restart this GUI, or update PH-BEAST.`
  - wrong file: `This file is not the one on PH-BEAST at that path.`
  - running-measurement tooltip: `Updates as points are measured`
  - other failures: `Could not analyse: <error>` (unchanged)
- UK English, Google-style docstrings describing current behaviour only; comment only the surprising.
- Use `get_logger`, never `logging.getLogger`.
- No parameters, hooks or fallbacks added to production code for tests' sake.
- Do not touch PH-BEAST: no SSH, no restarts. Rollout is the user's call after the PR.

## Review Focus

1. **A fast scan** (points every ~100 ms) on a frames file: one header read and one analysis request per 2 s, never a queue of them. → Task 6 test `test_a_burst_of_points_refreshes_the_analysis_once`.
2. **Selecting another measurement while a live refresh is pending**: the delayed refresh must not put the old file back on the view. → Task 6 test `test_a_pending_live_refresh_is_dropped_when_another_file_is_selected`.
3. **Refreshing a running file keeps the viewer's choices** (cloud fit's Point, trap frequency's argument) rather than resetting them as selecting a new file does. → Task 5 test `test_refreshing_the_same_file_keeps_the_chosen_point`.
4. **A transient read error on a file being written** (an `OSError` mid-flush) shows "Could not analyse" once and the next request succeeds; nothing bad is cached. → Task 2 test `test_a_failed_load_is_not_cached`.
5. **A reply the view cannot draw** (a client older or newer than PH-BEAST) shows the version-skew message, never a traceback. → Task 5 test `test_a_result_the_view_cannot_draw_shows_the_version_message`.

---

### Task 1: Wire codec for settings and results

**Files:**
- Create: `pytweezer/experiment/wire.py`
- Modify: `pytweezer/experiment/archive.py` (replace `_to_wire`/`_from_wire`/`_OBJECT_ARRAY` with imports from `wire`)
- Test: `tests/test_wire.py`

**Interfaces:**
- Produces:
  - `class VersionMismatch(Exception)`: raised when an encoded value names a type the decoder does not know, or whose fields no longer match.
  - `to_wire(value: Any) -> Any`: recursively encodes dicts, lists, tuples (kept as tuples), object-dtype arrays (as today: `{"__object_array__": flat_list, "shape": shape}`) and dataclass instances (`{"__dataclass__": type(value).__name__, "fields": {name: to_wire(v)}}`); everything else (numpy arrays/scalars, floats, str, None) passes through for pyon.
  - `from_wire(value: Any, types: Mapping[str, type] = {}) -> Any`: the inverse; a `__dataclass__` whose name is not in `types`, or whose fields make the constructor raise `TypeError`, raises `VersionMismatch`.

- [ ] **Step 1: Write the failing tests** in `tests/test_wire.py`:

```python
@dataclass(frozen=True)
class Old:
    a: float

@dataclass(frozen=True)
class New:
    a: float
    b: tuple

def test_dataclasses_round_trip_with_their_contents():
    value = {"fit": New(a=1.0, b=(np.arange(3), "x")), 3: [np.array(["s"], dtype=object)]}
    back = from_wire(pyon.decode(pyon.encode(to_wire(value))), {"New": New})
    assert back["fit"].b[1] == "x" and isinstance(back["fit"].b, tuple)
    np.testing.assert_array_equal(back["fit"].b[0], np.arange(3))
    assert back[3][0].dtype == object and back[3][0][0] == "s"

def test_an_unknown_or_changed_type_is_a_version_mismatch():
    with pytest.raises(VersionMismatch):
        from_wire(to_wire(New(a=1.0, b=())), {})
    with pytest.raises(VersionMismatch):
        from_wire(to_wire(New(a=1.0, b=())), {"New": Old})
```

- [ ] **Step 2: Run** `uv run pytest tests/test_wire.py -q`. Expected: FAIL, `ModuleNotFoundError: pytweezer.experiment.wire`.
- [ ] **Step 3: Implement `pytweezer/experiment/wire.py`** with the interfaces above; point `archive.py` at it (behaviour of the archive's wire format unchanged).
- [ ] **Step 4: Run** `uv run pytest tests/test_wire.py tests/test_results_archive.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `Add a wire codec that carries dataclasses, shared with the archive`.

---

### Task 2: Qt-free registry and `analyse_file`

**Files:**
- Create: `pytweezer/analyses/default/registry.py`, `pytweezer/analyses/default/service.py`
- Modify: `pytweezer/analyses/default/cloud.py` (gain `CloudFitDrawing`, `TemperatureDrawing`, `axis_scale`, `cloud_fit_drawing`, moved from `GUI/default_analyses/cloud.py`), `pytweezer/analyses/default/__init__.py` docstring
- Test: `tests/test_results_analysis_service.py`

**Interfaces:**
- Consumes: Task 1 `to_wire`, `from_wire`, `VersionMismatch`.
- Produces:
  - `registry.PointReader = Callable[[str, int], Any]` (result name, point index → that point's value).
  - `@dataclass(frozen=True) class Computation: needed_results: Callable[[Measurement], list[str]]; compute: Callable[[Measurement, Any, PointReader], Any]`.
  - `registry.COMPUTATIONS: dict[str, Computation]` with keys `tweezer_histogram`, `tweezer_photon_histogram` (both `tweezer_histogram`; the unit is in `HistogramSettings`), `cloud_fit`, `cloud_temperature`, `trap_frequency`, `trap_lifetime`, `caf_tweezer_sites`. Settings keep their current shapes: `HistogramSettings`; `(camera, axis, row)`; `(camera, argument, seconds_per_unit)`; `(argument, min_relative_depth)`; `argument`; `SiteSettings`. `caf_tweezer_sites` returns `(SiteAnalysis, SiteSettings)` as the view expects today.
  - `registry.WIRE_TYPES: dict[str, type]`: every dataclass a setting or result can contain (`HistogramSettings`, `SiteSettings`, `SiteAnalysis`, `LifetimeFit`, `DipFit`, `TrapFrequencyFit`, `CloudFitDrawing`, `TemperatureDrawing`, plus any dataclass inside `cloud_temperature`'s result dict, e.g. `TofFit`, `GravityFit`; check by running it).
  - `cloud.cloud_fit_drawing(measurement, camera: str, axis: str, row: int, point_result: PointReader) -> CloudFitDrawing`: today's `CloudFitView.compute` body.
  - `service.analyse_file(root: str, name: str, path: str, rid: int, settings_wire: Any) -> dict`: returns `{"result": to_wire(result)}` or `{"error": kind, "message": str}` with `kind` in `"version"` (unknown name, or settings fail to decode), `"wrong_file"` (header rid ≠ `rid`; message is the exact wrong-file copy), `"failed"` (any other exception; logged with `logger.exception`). Loads the header (`results=[]`), then the needed results, through `ResultsArchive(root)`; keeps the last `_FILES_KEPT = 4` loads keyed `(root, path, n_done, tuple(needed))` behind a lock; a failed load is never cached.

- [ ] **Step 1: Write the failing tests** in `tests/test_results_analysis_service.py`. Build a file with `tests.helpers.write_run` recording `survival` over the default `x` = 1, 2, 3 V scan; simulate a running file by setting attrs with `h5py.File(path, "r+")` (`status="running"`, `n_done=2`).

```python
def test_a_running_file_is_reanalysed_with_its_new_points(tmp_path): ...
    reply = analyse_file(str(tmp_path), "trap_lifetime", rel, rid, to_wire("x"))
    assert len(from_wire(reply["result"], WIRE_TYPES).hold_time) == 2
    # set n_done=3
    assert len(from_wire(analyse_file(...)["result"], WIRE_TYPES).hold_time) == 3

def test_a_file_with_another_rid_is_refused(tmp_path):
    assert analyse_file(str(tmp_path), "trap_lifetime", rel, rid + 1, to_wire("x")) == {
        "error": "wrong_file", "message": "This file is not the one on PH-BEAST at that path."}

def test_an_unknown_analysis_is_a_version_mismatch(tmp_path):
    assert analyse_file(..., "from_the_future", ...)["error"] == "version"

def test_a_failed_load_is_not_cached(tmp_path, monkeypatch):
    # make ResultsArchive.load raise OSError once, then behave
    assert analyse_file(...)["error"] == "failed"
    assert "result" in analyse_file(...)

def test_cloud_fit_reads_only_the_chosen_points_mean_image(tmp_path, monkeypatch):
    # replaces the two RecordingArchive view tests in tests/test_results_analyses.py:
    # patch service.ResultsArchive with a recording subclass; the cloud-fit file
    # comes from cloud_fit_file() in tests/test_results_analyses.py (move it to
    # tests/helpers.py if importing it would be circular)
    assert no load asked for a "*_mean_image" result
    assert point reads == [("thorcam_mean_image", 3)] for settings ("thorcam", "x", 3)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_results_analysis_service.py -q`. Expected: FAIL on import.
- [ ] **Step 3: Implement** the registry, the moved cloud pieces and `analyse_file` (the GUI views still have their own `compute` until Task 5; have `GUI/default_analyses/cloud.py` import the moved names so it keeps working).
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_results_analysis_service.py tests/test_cloud_results.py tests/test_results_analyses.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `Run any Results-tab analysis from a file, Qt-free, with a load cache`.

---

### Task 3: `LocalAnalyser`, `RemoteAnalyser`, `default_analyser`

**Files:**
- Create: `pytweezer/analyses/default/analyser.py`
- Modify: `pytweezer/configuration/config.py` (add the `Results Analysis` entry under `Servers`, after `Experiment Manager`, so `analysis_address()` resolves; its script arrives in Task 4)
- Test: `tests/test_results_analysis_service.py`

**Interfaces:**
- Consumes: Task 2 `analyse_file`, `WIRE_TYPES`; Task 1 codec.
- Produces:
  - `RPC_TARGET = "analysis"`; `SERVER_NAME = "Results Analysis"`.
  - CONFIG entry `"Results Analysis": {"run_at_startup": True, "script": "../pytweezer/servers/results_analysis.py", "host": SERVER_HOST, "port": get_next_port()}` with a one-line comment that it must be on the Experiment Manager's PC because it reads the data root directly.
  - `analysis_address() -> tuple[str, int]`: `connect_host(conf["host"]), conf["port"]`.
  - Exceptions: `AnalysisUnavailable(ConnectionError)`, `AnalysisFailed(Exception)`, `WrongFile(Exception)`; plus `VersionMismatch` re-exported from `experiment.wire`.
  - `LocalAnalyser(root: Path | str)` and `RemoteAnalyser(address: tuple[str, int] | None = None, timeout: float = 60.0)` both with `analyse(name: str, path: str, rid: int, settings: Any) -> Any` (raises the exceptions above according to the reply's `error` kind; decodes the result with `WIRE_TYPES`), `LocalAnalyser` going through `to_wire`/`from_wire` too so simulation exercises the codec. `RemoteAnalyser` connects on first use, reconnects after a failure and maps connection errors to `AnalysisUnavailable`, as `RemoteArchive._call` does; `close()`.
  - `default_analyser(archive) -> LocalAnalyser | RemoteAnalyser`: `LocalAnalyser(archive.root)` when `SIMULATING`, else `RemoteAnalyser()`.

- [ ] **Step 1: Write the failing test:**

```python
def test_an_unreachable_service_is_unavailable():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    with pytest.raises(AnalysisUnavailable):
        RemoteAnalyser(("127.0.0.1", port), timeout=1).analyse("trap_lifetime", "x.h5", 1, "x")
```

- [ ] **Step 2: Run it.** Expected: FAIL on import.
- [ ] **Step 3: Implement `analyser.py`** and the CONFIG entry.
- [ ] **Step 4: Run** `uv run pytest tests/test_results_analysis_service.py tests/test_simulation_mode.py -q`. Expected: PASS (the latter checks CONFIG still resolves when simulating).
- [ ] **Step 5: Commit** `Add the Results Analysis clients and its CONFIG entry`.

---

### Task 4: The `Results Analysis` server process

**Files:**
- Create: `pytweezer/servers/results_analysis.py`
- Modify: `.claude/skills/pytweezer-architecture/SKILL.md` (add `Results Analysis` to the `CONFIG["Servers"]` list, line ~48: computes Results-tab analyses for other PCs; same PC as the Experiment Manager; minor edit)

**Interfaces:**
- Consumes: Task 3 `RPC_TARGET`, `SERVER_NAME`; Task 2 `analyse_file`; `data_root()`.
- Produces:
  - `code_fingerprint(package_dir: Path) -> tuple`: sorted `(relative path, st_mtime_ns, st_size)` of every `*.py` under the `pytweezer` package except `pytweezer/GUI/`.
  - `class AnalysisTarget(root: Path, workers: int = 2)` with `async def analyse(self, name, path, rid, settings_wire) -> dict`: computes `code_fingerprint` per request; on a change replaces its `ProcessPoolExecutor(max_workers=workers)` with a new one (old one `shutdown(wait=False)` so in-flight requests finish); submits `analyse_file(str(root), …)` and awaits it with `asyncio.wrap_future`. The RPC process itself never imports the analysis modules' computations beyond referencing `analyse_file` for pickling.
  - `main()`: `python results_analysis.py <name>` launch protocol (name defaults to `SERVER_NAME`, optional `Servers/` prefix stripped as in `experiment_manager.main`), `sipyco.pc_rpc.simple_server_loop({RPC_TARGET: AnalysisTarget(data_root())}, conf["host"], conf["port"], allow_parallel=True)`, logging via `get_logger("Results Analysis")`. Guard with `if __name__ == "__main__":` (spawned workers on Windows re-import the main module).

No automated test: the pool swap is process plumbing the suite can't exercise cheaply, and `analyse_file` is covered by Task 2.

- [ ] **Step 1: Implement** the module.
- [ ] **Step 2: Verify by hand on this laptop**, simulating, with a throwaway data root in the scratchpad: start `PYTWEEZER_SIMULATION=1 PYTWEEZER_DATA_DIR=<scratch> uv run python pytweezer/servers/results_analysis.py`, make a file there with a scratch script using `tests.helpers.write_run`, and call it with `RemoteAnalyser(("127.0.0.1", port)).analyse("trap_lifetime", rel, rid, "x")` from a scratch script. Expected: a `LifetimeFit`. Then `touch pytweezer/analyses/default/trap_lifetime.py`, call again. Expected: a result, and the server log shows a new pool. Stop the server and delete the scratch files.
- [ ] **Step 3: Commit** `Add the Results Analysis server, picking up analysis edits as they land`.

---

### Task 5: Views send settings and draw replies

**Files:**
- Modify: `pytweezer/GUI/experiments/analyses.py` (`ComputedAnalysisView`, module docstring), every view in `pytweezer/GUI/default_analyses/*.py` and its `ANALYSES` lambdas, `pytweezer/GUI/default_analyses/__init__.py` docstring
- Test: `tests/test_results_analyses.py`

**Interfaces:**
- Consumes: Task 3 `default_analyser`, exceptions; Task 2 moved cloud names.
- Produces:
  - `ComputedAnalysisView.__init__(self, analysis: str, parent=None)`; subclasses pass their `ANALYSES` name (`TweezerHistogramView(unit)` passes `"tweezer_histogram"` for counts and `"tweezer_photon_histogram"` for photons).
  - Subclasses implement only `settings`, `show_result`, `unavailable_reason` (and their `set_measurement` overrides). `needed_results`, `compute`, `point_result`, `_loaded`, `_point_results`, `_clone` go.
  - `is_refresh(self, path: str) -> bool`: whether `path` is the file already shown; subclass `set_measurement` overrides call it *before* `super().set_measurement` and keep choices on a refresh (`refill(..., keep=True)`, no default-argument guess).
  - The worker thread calls `self._analyser.analyse(self.analysis, path, measurement.attrs["rid"], settings)`; `self._analyser = default_analyser(archive)` whenever the archive changes. Errors map to the Global Constraints messages (`AnalysisUnavailable` → unreachable, `VersionMismatch` → version skew, `WrongFile` → its message, else `Could not analyse: …`). `show_result` runs inside a guard: an exception there logs it, calls `show_result(None)` (itself guarded) and shows the version-skew message.

- [ ] **Step 1: Adapt the existing tests** in `tests/test_results_analyses.py`: tests that monkeypatch `tweezer_analysis.tweezer_histogram` instead `monkeypatch.setitem(COMPUTATIONS, "tweezer_histogram", Computation(needed_results, fake))`; the `ArchiveUnavailable` case of `test_view_shows_the_compute_error_instead_of_raising` becomes `AnalysisUnavailable("down")` → `"Analysis server not reachable."`, injected by patching `pytweezer.GUI.experiments.analyses.default_analyser` to return an object whose `analyse` raises it; delete the two `RecordingArchive` view tests (Task 2 covers them). Add:

```python
def test_refreshing_the_same_file_keeps_the_chosen_point(qapp, tmp_path):
    archive = ResultsArchive(tmp_path)
    relative = cloud_fit_file(tmp_path)
    view = open_cloud_view(qapp, archive, relative)
    view.point.setCurrentIndex(3)
    view.set_measurement(archive, relative, archive.load(relative, results=[]))
    assert view.point.currentIndex() == 3

def test_a_result_the_view_cannot_draw_shows_the_version_message(qapp, tmp_path, monkeypatch):
    monkeypatch.setitem(COMPUTATIONS, "tweezer_histogram",
                        Computation(lambda m: [], lambda m, s, p: ("not", "a", "histogram")))
    view = open_view(ResultsArchive(tmp_path), frames_file(tmp_path))
    assert until(lambda: "different versions" in view.message.text(), qapp=qapp)
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_results_analyses.py -q`. Expected: the new and adapted tests FAIL.
- [ ] **Step 3: Implement** the view changes.
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_results_analyses.py tests/test_results_browser.py tests/test_trap_frequency_analysis.py tests/test_trap_lifetime_analysis.py tests/test_tweezer_histogram.py tests/test_cloud_results.py -q`, plus any test file that `grep -l "default_analyses" tests/` adds. Expected: PASS.
- [ ] **Step 5: Commit** `Results-tab views ask an analyser and only draw`.

---

### Task 6: Live analyses of running measurements in the Results tab

**Files:**
- Modify: `pytweezer/GUI/experiments/results.py` (module docstring lines 1-28, `_fill_analyses`, `_point_received`, new refresh timer), `.claude/skills/add-experiment/SKILL.md` ("Results-tab analyses", lines 174-191: rewrite as the spec's Docs section says; approved with the spec)
- Test: `tests/test_results_browser.py`, `tests/test_results_analyses.py`

**Interfaces:**
- Consumes: Task 5 view API.
- Produces:
  - `_LIVE_ANALYSIS_REFRESH_MS = 2000`.
  - `_fill_analyses`: a running measurement's known analyses are enabled with tooltip `Updates as points are measured`.
  - `_point_received` for the selected running measurement starts a single-shot `QTimer` (interval `_LIVE_ANALYSIS_REFRESH_MS`) if it isn't already running. On timeout, if the current page is a computed analysis view and the same running file is still selected, read its header off the GUI thread (`self._loader.load(path, results=[])`, through `_read_in_background` under its own kind) and pass it to `view.set_measurement(self.archive, path, header)`; drop the answer if the selection changed meanwhile. The finished-task reload already re-sends the final header.

- [ ] **Step 1: Write the failing tests.** Replace `test_analyses_are_disabled_while_the_measurement_runs` with `test_analyses_of_a_running_measurement_are_offered` (same set-up; expects `("Tweezer loading histogram (counts)", True)`). In `tests/test_results_analyses.py`, with `class HistogramImages(ImagesArray): analyses = ("tweezer_histogram",)` and a frames file from it (status `running`, `n_done=10`), a `ResultsPanel(root=tmp_path, feed=FakeFeed())` with "Show running" checked, the file selected, the analysis chosen and its view's `sites`/`detection_step` set as `open_view` does:

```python
def test_a_running_measurements_analysis_follows_new_points(qapp, tmp_path):
    assert until(lambda: "10 shots" in view.plots.readout.text(), qapp=qapp)
    set n_done=20; feed.point_received.emit({"rid": rid, "index": 19, "values": {}, "scalars": {}})
    assert until(lambda: "20 shots" in view.plots.readout.text(), timeout=5, qapp=qapp)

def test_a_burst_of_points_refreshes_the_analysis_once(qapp, tmp_path):
    # count header loads with a recording ResultsArchive passed as archive=
    emit point_received 20 times within 100 ms; settle for 2.5 s
    assert header loads after the burst == 1

def test_a_pending_live_refresh_is_dropped_when_another_file_is_selected(qapp, tmp_path):
    emit a point, then select a second (finished) file before 2 s pass; wait 2.5 s
    assert the view's current path is the second file
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run pytest tests/test_results_browser.py tests/test_results_analyses.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the tab changes and correct the module docstring (running files are readable mid-run; analyses are computed by the Results Analysis service, in-process when simulating, and follow a running measurement). Rewrite the add-experiment skill section.
- [ ] **Step 4: Run** the same command. Expected: PASS. Then `uv run ruff check . && uv run ruff format --check .` and `cd docs && uv run make html` (needs `uv sync --group docs`). Expected: clean, docs build.
- [ ] **Step 5: Commit** `Results tab: analyses follow a running measurement`.

---

## After the last task

Push the branch and open a PR to `main`. Its description states the rollout order from the spec: update PH-BEAST and start `Results Analysis` there first (between runs, with the user's go-ahead), then update the clients; until then updated clients show `Analysis server not reachable.` for every analysis.
