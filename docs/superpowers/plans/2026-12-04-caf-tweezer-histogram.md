# CaF Tweezer Loading Histogram Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Results-tab loading histogram for `MergeCaFTweezer` files, in counts and photons, scored with the CaF photometry at sites shifted by one offset fitted on the mean frame.

**Architecture:** The offset fit is a numerical function in `analysis/site_photometry.py`. The calculation in `analyses/default/caf_tweezer_histogram.py` reuses `caf_tweezer_sites`' placement and frame helpers and returns the same `(head, values)` pair as the Rb `tweezer_histogram`, so the Rb `TweezerLoadingPlots` draws it. The view lives in `GUI/default_analyses/caf_tweezer_histogram.py`.

**Tech Stack:** numpy, scipy (via `site_photometry.signal_maps`), PyQt6/pyqtgraph, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-caf-tweezer-histogram-design.md`

## Global Constraints

- Work on branch `caf-tweezer-histogram`; commit with the pre-commit hook (ruff check --fix, ruff format), never `--no-verify`.
- Run only the affected test files (`uv run pytest tests/<file>.py -q`), never the whole suite.
- Google-style docstrings, UK spelling, comments only for what is surprising.
- Analysis names: `caf_tweezer_histogram` (counts) and `caf_tweezer_photon_histogram` (photons). Labels: "CaF tweezer loading histogram (counts)" and "CaF tweezer loading histogram (photons)".
- The offset shifts the whole array; scale and angle stay at the calibration. It is fitted on every shot taken with the selected array, not only the Shots from group.
- Photons = counts × HamCam conversion factor / 0.7, with **no** offset subtracted (the ring has already removed it).

## Review Focus

- A scan of `spacing` (or any array argument) with "all points" selected: refused with the "differently placed SLM arrays; pick one scan value in Shots from" message, not a crash. Test in Task 2.
- A site near the frame edge, where some search offsets would push its ring off the frame: those offsets are skipped and the fit still returns. Test in Task 1.
- A running file with very few shots, where the two-Gaussian threshold fit fails: the fallback threshold is used and the plots still draw. This is covered by `loading_statistics`' existing fallback; Task 2's faint-frame test exercises it.
- Files recorded before this change declare only `caf_tweezer_sites`, so they won't offer the histogram. That is by design (`declared_analyses`): say so in the hand-over, no test.
- Single-image `MergeCaFTweezer`/`HamCamBackground` files (`hamcam_image` with `hamcam_background`): handled by the shared `site_frames` helper. Task 2 builds its file with `hamcam_image`.

---

### Task 0: Commit the live-analysis fix on the branch

The working tree holds the fix that places CaF sites from the array arguments (uncommitted on `main`): `pytweezer/analyses/default/caf_tweezer_sites.py`, `pytweezer/GUI/default_analyses/caf_tweezer_sites.py`, `pytweezer/experiments/merge_caf_tweezer.py`, `.claude/skills/caf-tweezer-site-analysis/SKILL.md`, `tests/test_caf_tweezer_sites.py`. Leave `docs/superpowers/sequecner-task-14-review.md` alone: it isn't ours.

- [ ] **Step 1:** `git switch -c caf-tweezer-histogram`
- [ ] **Step 2:** `uv run pytest tests/test_caf_tweezer_sites.py tests/test_results_analyses.py -q`. Expected: all pass.
- [ ] **Step 3:** Stage those five files and commit: "CaF tweezer sites: place them from the array arguments, so running files analyse".
- [ ] **Step 4:** Stage the spec and this plan, and commit: "Design and plan: CaF tweezer loading histogram".

### Task 1: `fit_array_offset`

**Files:**
- Modify: `pytweezer/analysis/site_photometry.py`
- Test: `tests/test_site_photometry.py`

**Interfaces:**
- Produces: `OFFSET_MIN_Z: float = 5.0` and
  `fit_array_offset(frame: np.ndarray, sites: np.ndarray, aperture: float, ring_inner: float, ring_outer: float, search_radius: int) -> tuple[int, int] | None`.
  `frame` is one `(H, W)` frame; `sites` is `(n, 2)` `(y, x)`; the return is `(dy, dx)` in whole pixels, or `None` when no offset clears `OFFSET_MIN_Z`.

- [ ] **Step 1: Write the failing tests** in `tests/test_site_photometry.py`:

```python
SITES = np.array([[40.0, 60.0], [40.0, 40.0]])

def spots(shape, centres, amplitude=50.0):
    rows, columns = np.mgrid[: shape[0], : shape[1]]
    return sum(amplitude * np.exp(-((rows - y) ** 2 + (columns - x) ** 2) / 8) for y, x in centres)

def test_array_offset_is_the_shift_that_puts_the_sites_on_the_spots():
    noise = np.random.default_rng(1).normal(size=(80, 100))
    frame = spots((80, 100), SITES + [2, -3]) + noise
    assert fit_array_offset(frame, SITES, 4, 8, 12, 6) == (2, -3)

def test_no_offset_is_fitted_to_a_frame_without_spots():
    frame = np.random.default_rng(2).normal(size=(80, 100))
    assert fit_array_offset(frame, SITES, 4, 8, 12, 6) is None

def test_offsets_that_push_a_ring_off_the_frame_are_skipped():
    near_edge = np.array([[14.0, 50.0]])
    frame = spots((80, 100), near_edge + [1, 0]) + np.random.default_rng(3).normal(size=(80, 100))
    assert fit_array_offset(frame, near_edge, 4, 8, 12, 6) == (1, 0)
```

- [ ] **Step 2:** `uv run pytest tests/test_site_photometry.py -q`. Expected: ImportError for `fit_array_offset`.
- [ ] **Step 3: Implement `fit_array_offset`.** Compute `maps = signal_maps(frame[None], ...)[0]` once. For every whole-pixel `(dy, dx)` with `|dy|, |dx| <= search_radius`, skip it if any shifted `np.rint(sites)` pixel is within `ceil(ring_outer)` of the edge; otherwise sum `maps` at the shifted pixels. Take the best total. Judge it against `empty_positions(frame.shape, best_sites, aperture, ring_outer)`: with `m`, `s` the mean and standard deviation of `maps` there, accept if `(best - n * m) / (s * sqrt(n)) > OFFSET_MIN_Z`. Return `None` if fewer than two empty positions or no offset fits on the frame. Add a module-docstring sentence on the offset fit and the threshold, which exceeds the largest chance value of the roughly 170 offsets searched.
- [ ] **Step 4:** `uv run pytest tests/test_site_photometry.py -q`. Expected: all pass.
- [ ] **Step 5:** Commit: "site_photometry: fit one offset that puts an array's sites on its spots".

### Task 2: the `caf_tweezer_histogram` calculation

**Files:**
- Modify: `pytweezer/analyses/default/caf_tweezer_sites.py` (extract two helpers; behaviour unchanged)
- Create: `pytweezer/analyses/default/caf_tweezer_histogram.py`
- Modify: `pytweezer/analyses/default/registry.py`
- Test: `tests/test_caf_tweezer_histogram.py`

**Interfaces:**
- Consumes: `fit_array_offset`, `OFFSET_MIN_Z` (Task 1); from `caf_tweezer_sites`: `images`, `missing`, `needed_results`, `point_arrays`, `site_positions`, `IMAGES`; `merge_overlapping`, `score_sites`; `point_groups` (`tweezer_histogram`); `loading_statistics` (`analysis/array_loading.py`); `hamcam_conversion` (`analysis/analysis.py`).
- Produces, in `caf_tweezer_sites.py`:
  - `selected_array(measurement: Measurement, mask: np.ndarray) -> tuple[tuple, tuple, tuple]`: the `(x_um, y_um, blaze_um)` shared by the masked points. Raises `ValueError("these shots were taken with differently placed SLM arrays; pick one scan value in Shots from")`.
  - `site_frames(measurement: Measurement, image: str, mask: np.ndarray) -> tuple[np.ndarray, bool]`: the masked frames as float, less their background frames when the file has them, and whether it did. `caf_tweezer_sites()` uses both.
- Produces, in `caf_tweezer_histogram.py`:
  - `@dataclass(frozen=True) class CafHistogramSettings: image: str | None = None; unit: str = "counts"; group: int | None = None; aperture: float = 4.0; ring_inner: float = 8.0; ring_outer: float = 12.0; search_radius: int = 6; fallback_threshold: float = 100.0` (the fallback threshold is in photons, as in Rb).
  - `caf_tweezer_histogram(measurement: Measurement, settings: CafHistogramSettings) -> tuple[dict, np.ndarray | None]`. `values` are `(shots, sites)` in `settings.unit`. `head` holds `shots`, `sites`, `unit`, `image` and `offset` (`[dy, dx]` or `None`), merged with `loading_statistics(values, {i: (row, col)}, fallback)`, whose site rows and columns are the integer pixels scored. On "no shots in this selection" or differently placed arrays: `(head | {"error": message}, None)`.
- Registry: both names map to `Computation(caf_tweezer_sites.needed_results, ...)` returning the pair; add `CafHistogramSettings` to `WIRE_TYPES`.

- [ ] **Step 1: Write the failing tests** in `tests/test_caf_tweezer_histogram.py`. Build the file as `tests/test_caf_tweezer_sites.py` does: import `TwoTraps` and `TRAP_PIXELS` from it, 40 planned points, ROI origin `(50, 20)`, `hamcam_image` per point. Monkeypatch `pytweezer.analysis.analysis.ExpParameterManager` with a fake giving `conversion_factor_speed<N>: 1.4` and offset `0.0` for the default readout speed (as `tests/test_array_loading.py` does).

```python
def test_shots_are_scored_at_the_sites_shifted_onto_the_spots(tmp_path):
    # Spots at TRAP_PIXELS + (2, -3); site 0 (x 60) lit in even shots only, site 1 (x 40) in all.
    head, values = caf_tweezer_histogram(running_file(...), CafHistogramSettings())
    assert head["offset"] == [2, -3]
    assert list(zip(head["site_rows"], head["site_cols"])) == [(42, 57), (42, 37)]
    assert head["site_loading"] == pytest.approx([0.5, 1.0])

def test_a_frame_too_faint_to_fit_is_scored_at_the_calibrated_sites(tmp_path):
    head, values = caf_tweezer_histogram(running_file(..., amplitude=0.0), CafHistogramSettings())
    assert head["offset"] is None
    assert list(zip(head["site_rows"], head["site_cols"])) == [(40, 60), (40, 40)]
    assert values.shape == (40, 2)

def test_photons_are_the_counts_times_the_conversion_factor(tmp_path):
    counts = caf_tweezer_histogram(m, CafHistogramSettings())[1]
    photons = caf_tweezer_histogram(m, CafHistogramSettings(unit="photons"))[1]
    np.testing.assert_allclose(photons, counts * 1.4 / 0.7)

def test_shots_with_differently_placed_arrays_are_refused(tmp_path):
    # scan `spacing` over 20 µm and 30 µm
    head, values = caf_tweezer_histogram(m, CafHistogramSettings())
    assert values is None and "pick one scan value" in head["error"]
```

- [ ] **Step 2:** `uv run pytest tests/test_caf_tweezer_histogram.py -q`. Expected: ImportError.
- [ ] **Step 3:** Extract `selected_array` and `site_frames` into `caf_tweezer_sites.py` and make `caf_tweezer_sites()` use them. Run `uv run pytest tests/test_caf_tweezer_sites.py -q`. Expected: it passes.
- [ ] **Step 4: Implement `caf_tweezer_histogram`.** Steps: mask from `settings.group`; the array from `selected_array`. The fit frames are every point whose `point_arrays` entry equals that array, via `site_frames`. Sites come from `merge_overlapping(site_positions(...), aperture)`, plus `fit_array_offset` on the fit frames' mean when it isn't `None`. Counts are `score_sites(selected frames, sites, ...).counts`. For photons, multiply by `factor / 0.7` from `hamcam_conversion(constants.get("hamcam_readout_speed"))`. For counts, convert the fallback threshold back with `0.7 / factor`. Register both names and the settings type in `registry.py`.
- [ ] **Step 5:** `uv run pytest tests/test_caf_tweezer_histogram.py tests/test_caf_tweezer_sites.py tests/test_results_analysis_service.py -q`. Expected: all pass.
- [ ] **Step 6:** Commit: "caf_tweezer_histogram: CaF loading histogram at sites fitted on the mean frame".

### Task 3: the view, the entries and the experiment

**Files:**
- Create: `pytweezer/GUI/default_analyses/caf_tweezer_histogram.py`
- Modify: `pytweezer/GUI/default_analyses/__init__.py` (merge its `ANALYSES`)
- Modify: `pytweezer/experiments/merge_caf_tweezer.py:54` (`analyses = ("caf_tweezer_sites", "caf_tweezer_histogram", "caf_tweezer_photon_histogram")`)
- Modify: `.claude/skills/caf-tweezer-site-analysis/SKILL.md` (one line naming the histogram analysis and its offset fit)
- Test: `tests/test_caf_tweezer_histogram.py`

**Interfaces:**
- Consumes: `CafHistogramSettings` and `caf_tweezer_histogram`'s `(head, values)` (Task 2); `TweezerLoadingPlots(show_site_labels=True)`; `ComputedAnalysisView`, `AnalysisEntry`; `refill`, `refill_shots_from` (`GUI/default_analyses/cloud.py`); `CompactDoubleSpinBox`.
- Produces: `CafTweezerHistogramView(unit: str = "counts")` and `ANALYSES` with the two entries.

- [ ] **Step 1: Write the failing test.**

```python
def test_the_view_draws_a_running_file(qapp, tmp_path):
    view = CafTweezerHistogramView()
    view.set_measurement(archive, relative, archive.load(relative, results=[]))
    assert until(lambda: "loading" in view.plots.readout.text(), qapp=qapp)
    assert "shifted by (2, -3) px" in view.placement.text()
```

- [ ] **Step 2:** Run it. Expected: ImportError.
- [ ] **Step 3: Implement the view**, modelled on `TweezerHistogramView` and `CafTweezerSitesView`. Its controls are Image (filled from `images()`, hidden when there is only one), Shots from, Aperture, Ring from, to (the spin boxes `CafTweezerSitesView` uses) and Search radius (0–30 px). `unavailable_reason` is `missing()`. Show `head` in `TweezerLoadingPlots`, and show the placement in a `placement` QLabel: "Sites shifted by (dy, dx) px from the calibration" or "Mean frame too faint to fit: sites at the calibration". Merge `ANALYSES`, update `MergeCaFTweezer.analyses`, and add the skill line.
- [ ] **Step 4:** `uv run pytest tests/test_caf_tweezer_histogram.py tests/test_results_analyses.py tests/test_merge_caf_tweezer.py -q`. Expected: all pass.
- [ ] **Step 5:** Run the calculation against the lab copies of runs 1445 and 1448 in the scratchpad (`/tmp/claude-1000/s/643407819157/scratchpad/data`), and screenshot the view offscreen to check it by eye.
- [ ] **Step 6:** Commit: "Results tab: CaF tweezer loading histogram view", then push the branch and open a PR.
