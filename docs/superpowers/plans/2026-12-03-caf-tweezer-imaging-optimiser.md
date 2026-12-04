# CaF Tweezer Λ-Imaging Optimiser Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Bayesian optimiser that tunes the Λ imaging light (two amplitudes, global offset, relative offset) of the CaF three-image tweezer run for the most fluorescence at the tweezer sites.

**Architecture:** Bayesian dimensions gain an on/off switch (`Dimension(run=...)`). Two pure functions in `analysis/` place the SLM array on the HamCam frame and sum the site signals. `OptimiseCaFTweezerImaging(BayesianOptimisation, MergeCaFTweezerThreeShot)` takes `shots` shots per evaluation and scores `imaging_image − background`. The two HamCamBackground experiments bind the four imaging parameters to saved parameters. The MOTMaster script change is a copy for the user to install.

**Tech Stack:** Python 3.11, numpy/scipy, skopt, pytest; C# MOTMaster script (copy only).

**Spec:** `docs/superpowers/specs/2026-12-03-caf-tweezer-imaging-optimiser-design.md`

## Global Constraints

- Never edit `C:\ControlPrograms\EDMSuite\MoleculeMOTMasterScripts\MERGE.CaFTweezerHamCamBackground.cs`: MOTMaster compiles it from disk. The edited script goes in the scratchpad.
- Do not create saved parameters or write to the lab database; the user does that (or approves it) at deployment.
- Script parameter names, verbatim: `tLambdaImaging1Amp`, `tLambdaImaging2Amp`, `tLambdaImagingGlobalOffset`, `tLambdaImagingRelativeOffset`, `tFreeFallDuration`.
- Initial saved values: global offset −3.2 (MHz), relative offset 0, `tLambdaImaging1Amp` 0.24, `tLambdaImaging2Amp` 0.1 (today's `Lambda1Amp`/`Lambda2Amp` in `globalParameters.json`).
- UK spelling; Google-style docstrings; comment only the surprising; `get_logger` not `logging`.
- Run only the affected test files, never the whole suite. Ruff check/format changed files before each commit.

## Review Focus

1. **A switched-off dimension whose `objective_of` reads `settings[...]` or `self.bounds[...]`** (`OptimiseMolassesLightMinTime` with `molasses_time_run=False`): a `KeyError` mid-run. Expected: refused in `prepare()` with a message naming the argument. The test goes in Task 1.
2. **Optimisers tab plots for a switched-off setting**: `evaluation_curves` gets no values, so the plot is empty but nothing crashes. The test goes in Task 1, with `evaluation_curves` given a schema with a setting that has no results.
3. **Site ring leaves the HamCam ROI** (small ROI or array near the edge): expect a `ValueError` naming the ring before any shot is taken, not a numpy index error. The test goes in Task 2.
4. **Overlapping traps (2 µm array)**: counted once, at their mean position, not double-summed. The test goes in Task 2.
5. **Deployment order**: binding before the script/saved parameters exist breaks every HamCamBackground/ThreeShot run. Expected: the PR says the order (spec, Deployment order). No test; a PR checklist item.

---

### Task 1: `Dimension(run=...)` in the Bayesian framework

**Files:**
- Modify: `pytweezer/experiment/optimisers.py` (`Dimension`, `BayesianOptimisation`)
- Modify: `pytweezer/optimisers/optimise_molasses_light.py`, `optimise_molasses_shims.py`, `optimise_mot_light.py`, `optimise_tweezer_imaging.py`: only if a `…MinTime` `objective_of` reads `molasses_time` (Review Focus 1)
- Test: `tests/test_optimisers.py`
- Skill: `.claude/skills/add-optimiser/SKILL.md`: one line under Search optimisers

**Interfaces:**
- Produces: `Dimension.run: bool = True`; generated argument `<setting>_run` (`Bool(dimension.run, group=SEARCH, tooltip="search this setting; off, the experiment keeps its own value")`); `BayesianOptimisation.enabled_dimensions() -> list[Dimension]`; class attribute `BayesianOptimisation.required_settings: ClassVar[frozenset[str]] = frozenset()`, the settings whose `objective_of` needs them, refused if switched off.

- [ ] **Step 1: Write the failing tests** (beside the existing Bayesian tests)

```python
class SpyBayesian(DemoBayesian):
    def measure(self, **settings):
        self.seen = getattr(self, "seen", []) + [set(settings)]
        return super().measure(**settings)


def test_a_dimension_switched_off_is_not_searched_passed_or_proposed():
    m = run_local(SpyBayesian, n_calls=4, n_initial=2, power_run=False)
    assert m.status == "completed", m.attrs["error"]
    assert "power" not in m.results
    assert set(m.constants["search_bounds"]) == {"detuning"}
    assert "proposed.demo_resonance" in m.constants
    assert "proposed.demo_power" not in m.constants


def test_a_bayesian_run_with_no_dimension_enabled_is_refused():
    m = run_local(DemoBayesian, detuning_run=False, power_run=False)
    assert m.status == "failed"
    assert "detuning_run" in m.attrs["error"]


def test_a_switched_off_span_dimension_needs_no_saved_parameter(monkeypatch):
    monkeypatch.setattr(optimisers, "get_saved_parameters", lambda: {})
    m = run_local(AroundSavedResonance, n_calls=3, n_initial=2, detuning_run=False)
    assert m.status == "completed", m.attrs["error"]


def test_dimension_run_defaults_follow_the_declaration():
    cls = _bayesian([Dimension("detuning", low=0, high=1, save_as="a", run=False),
                     Dimension("power", low=0, high=1, save_as="b")])
    arguments = cls.schema()["arguments"]
    assert arguments["detuning_run"]["default"] is False
    assert arguments["power_run"]["default"] is True


def test_a_required_setting_switched_off_is_refused():
    # a DemoBayesian subclass with required_settings = frozenset({"power"})
    m = run_local(RequiresPower, power_run=False)
    assert m.status == "failed" and "power_run" in m.attrs["error"]


def test_curves_for_a_setting_with_no_results_are_empty():
    # evaluation_curves({"goal": "max", "settings": ["a", "b"], "proposes": ["A", "B"]},
    #                   {"objective": [1.0, 2.0], "a": [0.1, 0.2]})
    # -> settings[1]["x"] has length 0 and best_index None
```

`SpyBayesian.seen` can't be read back from `run_local`. Instead, assert it through a class-level list the spy appends to, so that every recorded call lacks `"power"`. Check the `schema()["arguments"][...]["default"]` key name against an existing schema test (`test_the_schema_lists_generated_arguments_and_proposals`) and use whatever it uses.

- [ ] **Step 2: Run and see them fail**

Run: `uv run pytest tests/test_optimisers.py -q -k "switched_off or no_dimension or run_defaults or required_setting or no_results"`
Expected: FAIL (`unexpected keyword power_run` / `TypeError: Dimension() got an unexpected keyword argument 'run'`). The curves test may already pass; keep it as a guard.

- [ ] **Step 3: Implement**

- `Dimension.run: bool = True`, with a docstring line mirroring `Stage`'s.
- `generated_arguments`: add `<setting>_run` for every dimension.
- `enabled_dimensions()`: dimensions whose `<setting>_run` is set, in declaration order.
- `prepare()`: refuse when none is enabled. The `ValueError` names every `<setting>_run`, as `StagedScan` does. Also refuse when a `required_settings` member is off, naming its `_run`. Then set `self._searched = self.enabled_dimensions()`.
- Use `self._searched` in place of `self.dimensions` in `search_bounds`, `prepare` (skopt dimensions), `run_point` and `finish`. `search_bounds` reads saved parameters only when an *enabled* dimension has a span.
- Set `required_settings = frozenset({"molasses_time"})` on every `…MinTime` optimiser whose `objective_of` reads `settings["molasses_time"]` or `self.bounds["molasses_time"]`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_optimisers.py tests/test_tweezer_array.py -q`
Expected: PASS. `test_tweezer_array.py` covers the Rb optimisers that use `Dimension`; if it doesn't exist under that name, run the test files that import `optimise_molasses_light`.

- [ ] **Step 5: Skill line, then commit**

Add to the Dimension bullets in `add-optimiser/SKILL.md`: "`Dimension(..., run=False)` makes `<setting>_run` default false; a switched-off dimension is not searched, not passed to `measure()` (the experiment keeps its own value) and not proposed; a run with none enabled, or with a `required_settings` member off, is refused in `prepare()`."

```bash
uv run ruff check --fix pytweezer/experiment/optimisers.py pytweezer/optimisers tests/test_optimisers.py
uv run ruff format pytweezer/experiment/optimisers.py pytweezer/optimisers tests/test_optimisers.py
git add pytweezer/experiment/optimisers.py pytweezer/optimisers tests/test_optimisers.py .claude/skills/add-optimiser/SKILL.md
git commit -m "Bayesian dimensions can be switched off per run"
```

---

### Task 2: Site placement and summed site signal in `analysis/`

**Files:**
- Modify: `pytweezer/analysis/trap_sites.py` (new `array_roi_pixels`)
- Modify: `pytweezer/analysis/site_photometry.py` (new `summed_site_signal`; factor the ring-inside check out of `score_sites`)
- Modify: `pytweezer/analyses/default/caf_tweezer_sites.py` (`site_positions` calls `array_roi_pixels`)
- Test: `tests/test_trap_sites.py`, new `tests/test_site_photometry.py`

**Interfaces:**
- Produces:
  - `array_roi_pixels(x_um, y_um, px_per_um: float, angle_deg: float, centre_x: float, centre_y: float, roi_origin_xy: tuple[float, float], binning: int = 1) -> np.ndarray`: `(traps, 2)` `(y, x)` pixels in the ROI frame, i.e. `to_roi(geometry_to_pixels(...), y0, x0, binning)`.
  - `summed_site_signal(frames, sites, aperture: float = 4.0, ring_inner: float = 8.0, ring_outer: float = 12.0) -> np.ndarray`: `(shots,)` sum over `sites` of `signal_maps` at each site's rounded pixel. Raises `ValueError` (same message as `score_sites`) if a ring leaves the frame. The caller merges overlapping traps first (`merge_overlapping`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trap_sites.py
def test_the_blaze_spot_lands_at_the_centre_less_the_roi_origin():
    pixels = array_roi_pixels([0.0], [0.0], 2.139, -3.0, 194.7, 304.6, (160, 256))
    assert pixels[0] == pytest.approx([304.6 - 256, 194.7 - 160])

def test_array_roi_pixels_bins_as_to_roi():
    pixels = array_roi_pixels([6.0], [0.0], 2.0, 0.0, 200.0, 300.0, (160, 256), binning=2)
    sensor = geometry_to_pixels(np.array([[6.0, 0.0]]), 2.0, 0.0, 200.0, 300.0)
    assert pixels == pytest.approx(to_roi(sensor, 256, 160, 2))

# tests/test_site_photometry.py
def test_summed_site_signal_is_the_light_at_every_site_above_the_offset():
    frames = np.full((2, 64, 64), 100.0)
    frames[0, 20, 20] += 500.0
    frames[0, 40, 44] += 300.0
    sums = summed_site_signal(frames, np.array([[20, 20], [40, 44]]))
    assert sums == pytest.approx([800.0, 0.0], abs=1e-6)

def test_overlapping_traps_merged_first_are_counted_once():
    frames = np.full((1, 64, 64), 0.0)
    frames[0, 32, 32] = 400.0
    merged, _ = merge_overlapping(np.array([[32, 31], [32, 33]]), 4.0)
    assert summed_site_signal(frames, merged) == pytest.approx([400.0])

def test_a_site_whose_ring_leaves_the_frame_is_refused():
    with pytest.raises(ValueError, match="ring"):
        summed_site_signal(np.zeros((1, 64, 64)), np.array([[5, 32]]))
```

- [ ] **Step 2: Run and see them fail**

Run: `uv run pytest tests/test_trap_sites.py tests/test_site_photometry.py -q`
Expected: FAIL with ImportError on `array_roi_pixels` / `summed_site_signal`.

- [ ] **Step 3: Implement both functions.** Make `caf_tweezer_sites.site_positions` a thin call to `array_roi_pixels`, passing `arguments["site_scale"] * 1e-6` as px/µm and `math.degrees(arguments["site_angle"])`.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_trap_sites.py tests/test_site_photometry.py -q`, then any test file that imports `caf_tweezer_sites` (`grep -l caf_tweezer_sites tests/*.py`).
Expected: PASS.

- [ ] **Step 5: Ruff, commit** ("Place a CaF array on the HamCam and sum its site signals in analysis/")

---

### Task 3: Bind the imaging parameters on the three-image experiments

**Files:**
- Modify: `pytweezer/experiments/merge_caf_tweezer.py`
- Test: new `tests/test_merge_caf_tweezer.py`

**Interfaces:**
- Produces: `IMAGING_PARAMETERS: tuple[str, ...] = ("tLambdaImaging1Amp", "tLambdaImaging2Amp", "tLambdaImagingGlobalOffset", "tLambdaImagingRelativeOffset")` in `merge_caf_tweezer.py`. `MergeCaFTweezer.prepare()` keeps `self.hamcam_roi_origin: tuple[int, int]` (x0, y0) and `self.hamcam_frame_binning: int` as attributes, beside recording them.

- [ ] **Step 1: Failing test**

```python
@pytest.mark.parametrize("cls", [MergeCaFTweezerHamCamBackground, MergeCaFTweezerThreeShot])
def test_the_three_image_experiments_send_the_saved_imaging_light(cls):
    assert cls.motmaster()[1].saved == {name: name for name in IMAGING_PARAMETERS}

def test_the_single_image_experiment_binds_nothing():
    assert MergeCaFTweezer.motmaster()[1].saved == {}
```

- [ ] **Step 2: Run**: `uv run pytest tests/test_merge_caf_tweezer.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement.** Add `saved=IMAGING_PARAMETERS` to both `caf = MotMaster(...)` declarations. Add one docstring line on each class saying the imaging light comes from these saved parameters. Store the two attributes in `MergeCaFTweezer.prepare`.

- [ ] **Step 4: Run**: same command plus `uv run pytest tests/test_motmaster_experiment.py -q`. Expected: PASS.

- [ ] **Step 5: Ruff, commit** ("Three-image CaF tweezer runs send the saved Λ imaging light")

---

### Task 4: `OptimiseCaFTweezerImaging`

**Files:**
- Create: `pytweezer/optimisers/optimise_caf_tweezer_imaging.py`
- Test: new `tests/test_optimise_caf_tweezer_imaging.py`
- Skill: `.claude/skills/caf-tweezer-site-analysis/SKILL.md`: one line naming the optimiser, its objective and the four saved parameters

**Interfaces:**
- Consumes: `Dimension(run=)` (Task 1); `array_roi_pixels`, `summed_site_signal`, `merge_overlapping` (Task 2); `IMAGING_PARAMETERS`, `self.hamcam_roi_origin`, `self.hamcam_frame_binning` (Task 3); `SiteSettings()` defaults for the radii.
- Produces: `class OptimiseCaFTweezerImaging(BayesianOptimisation, MergeCaFTweezerThreeShot)` with `objective = "site_signal"`, `goal = "max"`, `proposal_group = "CaF tweezer imaging"`, `proposal_units` MHz for the offsets and "" for the amplitudes.

Dimensions (`save_as` is the script parameter, as in `TweezerOptimisation`):

| setting | save_as | span | limits |
|---|---|---|---|
| `imaging_amp1` | `tLambdaImaging1Amp` | 0.1 | (0, 1) |
| `imaging_amp2` | `tLambdaImaging2Amp` | 0.05 | (0, 1) |
| `imaging_global_offset` | `tLambdaImagingGlobalOffset` | 3.0 (MHz) | none |
| `imaging_relative_offset` | `tLambdaImagingRelativeOffset` | 1.0 (MHz) | none |

Arguments: `shots = Integer(20, min=1, group="Analysis", tooltip="shots per evaluation")`; `free_fall_duration = Integer(2000, min=0, group="Analysis", tooltip="the script's tFreeFallDuration: Λ light off before the image, in 10 µs ticks")`; `save_raw_images = Bool(False, group="Camera")`.

- [ ] **Step 1: Failing tests**

```python
def test_the_four_imaging_parameters_are_searched_and_proposed():
    assert OptimiseCaFTweezerImaging.proposes() == list(IMAGING_PARAMETERS)
    arguments = OptimiseCaFTweezerImaging.schema()["arguments"]
    assert all(arguments[f"{d.setting}_run"]["default"] for d in OptimiseCaFTweezerImaging.dimensions)
    assert arguments["shots"]["default"] == 20
    assert arguments["free_fall_duration"]["default"] == 2000

def test_an_evaluation_scores_the_mean_summed_site_signal(monkeypatch):
    # Build the instance without hardware: stub update_slm_array to set
    # _slm_arrays = [{"x_um": [0.0, 8.0], "y_um": [0.0, 0.0], ...}], set
    # site_* / hamcam_roi_origin / hamcam_frame_binning attributes, and stub
    # take_shots to return (shots, 3, 64, 64) frames with 500 counts at both
    # sites in half the shots. Assert measure()["site_signal"] == pytest.approx(500.0)
    # (2 sites × 500 × half the shots) and that the overrides sent include
    # tFreeFallDuration and only the enabled settings' script parameters.
```

Build the second test however the existing optimiser tests construct an experiment without devices: check `tests/test_optimise_caf_mot.py` (fake devices through `_get_device`) and use that pattern if it's cheaper than stubbing. It must not reach real devices.

- [ ] **Step 2: Run**: `uv run pytest tests/test_optimise_caf_tweezer_imaging.py -q`. Expected: FAIL (module missing).

- [ ] **Step 3: Implement**

- `measure(**settings) -> dict[str, float]`. Call `self.update_slm_array(self.slm_settle_time)`, map the settings to their `save_as` names, add `tFreeFallDuration`, and take `shots` shots with `take_shots(**overrides)`. Compute the site pixels from `self._slm_arrays[-1]` with `array_roi_pixels` and merge them with `merge_overlapping(…, aperture)`. Then `summed_site_signal(imaging − background, sites)`. Record `shot_site_signals` (per shot) and `slm_array`. Return `site_signal` (mean), `site_signal_se`, `loading_signal` (mean of the summed loading-minus-background frames) and `cafmot_counts` (mean).
- `take_shots(**overrides) -> np.ndarray`: `(shots, 3, H, W)`, with the HamCam and CaFMOT Cam marks per shot as in `MergeCaFTweezerThreeShot.run_point`. With `save_raw_images` it records `hamcam_images`.
- `run_point` is the mixin's; nothing else is overridden. `finish` is inherited (records `slm_arrays`, restores cameras).
- The module docstring says what it optimises and that the four saved parameters must exist (spec, Deployment order).

- [ ] **Step 4: Run**: `uv run pytest tests/test_optimise_caf_tweezer_imaging.py tests/test_optimisers.py -q`. Expected: PASS. Also check that the optimisers catalogue lists it: `uv run python -c "from pytweezer.experiment.catalogue import Catalogue; ..."`, or the catalogue test in `tests/test_optimise_caf_mot.py` as the pattern.

- [ ] **Step 5: Skill line, ruff, commit** ("Add OptimiseCaFTweezerImaging")

---

### Task 5: The MOTMaster script copy (no repo change)

**Files:**
- Create: `<scratchpad>/MERGE.CaFTweezerHamCamBackground.cs`, a copy of the live file with the edit
- Create: `<scratchpad>/MERGE.CaFTweezerHamCamBackground.diff`

- [ ] **Step 1:** Copy the live file to the scratchpad (read only from `C:\ControlPrograms\EDMSuite`).
- [ ] **Step 2:** Edit the copy:
  - In the constructor, add `tLambdaImaging1Amp = 0.24`, `tLambdaImaging2Amp = 0.1` and `tLambdaImagingRelativeOffset = 0.0`.
  - In `tImage` and `tTweezerBackground`, use the two new amplitudes in place of `Lambda1Amp`/`Lambda2Amp`.
  - Add `+ (double)Parameters["tLambdaImagingRelativeOffset"]` to the F1plus frequency (slot 4) of `tImage`, `tTweezerDrop` and `tTweezerBackground`.
- [ ] **Step 3:** `git diff --no-index <live> <copy> > <scratchpad>/….diff`. Check that the diff touches only those lines.
- [ ] **Step 4:** Give the user the diff and both full paths in the final report. No commit.

---

### Task 6: PR and deployment notes

- [ ] Push the branch and mark the draft PR ready only after the user has reviewed it. Fill the PR description with the deployment-order checklist from the spec and the saved values to create (Global Constraints).
- [ ] Final whole-branch review: one fresh reviewer.
