# CaF tweezer Λ-imaging optimiser — design

## Intent

Find the Λ imaging light (powers, global detuning, relative detuning) that
gives the most fluorescence from CaF molecules in the tweezers, with a Bayesian
optimiser run from the Optimisers tab on the three-image CaF tweezer
experiment (`MergeCaFTweezerThreeShot`). Accepted values become what every
following three-image run images with.

The score is the total light at the tweezer sites in the imaging frame. The
exposure is fixed (`tImageExpo`), so more power scatters faster but loses
molecules sooner; the optimum is a real trade-off, not "maximum power".

## Goals

- A `BayesianOptimisation` over the imaging-phase Λ parameters of
  `MERGE.CaFTweezerHamCamBackground`:
  - `tLambdaImaging1Amp`, `tLambdaImaging2Amp` (new, see Script)
  - `tLambdaImagingGlobalOffset` (global detuning: added to both F1− and F1+)
  - `tLambdaImagingRelativeOffset` (new; relative detuning: added to F1+ only)
- The saved parameters start at today's imaging light: global offset −3.2 MHz
  (the live script's value), relative offset 0.
- Which of the four are searched is chosen per run in the GUI form.
- `shots` per evaluation (default 20; loading is ~25 %, so one shot says
  little), averaged into one objective.
- The molasses-off time before the image (`tFreeFallDuration`) is an argument
  of the optimiser, sent with every shot; not searched.
- Accepting a run writes saved parameters that every
  `MergeCaFTweezerHamCamBackground` / `MergeCaFTweezerThreeShot` run then sends
  to MOTMaster.

## Non-goals

- Tuning the loading (`tLambdaLoad`) or the 3 ms `tLambdaCool` phase, or the
  CaF-chamber Λ stages. They keep `Lambda1Amp`/`Lambda2Amp` and their own
  detunings.
- Searching the off time or the exposure time.
- Any change to `MERGE.CaFTweezer.cs` or the other MERGE scripts.

## Anti-goals

- The optimiser must not change the loading light: a better score from more
  molecules loaded would not be an imaging improvement.
- Site positions must never be found from the data (peak search, fitted
  centre); they come from the SLM array and the saved CaF calibration, as in
  the `caf_tweezer_sites` analysis.

## Approaches considered

**Where accepted values take effect** (user's choice: A)

- **A — bind the four searched imaging parameters as saved parameters on the
  HamCamBackground script's MotMaster (`saved=`).** Accepting changes what
  the next run images with; Grafana keeps the history. Saved values beat the
  script's own; `use_motmaster_parameter_overrides` off falls back to the
  script.
- B — only the optimiser reads them. Accepting records a result that nothing
  uses until someone copies it into the `.cs` by hand. Rejected: accepting
  would do nothing visible.

**Choosing which parameters are searched**

- **Chosen — a `run` field on `Dimension`, as `Stage` already has**, generating
  `<setting>_run` (Bool, group SEARCH). Framework-level, so every Bayesian
  optimiser gets it.
- Rejected — a one-off override of `dimensions` in this optimiser: more code,
  duplicates what `StagedScan` already does, and no other optimiser benefits.

## Script (EDMSuite, `MoleculeMOTMasterScripts/MERGE.CaFTweezerHamCamBackground.cs`)

- Add `tLambdaImaging1Amp`, `tLambdaImaging2Amp` to the constructor, at the
  values `Lambda1Amp`/`Lambda2Amp` hold in the global parameters today.
- Use them in the `tImage` and `tTweezerBackground` DDS events in place of
  `Lambda1Amp`/`Lambda2Amp`. Every other event is unchanged.
- Add `tLambdaImagingRelativeOffset = 0.0`, added to F1+ (not F1−) wherever
  the imaging frequencies are used (`tImage`, `tTweezerDrop`,
  `tTweezerBackground`), alongside `tLambdaImagingGlobalOffset`, which is
  added to both.
- The base frequencies and `tLambdaImagingGlobalOffset = -3.2` stay as they
  are in the live script.
- The live copy is on ph-bonesaw (`C:\ControlPrograms\EDMSuite`) and has
  uncommitted edits. MOTMaster compiles it from disk on every run, so it is
  **never edited in place**: the edit is made to a copy of the live file,
  shown to the user as a diff, and the user puts it in place.

## Deployment order

The binding makes every HamCamBackground/ThreeShot run send the four
parameters, so the pieces must land in this order or those runs fail:

1. The edited script in place on ph-bonesaw (otherwise MOTMaster rejects the
   unknown `tLambdaImaging1Amp`/`2Amp`/`RelativeOffset` overrides).
2. The four saved parameters created (otherwise `prepare()` raises
   `KeyError: no saved parameter …`).
3. The pytweezer change merged and pulled on PH-BEAST.

## Framework: `Dimension(run=...)` (`pytweezer/experiment/optimisers.py`)

- `Dimension` gains `run: bool = True`; `BayesianOptimisation.generated_arguments`
  adds `<setting>_run` = `Bool(dimension.run, group=SEARCH)`.
- An `enabled_dimensions()` list (as `enabled_stages()`); the skopt space,
  `ask`/`tell`, recorded settings, `search_bounds`, proposals and `best` all
  use only the enabled dimensions. A switched-off dimension is not passed to
  `measure()`, so the experiment sends whatever it otherwise would (saved
  value, else the script's).
- A run with no dimension enabled is refused in `prepare()` (`ValueError`), as
  for `StagedScan`. A switched-off span dimension does not need its saved
  parameter to exist.
- `search_bounds`/plots for a run record only the enabled settings; existing
  optimisers (all dimensions default `run=True`) behave exactly as before.

## Saved-parameter binding (`pytweezer/experiments/merge_caf_tweezer.py`)

- The four bound parameters are the searched ones: `tLambdaImaging1Amp`,
  `tLambdaImaging2Amp`, `tLambdaImagingGlobalOffset`,
  `tLambdaImagingRelativeOffset`. The base frequencies `tLambdaImagingF1minus`
  / `F1plus` stay in the script, unbound: the optimiser only ever moves the
  offsets.
- `MergeCaFTweezerHamCamBackground.caf` and `MergeCaFTweezerThreeShot.caf`
  (each declares its own `caf`; both use the HamCamBackground script) get
  `saved=` for the four, bound to keys of the same name. `MergeCaFTweezer`
  (other script) is unchanged.
- The four saved parameters are created once (group "CaF tweezer imaging",
  units MHz / DDS amplitude) at today's values: global offset −3.2, relative
  offset 0, amplitudes at today's `Lambda1Amp`/`Lambda2Amp` — a write to the shared lab database, done only
  with the user's go-ahead.

## Optimiser (`pytweezer/optimisers/optimise_caf_tweezer_imaging.py`)

`class OptimiseCaFTweezerImaging(BayesianOptimisation, MergeCaFTweezerThreeShot)`

- `objective = "site_signal"`, `goal = "max"`.
- Dimensions, each a span about its saved value with hardware `limits`:
  `imaging_amp1`, `imaging_amp2` (DDS amplitude), `imaging_global_offset`,
  `imaging_relative_offset` (MHz). All `run=True` by default.
- Arguments: `shots` (Integer, default 20, group Analysis),
  `free_fall_duration` (Integer, script ticks, default the script's 2000,
  sent as `tFreeFallDuration`).
- `measure(**settings)`: for `shots` shots, run the sequence with the settings
  mapped to their script parameters plus `tFreeFallDuration`, read the three
  HamCam frames, and score `imaging_image − background` at the sites.
  Returns `site_signal` (mean over shots of the summed site signals) plus
  diagnostics: `site_signal_se`, `loading_signal` mean, per-shot summed site
  signals.
- The SLM array is written once (`update_slm_array`) before the first shot;
  site positions are computed in `prepare()`/first point from that array, the
  `site_*` arguments, `hamcam_roi_origin` and binning — the same mapping as
  `caf_tweezer_sites.site_positions`, factored so both call one function
  taking plain values rather than a `Measurement`.
- Signal per site and shot: `signal_maps` / `score_sites` from
  `analysis/site_photometry.py` with the `SiteSettings` defaults (aperture
  4 px, ring 8–12 px), sites merged with `merge_overlapping`. The numerics
  live in `analysis/`, not inline.
- `finish` records `slm_arrays` and restores cameras as the base experiment
  does.

## Tests

- `tests/test_optimisers.py`: `Dimension(run=False)` makes `<setting>_run`;
  a switched-off dimension is not asked, not passed to `measure()`, not
  proposed; none enabled is refused; existing behaviour unchanged.
- The optimiser's objective on synthetic frames with light at known sites
  (fakes as in `tests/test_slm_tweezer_array.py`).

## Skills to update

- `add-optimiser`: one line on `Dimension(..., run=False)` (minor, in scope).
- `caf-tweezer-site-analysis`: a line pointing at the optimiser and the new
  saved parameters (minor).

## Left to the builder

- Default spans and hardware limits for the amplitudes and detunings (check
  the DDS amplitude range in EDMSuite).
- Exact names of the diagnostic results.
