# CaF tweezer loading histogram — design

## Intent

A Results-tab analysis for `MergeCaFTweezer` files (and its subclasses) that
does for CaF what the Rb tweezer loading histogram does: each shot's signal at
each site, histogrammed, with a fitted threshold and the loading fraction per
site. It should follow a running scan as points arrive.

## Approaches

- **A. Copy the Rb pipeline** (top-hat filter, a box summed at each site,
  `loading_statistics`, `TweezerLoadingPlots`). Rejected because its signal
  isn't the number "Light at the tweezer sites" and `OptimiseCaFTweezerImaging`
  report.
- **B. Same fit, threshold and plots as A, with the signal from the CaF
  photometry** (`site_photometry.score_sites` counts: aperture sum minus ring
  background). **Chosen**: a site's counts mean the same thing in all three
  places, and the ring copes with CaF's uneven scattered light.
- **C. Build the fit and threshold into "Light at the tweezer sites".**
  Rejected: that view is already full and answers a different question.

## Decided with the user

- Sites start from the calculated positions: each point's array from its
  `rows`/`columns`/`spacing`/`angle` (`point_arrays`), placed by the `site_*`
  calibration, ROI origin and binning (`site_positions`), with overlapping
  traps merged (`merge_overlapping`).
- The fit **shifts the whole array by one offset** `(dy, dx)` in frame pixels.
  Scale and angle stay at the calibration.
- The fit is made on the **mean of all frames** taken with that array, after
  subtracting their background frames.

## Design

- **Calculation**: in `pytweezer/analyses/default/caf_tweezer_histogram.py`,
  registered in `registry.py`. It shares settings and helpers with
  `caf_tweezer_sites` (images, point groups, background subtraction).
- **Offset fit**: maximise the summed aperture-minus-ring signal of the mean
  frame at the shifted sites. A coarse integer search goes out to a search
  radius (a setting, default 6 px), then a sub-pixel refinement. The fit is
  accepted only if the summed signal at the fitted sites stands well clear of
  the same sum at random sets of empty positions (the `combined_chance`
  idea). Otherwise the calculated positions are used, and the result says so.
- **Signal**: `score_sites(...).counts`, `(shots, sites)`, in counts. In
  photons it is multiplied by the HamCam conversion factor (and `/ 0.7`, as
  `convert_counts_to_photons` does) but *not* offset-corrected, because the
  ring has already removed the offset.
- **Threshold and loading**: `loading_statistics(values, sites, fallback)`.
  There is no imaging survival: CaF takes one tweezer image per shot.
- **Selections**: Image (`imaging_image` by default, `loading_image`, or
  `hamcam_image` in single-image files) and Shots from (`point_groups`). The
  offset is fitted on every shot with the selected array, not only on the
  chosen Shots from group, so the sites don't move when the selection changes.
  Shots taken with different arrays are refused, as in "Light at the tweezer
  sites".
- **View**: `TweezerLoadingPlots` inside a `ComputedAnalysisView` in
  `GUI/default_analyses/caf_tweezer_histogram.py`, with controls for Image,
  Shots from, Aperture, Ring from/to and Search radius. The readout says
  "sites shifted by (dy, dx) px", or "mean frame too faint to fit: calculated
  positions".
- **Entries**: two, as for Rb: "CaF tweezer loading histogram (counts)" and
  "(photons)", added to `MergeCaFTweezer.analyses`.
- **Running files**: work as soon as the first point lands, through the
  argument-derived positions (the live-analysis fix of the same day).

## Non-goals

- Writing the fitted offset back to `caf_hamcam_centre_x/_y`.
- Fitting scale or angle.
- Changing "Light at the tweezer sites".

## Tests (`tests/test_caf_tweezer_histogram.py`)

- Spots placed at a known offset from the calculated positions: the fit
  recovers the offset, and the loading fraction matches the shots that had
  a spot.
- A frame with no spots: the analysis falls back to the calculated positions
  and says so.

## Left to the builder

- The search grid, the refinement method and the exact acceptance threshold.
- Readout wording; whether `TweezerLoadingPlots` needs a small change to
  leave out the survival line.
