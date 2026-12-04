# ROI sums: live counts in hand-drawn ROIs

## Why

While queued experiments run, we want to watch the counts inside a few
hand-drawn ROIs on a camera image (the blue boxes of the Image Monitor), and
quantities built from them such as their mean, plotted live. Viewing only:
nothing is saved to the measurement files or the database.

## Goals

- An image applet with N numbered, hand-drawn ROIs; N set from the GUI.
- A button/action that makes every ROI the same size.
- A live analysis that sums the pixels in each ROI of each frame and publishes
  the sums and their mean as data fields.
- Those fields plotted in real time with the existing Live Plot applet.
- Further functions of the ROI sums done in analysis scripts.

## Non-goals

- Saving the sums (h5 files, database), or the Results tab.
- Changing the tweezer-site machinery (`tweezer_counts`, trap sites).
- Changing `roi_slice.py`'s behaviour (its pixel-bounds helper moves, unchanged)
  or the plain Image Monitor.
- Background subtraction, photon conversion, fits.

## Anti-goals

- Maths in GUI code: the applet only draws and places ROIs.
- Sums that silently disagree with the boxes on screen (off-by-a-pixel or a
  stale ROI position).

## Approaches

- **A (chosen): ROI controls in an Image Monitor subclass, maths in a live
  analysis, plotting in Live Plot.** Same pattern as `image_stats` and
  `tweezer_counts`; no new plotting or analysis framework; the sums keep
  coming when the monitor window is closed. Cost: two things to start.
- B: the subclass sums its own ROIs and publishes them. Simpler wiring, but
  maths in the GUI and the numbers stop when the window closes.
- C: the subclass shows the sums in its own panel. Duplicates Live Plot and
  the numbers can't feed other analyses.

## Design

### Applet: `GUI/viewers/roi_monitor.py` — "ROI Monitor"

- `RoiMonitor(ImageApplet)`; everything the Image Monitor does still works.
- Property `n_rois` (int, default 1). The ROIs are named `"1"` … `"N"`, stored
  as today under `/<applet>/ROI/<n>/pos|size`, and the applet keeps its `ROIs`
  property equal to that list so the analysis can find them.
- Each ROI carries a text label with its number, moving with it.
- Context menu:
  - **number of ROIs…**: a spin box; adding ROIs creates new boxes (placed so
    they don't sit exactly on top of each other), removing drops the highest
    numbers.
  - **same size as ROI 1**: sets every ROI's size to ROI 1's, keeping each
    position.

### Analysis: `analyses/live/roi_sums.py`

- `ImageAnalysis` subscribed to the camera stream (`imagestreams`).
- Property `monitor` (str): the name of the applet whose ROIs it sums (default
  `"ROI Monitor"`); it reads `/<monitor>/ROIs` and each ROI's `pos`/`size`
  from Properties on every frame, so moving a box takes effect within the ROI's
  ~1 s property publish interval.
- Property `image_index` (int, default -1): which frame of a shot to sum, as in
  `tweezer_counts` (experiments may send an image and a background per shot).
- Publishes one data message per accepted frame on the Data hub with
  `roi_<n>_sum` per ROI, `mean_sum` over the ROIs, `roi_<n>_pixels`, and
  `index`, `timestamp`, `rid` when present. An ROI off the frame gives NaN.
- The ROI-to-pixel conversion is `roi_slice.py`'s `_pixel_bounds`, which a test
  already pins to the pixels the viewer draws under a box. It moves to a
  function in `analysis/roi.py` shared by both analyses, so they cannot
  disagree.
- No ROIs found under the monitor's name: publish `mean_sum` NaN and an
  `error` field saying so, rather than nothing.

### Further functions

Other quantities (ratios, differences, normalisations) are new analysis
scripts that subscribe to `roi_sums`' data stream, or extra fields in
`roi_sums` itself when they are generally useful.

### Plotting

No Live Plot changes: subscribe a plot to the `roi_sums` stream and pick
`mean_sum` (or any `roi_<n>_sum`) under *data fields*.

## Left to the builder

- How the applet and analysis are registered (applet launcher / CONFIG) so
  they appear in the GUI and the Analysis Manager.
- Label styling and the placement of newly added ROIs.
- Tests: the pixel-bounds function and `roi_sums`' published fields.
