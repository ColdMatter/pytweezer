---
name: add-analysis-script
description: Write a new streaming analysis process in pytweezer/analyses/live/ that subscribes to a live image or data stream, transforms each message, and republishes the result. Use this whenever the user wants to create, add, or write an analysis script, an analysis filter, or an image/data processing step — computing a centre of mass, fitting a peak, thresholding, counting atoms, averaging or subtracting frames, extracting a profile, deriving any quantity from a live camera or data stream — or asks how to get a new derived quantity onto a live plot or into the Analysis Manager. Applies even when the user only describes the maths ("find the centre of mass of images", "fit a Lorentzian to the trace") without saying "analysis" or "script".
---

# Adding a streaming analysis to pytweezer

An analysis is one small long-lived process: it subscribes to one or more pub/sub
streams, receives `(message, head, data)` in a loop, transforms each one, and
republishes. `pytweezer/analysis/analysis_base.py` owns that loop, so writing an
analysis means writing **one class with one `process` method** in a new file
under `pytweezer/analyses/live/`. The folder names carry the rule: the singular
`analysis/` is framework and shared maths (no Qt, no scripts people edit), and
the plural `analyses/` is what you edit. Maths that a live script shares with an
experiment, optimiser or default analysis goes in `analysis/` (as
`array_loading.py` does for tweezer counts), so a script only wires it to a
stream.

There is no registry to edit and no config entry to add. The Analysis Manager
scans the directory at runtime, so a correctly written file shows up in the GUI
by existing. That makes the two things worth getting right (1) the `process`
transform and (2) the handful of conventions that decide whether the GUI can see
your script at all.

An analysis of a *finished measurement file*, offered in the Results tab, is a
different thing: no process, no stream, nothing in this skill's `process`
contract applies. It has two parts:

- its calculation, free of Qt, in its own module of
  `pytweezer/analyses/default/` (the Analysis Manager lists only files directly
  in `pytweezer/analyses/live/`);
- its view in the same-named module of `pytweezer/GUI/default_analyses/`: an
  `AnalysisView` from `pytweezer/GUI/experiments/analyses.py`, whose
  `set_measurement(archive, path, measurement)` loads over its own archive
  connection and computes off the GUI thread, plus its `ANALYSES` entries. Merge
  those into that package's `ANALYSES` in its `__init__`, and name the analysis
  in the experiment's `analyses = (...)` (the experiment side is the
  `add-experiment` skill's).

`analyses/default/tweezer_histogram.py` and
`GUI/default_analyses/tweezer_histogram.py` are the example. The calculation
shares its numbers with the live `analyses/live/tweezer_loading.py` through
`analysis/array_loading.py`, so the two cannot disagree. Do the same whenever a
live and a file analysis compute one quantity. Drawing code shared with an
applet belongs in `GUI/views/` (see the `add-applet` skill).

## How the framework runs your class

`AnalysisProcess.__init__` opens a `Properties` connection named after the
process, creates the pub/sub client, and subscribes it to the streams named in
the `imagestreams`/`datastreams` property. Then `run()` loops forever:

```
msg = client.recv()  →  head, data  →  process(head, data)  →  send_result(...)
```

`process` returning `(head, data)` republishes that message on the process's own
stream; returning `None` drops it. That's the whole contract. After each
message the loop also records every stream the process has sent on, through
any client, in its `outputs` property, which the Analysis tab shows as the
output stream (`OutputReport`; a script with its own loop calls
`OutputReport.update()` after sending). Because
construction opens sockets and the loop never exits, everything testable lives
inside `process` — keep it that way and verification stays cheap.

`process` gets `data=None` for a header-only message, which is how scalar
streams (`image_stats.py`'s output) arrive; check for it if your input stream
may carry scalars.

## Pick the base class by what you consume

`ImageAnalysis` subscribes to an image stream via `ImageClient` and republishes
on channel `_`. `DataAnalysis` subscribes to a data stream via `DataClient` and
republishes on the default channel.

Choose by the **input**, not the output. An analysis that eats frames and emits
numbers is still an `ImageAnalysis` — it just publishes through a second client
it makes itself:

```python
class ImageStats(ImageAnalysis):
    def __init__(self, name):
        super().__init__(name)
        # Stats are scalars, so publish them on the Data hub.
        self.dataq = DataClient(name.split("/")[-1])
```

then `self.dataq.send(head, data, channel=...)` inside `process` and `return
None`, since the base's republish path would put them on the wrong hub.
`projections.py` (image in, two data profiles with Gaussian fits out) and `image_stats.py` are the
two examples to copy from.

## Writing `process`

```python
def process(self, head, data):
    if data.ndim != 2:  # guard the shape you require
        return None
    ...
    out_head = dict(head)  # copy before mutating
    out_head["centre_x"] = float(cx)
    return out_head, result
```

A few conventions that come from the transport rather than the maths:

- **Copy `head` before you change it.** The incoming dict belongs to the
  message you were handed; mutating it in place surprises anything that reads it
  after you.
- **Send scalars in the header with `data=None`.** `DataClient` publishes a
  header-only message fine, and that's how the viewers' data sidebar,
  `scalar_history.py` and `live_plot.py` (*data fields*) pick up derived
  numbers. The header goes as JSON: the
  client converts numpy integers, floats and arrays, but not a numpy bool (any
  comparison of array values), which raises — wrap it in `bool()`.
- **Emit 1-D traces as a 2xN `[coords, values]` array**, so `live_plot.py` and
  `gaussian_fit.py` can read `A[0]` as the axis and `A[1]` as the values. Extra
  rows are fine (`projections.py` adds a fit curve as row 2); readers use rows 0-1.
- **Accumulate in `float64`** (`data.sum(axis=0, dtype=np.float64)`) — raw camera
  frames are integer and overflow quietly.
- **Return `None` rather than raising** on a message you can't handle. An
  exception kills the process, and the GUI shows it as simply stopped.
- **Ask the Experiment Manager or a device at most every few seconds**, never per
  frame, and keep the last answer while it cannot be reached:
  `tweezer_loading.py` reads the saved parameters and the rig that way
  (`REFRESH_S`), catching `ManagerUnavailable`/`ManagerError` and any device
  error.

Useful header keys, all optional — read them with `head.get(...)`. A camera
frame (`Camera.broadcast_image` in `drivers/camera_base.py`) carries `timestamp`,
`index` (the frame's number as read: its place in the shot when an experiment
reads a shot, counting up from the acquisition start when broadcast live),
`roi_x0`/`roi_y0` (the sensor pixel of the frame's corner), `binning` (sensor
pixels per frame pixel, per side) and `rid` when the
experiment that read it passes one. A change of `rid` is the natural reset for
anything that accumulates over a task, as `tweezer_loading.py` does. Some
publishers add `_offset` (pixel origin of a crop within its parent frame) and
`_imgresolution` (metres per pixel). Frame coordinates are
`(origin + pixel + 0.5) * resolution`, in pixels (resolution 1) without `_imgresolution`:
`cloud_fit.frame_geometry(head)` reads them.

Saved trap sites (`trap_sites`, fitted by `trap_sites.fit_trap_sites`) are
full-sensor `(y, x)` pixels; place them in a frame with
`trap_sites.to_roi(sites, head.get("roi_y0", 0), head.get("roi_x0", 0))`. If your
result is a position in the frame, decide whether to report pixels or physical
units and say which in the docstring — `roi_slice.py` shows the conversion both
ways.

## One process, several input streams

An analysis may subscribe to several streams. `self.current_stream` is the topic of the message
`process` is handling; key any state on it (`shot_background.py` keeps one held background per
stream, and replaces its state dict rather than mutating it). Pass the input header's `rid`,
`_offset` and `_imgresolution` through, so downstream viewers and fits can place the result.

Fits: put a fit on the Data hub as header fields (`CloudFitAnalysis` in `analyses/live/cloud_fit.py`, fit functions in `analysis/cloud_fit.py`:
`fit_cloud(data, resolution, origin)` then `.as_dict()`). When it fails, publish `success: False`
with every numeric field NaN, never the fit's seed or an exception, so a live plot shows a gap
rather than a false zero; the Image Monitor's `overlaystreams` draws such a header over the image.
A 1-D profile with its fit goes out as a 3xN `[coords, values, fit_curve]` array (`projections.py`;
`live_plot.py` reads rows 0-1, an all-NaN row 2 means no trusted fit).

## Properties are the user's knobs

Anything the user might want to change without editing code — a threshold, a fit
method, a number of frames to average — is a `PropertyAttribute` with a sensible
default:

```python
class CentreOfMass(ImageAnalysis):
    _threshold = PropertyAttribute("threshold", 0.0)
```

Reading `self._threshold` fetches from a local dict the Properties thread keeps
in sync, so per-frame reads are cheap and the user can retune it live from the
GUI while the analysis runs. It is a deep copy on each access, though, so don't
read a large list-valued property inside a per-pixel loop.

## Document it in the module docstring

The docstring is the only thing a labmate sees before running your analysis, and
the properties section is how they know what the GUI's property editor lets them
set. Follow the existing shape exactly:

```python
"""One-line summary of what this computes.

Input:
    One image stream.

Output:
    A data message (no array) carrying ``centre_x``, ``centre_y`` ... published
    on ``<name>``.

Properties:
    *   imagestreams: ([str]) input image streams.
    *   threshold: (float) counts below this are treated as background.
"""
```

Then any non-obvious constraint as prose below it — what the coordinates mean,
what happens on an empty frame, why a dtype was chosen. Write it for someone
who has never seen this task.

## Naming the output

Subscriptions match stream-name *prefixes*: a subscriber to `HamCam` also gets
`HamCam_x`, `HamCam2` and `HamCam bg`. So an output must never start with an
input stream's name, or it reaches everyone watching that input, your own
process included. The base's default (the analysis's name plus `_`) is safe;
if you name outputs yourself, start them with the analysis's name, or an
`output_stream` property defaulting to it, never with the input's, so two
instances on the same input don't publish on the same stream
(`bg_subtract.py`).

## The category trap

`AnalysisManager._classify_script` decides whether your script appears under
**Image** or **Data** in the GUI by *text-searching the whole file*:

- contains `imagestreams` or `ImageAnalysis`, and not the data equivalents → Image
- contains `datastreams` or `DataAnalysis`, and not the image equivalents → Data
- **contains both, or neither → the script is silently invisible in the GUI**

So an image analysis must never contain the literal string `datastreams` or
`DataAnalysis` anywhere — including in a comment or docstring. This is easy to
trip by writing "publishes two datastreams" in prose; `projections.py` says
"two *data* streams" with a space precisely to stay classifiable. Importing
`DataClient` is safe (it matches neither pattern).

After writing the file, check it the way the GUI will:

```bash
grep -c "imagestreams\|ImageAnalysis" pytweezer/analyses/live/<yourfile>.py
grep -c "datastreams\|DataAnalysis" pytweezer/analyses/live/<yourfile>.py
```

Exactly one of those must be non-zero.

## End the file with the standard main

```python
if __name__ == "__main__":
    run_analysis(CentreOfMass)
```

`run_analysis` parses the single `name` argument the Analysis Manager passes when
it launches `python <script> Analysis/<Category>/<name>`.

## Verify it with a test

Add a case to `tests/test_analysis.py`, which carries the helpers plus worked
cases for the existing analyses. `build(cls, props)` allocates the analysis **without running `__init__`**, so no
hubs, no sockets, and no non-daemon threads: it installs a dict-backed fake for
`_props` (which every `PropertyAttribute` reads through) and recording fakes for
`client` and `dataq`. You then push a synthetic frame or trace through `process`
and assert on what came back or what got published:

```python
def test_centre_of_mass_finds_a_single_bright_spot():
    from pytweezer.analyses.live.centre_of_mass import CentreOfMass

    com = build(CentreOfMass, {"threshold": 0.0})
    frame = np.zeros((8, 8), dtype=np.uint16)
    frame[5, 3] = 100

    head, data = com.process({}, frame)

    assert head["centre_x"] == pytest.approx(3.0)
    assert head["centre_y"] == pytest.approx(5.0)
```

Since `__init__` never runs, set by hand anything else it creates; an analysis
that reads saved parameters gets them by monkeypatching the name it imported.
`loading_analysis` in that file does both for `tweezer_loading.py`.

Test the cases that actually bite: a known-answer input where you can compute the
right number by hand, the degenerate input (empty frame, all-background, wrong
ndim) that must return `None` rather than raise, and any property that changes
behaviour. Run:

```bash
uv run pytest tests/test_<your_analysis>.py -q   # only the files you touched
```

## Turning it on

Nothing else to edit. In the GUI's **Analysis** tab, *Add analysis* creates
one: give it a name, pick the input data type (Image or Data), pick your script
from the dropdown, and select the input stream. Its row's gear (Configure) button
opens the editor at `/Analysis/<Category>/<name>/` where the defaults you
declared appear, ready to tune. Its *Start* button launches your script as its
own process.

Tell the user this is where they finish the job; the skill's work ends at a
tested file. A passing test proves the transform, not that the stream names line
up or that the numbers mean what the physics needs — say so plainly rather than
implying it's verified end to end.
