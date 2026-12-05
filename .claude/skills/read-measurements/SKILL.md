---
name: read-measurements
description: Get the data of a pytweezer measurement (a rid) into Python — Dataset(rid), results=[...] subsets, metadata only, stacked image arrays, DataFrames, plot_scan, finding rids by day, class or status with Dataset.find_runs, the MOTMaster sequence a run used. Use whenever a notebook or script needs to load, read, fetch, plot, compare or summarise the data, arguments, constants or images of a past or running experiment — "load rid 1015", "what did last night's HamCam runs give", "the images of that scan" — on any PC, including from the lab notebooks. Not for running or queuing experiments or saved parameters (run-experiments).
---

# Reading measurements

Each measurement is one h5 file, `{data_root}/YYYY/MM/DD/{rid:06d}_{Class}.h5`.
**`Dataset` is the way to get its data**, on any PC, running or finished. Never
open the file by path from another PC, and don't import `fetch_measurement`,
`load_measurement` or `default_archive` in a notebook or script: `Dataset`
wraps them.

```python
from pytweezer.experiment import Dataset, sequence_differences

ds = Dataset(rid)  # root=... for another data dir; a file path also works
ds = Dataset(rid, results=["hamcam_signal_counts"])  # load only these results
ds = Dataset(rid, results=[])  # metadata only: ds.arguments, ds.constants, ds.result_shapes
```

**Always pass `results=[...]` when the run holds images.** Loading every frame
of a big scan runs out of memory; name the results you need, or use
`results=[]` first and read `ds.result_shapes` to see what is there.

## Getting the data out

```python
ds.summarise()  # same text as the Results tab's metadata pane
df = ds.get_data()  # "dataframe" (default) | "dict" | "array"
d = ds.get_dict()  # every column; array results stacked as (n_points, *shape)
ax = ds.plot_scan("atom_number")  # mean ± SEM over repetitions, stamped with the git commit
ds.results["atom_number"], ds.points["load_time"], ds.arguments, ds.constants
```

Rows are the points run, in run order: `index`, `repetition`, scanned
arguments, `t_start`, `t_end`, then results (SI). The DataFrame drops array
results; `get_dict` stacks them. Any other attribute of the underlying
`Measurement` (`status`, `scan`, `units`, `attrs`) is reachable on `ds`.

**`ds.measurement`** is the `Measurement` itself. Use it when passing to a
function that takes one (the `analyses/` functions such as
`caf_tweezer_sites(ds.measurement, settings)`, `needed_results(...)`) or to
`dataclasses.replace(...)`, which `Dataset` doesn't support.

## Finding a rid

```python
Dataset.find_runs()  # every run, newest first
Dataset.find_runs("2026/12/03", class_name="HamCam", status="done")
# [{"rid", "class_name", "day", "status", "label"}, ...]; days: one "YYYY/MM/DD" or a list
```

`class_name` matches as a substring, `status` exactly (`"running"` while a
run is going). Then `Dataset(run["rid"], results=[...])` for the ones you want.

## MOTMaster sequences and pattern shots

```python
seq = ds.motmaster_sequence(point, run=0)  # events, parameters, script text
sequence_differences(seq, Dataset(1338).motmaster_sequence(0))  # where two runs differ; [] if identical
```

`point=-1` picks runs outside any point (from `prepare()`).

A `PatternExperiment`'s shots are in `/pattern` instead:
`ds.pattern_sequence(point, run=0)` is the shot's record (the pattern's
events, overrides, master and secondaries, each device's `describe()`), and
`ds.pattern_runs` lists every shot.

## Notes

- Older notebooks use the archive module directly (`fetch_measurement`,
  `default_archive`); this behaviour should not be replicated. Use `Dataset`
  in new work.
- A notebook is a record of what was done then: write loads into new cells,
  don't rewrite old ones.
- Running or queuing is run-experiments; what an experiment records is
  add-experiment (file layout and the archive: its `manager.md`).
