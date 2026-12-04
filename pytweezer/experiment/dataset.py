"""Load a measurement by rid and get its data out for analysis in a notebook."""

from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np

from pytweezer.experiment.archive import ResultsArchive, default_archive
from pytweezer.experiment.storage import (
    Measurement,
    find_measurement,
    load_measurement,
    read_motmaster_sequence,
    read_pattern_sequence,
)
from pytweezer.experiment.summary import aggregate, describe, display_value


class Dataset:
    """One measurement file, read once, with helpers for extracting and plotting it.

    ``source`` is a rid or a file path; ``results`` limits which results are
    loaded (default all). A rid is looked up under ``root`` if given, and
    otherwise fetched through :func:`~pytweezer.experiment.archive.default_archive`,
    which works from any PC. Any other attribute is the
    underlying :class:`~pytweezer.experiment.storage.Measurement`'s, so
    ``ds.arguments``, ``ds.results``, ``ds.constants``, ``ds.status`` work as there.

    The ``get_*`` methods give one row per point that ran, in the order run:
    the ``/points`` columns (``index``, ``repetition``, each scanned argument,
    ``t_start``, ``t_end``) then the results, all in SI.
    """

    def __init__(
        self,
        source: int | str | Path,
        results: Iterable[str] | None = None,
        root: str | Path | None = None,
    ):
        if isinstance(source, (int, np.integer)) and root is None:
            archive = default_archive()
            relpath = archive.find(int(source))
            self.measurement: Measurement = archive.load(relpath, results)
            self._read_sequence = lambda digest: archive.motmaster_sequence(
                relpath, digest
            )
            self._read_pattern = lambda digest: archive.pattern_sequence(
                relpath, digest
            )
            return
        if isinstance(source, (int, np.integer)):
            source = find_measurement(int(source), root)
        self.measurement = load_measurement(source, results)
        self._read_sequence = lambda digest: read_motmaster_sequence(source, digest)
        self._read_pattern = lambda digest: read_pattern_sequence(source, digest)

    @staticmethod
    def find_runs(
        days: str | Iterable[str] | None = None,
        class_name: str | None = None,
        status: str | None = None,
        root: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """The measurements of ``days``, newest first, to pick rids from for ``Dataset(rid)``.

        ``days`` is a ``"YYYY/MM/DD"`` string or a list of them (default: every
        day). ``class_name`` keeps runs whose experiment class name contains it,
        and ``status`` those with exactly that status (e.g. ``"done"``). Each
        run is ``{"rid", "class_name", "day", "status", "label"}``. Works from
        any PC, like ``Dataset(rid)``; ``root`` reads another data directory.
        """
        archive = default_archive() if root is None else ResultsArchive(root)
        if days is None:
            days = archive.days()
        elif isinstance(days, str):
            days = [days]
        found = []
        for day in days:
            for run in archive.runs(day):
                rid, _, name = PurePosixPath(run["path"]).stem.partition("_")
                if class_name is not None and class_name not in name:
                    continue
                if status is not None and run["status"] != status:
                    continue
                found.append(
                    {
                        "rid": int(rid),
                        "class_name": name,
                        "day": day,
                        "status": run["status"],
                        "label": run["label"],
                    }
                )
        return found

    def __getattr__(self, name: str) -> Any:
        if name == "measurement":
            raise AttributeError(name)
        return getattr(self.measurement, name)

    def motmaster_sequence(self, point: int, run: int = 0) -> dict[str, Any]:
        """The record of the MOTMaster sequence that run ``run`` of point ``point`` ran.

        Runs count from 0 within a point, in the order run; ``point=-1`` picks
        those outside any point (e.g. from ``prepare()``). The record is
        MOTMaster's own (``SequenceRecord.cs`` in EDMSuite), scripts' text
        included; ``motmaster_runs`` lists every run.

        Raises:
            IndexError: If point ``point`` has no run ``run``.
            LookupError: If MOTMaster could not record that run's sequence.
        """
        digest = _run_digest(self.measurement.motmaster_runs, point, run, "MOTMaster")
        if not digest:
            raise LookupError(
                f"MOTMaster could not record the sequence of run {run} of point "
                f"{point}: it was built without GoCachedRecording"
            )
        return self._read_sequence(digest)

    def pattern_sequence(self, point: int, run: int = 0) -> dict[str, Any]:
        """The record of pattern shot ``run`` of point ``point``.

        Runs count as in :meth:`motmaster_sequence`; ``pattern_runs`` lists
        every shot. The record is what ``run_pattern()`` stored: the pattern's
        events, the overrides, the master and secondaries, and each device's
        ``describe()``.

        Raises:
            IndexError: If point ``point`` has no shot ``run``.
        """
        return self._read_pattern(
            _run_digest(self.measurement.pattern_runs, point, run, "pattern")
        )

    def __repr__(self) -> str:
        return (
            f"<Dataset rid={self.rid} {self.attrs['class_name']} "
            f"{self.n_done}/{self.attrs['n_points']} points, {self.status}>"
        )

    @property
    def scanned(self) -> list[str]:
        """Names of the scanned arguments, outermost axis first."""
        return [axis.argument for axis in self.scan.axes]

    @property
    def git_label(self) -> str:
        """Short commit the measurement ran, ``-dirty`` if uncommitted changes, for plots."""
        commit = self.attrs.get("git_commit")
        if not commit:
            return "git unknown"
        return f"git {commit[:7]}" + ("-dirty" if self.attrs.get("git_dirty") else "")

    @property
    def scalar_results(self) -> list[str]:
        """Loaded results with one numeric value per point."""
        return [
            name
            for name in self.results
            if self.result_shapes[name] == () and self.result_kinds[name] in "biuf"
        ]

    def get_data(
        self,
        kind: Literal["dataframe", "dict", "array"] = "dataframe",
        results: Iterable[str] | None = None,
    ):
        """The data as :meth:`get_dataframe`, :meth:`get_dict` or :meth:`get_array`."""
        getters = {
            "dataframe": self.get_dataframe,
            "dict": self.get_dict,
            "array": self.get_array,
        }
        if kind not in getters:
            raise ValueError(f"kind must be one of {list(getters)}, not {kind!r}")
        return getters[kind](results)

    def get_dict(self, results: Iterable[str] | None = None) -> dict[str, Any]:
        """Every column, array results stacked as ``(n_points, *shape)``."""
        return {**self._ordered_points(), **self._results(results)}

    def get_dataframe(self, results: Iterable[str] | None = None):
        """A :class:`pandas.DataFrame` of the results with one value per point (no images)."""
        import pandas as pd

        chosen = {
            name: value
            for name, value in self._results(results).items()
            if self.result_shapes[name] == ()
        }
        return pd.DataFrame({**self._ordered_points(), **chosen})

    def get_array(self, results: Iterable[str] | None = None) -> np.recarray:
        """A structured array of the numeric results with one value per point, fields named."""
        numeric = [
            name for name in self._results(results) if name in self.scalar_results
        ]
        return self.get_dataframe(numeric).to_records(index=False)

    def summarise(self) -> None:
        """Print the provenance, arguments, scan and results of this measurement."""
        print(describe(self.measurement))

    def plot_scan(
        self,
        y: str | None = None,
        x: str | None = None,
        series: str | None = None,
        ax=None,
    ):
        """Plot the mean and standard error of result ``y`` over repetitions against ``x``.

        ``y`` may be left out when there is only one numeric scalar result.
        ``x`` defaults to the first scanned argument (the point index if none
        was scanned) and ``series`` to the second, one curve per value. Numeric
        arguments are shown in their display unit. Returns the matplotlib axes.
        """
        # pyplot is not imported at module level: every experiment worker imports this package.
        import matplotlib.pyplot as plt

        if y is None:
            if len(self.scalar_results) != 1:
                raise ValueError(
                    f"choose y from the numeric results: {self.scalar_results}"
                )
            y = self.scalar_results[0]
        elif y not in self.scalar_results:
            raise ValueError(
                f"{y!r} is not a loaded numeric scalar result: {self.scalar_results}"
            )
        if x is None:
            x = self.scanned[0] if self.scanned else "index"
        if series is None and len(self.scanned) > 1:
            series = self.scanned[1]
        if ax is None:
            ax = plt.figure().add_subplot()

        x_values = self.points[x]
        categorical = x_values.dtype.kind not in "biuf"
        if categorical:
            labels = list(dict.fromkeys(x_values.tolist()))
            x_values = np.array([labels.index(v) for v in x_values.tolist()])
            ax.set_xticks(range(len(labels)), labels)
        else:
            x_values = x_values / (self.argument_schema.get(x, {}).get("scale") or 1.0)
        series_values = None if series is None else self.points[series]

        curves = aggregate(x_values, self.results[y], series_values)
        for value, (xs, means, sems, _counts) in curves.items():
            ax.errorbar(
                xs,
                means,
                yerr=sems if np.isfinite(sems).any() else None,
                fmt="o-",
                capsize=3,
                label=None
                if series is None
                else f"{series} = {display_value(self.measurement, series, value)}",
            )

        x_unit = "" if categorical else self.argument_schema.get(x, {}).get("unit", "")
        ax.set_xlabel(f"{x} ({x_unit})" if x_unit else x)
        y_unit = self.units.get(y, "")
        ax.set_ylabel(f"{y} ({y_unit})" if y_unit else y)
        label = self.attrs.get("label")
        ax.set_title(
            f"{self.rid}: {self.attrs['class_name']}"
            + (f" ({label})" if label else ""),
            loc="left",
        )
        ax.set_title(self.git_label, loc="right", fontsize="small", color="grey")
        if series is not None:
            ax.legend()
        return ax

    def _ordered_points(self) -> dict[str, np.ndarray]:
        first = ["index", "repetition", *self.scanned, "t_start", "t_end"]
        order = [name for name in first if name in self.points]
        order += [name for name in self.points if name not in order]
        return {name: self.points[name] for name in order}

    def _results(self, names: Iterable[str] | None) -> dict[str, Any]:
        if names is None:
            return self.results
        return {name: self.results[name] for name in names}


def _run_digest(runs: dict[str, np.ndarray], point: int, run: int, kind: str) -> str:
    rows = [row for row, index in enumerate(runs.get("point", ())) if index == point]
    if not 0 <= run < len(rows):
        raise IndexError(
            f"point {point} has {len(rows)} {kind} run(s), not a run {run}"
        )
    return runs["sequence"][rows[run]]
