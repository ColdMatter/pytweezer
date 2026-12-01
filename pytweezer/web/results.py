"""Finished measurements for the Results page: what a run was, and its scalar results.

Mirrors the Results tab's "Plot against": a scalar result against a scanned
argument (or the point index), averaged over repeats with standard errors.
"""

import math
import threading

import numpy as np

from pytweezer.experiment.archive import default_archive
from pytweezer.experiment.summary import aggregate, describe, resubmission
from pytweezer.experiment.task import TaskRequest
from pytweezer.GUI.grafana import run_url

POINT_INDEX = "point index"


class Results:
    """Reads measurement files, one at a time: an RPC archive is not thread-safe."""

    def __init__(self):
        self._archive = default_archive()
        self._lock = threading.Lock()

    def _load(self, rid: int, results: list[str] | None = None):
        with self._lock:
            return self._archive.load(self._archive.find(rid), results)

    def overview(self, rid: int) -> dict:
        m = self._load(rid, results=[])
        attrs = m.attrs
        scalars = [
            name
            for name, shape in m.result_shapes.items()
            if shape == () and m.result_kinds[name] in "biuf"
        ]
        return {
            "rid": rid,
            "description": describe(m),
            "status": attrs.get("status"),
            "scalars": scalars,
            "axes": [axis.argument for axis in m.scan.axes] + [POINT_INDEX],
            "grafana": run_url(rid, attrs["t_start"], attrs.get("t_end"))
            if attrs.get("t_start")
            else None,
        }

    def resubmission(self, rid: int, submitter: str) -> TaskRequest:
        """A request repeating run ``rid``'s arguments and scan."""
        request = resubmission(self._load(rid, results=[]))
        return request.model_copy(update={"submitter": submitter})

    def curve(self, rid: int, y_name: str, x_name: str) -> dict:
        m = self._load(rid, results=[y_name])
        y = np.asarray(m.results[y_name], dtype=float)
        x = m.points["index"] if x_name == POINT_INDEX else m.points[x_name]
        labels = None
        if x.dtype.kind not in "biuf":
            labels = list(dict.fromkeys(x.tolist()))
            x = np.array([labels.index(value) for value in x.tolist()])
        else:
            x = x / (m.argument_schema.get(x_name, {}).get("scale") or 1.0)
        n = min(len(x), len(y))
        curves = aggregate(x[:n], y[:n])
        xs, means, sems, _counts = next(iter(curves.values()), ([], [], [], []))
        return {
            "x": _finite_or_none(xs),
            "mean": _finite_or_none(means),
            "sem": _finite_or_none(sems),
            "x_labels": labels,
            "x_unit": m.argument_schema.get(x_name, {}).get("unit", ""),
            "y_unit": m.units.get(y_name, ""),
        }


def _finite_or_none(values) -> list[float | None]:
    """JSON has no NaN."""
    return [float(v) if math.isfinite(v) else None for v in np.asarray(values, float)]
