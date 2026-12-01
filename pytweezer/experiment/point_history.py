"""Experiment points and header fields as live plots draw them, without the drawing.

Shared by the Live Plot applet and the web app's Live Plot page.
"""

from numbers import Real

import numpy as np

ARRIVAL_ORDER = "point"
MESSAGES_RECEIVED = "messages received"


class ResultHistory:
    """Experiment points accumulated across tasks, oldest first, each kept once."""

    def __init__(self):
        self._points = {}

    def add(self, point, limit):
        """Keep ``point`` (``{"rid", "index", "values", "scalars", ...}``), then the newest ``limit``."""
        self._points.setdefault((point["rid"], point["index"]), point)
        while len(self._points) > limit:
            del self._points[next(iter(self._points))]

    def clear(self):
        self._points.clear()

    def result_names(self):
        return {name for point in self._points.values() for name in point["scalars"]}

    def x_argument(self, names):
        """The argument scanned first by the newest point with any of ``names``, or ``None`` if it scans nothing numeric."""
        newest = next(
            (
                point
                for point in reversed(self._points.values())
                if not point["scalars"].keys().isdisjoint(names)
            ),
            None,
        )
        if newest is None:
            return None
        values = newest["values"]
        argument = next(iter(values), None)
        if argument is None or not isinstance(values[argument], Real):
            return None
        return argument

    def curve(self, name, argument):
        """``(x, y, rids)`` of result ``name``: against ``argument``, or arrival order if ``None``."""
        x, y, rids = [], [], set()
        for order, point in enumerate(self._points.values()):
            if name not in point["scalars"]:
                continue
            value = order if argument is None else point["values"].get(argument)
            if not isinstance(value, Real):
                continue
            x.append(value)
            y.append(point["scalars"][name])
            rids.add(point["rid"])
        return np.array(x, dtype=float), np.array(y, dtype=float), rids


def rid_title(rids):
    if not rids:
        return None
    first, last = min(rids), max(rids)
    return f"RID {first}" if first == last else f"RID {first}–{last}"


def numeric_fields(head):
    """``{field: value}`` of the header's plain numbers (not bools)."""
    return {
        field: float(value)
        for field, value in head.items()
        if isinstance(value, Real) and not isinstance(value, bool)
    }
