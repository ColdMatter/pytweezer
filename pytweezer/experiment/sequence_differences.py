"""Where two MOTMaster sequence records differ.

Records are what :meth:`Dataset.motmaster_sequence` returns. To ask only
whether two runs ran the same sequence, compare their keys in
``Dataset.motmaster_runs["sequence"]``: equal keys mean identical sequences, in
any file.
"""

import json
import math
from typing import Any

import numpy as np

_LONG_TEXT = 80


def sequence_differences(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """One line for each place where records ``a`` and ``b`` differ; empty if they ran the same sequence.

    An analog channel is summarised in one line (how many events differ, the
    first, and by how much) rather than event by event.

    Example::

        a = Dataset(1310).motmaster_sequence(0)
        b = Dataset(1338).motmaster_sequence(0)
        print("\\n".join(sequence_differences(a, b)) or "identical")
    """
    lines: list[str] = []
    _compare(a, b, "", lines)
    return lines


def _compare(a: Any, b: Any, path: str, lines: list[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if _is_analog_channel(a) and _is_analog_channel(b):
            lines.extend(_analog_differences(path, a, b))
            return
        for key in sorted(set(a) | set(b), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in b:
                lines.append(f"{where}: only in the first")
            elif key not in a:
                lines.append(f"{where}: only in the second")
            else:
                _compare(a[key], b[key], where, lines)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for index, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f"{path}[{index}]", lines)
    elif not _same(a, b):
        lines.append(f"{path}: {_short(a)} -> {_short(b)}")


def _same(a: Any, b: Any) -> bool:
    if _is_number(a) and _is_number(b):
        return a == b or (math.isnan(a) and math.isnan(b))
    return type(a) is type(b) and a == b


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _short(x: Any) -> str:
    if isinstance(x, list):
        return f"{len(x)} items"
    if isinstance(x, str) and len(x) > _LONG_TEXT:
        return f"{len(x)} characters"
    return json.dumps(x)


def _is_analog_channel(x: dict[str, Any]) -> bool:
    return set(x) == {"ticks", "values", "volts"}


def _analog_differences(path: str, a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    ticks_a, ticks_b = np.asarray(a["ticks"]), np.asarray(b["ticks"])
    if not np.array_equal(ticks_a, ticks_b):
        n = min(len(ticks_a), len(ticks_b))
        unequal = np.flatnonzero(ticks_a[:n] != ticks_b[:n])
        first = int(unequal[0]) if len(unequal) else n
        tick = min(
            ticks_a[first : first + 1].tolist() + ticks_b[first : first + 1].tolist()
        )
        return [
            (
                f"{path}: events at different ticks ({len(ticks_a)} -> "
                f"{len(ticks_b)} events), the first at tick {tick}"
            )
        ]
    lines = []
    calibrated = a["values"] != a["volts"] or b["values"] != b["volts"]
    for key, unit in (
        (("volts", " V"), ("values", "")) if calibrated else (("volts", " V"),)
    ):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        unequal = np.flatnonzero(~((x == y) | (np.isnan(x) & np.isnan(y))))
        if not len(unequal):
            continue
        i = unequal[0]
        largest = np.nanmax(np.abs(x[unequal] - y[unequal]))
        lines.append(
            f"{path}.{key}: {len(unequal)} of {len(x)} events differ, the first "
            f"at tick {ticks_a[i]} ({x[i]:.6g} -> {y[i]:.6g}{unit}), by up to "
            f"{largest:.3g}{unit}"
        )
    return lines
