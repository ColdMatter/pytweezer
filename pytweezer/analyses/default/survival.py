"""Tweezer survival between the two images, pooled per value of a scanned argument."""

from __future__ import annotations

import numpy as np

from pytweezer.experiment.storage import Measurement
from pytweezer.experiment.summary import aggregate

OCCUPANCY = ("first_occupied", "second_occupied")


def needed_results(measurement: Measurement) -> list[str]:
    """Each site's occupancy in both images if recorded, else the survival per shot."""
    if all(name in measurement.result_shapes for name in OCCUPANCY):
        return list(OCCUPANCY)
    return ["survival"]


def recorded_survival_reason(measurement: Measurement) -> str | None:
    """Why ``measurement`` has no survival to pool, or ``None`` if it has."""
    recorded = measurement.result_shapes
    if "survival" in recorded or all(name in recorded for name in OCCUPANCY):
        return None
    return (
        "This file recorded no survival: the experiment needs saved trap "
        "sites (run FindTrapSites and accept its proposal)."
    )


def pooled_survival(
    measurement: Measurement, argument: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x, survival, error)`` against scanned ``argument``, sorted by ``x``.

    With the site occupancies recorded, the survival at a value is the
    fraction of all atoms loaded in its shots that survived, with its binomial
    error; otherwise the mean and standard error of the shots' ``survival``.
    """
    x = np.asarray(measurement.points[argument], dtype=float)
    if all(name in measurement.results for name in OCCUPANCY):
        first = np.asarray(measurement.results["first_occupied"], dtype=bool)
        second = np.asarray(measurement.results["second_occupied"], dtype=bool)
        recorded = np.asarray(measurement.recorded["first_occupied"], dtype=bool)
        loaded = first.reshape(len(x), -1).sum(axis=1)
        survived = (first & second).reshape(len(x), -1).sum(axis=1)
        values = np.unique(x[recorded])
        survival, error = [], []
        for value in values:
            shots = recorded & (x == value)
            n = loaded[shots].sum()
            p = survived[shots].sum() / n if n else np.nan
            survival.append(p)
            error.append(np.sqrt(p * (1 - p) / n) if n else np.nan)
        return values, np.array(survival), np.array(error)
    empty = (x[:0], np.empty(0), np.empty(0), np.empty(0, dtype=int))
    xs, means, errors, _ = next(
        iter(aggregate(x, measurement.results["survival"]).values()), empty
    )
    return np.asarray(xs, dtype=float), np.asarray(means), np.asarray(errors)
