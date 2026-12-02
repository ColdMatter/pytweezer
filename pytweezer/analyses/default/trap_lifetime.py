"""The tweezer trap lifetime from survival against the hold time between the two images.

:func:`trap_lifetime` fits ``A exp(-t / τ)`` to the pooled survival. ``A``
is the survival extrapolated to no hold, which the imaging loss keeps below 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from pytweezer.analyses.default.survival import pooled_survival
from pytweezer.experiment.storage import Measurement

HOLD_ARGUMENT = "hold_time"


@dataclass
class LifetimeFit:
    """Survival against hold time and its exponential fit; times in seconds.

    ``curve`` is ``(amplitude, lifetime)`` of :func:`exponential_decay`, with
    ``curve_err`` their errors; both are ``None`` when the fit failed, and
    ``message`` says why.
    """

    hold_time: np.ndarray
    survival: np.ndarray
    error: np.ndarray
    curve: tuple[float, float] | None = None
    curve_err: tuple[float, float] | None = None
    message: str = ""

    @property
    def success(self) -> bool:
        return self.curve is not None

    @property
    def lifetime_s(self) -> float:
        return np.nan if self.curve is None else self.curve[1]

    @property
    def lifetime_err_s(self) -> float:
        return np.nan if self.curve_err is None else self.curve_err[1]

    @property
    def amplitude(self) -> float:
        return np.nan if self.curve is None else self.curve[0]

    @property
    def amplitude_err(self) -> float:
        return np.nan if self.curve_err is None else self.curve_err[0]


def exponential_decay(t, amplitude, lifetime):
    return amplitude * np.exp(-t / lifetime)


def trap_lifetime(
    measurement: Measurement, argument: str = HOLD_ARGUMENT
) -> LifetimeFit:
    """Fit an exponential decay to the survival against ``argument`` in seconds.

    Args:
        measurement: Loaded with
            :func:`~pytweezer.analyses.default.survival.needed_results`.
        argument: The scanned hold time between the two images.
    """
    hold_time, survival, error = pooled_survival(measurement, argument)
    keep = np.isfinite(survival)
    result = LifetimeFit(hold_time[keep], survival[keep], error[keep])
    t, p, sigma = result.hold_time, result.survival, result.error
    if t.size < 3:
        result.message = "Too few hold times measured to fit a decay."
        return result
    span = t.max() - t.min()
    if span <= 0:
        result.message = "Every point has the same hold time."
        return result
    weighted = np.isfinite(sigma).all() and (sigma > 0).all()
    try:
        parameters, covariance = curve_fit(
            exponential_decay,
            t,
            p,
            p0=(max(p.max(), 1e-3), initial_lifetime(t, p)),
            sigma=sigma if weighted else None,
            absolute_sigma=weighted,
            bounds=((0, span / 1e3), (1.5, np.inf)),
        )
    except (RuntimeError, ValueError):
        result.message = "The exponential decay could not be fitted."
        return result
    errors = np.sqrt(np.diag(covariance))
    if not np.isfinite(errors).all():
        result.message = "The decay's fit is unconstrained."
        return result
    result.curve = (float(parameters[0]), float(parameters[1]))
    result.curve_err = (float(errors[0]), float(errors[1]))
    if result.lifetime_s > 10 * t.max():
        result.message = (
            "The lifetime is far beyond the longest hold time, so it is poorly "
            "determined: hold for longer."
        )
    return result


def initial_lifetime(t: np.ndarray, p: np.ndarray) -> float:
    """A starting lifetime from a straight-line fit to ``log p``; the scan's span if that fails."""
    positive = p > 0
    if positive.sum() >= 2:
        slope = np.polyfit(t[positive], np.log(p[positive]), 1)[0]
        if slope < 0:
            return float(-1 / slope)
    return float(t.max() - t.min())
