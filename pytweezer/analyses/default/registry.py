"""Every Results-tab analysis by name: what it loads from a file and how it computes.

The names are those an experiment lists in ``Experiment.analyses``.
:func:`~pytweezer.analyses.default.service.analyse_file` runs them, on the
Experiment Manager's PC or, when simulating, in the GUI.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pytweezer.analyses.default import (
    caf_tweezer_histogram,
    caf_tweezer_sites,
    cloud,
    survival,
    trap_frequency,
    trap_lifetime,
    tweezer_histogram,
)
from pytweezer.experiment.storage import Measurement

#: Reads one point's value of a result: ``(name, point row) -> value``.
PointReader = Callable[[str, int], Any]


@dataclass(frozen=True)
class Computation:
    """How to analyse a file: the results to load, and the analysis of the loaded file.

    ``compute(measurement, settings, point_result)`` gets the settings the
    view sent and may read single points' large results with ``point_result``.
    """

    needed_results: Callable[[Measurement], list[str]]
    compute: Callable[[Measurement, Any, PointReader], Any]


def _histogram(measurement, settings, point_result):
    return tweezer_histogram.tweezer_histogram(measurement, settings)


def _cloud_fit(measurement, settings, point_result):
    camera, axis, row = settings
    return cloud.cloud_fit_drawing(measurement, camera, axis, row, point_result)


def _cloud_temperature(measurement, settings, point_result):
    camera, argument, seconds_per_unit = settings
    return cloud.TemperatureDrawing(
        cloud.cloud_temperature(measurement, camera, argument, seconds_per_unit),
        argument,
        seconds_per_unit,
    )


def _trap_frequency(measurement, settings, point_result):
    argument, min_relative_depth = settings
    return trap_frequency.trap_frequency(measurement, argument, min_relative_depth)


def _trap_lifetime(measurement, settings, point_result):
    return trap_lifetime.trap_lifetime(measurement, settings)


def _caf_tweezer_sites(measurement, settings, point_result):
    return caf_tweezer_sites.caf_tweezer_sites(measurement, settings), settings


def _caf_histogram(measurement, settings, point_result):
    return caf_tweezer_histogram.caf_tweezer_histogram(measurement, settings)


_HISTOGRAM = Computation(tweezer_histogram.needed_results, _histogram)
_CAF_HISTOGRAM = Computation(caf_tweezer_sites.needed_results, _caf_histogram)

COMPUTATIONS: dict[str, Computation] = {
    # The unit is in the settings, so both histograms compute alike.
    "tweezer_histogram": _HISTOGRAM,
    "tweezer_photon_histogram": _HISTOGRAM,
    "cloud_fit": Computation(cloud.needed_results, _cloud_fit),
    "cloud_temperature": Computation(cloud.needed_results, _cloud_temperature),
    "trap_frequency": Computation(survival.needed_results, _trap_frequency),
    "trap_lifetime": Computation(survival.needed_results, _trap_lifetime),
    "caf_tweezer_histogram": _CAF_HISTOGRAM,
    "caf_tweezer_photon_histogram": _CAF_HISTOGRAM,
    "caf_tweezer_sites": Computation(
        caf_tweezer_sites.needed_results, _caf_tweezer_sites
    ),
}

#: Every dataclass a setting or result can contain, by name, for the wire.
WIRE_TYPES: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        tweezer_histogram.HistogramSettings,
        caf_tweezer_histogram.CafHistogramSettings,
        caf_tweezer_sites.SiteSettings,
        caf_tweezer_sites.SiteAnalysis,
        cloud.CloudFitDrawing,
        cloud.TemperatureDrawing,
        cloud.TofFit,
        cloud.GravityFit,
        trap_frequency.DipFit,
        trap_frequency.TrapFrequencyFit,
        trap_lifetime.LifetimeFit,
    )
}
