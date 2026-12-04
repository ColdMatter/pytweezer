"""Optimisers: mixins that run a measurement experiment to propose saved parameters.

A search optimiser combines a building block with a measurement experiment,
which provides ``measure(**settings) -> dict[str, float]``::

    class DemoStagedScan(StagedScan, DemoResonance):
        objective = "counts"
        stages: ClassVar[list[Stage]] = [
            Stage("detuning", start=-5.0, stop=5.0, points=21, save_as="demo_resonance"),
        ]

The mixin comes first, so it sets the points and runs each one; the
measurement's own ``prepare`` and ``finish`` still run. A :class:`Fit` instead
runs one point and proposes what its ``fit()`` returns. The values it proposes
are recorded as constants ``proposed.<saved key>``; nothing is saved until a
person accepts them in the Optimisers tab, through :func:`accept_proposals`.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass
from typing import Any, ClassVar

import numpy as np
import skopt

from pytweezer.experiment.arguments import Argument, Bool, Integer, Number, collect
from pytweezer.experiment.client import (
    ExperimentManagerClient,
    get_saved_parameters,
    submitter_name,
)
from pytweezer.experiment.saved_parameters import SavedParameterChange
from pytweezer.experiment.scan import Point, Scan
from pytweezer.experiment.task import Task, TaskStatus

#: Argument group of an optimiser's own arguments, shown first in the Optimisers tab.
SEARCH = "Search"


@dataclass(frozen=True)
class Stage:
    """One setting of a :class:`StagedScan`, swept from ``start`` to ``stop``.

    Given ``span`` instead, it is swept within ``span`` of its centre, which
    is the value ``save_as`` holds when the run starts unless the run sets it.
    Its best value is proposed for the saved parameter ``save_as``. ``run`` is
    the default of the stage's ``<setting>_run`` argument; a stage switched off
    is neither scanned nor proposed. ``unit`` and ``scale`` are how the
    stage's range arguments and its plot show the setting, as an argument's
    ``unit`` and ``scale``.
    """

    setting: str
    _: KW_ONLY
    points: int
    save_as: str
    span: float | None = None
    start: float | None = None
    stop: float | None = None
    run: bool = True
    unit: str = ""
    scale: float = 1.0


@dataclass(frozen=True)
class Dimension:
    """One setting searched by a :class:`BayesianOptimisation`.

    It is searched between ``low`` and ``high`` or, given ``span`` instead,
    within ``span`` of the value ``save_as`` holds when the run starts, never
    outside ``limits`` (the ``(low, high)`` the hardware takes). Its best value
    is proposed for the saved parameter ``save_as``. With ``whole`` it is
    only ever asked at whole numbers, for a script parameter that is an integer.
    ``run`` is the default of the dimension's ``<setting>_run`` argument; a
    dimension switched off is neither searched, passed to ``measure()``, nor
    proposed.
    """

    setting: str
    _: KW_ONLY
    save_as: str
    low: float | None = None
    high: float | None = None
    span: float | None = None
    limits: tuple[float, float] | None = None
    whole: bool = False
    run: bool = True


def shortfall(value: float, threshold: float) -> float:
    """How far ``value`` falls below ``threshold``; zero at or above it."""
    return max(0.0, threshold - value)


def shortness(value: float, bounds: tuple[float, float]) -> float:
    """Where ``value`` sits in ``bounds``: 1 at the low end, 0 at the high end."""
    low, high = bounds
    return 1 - (value - low) / (high - low)


def mean_objective_at(shots: Iterable[tuple[Any, float]], setting: Any) -> float | None:
    """The mean finite objective of the ``shots`` taken at ``setting``; ``None`` if there are none."""
    finite = [
        objective
        for shot_setting, objective in shots
        if shot_setting == setting and math.isfinite(objective)
    ]
    return sum(finite) / len(finite) if finite else None


class Optimiser:
    """Base of the optimiser mixins.

    Subclasses name one result of ``measure()`` as :attr:`objective` and a
    :attr:`goal` of ``"max"`` or ``"min"``. Arguments a subclass generates
    from its declarations (:meth:`generated_arguments`) are added to every
    subclass that does not declare one of the same name itself. A class that
    declares stages or dimensions is checked when it is defined.
    """

    objective: str
    goal: str = "max"
    kind: str = ""
    #: An optimiser's run is analysed in the Optimisers tab, not the Results tab.
    analyses: ClassVar[tuple[str, ...]] = ()
    #: Unit of each proposed saved parameter, by key; "" when not listed.
    proposal_units: ClassVar[dict[str, str]] = {}
    #: Group a proposed saved parameter is created in when first accepted.
    proposal_group: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.declarations():
            cls.check_declarations()
        declared = collect(cls, Argument)
        inherited = getattr(cls, "_generated_names", frozenset())
        generated = set()
        for name, argument in cls.generated_arguments().items():
            if name in declared and (name in vars(cls) or name not in inherited):
                continue
            argument.__set_name__(cls, name)
            setattr(cls, name, argument)
            generated.add(name)
        cls._generated_names = frozenset(generated)

    @classmethod
    def declarations(cls) -> list[Any]:
        """The stages or dimensions this optimiser declares, in order."""
        return []

    @classmethod
    def check_declarations(cls) -> None:
        """Refuse declarations that cannot run.

        Raises:
            TypeError: If two declarations share a setting or a ``save_as``,
                or :attr:`goal` is neither ``"max"`` nor ``"min"``.
        """
        for field_name in ("setting", "save_as"):
            names = [getattr(declared, field_name) for declared in cls.declarations()]
            if repeated := sorted({name for name in names if names.count(name) > 1}):
                raise TypeError(
                    f"{cls.__name__}: {field_name} {', '.join(map(repr, repeated))} "
                    "is declared more than once"
                )
        if cls.goal not in ("max", "min"):
            raise TypeError(
                f"{cls.__name__}: goal is {cls.goal!r}; it must be 'max' or 'min'"
            )

    @classmethod
    def generated_arguments(cls) -> dict[str, Argument]:
        """The arguments this optimiser's declarations give it."""
        return {}

    @classmethod
    def proposes(cls) -> list[str]:
        """The saved-parameter keys this optimiser proposes values for."""
        return [declared.save_as for declared in cls.declarations()]

    @classmethod
    def optimiser_schema(cls) -> dict[str, Any]:
        """The optimiser's description, for the catalogue and the Optimisers tab.

        ``settings[i]`` is the setting whose best value is proposed for
        ``proposes[i]``, and ``setting_units[i]`` its ``[unit, scale]`` in plots
        (a :class:`Stage`'s; ``["", 1.0]`` otherwise); ``objective`` is
        ``None`` for a class that names none. ``units`` and ``group`` are what
        an accepted proposal is created with.
        ``applies`` is true when the class overrides :meth:`apply`.
        """
        return {
            "kind": cls.kind,
            "goal": cls.goal,
            "objective": getattr(cls, "objective", None),
            "proposes": cls.proposes(),
            "settings": [declared.setting for declared in cls.declarations()],
            "setting_units": [
                [getattr(declared, "unit", ""), getattr(declared, "scale", 1.0)]
                for declared in cls.declarations()
            ],
            "units": {key: cls.proposal_units.get(key, "") for key in cls.proposes()},
            "group": cls.proposal_group,
            "applies": cls.apply.__func__ is not Optimiser.apply.__func__,
        }

    @classmethod
    def apply(cls, proposals: dict[str, Any]) -> None:
        """Put accepted proposals to use, after they are saved; does nothing by default.

        Called once the accepted values are saved, by the Optimisers tab (on a
        worker thread), which does not undo the save if it raises and does not
        call it while a running task reserves one of the optimiser's devices
        (:func:`live_task_using`).

        Args:
            proposals: ``{saved key: value}`` of the values accepted.
        """

    def planned_points(self, scan: Scan) -> list[Point]:
        if scan.axes or scan.repetitions != 1:
            raise ValueError(
                f"{type(self).__name__} sets its own points; submit it without "
                "scan axes or repetitions"
            )
        return [Point(index, 0, (), {}) for index in range(self.number_of_points())]

    def number_of_points(self) -> int:
        """How many points the run has, from the argument values."""
        raise NotImplementedError

    def objective_of(
        self, results: dict[str, float], settings: dict[str, float]
    ) -> float:
        """The objective of one shot, from ``measure()``'s results.

        Args:
            results: What ``measure()`` returned.
            settings: The settings the shot was measured at.
        """
        return results[self.objective]

    def best(self, settings: list[Any], objectives: list[float]) -> Any:
        """The proposal, from every setting measured and its objective.

        Each building block defines the shapes it passes and expects back.
        """
        raise NotImplementedError


class StagedScan(Optimiser):
    """Scans one setting per stage, each at the best values of the stages before.

    Each :class:`Stage` adds the arguments ``<setting>_run`` and
    ``<setting>_points``, then ``<setting>_start`` and ``<setting>_stop``, or
    ``<setting>_span`` and ``<setting>_centre`` if it declares a span. The
    centre takes the saved parameter ``save_as`` when it is not set, so the
    saved parameter must exist; it is read for every span stage, enabled or
    not (:meth:`centre_argument` and :meth:`centre_of` change that). The sweep
    of a span stage runs from ``centre - span`` to ``centre + span``. Only
    enabled stages (:meth:`enabled_stages`) are scanned, and at least one must
    be. Within a stage the sweep runs ``repeats`` times. When a stage's points
    are done, :meth:`best` gives its proposal, which every later enabled stage
    passes to ``measure()``.

    Each point records ``stage`` (its index in ``stages``, whether or not the
    others are enabled), ``setting``, ``objective``, ``reference`` if
    :meth:`reference_of` gives one, and every result of ``measure()``, so
    ``measure()`` must not return a result of any of those names. :meth:`finish` records ``proposed.<key>`` for
    each finished stage, ``proposed_objective`` (the mean objective at the last
    finished stage's chosen setting, which has the earlier stages' values
    applied), and ``stages_done`` and ``stages_total`` counting enabled stages.

    While a run is in progress, :attr:`stage` is the :class:`Stage` being
    scanned, so an overridden :meth:`best` can tell which stage it chooses for.
    """

    kind = "staged"
    stages: ClassVar[list[Stage]]
    stage: Stage
    repeats = Integer(1, min=1, group=SEARCH)

    @classmethod
    def declarations(cls) -> list[Stage]:
        return list(getattr(cls, "stages", []))

    @classmethod
    def check_declarations(cls) -> None:
        """Refuse declarations that cannot run.

        Raises:
            TypeError: As :meth:`Optimiser.check_declarations`, or if a stage
                does not give exactly one of a positive ``span`` or both
                ``start`` and ``stop``.
        """
        super().check_declarations()
        for stage in cls.declarations():
            if stage.span is not None:
                if stage.start is not None or stage.stop is not None:
                    raise TypeError(
                        f"{cls.__name__}: stage {stage.setting!r} gives "
                        "both a span and start/stop; give one or the other"
                    )
                if not stage.span > 0:
                    raise TypeError(
                        f"{cls.__name__}: stage {stage.setting!r} has "
                        f"span {stage.span}; it must be positive"
                    )
            elif stage.start is None or stage.stop is None:
                raise TypeError(
                    f"{cls.__name__}: stage {stage.setting!r} needs "
                    "start and stop, or a span"
                )

    @classmethod
    def centre_argument(cls, stage: Stage) -> tuple[str, Argument]:
        """The name and declaration of the argument that places a span ``stage``'s centre.

        A subclass overrides this together with :meth:`centre_of`.
        """
        return f"{stage.setting}_centre", Number(
            saved=stage.save_as,
            unit=stage.unit,
            scale=stage.scale,
            group=SEARCH,
            tooltip=f"the saved {stage.save_as} unless set",
        )

    def centre_of(self, stage: Stage) -> float:
        """The centre of a span ``stage``'s sweep; called once the run is prepared."""
        return getattr(self, f"{stage.setting}_centre")

    def reference_of(self, stage: Stage) -> float | None:
        """The value ``stage``'s plot shows its setting relative to, or ``None`` for none.

        Recorded with each of the stage's points as ``reference``; called once
        the run is prepared.
        """
        return None

    @classmethod
    def generated_arguments(cls) -> dict[str, Argument]:
        arguments: dict[str, Argument] = {}
        for stage in cls.declarations():
            arguments[f"{stage.setting}_run"] = Bool(stage.run, group=SEARCH)
            if stage.span is not None:
                arguments[f"{stage.setting}_span"] = Number(
                    stage.span,
                    min=0,
                    unit=stage.unit,
                    scale=stage.scale,
                    group=SEARCH,
                    tooltip="scanned within this of the centre",
                )
                name, argument = cls.centre_argument(stage)
                arguments[name] = argument
            else:
                for end in ("start", "stop"):
                    arguments[f"{stage.setting}_{end}"] = Number(
                        getattr(stage, end),
                        unit=stage.unit,
                        scale=stage.scale,
                        group=SEARCH,
                    )
            arguments[f"{stage.setting}_points"] = Integer(
                stage.points, min=1, group=SEARCH
            )
        return arguments

    def best(self, settings: list[float], objectives: list[float]) -> float:
        """The setting of this :attr:`stage` whose mean objective is best for :attr:`goal`.

        Args:
            settings: The setting of each shot of the stage, repeats included.
            objectives: The objective of each shot.

        Returns:
            The setting to propose. Repeat shots of a setting are averaged,
            ignoring non-finite objectives.

        Raises:
            ValueError: If no setting has a finite objective.
        """
        by_setting: dict[float, list[float]] = defaultdict(list)
        for setting, objective in zip(settings, objectives, strict=True):
            if math.isfinite(objective):
                by_setting[setting].append(objective)
        if not by_setting:
            raise ValueError("no setting gave a finite objective")
        means = {
            setting: float(np.mean(shots)) for setting, shots in by_setting.items()
        }
        choose = {"max": max, "min": min}[self.goal]
        return float(choose(means, key=means.__getitem__))

    def enabled_stages(self) -> list[tuple[int, Stage]]:
        """``(index in stages, stage)`` for each stage whose ``<setting>_run`` is set."""
        return [
            (index, stage)
            for index, stage in enumerate(self.stages)
            if getattr(self, f"{stage.setting}_run")
        ]

    def number_of_points(self) -> int:
        for _, stage in self.enabled_stages():
            if stage.span is not None:
                span = getattr(self, f"{stage.setting}_span")
                if not span > 0:
                    raise ValueError(
                        f"{stage.setting}_span is {span}; it must be positive"
                    )
        return self.repeats * sum(
            getattr(self, f"{stage.setting}_points")
            for _, stage in self.enabled_stages()
        )

    def _schedule(self) -> list[tuple[int, float]]:
        """``(stage index, setting value)`` for every point, in run order."""
        schedule = []
        for index, stage in self.enabled_stages():
            if stage.span is None:
                start = getattr(self, f"{stage.setting}_start")
                stop = getattr(self, f"{stage.setting}_stop")
            else:
                span = getattr(self, f"{stage.setting}_span")
                centre = self.centre_of(stage)
                start, stop = centre - span, centre + span
            values = np.linspace(
                start, stop, getattr(self, f"{stage.setting}_points")
            ).tolist()
            for _ in range(self.repeats):
                schedule.extend((index, value) for value in values)
        return schedule

    def prepare(self) -> None:
        self._best_values: dict[int, float] = {}
        self._best_objective: float | None = None
        self._shots: list[tuple[float, float]] = []
        if not self.enabled_stages():
            names = ", ".join(f"{stage.setting}_run" for stage in self.stages)
            raise ValueError(f"no stage is enabled; set at least one of {names}")
        super().prepare()
        self._points_schedule = self._schedule()

    def run_point(self) -> None:
        stage_index, setting = self._points_schedule[self.point.index]
        stage = self.stage = self.stages[stage_index]
        settings = {
            self.stages[index].setting: value
            for index, value in self._best_values.items()
        }
        settings[stage.setting] = setting
        results = self.measure(**settings)
        objective = float(self.objective_of(results, settings))
        self.record("stage", stage_index)
        self.record("setting", setting)
        self.record("objective", objective)
        reference = self.reference_of(stage)
        if reference is not None:
            self.record("reference", float(reference))
        for name, value in results.items():
            self.record(name, value)

        self._shots.append((setting, objective))
        is_last_of_stage = (
            self.point.index + 1 == len(self._points_schedule)
            or self._points_schedule[self.point.index + 1][0] != stage_index
        )
        if is_last_of_stage:
            stage_settings, objectives = zip(*self._shots, strict=True)
            try:
                value = self.best(list(stage_settings), list(objectives))
            except ValueError as error:
                raise ValueError(
                    f"stage {stage_index} ({stage.setting}): {error}"
                ) from error
            self._best_values[stage_index] = value
            self._best_objective = mean_objective_at(self._shots, value)
            self._shots = []

    def finish(self) -> None:
        try:
            for index, value in self._best_values.items():
                self.record(f"proposed.{self.stages[index].save_as}", value)
            if self._best_objective is not None:
                self.record("proposed_objective", self._best_objective)
            self.record("stages_done", len(self._best_values))
            self.record("stages_total", len(self.enabled_stages()))
        finally:
            super().finish()


class BayesianOptimisation(Optimiser):
    """Searches every :class:`Dimension` at once with a Gaussian-process model.

    Each dimension adds the arguments ``<setting>_run`` and ``<setting>_low``
    and ``<setting>_high``, or ``<setting>_span`` if it declares a span. Only
    the dimensions whose ``<setting>_run`` is set are searched; a switched-off
    one is not passed to ``measure()``, so the experiment keeps its own value
    for it. A run with none enabled, or with one of :attr:`required_settings`
    switched off, is refused. The run makes ``n_calls`` evaluations, the first ``n_initial`` of them at
    random settings. Each point asks a ``skopt.Optimizer`` (expected
    improvement) for settings, calls ``measure()`` and tells it the objective.
    The exploration parameter ``xi`` falls geometrically from ``xi_start`` to
    ``xi_end`` across the calls. A non-finite objective is told as the worst
    finite one so far, or not told if there is none yet.

    Each point records every setting by name, ``objective``, the ``xi`` its
    settings were chosen with, and every result of ``measure()``, so
    ``measure()`` must not return a result named after a setting, ``objective``
    or ``xi``. :meth:`prepare` records each setting's ``search_bounds``.
    :meth:`finish` records ``evaluations_done`` and ``evaluations_total`` and,
    after at least one evaluation, ``proposed.<key>`` for each dimension from
    :meth:`best` and ``proposed_objective``, that evaluation's objective.
    """

    kind = "bayesian"
    dimensions: ClassVar[list[Dimension]]
    #: Settings :meth:`objective_of` reads, which may not be switched off.
    required_settings: ClassVar[frozenset[str]] = frozenset()
    n_calls = Integer(30, min=1, group=SEARCH)
    n_initial = Integer(5, min=1, group=SEARCH)
    seed = Integer(0, group=SEARCH)
    xi_start = Number(0.1, group=SEARCH)
    xi_end = Number(0.001, group=SEARCH)

    @classmethod
    def declarations(cls) -> list[Dimension]:
        return list(getattr(cls, "dimensions", []))

    @classmethod
    def check_declarations(cls) -> None:
        """Refuse declarations that cannot run.

        Raises:
            TypeError: As :meth:`Optimiser.check_declarations`, or if a
                dimension's ``low`` is not below its ``high``, or the first of
                its ``limits`` not below the second.
        """
        super().check_declarations()
        for dimension in cls.declarations():
            if dimension.limits is not None and not (
                dimension.limits[0] < dimension.limits[1]
            ):
                raise TypeError(
                    f"{cls.__name__}: dimension {dimension.setting!r} has "
                    f"limits {dimension.limits}; the first must be below the second"
                )
            if dimension.span is not None:
                if dimension.low is not None or dimension.high is not None:
                    raise TypeError(
                        f"{cls.__name__}: dimension {dimension.setting!r} gives "
                        "both a span and low/high; give one or the other"
                    )
                if not dimension.span > 0:
                    raise TypeError(
                        f"{cls.__name__}: dimension {dimension.setting!r} has "
                        f"span {dimension.span}; it must be positive"
                    )
                continue
            if dimension.low is None or dimension.high is None:
                raise TypeError(
                    f"{cls.__name__}: dimension {dimension.setting!r} needs "
                    "low and high, or a span"
                )
            if not dimension.low < dimension.high:
                raise TypeError(
                    f"{cls.__name__}: dimension {dimension.setting!r} has low "
                    f"{dimension.low} not below high {dimension.high}"
                )

    @classmethod
    def generated_arguments(cls) -> dict[str, Argument]:
        arguments: dict[str, Argument] = {}
        for dimension in cls.declarations():
            arguments[f"{dimension.setting}_run"] = Bool(
                dimension.run,
                group=SEARCH,
                tooltip="search this setting; off, the experiment keeps its own value",
            )
            if dimension.span is not None:
                arguments[f"{dimension.setting}_span"] = Number(
                    dimension.span,
                    min=0,
                    group=SEARCH,
                    tooltip=f"searched within this of the saved {dimension.save_as}",
                )
            else:
                arguments[f"{dimension.setting}_low"] = Number(
                    dimension.low, group=SEARCH
                )
                arguments[f"{dimension.setting}_high"] = Number(
                    dimension.high, group=SEARCH
                )
        return arguments

    def enabled_dimensions(self) -> list[Dimension]:
        """The dimensions whose ``<setting>_run`` is set, in declaration order."""
        return [d for d in self.dimensions if getattr(self, f"{d.setting}_run")]

    def search_bounds(self) -> dict[str, tuple[float, float]]:
        """``(low, high)`` of each enabled setting for this run, by setting, within its ``limits``.

        Raises:
            ValueError: If a span is not positive, or a setting's range lies
                outside its ``limits``.
            KeyError: If a spanned setting's saved parameter does not exist.
        """
        searched = self.enabled_dimensions()
        spanned = [d for d in searched if d.span is not None]
        saved = get_saved_parameters() if spanned else {}
        bounds = {}
        for dimension in searched:
            if dimension.span is None:
                low = getattr(self, f"{dimension.setting}_low")
                high = getattr(self, f"{dimension.setting}_high")
            else:
                span = getattr(self, f"{dimension.setting}_span")
                if not span > 0:
                    raise ValueError(
                        f"{dimension.setting}_span is {span}; it must be positive"
                    )
                if dimension.save_as not in saved:
                    raise KeyError(
                        f"{dimension.setting} is searched around saved parameter "
                        f"{dimension.save_as!r}, which does not exist"
                    )
                centre = float(saved[dimension.save_as])
                low, high = centre - span, centre + span
            if dimension.limits is not None:
                low = max(low, dimension.limits[0])
                high = min(high, dimension.limits[1])
                if not low < high:
                    raise ValueError(
                        f"{dimension.setting} would be searched outside its "
                        f"limits {dimension.limits}"
                    )
            bounds[dimension.setting] = (low, high)
        return bounds

    def number_of_points(self) -> int:
        return self.n_calls

    def prepare(self) -> None:
        self._evaluations: list[tuple[list[float], float]] = []
        self._told: list[float] = []
        self._searched = self.enabled_dimensions()
        if not self._searched:
            names = ", ".join(f"{d.setting}_run" for d in self.dimensions)
            raise ValueError(f"no dimension is enabled; set at least one of {names}")
        searched = {d.setting for d in self._searched}
        if missing := sorted(self.required_settings - searched):
            names = ", ".join(f"{setting}_run" for setting in missing)
            raise ValueError(f"{type(self).__name__}'s objective needs {names} set")
        self.bounds = bounds = self.search_bounds()
        self.record("search_bounds", {s: list(b) for s, b in bounds.items()})
        self._optimizer = skopt.Optimizer(
            dimensions=[self._space(dimension) for dimension in self._searched],
            base_estimator="GP",
            acq_func="EI",
            n_initial_points=self.n_initial,
            acq_func_kwargs={"xi": self._xi(0)},
            random_state=self.seed,
        )
        super().prepare()

    def _space(self, dimension: Dimension) -> tuple[float, float] | skopt.space.Integer:
        low, high = self.bounds[dimension.setting]
        if not dimension.whole:
            return (low, high)
        first, last = math.ceil(low), math.floor(high)
        if not first < last:
            raise ValueError(
                f"{dimension.setting} is whole but its range {low} to {high} "
                "holds fewer than two whole numbers"
            )
        return skopt.space.Integer(first, last)

    def _xi(self, index: int) -> float:
        fraction = index / max(self.n_calls - 1, 1)
        return self.xi_start * (self.xi_end / self.xi_start) ** fraction

    def run_point(self) -> None:
        xi = self._optimizer.acq_func_kwargs["xi"]
        values = [
            int(value) if dimension.whole else float(value)
            for dimension, value in zip(
                self._searched, self._optimizer.ask(), strict=True
            )
        ]
        settings = {
            dimension.setting: value
            for dimension, value in zip(self._searched, values, strict=True)
        }
        results = self.measure(**settings)
        objective = float(self.objective_of(results, settings))
        for dimension, value in zip(self._searched, values, strict=True):
            self.record(dimension.setting, value)
        self.record("objective", objective)
        self.record("xi", xi)
        for name, value in results.items():
            self.record(name, value)

        self._evaluations.append((values, objective))
        # skopt chooses the next point inside tell(), so set its xi first.
        self._optimizer.acq_func_kwargs = {"xi": self._xi(self.point.index + 1)}
        if math.isfinite(objective):
            loss = -objective if self.goal == "max" else objective
        elif self._told:
            loss = max(self._told)
        else:
            return
        self._told.append(loss)
        self._optimizer.tell(values, loss)

    def best(self, settings: list[list[float]], objectives: list[float]) -> list[float]:
        """The evaluation whose finite objective is best for :attr:`goal`.

        Args:
            settings: Each evaluation's settings, one per dimension.
            objectives: Each evaluation's objective.

        Returns:
            The best evaluation's settings, one per dimension.

        Raises:
            ValueError: If no evaluation has a finite objective.
        """
        finite = [
            (objective, values)
            for values, objective in zip(settings, objectives, strict=True)
            if math.isfinite(objective)
        ]
        if not finite:
            raise ValueError("no evaluation gave a finite objective")
        choose = {"max": max, "min": min}[self.goal]
        return choose(finite, key=lambda shot: shot[0])[1]

    def finish(self) -> None:
        try:
            self.record("evaluations_done", len(self._evaluations))
            self.record("evaluations_total", self.n_calls)
            if self._evaluations:
                settings, objectives = zip(*self._evaluations, strict=True)
                best_values = self.best(list(settings), list(objectives))
                for dimension, value in zip(self._searched, best_values, strict=True):
                    self.record(f"proposed.{dimension.save_as}", value)
                best_objective = next(
                    (o for v, o in self._evaluations if v == best_values), None
                )
                if best_objective is not None and math.isfinite(best_objective):
                    self.record("proposed_objective", best_objective)
        finally:
            super().finish()


class Fit(Optimiser):
    """Proposes the result of one fit, rather than the best of a search.

    The proposed keys are those of :attr:`proposal_units`. The run has one
    point, which calls :meth:`fit`; a fit that raises proposes nothing.
    """

    kind = "fit"

    @classmethod
    def proposes(cls) -> list[str]:
        return list(cls.proposal_units)

    def number_of_points(self) -> int:
        return 1

    def prepare(self) -> None:
        self._proposed: dict[str, Any] = {}
        super().prepare()

    def run_point(self) -> None:
        self._proposed = self.fit()

    def fit(self) -> dict[str, Any]:
        """The value to propose for each key of :attr:`proposal_units`."""
        raise NotImplementedError

    def finish(self) -> None:
        try:
            for key, value in self._proposed.items():
                self.record(f"proposed.{key}", value)
        finally:
            super().finish()


#: Task statuses in which a task holds the devices it reserves.
_LIVE = (TaskStatus.RUNNING, TaskStatus.PAUSED)


def proposals(constants: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """The values a run proposes for ``keys``, as plain Python values; arrays as nested lists."""
    proposed = {}
    for key in keys:
        value = constants.get(f"proposed.{key}")
        if value is not None:
            proposed[key] = value.tolist() if hasattr(value, "tolist") else value
    return proposed


def accept_proposals(
    values: dict[str, Any],
    rid: int,
    optimiser: dict[str, Any],
    *,
    objective: float | None = None,
    client: ExperimentManagerClient,
    submitter: str | None = None,
) -> list[SavedParameterChange]:
    """Save ``values``, proposed by run ``rid``, for the whole lab as accepted.

    A fit's keys not saved yet are created in its group with its units; a
    search only sets keys that exist. The store sets every value or, refusing
    any, none. Every key named is logged with ``rid``, unchanged ones included,
    which is how a run is known to be accepted
    (``saved_parameter_history(rid=rid)``).

    Args:
        values: ``{saved key: value}`` accepted.
        rid: The run that proposed them.
        optimiser: The optimiser's :meth:`Optimiser.optimiser_schema`.
        objective: The run's ``proposed_objective``, if it recorded one; the
            manager stores it in the database under the optimiser's objective.
        client: The Experiment Manager to save them through.
        submitter: Who accepted them; this process's user and PC by default.

    Returns:
        The change logged for each key.

    Raises:
        ManagerError: If the manager refuses any value.
        ManagerUnavailable: If the manager does not answer.
    """
    return client.set_saved_parameters(
        values,
        f"accepted from run {rid}",
        submitter or submitter_name(),
        create=optimiser["kind"] == "fit",
        group=optimiser.get("group", ""),
        units=optimiser.get("units", {}),
        rid=rid,
        **(
            {"objective": {"name": optimiser["objective"], "value": float(objective)}}
            if objective is not None and optimiser.get("objective")
            else {}
        ),
    )


def changed_summary(changes: list[SavedParameterChange]) -> str:
    """``2 values changed``, or ``nothing changed``."""
    changed = sum(change.old != change.new for change in changes)
    if not changed:
        return "nothing changed"
    return f"{changed} value{'' if changed == 1 else 's'} changed"


def live_task_using(
    tasks: Iterable[Task], devices: Iterable[str]
) -> tuple[int, list[str]] | None:
    """The lowest rid of a running or paused task reserving any of ``devices``, and which.

    An optimiser's :meth:`~Optimiser.apply` is not called while there is one,
    since that task may be moving the same hardware.
    """
    devices = set(devices)
    for task in sorted(tasks, key=lambda t: t.rid):
        shared = sorted(set(task.devices or ()) & devices)
        if task.status in _LIVE and shared:
            return task.rid, shared
    return None
