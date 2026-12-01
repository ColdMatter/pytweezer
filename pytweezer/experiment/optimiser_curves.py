"""What an optimiser run's plots show, as numbers, for any drawing of them.

A staged scan gets one plot per stage, a Bayesian run its objective per
evaluation and against each setting. Each is worked out from the run's results
(the file's, or the feed's while it runs) and its ``proposed.*`` constants.
The Optimisers and Results tabs (:mod:`pytweezer.GUI.views.optimiser_plots`)
and the web app draw them.
"""

import numpy as np

#: Results plotted; per-setting results are added for Bayesian runs.
PLOTTED = ["stage", "setting", "objective", "reference"]


def plotted_names(schema: dict) -> list[str]:
    """The results an optimiser run's plots need, for an optimiser of ``schema``."""
    optimiser = schema["optimiser"]
    if optimiser.get("kind") == "fit":
        return ["calibration_image", "roi_sites"]
    if optimiser.get("kind") == "bayesian":
        return [*PLOTTED, *optimiser["settings"]]
    return list(PLOTTED)


def live_results(points: list[dict], names: list[str]) -> dict[str, np.ndarray]:
    """``{name: one value per point}`` from the feed's points, in point order; NaN where missing."""
    ordered = sorted(points, key=lambda point: point["index"])
    return {
        name: np.array(
            [float(point.get("scalars", {}).get(name, np.nan)) for point in ordered]
        )
        for name in names
    }


def stage_titles(optimiser: dict) -> list[dict]:
    """Each stage's ``{"title", "setting", "saved", "unit", "scale", "saved_unit"}``."""
    setting_units = optimiser.get("setting_units") or [["", 1.0]] * len(
        optimiser["settings"]
    )
    return [
        {
            "title": f"Stage {index + 1}: {setting} → {saved}",
            "setting": setting,
            "saved": saved,
            "unit": unit,
            "scale": float(scale),
            "saved_unit": optimiser.get("units", {}).get(saved, ""),
        }
        for index, (setting, saved, (unit, scale)) in enumerate(
            zip(
                optimiser["settings"], optimiser["proposes"], setting_units, strict=True
            )
        )
    ]


def staged_curves(optimiser: dict, results: dict, constants: dict) -> list[dict]:
    """Per stage: objective against its setting, the mean at each setting, and the value chosen.

    The setting is in its stage's unit, relative to the points' ``reference``
    when they record one (``reference`` is then that value, else ``None``).
    Each stage is ``{**stage_titles(), "reference", "x", "y", "means_x",
    "means_y", "chosen"}``, ``chosen`` the proposed value on that axis or
    ``None``.
    """
    stages = np.asarray(results.get("stage", []))
    settings = np.asarray(results.get("setting", []), dtype=float)
    objectives = np.asarray(results.get("objective", []), dtype=float)
    references = np.asarray(
        results.get("reference", np.full(len(settings), np.nan)), dtype=float
    )
    curves = []
    for index, stage in enumerate(stage_titles(optimiser)):
        here = stages == index
        reference = _first_finite(references[here])
        origin = 0.0 if reference is None else reference
        x = (settings[here] - origin) / stage["scale"]
        y = objectives[here]
        means_x = np.unique(x)
        means_y = np.array([np.nanmean(y[x == value]) for value in means_x])
        value = constants.get(f"proposed.{stage['saved']}")
        chosen = None if value is None else (float(value) - origin) / stage["scale"]
        curves.append(
            {
                **stage,
                "reference": reference,
                "x": x,
                "y": y,
                "means_x": means_x,
                "means_y": means_y,
                "chosen": chosen,
            }
        )
    return curves


def evaluation_curves(optimiser: dict, results: dict) -> dict:
    """A Bayesian run's objective per evaluation, its best so far, and against each setting.

    Returns ``{"number", "objective", "best_so_far", "best_index", "settings":
    [{"setting", "saved", "x", "y"}]}``; ``best_so_far`` is ``None`` and
    ``best_index`` ``None`` until an objective is finite.
    """
    objective = np.asarray(results.get("objective", []), dtype=float)
    number = np.arange(1, len(objective) + 1)
    finite = np.where(np.isfinite(objective), objective, np.nan)
    goal = optimiser["goal"]
    best_so_far = best_index = None
    if np.isfinite(finite).any():
        accumulate = np.fmax.accumulate if goal == "max" else np.fmin.accumulate
        best_so_far = accumulate(finite)
        choose = np.nanargmax if goal == "max" else np.nanargmin
        best_index = int(choose(finite))
    per_setting = []
    for setting, saved in zip(
        optimiser["settings"], optimiser["proposes"], strict=True
    ):
        values = np.asarray(results.get(setting, []), dtype=float)
        per_setting.append(
            {
                "setting": setting,
                "saved": saved,
                "x": values,
                "y": objective[: len(values)],
                "best_index": best_index
                if best_index is not None and best_index < len(values)
                else None,
            }
        )
    return {
        "number": number,
        "objective": objective,
        "best_so_far": best_so_far,
        "best_index": best_index,
        "settings": per_setting,
    }


def _first_finite(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite[0]) if len(finite) else None
