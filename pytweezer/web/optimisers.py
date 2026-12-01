"""The Optimisers page: each optimiser's state, its last run's plots and proposals, accepting them.

Follows the desktop Optimisers tab (:mod:`pytweezer.GUI.optimisers`): the
plots come from :mod:`pytweezer.experiment.optimiser_curves` and accepting
from :func:`~pytweezer.experiment.optimisers.accept_proposals`, then the
optimiser's ``apply`` unless a running task is using its devices.
"""

import asyncio
import importlib
import threading
import time

import numpy as np

from pytweezer.experiment.archive import default_archive
from pytweezer.experiment.optimiser_curves import (
    evaluation_curves,
    live_results,
    plotted_names,
    staged_curves,
)
from pytweezer.experiment.optimisers import (
    accept_proposals,
    changed_summary,
    live_task_using,
    proposals,
)
from pytweezer.experiment.task import Task, TaskStatus
from pytweezer.logging_utils import get_logger

logger = get_logger("Web")

CATALOGUE_TTL_S = 60.0
HISTORY_SEARCHED = 300
LIVE = (TaskStatus.RUNNING, TaskStatus.PAUSED)
ACCEPTABLE = (TaskStatus.COMPLETED, TaskStatus.TERMINATED)


class Optimisers:
    """Reads the catalogue, runs and files; one file read at a time (an RPC archive is not thread-safe)."""

    def __init__(self, manager, queue_feed):
        self._manager = manager
        self._queue = queue_feed
        self._archive = default_archive()
        self._archive_lock = threading.Lock()
        self._catalogue: dict[tuple[str, str], dict] = {}
        self._catalogue_read = 0.0
        self._accepted: set[int] = set()
        self._applying: dict[tuple[str, str], dict] = {}

    # -- what there is ------------------------------------------------------

    async def catalogue(self) -> dict[tuple[str, str], dict]:
        if time.monotonic() - self._catalogue_read > CATALOGUE_TTL_S:
            modules = await self._manager.with_client(lambda c: c.optimisers())
            self._catalogue = {
                (cls["module"], cls["class_name"]): cls
                for module in modules
                if not module.get("error")
                for cls in module["classes"]
                if cls.get("optimiser")
            }
            self._catalogue_read = time.monotonic()
        return self._catalogue

    async def _tasks(self, key) -> list[Task]:
        """Every run of optimiser ``key`` the manager knows, oldest first."""
        history = await self._manager.with_client(
            lambda c: c.history(None, HISTORY_SEARCHED)
        )
        snapshot = self._queue.latest()
        live = [
            Task.model_validate(t)
            for t in snapshot.get("running", []) + snapshot.get("queue", [])
        ]
        tasks = {t.rid: t for t in [*history, *live]}
        return sorted(
            (t for t in tasks.values() if (t.experiment, t.class_name) == key),
            key=lambda t: t.rid,
        )

    async def _is_accepted(self, rid: int) -> bool:
        if rid not in self._accepted:
            changes = await self._manager.with_client(
                lambda c: c.saved_parameter_history(rid=rid)
            )
            if changes:
                self._accepted.add(rid)
        return rid in self._accepted

    async def overview(self) -> list[dict]:
        catalogue = await self.catalogue()
        history = await self._manager.with_client(
            lambda c: c.history(None, HISTORY_SEARCHED)
        )
        snapshot = self._queue.latest()
        live = [
            Task.model_validate(t)
            for t in snapshot.get("running", []) + snapshot.get("queue", [])
        ]
        latest: dict[tuple[str, str], Task] = {}
        for task in sorted([*history, *live], key=lambda t: t.rid):
            latest[(task.experiment, task.class_name)] = task
        rows = []
        for key, schema in sorted(catalogue.items(), key=lambda kv: kv[0][1]):
            task = latest.get(key)
            rows.append(
                {
                    "module": key[0],
                    "class_name": key[1],
                    "kind": schema["optimiser"]["kind"],
                    **await self._state(task),
                }
            )
        return rows

    async def _state(self, task: Task | None) -> dict:
        if task is None:
            return {"state": "never run", "text": "never run", "rid": None}
        status = task.status
        if status in (TaskStatus.QUEUED, TaskStatus.HELD):
            return {"state": "queued", "text": str(status), "rid": task.rid}
        if status in LIVE:
            total = task.points_total if task.points_total is not None else "?"
            text = f"{status}, {task.points_done} of {total}"
            return {"state": "running", "text": text, "rid": task.rid}
        when = (task.t_end or task.t_submit).isoformat()
        if status == TaskStatus.COMPLETED:
            accepted = await self._is_accepted(task.rid)
            state = "accepted" if accepted else "not accepted"
            return {
                "state": state,
                "text": f"completed, {state}",
                "rid": task.rid,
                "when": when,
            }
        if status == TaskStatus.TERMINATED:
            return {
                "state": "partial",
                "text": "terminated",
                "rid": task.rid,
                "when": when,
            }
        return {"state": "failed", "text": str(status), "rid": task.rid, "when": when}

    # -- one optimiser -------------------------------------------------------

    async def detail(self, module: str, class_name: str) -> dict:
        key = (module, class_name)
        schema = (await self.catalogue()).get(key)
        if schema is None:
            raise KeyError(f"{module}.{class_name} is not an optimiser")
        optimiser = schema["optimiser"]
        tasks = await self._tasks(key)
        latest = tasks[-1] if tasks else None
        shown = (
            latest
            if latest is not None and latest.status in LIVE
            else next(
                (t for t in reversed(tasks) if t.status.finished and t.h5_path), None
            )
        )
        page = {
            "module": module,
            "class_name": class_name,
            "doc": (schema.get("doc") or "").strip().split("\n\n")[0],
            "kind": optimiser["kind"],
            "objective": optimiser.get("objective"),
            "goal": optimiser.get("goal"),
            "latest": await self._state(latest),
            "live_rid": latest.rid
            if latest is not None and latest.status in LIVE
            else None,
            "shown": None,
            "applying": self._applying.get(key),
        }
        if shown is None:
            return page
        if shown.status in LIVE:
            points = self._queue.held_points().get(shown.rid, [])
            results, constants = live_results(points, plotted_names(schema)), {}
        else:
            try:
                results, constants = await self._read(shown, schema)
            except Exception as error:
                page["shown"] = {
                    "rid": shown.rid,
                    "error": str(error) or type(error).__name__,
                }
                return page
        page["shown"] = {
            "rid": shown.rid,
            "status": str(shown.status),
            "plots": _plots(optimiser, results, constants),
            "proposals": await self._proposals(shown, optimiser, constants),
            "accepted": shown.status == TaskStatus.COMPLETED
            and await self._is_accepted(shown.rid),
        }
        return page

    async def _read(self, task: Task, schema: dict) -> tuple[dict, dict]:
        def read():
            with self._archive_lock:
                m = self._archive.load(task.h5_path, results=plotted_names(schema))
            return dict(m.results), dict(m.constants)

        return await asyncio.to_thread(read)

    async def _proposals(self, task: Task, optimiser: dict, constants: dict) -> dict:
        if task.status not in ACCEPTABLE:
            return {"acceptable": False, "rows": [], "together": False}
        proposed = proposals(constants, list(optimiser["proposes"]))
        saved = {
            p.key: p
            for p in await self._manager.with_client(lambda c: c.saved_parameters())
        }
        units = optimiser.get("units", {})
        rows = [
            {
                "key": key,
                "new": _json_value(value),
                "current": _json_value(saved[key].value) if key in saved else None,
                "saved": key in saved,
                "unit": saved[key].unit if key in saved else units.get(key, ""),
            }
            for key, value in proposed.items()
        ]
        return {
            "acceptable": bool(rows),
            "rows": rows,
            "together": optimiser["kind"] == "fit",
        }

    # -- accepting -----------------------------------------------------------

    async def accept(
        self, module: str, class_name: str, rid: int, keys: list[str], submitter: str
    ) -> dict:
        """Save run ``rid``'s proposals for ``keys``, then apply them if the optimiser does."""
        key = (module, class_name)
        schema = (await self.catalogue()).get(key)
        if schema is None:
            raise KeyError(f"{module}.{class_name} is not an optimiser")
        optimiser = schema["optimiser"]
        task = next((t for t in await self._tasks(key) if t.rid == rid), None)
        if task is None or task.status not in ACCEPTABLE or not task.h5_path:
            raise ValueError(f"run {rid} can't be accepted")
        _results, constants = await self._read(task, schema)
        proposed = proposals(constants, list(optimiser["proposes"]))
        if optimiser["kind"] == "fit":
            keys = list(proposed)
        values = {k: proposed[k] for k in keys if k in proposed}
        if not values:
            raise ValueError("nothing ticked to accept")
        changes = await self._manager.with_client(
            lambda c: accept_proposals(
                values, rid, optimiser, client=c, submitter=submitter
            )
        )
        self._accepted.add(rid)
        accepted = f"Accepted: {changed_summary(changes)}"
        if not optimiser.get("applies"):
            return {"text": accepted, "state": "ok"}
        snapshot = self._queue.latest()
        running = [Task.model_validate(t) for t in snapshot.get("running", [])]
        busy = live_task_using(running, schema.get("reserves") or ())
        if busy:
            busy_rid, shared = busy
            text = (
                f"{accepted}; not applied: run {busy_rid} is using {', '.join(shared)}"
            )
            return {"text": text, "state": "error"}
        self._start_apply(key, rid, values, accepted)
        return {"text": f"{accepted}; applying…", "state": "busy"}

    def _start_apply(self, key, rid, values, accepted) -> None:
        module, class_name = key
        self._applying[key] = {
            "rid": rid,
            "text": f"{accepted}; applying…",
            "state": "busy",
        }

        def apply():
            try:
                getattr(importlib.import_module(module), class_name).apply(values)
            except Exception as error:
                logger.exception("Applying %s failed", class_name)
                reason = str(error) or type(error).__name__
                self._applying[key] = {
                    "rid": rid,
                    "text": f"Accepted run {rid}, but applying {class_name} failed: {reason}",
                    "state": "error",
                }
            else:
                self._applying[key] = {
                    "rid": rid,
                    "text": f"{accepted} and applied",
                    "state": "ok",
                }

        threading.Thread(
            target=apply, name=f"web apply {class_name}", daemon=True
        ).start()


def _plots(optimiser: dict, results: dict, constants: dict) -> list[dict]:
    """The run's plots as ``{"title", "x_label", "y_label", "curves", "vline"}`` for the page."""
    objective = optimiser.get("objective") or "objective"
    kind = optimiser["kind"]
    if kind == "fit":
        return []
    if kind == "staged":
        plots = []
        for stage in staged_curves(optimiser, results, constants):
            title = stage["title"]
            setting = stage["setting"]
            if stage["reference"] is not None:
                title += (
                    f" (from {stage['reference']:.10g} {stage['saved_unit']})".rstrip()
                )
                setting = f"Δ{setting}"
            unit = f" ({stage['unit']})" if stage["unit"] else ""
            chosen_y = None
            if stage["chosen"] is not None:
                at = np.isclose(stage["means_x"], stage["chosen"])
                chosen_y = stage["means_y"][at]
            curves = [
                _curve("points", stage["x"], stage["y"], role="shots"),
                _curve("mean", stage["means_x"], stage["means_y"], role="line"),
            ]
            if chosen_y is not None and len(chosen_y):
                curves.append(
                    _curve("chosen", [stage["chosen"]], chosen_y[:1], role="chosen")
                )
            plots.append(
                {
                    "title": title,
                    "x_label": setting + unit,
                    "y_label": objective,
                    "curves": curves,
                    "vline": stage["chosen"],
                }
            )
        return plots
    curves = evaluation_curves(optimiser, results)
    progress = [
        _curve("evaluations", curves["number"], curves["objective"], role="shots")
    ]
    if curves["best_so_far"] is not None:
        progress.append(
            _curve("best so far", curves["number"], curves["best_so_far"], role="line")
        )
    plots = [
        {
            "title": f"Objective per evaluation; best so far ({optimiser['goal']})",
            "x_label": "evaluation",
            "y_label": objective,
            "curves": progress,
            "vline": None,
        }
    ]
    for setting in curves["settings"]:
        shown = [_curve("evaluations", setting["x"], setting["y"], role="shots")]
        index = setting["best_index"]
        if index is not None:
            shown.append(
                _curve(
                    "best", [setting["x"][index]], [setting["y"][index]], role="chosen"
                )
            )
        plots.append(
            {
                "title": f"{setting['setting']} → {setting['saved']}",
                "x_label": setting["setting"],
                "y_label": objective,
                "curves": shown,
                "vline": None,
            }
        )
    return plots


def _curve(name, x, y, role) -> dict:
    return {"name": name, "x": _floats(x), "y": _floats(y), "role": role}


def _floats(values) -> list[float | None]:
    return [
        float(v) if np.isfinite(v) else None for v in np.asarray(values, dtype=float)
    ]


def _json_value(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
