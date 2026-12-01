"""What the web app asks of the Experiment Manager: queue controls, submission, history."""

import asyncio
import math
import threading

from pytweezer.experiment.client import (
    ExperimentManagerClient,
    ManagerError,
    ManagerUnavailable,
)
from pytweezer.experiment.task import TaskRequest

TASK_ACTIONS = ("pause", "resume", "terminate", "abort", "hold", "release", "delete")

__all__ = [
    "TASK_ACTIONS",
    "ManagerCommands",
    "ManagerError",
    "ManagerUnavailable",
    "request_summary",
]


def request_summary(request: TaskRequest) -> dict:
    """What a submission will run, for the page to show before it is queued."""
    scan = request.scan
    lengths = [len(axis.raw_values()) for axis in scan.axes]
    axes = [
        f"{axis.argument}: {axis.start:g} to {axis.stop:g} in {axis.n} steps"
        if axis.kind == "linear"
        else f"{axis.argument}: {', '.join(map(str, axis.values))}"
        for axis in scan.axes
    ]
    return {
        "experiment": request.experiment,
        "class_name": request.class_name,
        "label": request.label,
        "pipeline": request.pipeline,
        "priority": request.priority,
        "points": math.prod(lengths) * scan.repetitions,
        "repetitions": scan.repetitions,
        "axes": axes,
        "args": {k: v for k, v in request.args.items() if v is not None},
        "from_saved": sorted(k for k, v in request.args.items() if v is None),
    }


class ManagerCommands:
    """Calls the manager from the event loop, one request at a time.

    The client's REQ socket is blocking and must not be used by two calls at
    once, so every call runs on a worker thread under one lock.
    """

    def __init__(self):
        self._client = ExperimentManagerClient()
        self._lock = threading.Lock()

    async def _call(self, method: str, *args, **kwargs):
        def call():
            with self._lock:
                return getattr(self._client, method)(*args, **kwargs)

        return await asyncio.to_thread(call)

    async def task_action(self, rid: int, action: str) -> None:
        if action not in TASK_ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        await self._call(action, rid)

    async def recipes(self) -> list[dict]:
        recipes = await self._call("recipes")
        return [
            {
                **request_summary(recipe),
                "name": recipe.name,
                "saved_at": recipe.saved_at.isoformat(),
            }
            for recipe in sorted(recipes, key=lambda r: (r.class_name, r.name))
        ]

    async def submit_recipe(
        self, experiment: str, class_name: str, name: str, submitter: str
    ) -> int:
        return await self._call(
            "submit_recipe", experiment, class_name, name, submitter=submitter
        )

    async def experiments(self) -> list[dict]:
        """Every experiment class the manager can run, by class name."""
        modules = await self._call("experiments")
        classes = [
            {"experiment": cls["module"], "class_name": cls["class_name"]}
            for module in modules
            if not module.get("error")
            for cls in module["classes"]
        ]
        return sorted(classes, key=lambda c: c["class_name"])

    async def submit(self, request: TaskRequest) -> int:
        return await self._call("submit", request)

    async def submit_defaults(
        self, experiment: str, class_name: str, submitter: str
    ) -> int:
        return await self.submit(
            TaskRequest(
                experiment=experiment, class_name=class_name, submitter=submitter
            )
        )

    async def history(self, before_rid: int | None, limit: int) -> list[dict]:
        tasks = await self._call("history", before_rid, limit)
        return [task.model_dump(mode="json") for task in tasks]

    def close(self) -> None:
        self._client.close()
