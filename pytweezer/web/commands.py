"""What the web app asks of the Experiment Manager: queue controls, submission, history."""

import asyncio
import math
import threading

from pytweezer.experiment.client import (
    ExperimentManagerClient,
    ManagerError,
    ManagerUnavailable,
)
from pytweezer.experiment.summary import display_argument
from pytweezer.experiment.task import TaskRequest

TASK_ACTIONS = ("pause", "resume", "terminate", "abort", "hold", "release", "delete")

__all__ = [
    "TASK_ACTIONS",
    "ManagerCommands",
    "ManagerError",
    "ManagerUnavailable",
    "form_request",
    "request_summary",
]


def form_request(request: TaskRequest) -> dict:
    """The parts of a request the web form edits, as JSON."""
    return request.model_dump(
        mode="json",
        include={"args", "scan", "priority", "pipeline", "label", "due_time"},
    )


def request_summary(request: TaskRequest, arguments: dict | None = None) -> dict:
    """What a submission will run, for the page to show before it is queued.

    ``arguments`` is the class's argument schemas from the catalogue; with it,
    values and scan ranges are shown in the GUI's units.
    """
    arguments = arguments or {}

    def shown(name, value):
        return display_argument(arguments.get(name, {}), value)

    scan = request.scan
    lengths = [len(axis.raw_values()) for axis in scan.axes]
    axes = [
        f"{axis.argument}: {shown(axis.argument, axis.start)} to "
        f"{shown(axis.argument, axis.stop)} in {axis.n} steps"
        if axis.kind == "linear"
        else f"{axis.argument}: "
        + ", ".join(shown(axis.argument, value) for value in axis.values)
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
        "args": {k: shown(k, v) for k, v in request.args.items() if v is not None},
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

    async def with_client(self, fn):
        """``fn(client)`` on a worker thread, holding the client."""

        def call():
            with self._lock:
                return fn(self._client)

        return await asyncio.to_thread(call)

    async def task_action(self, rid: int, action: str) -> None:
        if action not in TASK_ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        await self._call(action, rid)

    async def argument_schemas(self) -> dict[tuple[str, str], dict]:
        """Each experiment and optimiser class's argument schemas, by ``(module, class_name)``."""
        modules = await self._call("experiments") + await self._call("optimisers")
        return {
            (cls["module"], cls["class_name"]): cls.get("arguments") or {}
            for module in modules
            if not module.get("error")
            for cls in module["classes"]
        }

    async def recipes(self) -> list[dict]:
        recipes = await self._call("recipes")
        schemas = await self.argument_schemas()
        return [
            {
                **request_summary(
                    recipe, schemas.get((recipe.experiment, recipe.class_name))
                ),
                "name": recipe.name,
                "saved_at": recipe.saved_at.isoformat(),
                "request": form_request(recipe),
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

    async def class_schema(self, experiment: str, class_name: str) -> dict:
        """The catalogue's schema of an experiment class (arguments, doc, ...)."""
        for module in await self._call("experiments"):
            for cls in module.get("classes") or []:
                if (cls["module"], cls["class_name"]) == (experiment, class_name):
                    return cls
        raise ValueError(f"{experiment}.{class_name} is not in the catalogue")

    async def saved_values(self) -> dict[str, dict]:
        """Every saved parameter's ``{"value", "unit"}``, by key."""
        return {
            p.key: {"value": p.value, "unit": p.unit}
            for p in await self._call("saved_parameters")
        }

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

    async def last_request(
        self, experiment: str, class_name: str
    ) -> TaskRequest | None:
        return await self._call("last_request", experiment, class_name)

    async def history(self, before_rid: int | None, limit: int) -> list[dict]:
        tasks = await self._call("history", before_rid, limit)
        return [task.model_dump(mode="json") for task in tasks]

    def close(self) -> None:
        self._client.close()
