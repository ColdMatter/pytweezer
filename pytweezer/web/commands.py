"""What the web app asks of the Experiment Manager: queue controls and recipe submission."""

import asyncio
import threading

from pytweezer.experiment.client import (
    ExperimentManagerClient,
    ManagerError,
    ManagerUnavailable,
)

TASK_ACTIONS = ("pause", "resume", "terminate", "abort", "hold", "release", "delete")

__all__ = ["TASK_ACTIONS", "ManagerCommands", "ManagerError", "ManagerUnavailable"]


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
                "experiment": recipe.experiment,
                "class_name": recipe.class_name,
                "name": recipe.name,
                "label": recipe.label,
                "pipeline": recipe.pipeline,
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

    def close(self) -> None:
        self._client.close()
