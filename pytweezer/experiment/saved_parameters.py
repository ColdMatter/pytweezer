"""Saved parameters: named calibrated values shared through the Experiment Manager.

A saved parameter is a single float, int, bool or string, or an array of
numbers (stored as nested lists of floats), kept under a key.
:class:`SavedParameterBook` holds the rules for creating and changing them,
:class:`SavedParameterStore` persists the book as JSON and
:class:`SavedParameterLog` appends every change to a JSONL file, newest read first.
"""

import difflib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, Field

from pytweezer.experiment.queue import ModelStore, now
from pytweezer.logging_utils import get_logger

if TYPE_CHECKING:
    from pytweezer.experiment.client import ExperimentManagerClient

logger = get_logger(__name__)

# FIXME: saved parameters overlap MOTMaster's globalParameters.json. A
# pytweezer run pushes saved values over the script's (and the globals'), but
# only for the keys each experiment binds (a MotMaster's saved= bindings), while a hand run from MOTMaster reads the globals,
# so the same parameter silently differs between the two routes. Decide whether
# they may differ (then show which source each value came from) or must match
# (pytweezer mirrors into the globals, MOTMaster fetches from the manager, or
# the globals become the master copy).

Value = float | int | bool | str | list[Any]

#: The ``readings`` measurement that Grafana plots saved-parameter changes from.
READINGS_MEASUREMENT = "saved_parameters"
#: Where an accepted optimiser run's objective goes: one field per objective name.
OBJECTIVE_MEASUREMENT = "optimiser_objective"
LOG_FILENAME = "saved_parameters_log.jsonl"


class SavedParameterError(ValueError):
    """A saved-parameter request that can't be carried out."""


class SavedParameter(BaseModel):
    """One saved value; ``updated_by`` and ``reason`` are those of its last change of value."""

    key: str
    value: Value
    group: str = ""
    unit: str = ""
    updated_at: datetime
    updated_by: str
    reason: str = ""


class SavedParameterChange(BaseModel):
    """One entry in the change log; ``old`` is ``None`` for a created key."""

    time: datetime
    who: str
    key: str
    old: Value | None
    new: Value
    reason: str
    rid: int | None = None

    def reading(self, simulated: bool = False) -> tuple[str, dict, dict, datetime]:
        """The ``DBWriter.write`` arguments that put this change in ``readings``.

        An array value is not a numeric field, so the writer drops it.
        """
        tags: dict[str, Any] = {"who": self.who, "reason": self.reason}
        if self.rid is not None:
            tags["rid"] = self.rid
        if simulated:
            tags["simulated"] = True
        return READINGS_MEASUREMENT, {self.key: self.new}, tags, self.time


class SavedParameterState(BaseModel):
    schema_version: int = 1
    parameters: list[SavedParameter] = Field(default_factory=list)


def _checked(key: str, value: Value, existing: Value | None) -> Value:
    """``value`` as it is to be stored, or :class:`SavedParameterError`.

    A key keeps the type of its current value; an int is accepted for a float
    key and stored as a float. An array key also keeps its number of
    dimensions and every axis length but the first.
    """
    if isinstance(value, list | tuple | np.ndarray) or isinstance(existing, list):
        return _checked_array(key, value, existing)
    if isinstance(value, float) and not math.isfinite(value):
        raise SavedParameterError(f"{key!r}: {value} is not a finite number")
    if existing is None:
        if type(value) not in (float, int, bool, str):
            raise SavedParameterError(
                f"{key!r}: {value!r} is not a float, int, bool or string"
            )
        return value
    kind = type(existing)
    if kind is float and type(value) is int:
        return float(value)
    if type(value) is not kind:
        raise SavedParameterError(
            f"{key!r} holds a {kind.__name__}; {value!r} is a {type(value).__name__}"
        )
    return value


def _checked_array(key: str, value: Any, existing: Value | None) -> list:
    if existing is not None and not isinstance(existing, list):
        raise SavedParameterError(
            f"{key!r} holds a {type(existing).__name__}; {value!r} is an array"
        )
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise SavedParameterError(
            f"{key!r}: {value!r} is not an array of numbers"
        ) from None
    if array.ndim == 0:
        raise SavedParameterError(f"{key!r} holds an array; {value!r} is not one")
    if not np.isfinite(array).all():
        raise SavedParameterError(f"{key!r}: the array has non-finite elements")
    if existing is not None:
        shape = np.shape(existing)
        if array.ndim != len(shape) or array.shape[1:] != shape[1:]:
            raise SavedParameterError(
                f"{key!r} holds an array of shape {shape}; "
                f"{array.shape} differs past its first axis"
            )
    return array.tolist()


class SavedParameterBook:
    """Every saved parameter, and the rules for changing them."""

    def __init__(self, state: SavedParameterState | None = None) -> None:
        self.state = state or SavedParameterState()

    def get(self, key: str) -> SavedParameter:
        key = key.strip()
        for parameter in self.state.parameters:
            if parameter.key == key:
                return parameter
        raise self._unknown(key)

    def _unknown(self, key: str) -> SavedParameterError:
        close = difflib.get_close_matches(
            key, [parameter.key for parameter in self.state.parameters], n=3
        )
        hint = f"; did you mean {', '.join(map(repr, close))}?" if close else ""
        return SavedParameterError(f"no saved parameter {key!r}{hint}")

    def all(self) -> list[SavedParameter]:
        return sorted(self.state.parameters, key=lambda p: (p.group, p.key))

    def set(
        self,
        values: dict[str, Value],
        *,
        reason: str,
        who: str,
        create: bool = False,
        group: str = "",
        unit: str = "",
        units: dict[str, str] | None = None,
        rid: int | None = None,
    ) -> list[SavedParameterChange]:
        """Set every value in ``values`` or, if any is refused, none of them.

        Keys that don't exist are refused unless ``create``; ``group`` and
        ``unit`` apply only to keys created here, and ``units[key]``, if given,
        replaces ``unit`` for that key. Returns a change for each
        value that differs from the stored one or, when ``rid`` is given (an
        acceptance from that run), for every key named, unchanged ones with
        ``old == new``. A parameter's ``updated_*`` and ``reason`` change only
        with its value.
        """
        existing = {parameter.key: parameter for parameter in self.state.parameters}
        planned: list[tuple[str, Value, SavedParameter | None]] = []
        for raw_key, value in values.items():
            key = raw_key.strip()
            if not key:
                raise SavedParameterError("a saved parameter needs a key")
            if any(key == planned_key for planned_key, _, _ in planned):
                raise SavedParameterError(f"{key!r} is given more than once")
            current = existing.get(key)
            if current is None and not create:
                raise self._unknown(key)
            stored = _checked(key, value, None if current is None else current.value)
            planned.append((key, stored, current))

        time = now()
        changes = []
        for key, value, current in planned:
            old = None if current is None else current.value
            if current is None:
                self.state.parameters.append(
                    SavedParameter(
                        key=key,
                        value=value,
                        group=group,
                        unit=(units or {}).get(key, unit),
                        updated_at=time,
                        updated_by=who,
                        reason=reason,
                    )
                )
            elif old == value:
                if rid is None:
                    continue
            else:
                current.value = value
                current.updated_at = time
                current.updated_by = who
                current.reason = reason
            changes.append(
                SavedParameterChange(
                    time=time,
                    who=who,
                    key=key,
                    old=old,
                    new=value,
                    reason=reason,
                    rid=rid,
                )
            )
        return changes


class SavedParameterStore(ModelStore):
    """Persists a :class:`SavedParameterState`.

    The file is ASCII-escaped JSON, so reasons and units with Greek letters or
    other non-ASCII text save and load under any default encoding.
    """

    model = SavedParameterState

    def _dump(self, state: BaseModel) -> str:
        return json.dumps(state.model_dump(mode="json"), indent=1)


class SavedParameterLog:
    """Append-only JSONL record of every change to a saved parameter.

    Lines are ASCII-escaped JSON, so any default encoding writes and reads them.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, changes: list[SavedParameterChange]) -> None:
        if not changes:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            file.writelines(
                json.dumps(change.model_dump(mode="json")) + "\n" for change in changes
            )

    def read(
        self,
        key: str | None = None,
        *,
        rid: int | None = None,
        limit: int | None = None,
    ) -> list[SavedParameterChange]:
        """Changes to ``key`` (every key if ``None``) made by run ``rid`` (any if ``None``).

        Newest first, at most ``limit``.

        A line that can't be parsed is skipped with a warning.
        """
        try:
            lines = self.path.read_text().splitlines()
        except FileNotFoundError:
            return []
        changes = []
        for number, line in enumerate(lines, 1):
            try:
                changes.append(SavedParameterChange.model_validate_json(line))
            except ValueError:
                logger.warning("Skipping unreadable line %d of %s", number, self.path)
        matching = [
            c
            for c in reversed(changes)
            if key in (None, c.key) and rid in (None, c.rid)
        ]
        return matching if limit is None else matching[:limit]


# FIXME: remove once parameters.json has been moved into the store
def import_parameters_json(
    path: Path | str, *, client: "ExperimentManagerClient | None" = None
) -> int:
    """Copy every value in a ``parameters.json`` into the store; return how many it holds.

    Each top-level category becomes the group of its keys. Importing again
    restores the file's values over any changed since, each change being logged;
    values that already match are left alone.
    """
    from pytweezer.experiment.client import set_saved_parameters

    categories = json.loads(Path(path).read_text())
    for category, values in categories.items():
        set_saved_parameters(
            values,
            "imported from parameters.json",
            create=True,
            group=category,
            client=client,
        )
    return sum(len(values) for values in categories.values())
