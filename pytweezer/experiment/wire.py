"""Values sent over sipyco RPC that pyon cannot carry by itself.

pyon carries dicts, lists, tuples, numpy arrays and scalars, but not numpy
arrays of dtype object (how h5py returns text) nor dataclasses. :func:`to_wire`
turns those into plain values and :func:`from_wire` back; a dataclass is
rebuilt only if the reader names its type, so an unknown or changed type is a
:class:`VersionMismatch` rather than a silently wrong value.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np

_OBJECT_ARRAY = "__object_array__"
_DATACLASS = "__dataclass__"


class VersionMismatch(Exception):
    """A value names a type this side does not know, or whose fields have changed."""


def to_wire(value: Any) -> Any:
    """``value`` with object arrays and dataclasses made pyon-encodable."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        return {_OBJECT_ARRAY: value.ravel().tolist(), "shape": value.shape}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            _DATACLASS: type(value).__name__,
            "fields": {
                field.name: to_wire(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, dict):
        return {key: to_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_wire(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_wire(item) for item in value)
    return value


def from_wire(value: Any, types: Mapping[str, type] = {}) -> Any:
    """Undo :func:`to_wire`, rebuilding the dataclasses named in ``types``.

    Raises:
        VersionMismatch: If a dataclass's type is not in ``types``, or its
            fields no longer fit that type.
    """
    if isinstance(value, dict):
        if _OBJECT_ARRAY in value:
            flat = np.empty(len(value[_OBJECT_ARRAY]), dtype=object)
            flat[:] = value[_OBJECT_ARRAY]
            return flat.reshape(value["shape"])
        if _DATACLASS in value:
            name = value[_DATACLASS]
            if name not in types:
                raise VersionMismatch(f"unknown type {name}")
            fields = {
                key: from_wire(item, types) for key, item in value["fields"].items()
            }
            try:
                return types[name](**fields)
            except TypeError as error:
                raise VersionMismatch(f"{name} has changed: {error}") from error
        return {key: from_wire(item, types) for key, item in value.items()}
    if isinstance(value, list):
        return [from_wire(item, types) for item in value]
    if isinstance(value, tuple):
        return tuple(from_wire(item, types) for item in value)
    return value
