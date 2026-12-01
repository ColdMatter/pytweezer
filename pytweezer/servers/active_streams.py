"""The streams sent on the hubs in the last day, kept in Properties for every stream picker.

The Datalogger and Imagelogger, on the server PC, watch the Data and Image hubs
and keep ``/Servers/<Category>Stream/active`` as ``{stream: {"timestamp",
"parts", "fields"}}``:

- ``timestamp``: when the stream last sent, to within :data:`REFRESH_S`;
- ``parts``: 2 for a header alone, 3 with an array;
- ``fields``: the numeric header fields it has sent.

A stream silent for :data:`ACTIVE_FOR_S` drops off. Properties saves the tree,
so the list survives restarts and a picker can offer a stream that is quiet
right now. Pickers read it through :func:`active_streams`, which also leaves
out entries past the window in case no logger is running to remove them.
"""

import copy
import time
from numbers import Real

from pytweezer.servers import Properties

ACTIVE_FOR_S = 24 * 3600
#: How stale a stream's timestamp may get before the logger rewrites it; writing
#: on every message would send the whole list to every process each time.
REFRESH_S = 60.0
WRITE_EVERY_S = 1.0


def active_path(category: str) -> str:
    """Where the list of ``category`` ("Data", "Image") streams lives in Properties."""
    return f"/Servers/{category}Stream/active"


def active_streams(entries: dict, now: float | None = None) -> dict:
    """The entries of a stored list that sent within the last :data:`ACTIVE_FOR_S`."""
    now = time.time() if now is None else now
    return {
        name: entry
        for name, entry in (entries or {}).items()
        if now - entry.get("timestamp", 0) < ACTIVE_FOR_S
    }


def stream_fields(entries: dict, streams) -> list[str]:
    """Every numeric header field any of ``streams`` has sent, per the stored list."""
    return sorted(
        {
            field
            for stream in streams
            for field in entries.get(stream, {}).get("fields", [])
        }
    )


def numeric_field_names(header) -> set[str]:
    if not isinstance(header, dict):
        return set()
    return {
        field
        for field, value in header.items()
        if isinstance(value, Real) and not isinstance(value, bool)
    }


class ActiveStreams:
    """The list a logger keeps; ``changed`` says it differs from what was last written."""

    def __init__(self, stored: dict, now: float | None = None):
        self.entries = active_streams(stored, now)
        self.changed = self.entries != (stored or {})

    def seen(self, stream: str, header, parts: int, now: float) -> None:
        fields = numeric_field_names(header)
        entry = self.entries.get(stream)
        if entry is None:
            self.entries[stream] = {
                "timestamp": now,
                "parts": parts,
                "fields": sorted(fields),
            }
            self.changed = True
            return
        known = set(entry.get("fields", []))
        if (
            now - entry["timestamp"] >= REFRESH_S
            or not fields <= known
            or parts != entry.get("parts")
        ):
            entry.update(timestamp=now, parts=parts, fields=sorted(known | fields))
            self.changed = True

    def expire(self, now: float) -> None:
        kept = active_streams(self.entries, now)
        if len(kept) != len(self.entries):
            self.entries = kept
            self.changed = True


def run_logger(category: str, client_class, name: str) -> None:
    """Watch every ``category`` stream and keep its list in Properties, forever."""
    props = Properties(name)
    client = client_class(name)
    client.subscribe("")
    path = active_path(category)
    active = ActiveStreams(props.get(path, {}))
    last_write = 0.0
    while True:
        message = client.recv()
        now = time.time()
        if message is not None:
            header = message[1] if len(message) > 1 else None
            active.seen(message[0], header, len(message), now)
        if now - last_write >= WRITE_EVERY_S:
            active.expire(now)
            if active.changed:
                props.set(path, copy.deepcopy(active.entries))
                active.changed = False
            last_write = now
