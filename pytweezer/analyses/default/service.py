"""Analyse one measurement file by name, for the Results tab.

:func:`analyse_file` is the whole of the work the Results Analysis server
(:mod:`pytweezer.servers.results_analysis`) does for a GUI on another PC, and
what a simulating GUI calls directly. It reads the file where it is, so it runs
on the PC holding the data root, and answers with a reply ready for the wire.
"""

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from pytweezer.analyses.default.registry import COMPUTATIONS, WIRE_TYPES
from pytweezer.experiment.archive import ResultsArchive
from pytweezer.experiment.storage import Measurement
from pytweezer.experiment.wire import VersionMismatch, from_wire, to_wire
from pytweezer.logging_utils import get_logger

logger = get_logger("pytweezer.analyses.default.service")

WRONG_FILE = "This file is not the one on PH-BEAST at that path."
#: Loaded files kept; a frames file can be large.
_FILES_KEPT = 4

_loaded: OrderedDict[tuple, Measurement] = OrderedDict()
_lock = threading.Lock()


def analyse_file(
    root: str, name: str, path: str, rid: int, settings_wire: Any
) -> dict[str, Any]:
    """Run analysis ``name`` on the file at ``path`` under data root ``root``.

    The file may still be being written: only the points run so far are
    analysed, and a file with more points run than last time is loaded again.

    Args:
        root: The data root holding the file.
        name: An analysis name from ``Experiment.analyses``.
        path: The file's path relative to ``root``.
        rid: The rid the caller read from the file's header, so a caller with
            other files at the same paths is refused rather than answered
            about the wrong one.
        settings_wire: The view's settings, through
            :func:`~pytweezer.experiment.wire.to_wire`.

    Returns:
        ``{"result": <wire-encoded result>}``, or
        ``{"error": kind, "message": text}`` with ``kind`` ``"version"`` (an
        unknown analysis or settings this side cannot read), ``"wrong_file"``
        or ``"failed"``.
    """
    computation = COMPUTATIONS.get(name)
    if computation is None:
        return _error("version", f"unknown analysis {name}")
    try:
        settings = from_wire(settings_wire, WIRE_TYPES)
    except VersionMismatch as error:
        return _error("version", str(error))
    try:
        archive = ResultsArchive(root)
        header = archive.load(path, results=[])
        if header.attrs["rid"] != rid:
            return _error("wrong_file", WRONG_FILE)
        measurement = _load(archive, root, path, header, computation)
        result = computation.compute(
            measurement,
            settings,
            lambda result, index: archive.point_result(path, result, index),
        )
        return {"result": to_wire(result)}
    except Exception as error:
        logger.exception("Could not analyse %s with %s", Path(root) / path, name)
        return _error("failed", str(error))


def _load(archive, root, path, header, computation) -> Measurement:
    needed = tuple(computation.needed_results(header))
    key = (str(root), path, header.n_done, needed)
    with _lock:
        if key in _loaded:
            _loaded.move_to_end(key)
            return _loaded[key]
    measurement = archive.load(path, results=list(needed))
    with _lock:
        # A running file is loaded again for each new point; keep only the newest.
        for older in [k for k in _loaded if k[:2] == key[:2] and k[3] == needed]:
            del _loaded[older]
        _loaded[key] = measurement
        while len(_loaded) > _FILES_KEPT:
            _loaded.popitem(last=False)
    return measurement


def _error(kind: str, message: str) -> dict[str, str]:
    return {"error": kind, "message": message}
