"""How a GUI asks for a Results-tab analysis: from the Results Analysis server, or in-process when simulating.

:class:`RemoteAnalyser` asks the server on the Experiment Manager's PC (CONFIG
``Servers["Results Analysis"]``), which computes from the files where they are
and answers with the result alone. :class:`LocalAnalyser` runs the same
:func:`~pytweezer.analyses.default.service.analyse_file` in this process, over
the same wire format; a simulating GUI uses it for its own simulated files.
Both raise the same errors.
"""

import threading
from pathlib import Path
from typing import Any

from sipyco.pc_rpc import Client

from pytweezer.analyses.default.registry import WIRE_TYPES
from pytweezer.experiment.wire import VersionMismatch, from_wire, to_wire

__all__ = [
    "RPC_TARGET",
    "SERVER_NAME",
    "AnalysisFailed",
    "AnalysisUnavailable",
    "LocalAnalyser",
    "RemoteAnalyser",
    "VersionMismatch",
    "WrongFile",
    "analysis_address",
    "default_analyser",
]

SERVER_NAME = "Results Analysis"
RPC_TARGET = "analysis"


class AnalysisUnavailable(ConnectionError):
    """The Results Analysis server could not be reached."""


class AnalysisFailed(Exception):
    """The analysis raised; the message is what it said."""


class WrongFile(Exception):
    """The file at that path on the server is not the one the caller read."""


def analysis_address(server_name: str = SERVER_NAME) -> tuple[str, int]:
    """``(host, port)`` of the Results Analysis server, from CONFIG."""
    from pytweezer.configuration.config import get_config
    from pytweezer.experiment.client import connect_host

    conf = get_config()["Servers"][server_name]
    return connect_host(conf["host"]), conf["port"]


def _unpack(reply: dict) -> Any:
    error = reply.get("error")
    if error is None:
        return from_wire(reply["result"], WIRE_TYPES)
    if error == "version":
        raise VersionMismatch(reply["message"])
    if error == "wrong_file":
        raise WrongFile(reply["message"])
    raise AnalysisFailed(reply["message"])


class LocalAnalyser:
    """Analyses the files under ``root`` in this process."""

    def __init__(self, root: Path | str):
        self.root = str(root)

    def analyse(self, name: str, path: str, rid: int, settings: Any) -> Any:
        """The result of analysis ``name`` of the file at ``path``.

        Raises:
            VersionMismatch: If the analysis or a type in its reply is unknown.
            WrongFile: If the file's rid is not ``rid``.
            AnalysisFailed: If the analysis raised.
        """
        from pytweezer.analyses.default.service import analyse_file

        return _unpack(analyse_file(self.root, name, path, int(rid), to_wire(settings)))

    def close(self) -> None:
        pass


class RemoteAnalyser:
    """Analyses the Experiment Manager's files on the Results Analysis server.

    Connects on first use and again after a failure, so it outlives server
    restarts.

    Args:
        address: ``(host, port)`` of the server; CONFIG by default.
        timeout: Seconds to wait for a reply; a frames file takes a while.
    """

    def __init__(self, address: tuple[str, int] | None = None, timeout: float = 60.0):
        self.host, self.port = address or analysis_address()
        self.timeout = timeout
        self._client: Client | None = None
        self._lock = threading.Lock()

    def analyse(self, name: str, path: str, rid: int, settings: Any) -> Any:
        """As :meth:`LocalAnalyser.analyse`, or :class:`AnalysisUnavailable` if the server is unreachable."""
        return _unpack(self._call(name, path, int(rid), to_wire(settings)))

    def close(self) -> None:
        with self._lock:
            self._disconnect()

    def _call(self, *args: Any) -> dict:
        where = f"the Results Analysis server ({self.host}:{self.port})"
        with self._lock:
            try:
                if self._client is None:
                    self._client = Client(
                        self.host, self.port, RPC_TARGET, timeout=self.timeout
                    )
                return self._client.analyse(*args)
            except (OSError, EOFError) as error:
                # OSError covers ConnectionError and TimeoutError.
                self._disconnect()
                raise AnalysisUnavailable(f"cannot reach {where}") from error

    def _disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.close_rpc()
            except OSError:
                pass
            self._client = None


def default_analyser(archive) -> LocalAnalyser | RemoteAnalyser:
    """In-process for ``archive``'s files when simulating; the Results Analysis server otherwise."""
    from pytweezer.configuration.config import SIMULATING

    if SIMULATING:
        return LocalAnalyser(archive.root)
    return RemoteAnalyser()
