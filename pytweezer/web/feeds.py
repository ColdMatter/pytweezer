"""What the web app reads from the lab: Device Status, image streams and the queue.

Each feed keeps only the newest state on a daemon thread, so a browser that is
slow or gone never backs anything up. The web handlers read it at their own pace.
"""

import copy
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import zmq

from pytweezer.configuration.config import get_config
from pytweezer.experiment.client import NOTIFIER_NAME, sync_address
from pytweezer.servers.active_streams import active_path, active_streams
from pytweezer.servers.clients import CommandClient, DataClient, ImageClient
from pytweezer.servers.device_status import SERVER_NAME as DEVICE_STATUS
from pytweezer.servers.messageclient import MessageClient
from pytweezer.servers.properties import server_address as properties_address
from pytweezer.servers.property_tree import lookup, parse_key
from pytweezer.servers.reachability import is_reachable
from pytweezer.servers.sync import SyncMirror

RECV_TIMEOUT_MS = 500
HUB_CLIENTS = {"Data": DataClient, "Command": CommandClient, "Message": MessageClient}


class _Feed:
    def __init__(self, thread_name: str):
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()

    def _run(self) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class DeviceSnapshot:
    received: float
    devices: dict


class DeviceStatusFeed(_Feed):
    """The newest snapshot Device Status published, and when it arrived."""

    def __init__(self):
        super().__init__("web device status")
        self._latest: DeviceSnapshot | None = None

    def latest(self) -> DeviceSnapshot | None:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        conf = get_config()["Servers"][DEVICE_STATUS]
        socket = zmq.Context.instance().socket(zmq.SUB)
        socket.setsockopt(zmq.RCVTIMEO, RECV_TIMEOUT_MS)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.connect(f"tcp://{conf['host']}:{conf['pub_port']}")
        try:
            while not self._stopping.is_set():
                try:
                    message = socket.recv_json()
                except zmq.Again:
                    continue
                with self._lock:
                    self._latest = DeviceSnapshot(time.time(), message["devices"])
        finally:
            socket.close(linger=0)


class ServerStatusFeed(_Feed):
    """Whether each ``CONFIG["Servers"]`` entry is up, by probing its port.

    Hubs are probed on ``pub_port``, the rest on ``port``. Entries with neither
    (the stream loggers, which only subscribe) are ``"unprobeable"``, except
    ``this_server``, which is up for as long as anyone can ask.
    """

    PROBE_INTERVAL_S = 3.0
    PROBE_TIMEOUT_S = 0.3

    def __init__(self, this_server: str):
        super().__init__("web server status")
        self._this_server = this_server
        self._states: dict[str, str] = {}

    def latest(self) -> dict[str, str]:
        with self._lock:
            return dict(self._states)

    def _run(self) -> None:
        while not self._stopping.is_set():
            states = {}
            for name, conf in get_config()["Servers"].items():
                port = conf.get("port") or conf.get("pub_port")
                if name == self._this_server:
                    states[name] = "up"
                elif port is None:
                    states[name] = "unprobeable"
                else:
                    reachable = is_reachable(conf["host"], port, self.PROBE_TIMEOUT_S)
                    states[name] = "up" if reachable else "down"
            with self._lock:
                self._states = states
            self._stopping.wait(self.PROBE_INTERVAL_S)


@dataclass(frozen=True)
class Frame:
    number: int
    received: float
    header: dict
    image: np.ndarray


class StreamStats:
    """How often each stream on each hub has sent lately, and its newest header."""

    RATE_WINDOW_S = 10.0
    MAX_FIELDS = 30
    MAX_TEXT = 200

    def __init__(self):
        self._lock = threading.Lock()
        self._arrivals: dict[tuple[str, str], deque[float]] = {}
        self._headers: dict[tuple[str, str], dict] = {}

    def record(self, hub: str, stream: str, header) -> None:
        now = time.time()
        key = (hub, stream)
        with self._lock:
            arrivals = self._arrivals.setdefault(key, deque())
            arrivals.append(now)
            while arrivals[0] < now - self.RATE_WINDOW_S and len(arrivals) > 1:
                arrivals.popleft()
            self._headers[key] = header

    def summary(self) -> list[dict]:
        now = time.time()
        with self._lock:
            items = [
                (key, arrivals[-1], self._rate(arrivals, now), self._headers[key])
                for key, arrivals in self._arrivals.items()
            ]
        return [
            {
                "hub": hub,
                "name": stream,
                "last_seen": last_seen,
                "rate_hz": rate,
                "header": self._scalar_fields(header),
            }
            for (hub, stream), last_seen, rate, header in sorted(items)
        ]

    def _rate(self, arrivals: deque[float], now: float) -> float:
        recent = sum(1 for t in arrivals if t >= now - self.RATE_WINDOW_S)
        return round(recent / self.RATE_WINDOW_S, 1)

    def _scalar_fields(self, header) -> dict:
        if not isinstance(header, dict):
            return {"value": str(header)[: self.MAX_TEXT]}
        fields = {}
        for key, value in header.items():
            if key in ("dtype", "shape") or len(fields) >= self.MAX_FIELDS:
                continue
            if isinstance(value, str):
                fields[key] = value[: self.MAX_TEXT]
            elif isinstance(value, (int, float, bool)) or value is None:
                fields[key] = value
        return fields


class HubFeed(_Feed):
    """Every message on the Data, Command and Message hubs, counted in ``stats``.

    Log records (the Message hub's ``Logs`` topic) are also kept, newest last,
    each numbered so a page can ask for only those it hasn't had, and each
    Data hub message is passed to ``on_data(stream, header, array or None)``.
    """

    LOGS_KEPT = 200

    def __init__(self, stats: StreamStats, on_data=None):
        super().__init__("web hub feed")
        self.stats = stats
        self._on_data = on_data
        self._logs: deque[tuple[int, dict]] = deque(maxlen=self.LOGS_KEPT)
        self._log_numbers = itertools.count(1)

    def logs_after(self, number: int) -> list[tuple[int, dict]]:
        with self._lock:
            return [(n, record) for n, record in self._logs if n > number]

    def _run(self) -> None:
        clients = {}
        for hub, client_class in HUB_CLIENTS.items():
            client = client_class("Web")
            client.subscribe("")
            clients[client.sub_socket] = (hub, client)
        poller = zmq.Poller()
        for socket in clients:
            poller.register(socket, zmq.POLLIN)
        while not self._stopping.is_set():
            for socket, _event in poller.poll(RECV_TIMEOUT_MS):
                hub, client = clients[socket]
                message = client.recv(zmq.NOBLOCK)
                if message is None:
                    continue
                stream, header = message[0], message[1]
                self.stats.record(hub, stream, header)
                if hub == "Data" and self._on_data is not None:
                    array = message[2] if len(message) == 3 else None
                    self._on_data(stream, header, array)
                if hub == "Message" and stream == "Logs" and isinstance(header, dict):
                    with self._lock:
                        self._logs.append((next(self._log_numbers), header))


class ImageFeed(_Feed):
    """The newest frame of every stream on the Imagehub, counted in ``stats``.

    ``Frame.number`` counts frames across all streams, so a handler can tell a
    new frame from one it has already sent.
    """

    def __init__(self, stats: StreamStats):
        super().__init__("web image feed")
        self.stats = stats
        self._latest: dict[str, Frame] = {}
        self._count = 0

    def latest(self, stream: str) -> Frame | None:
        with self._lock:
            return self._latest.get(stream)

    def streams(self) -> list[dict]:
        with self._lock:
            frames = dict(self._latest)
        return [
            {"name": name, "received": frame.received, "shape": frame.image.shape}
            for name, frame in sorted(frames.items())
        ]

    def _run(self) -> None:
        client = ImageClient("Web", recvtimeout=RECV_TIMEOUT_MS, subscribe="")
        while not self._stopping.is_set():
            message = client.recv()
            if message is None or len(message) != 3:
                continue
            stream, header, image = message
            self.stats.record("Image", stream, header)
            with self._lock:
                self._count += 1
                self._latest[stream] = Frame(self._count, time.time(), header, image)


class ActiveStreamsFeed:
    """The streams sent in the last day, as the stream loggers keep them in Properties.

    Reads a mirror of the Properties tree, so it never writes to it (a
    :class:`~pytweezer.servers.properties.Properties` handle would add its own
    entry).
    """

    def __init__(self):
        self._mirror: SyncMirror | None = None

    def start(self) -> None:
        host, port, _rpc_port = properties_address()
        self._mirror = SyncMirror(host, port, "properties")

    def stop(self) -> None:
        if self._mirror is not None:
            self._mirror.close()

    def entries(self, category: str) -> dict:
        """``{stream: {"timestamp", "parts", "fields"}}`` for "Data" or "Image"."""

        def read(tree):
            try:
                return lookup(tree or {}, parse_key("", active_path(category)))
            except (KeyError, TypeError):
                return {}

        return active_streams(self._mirror.read(read) if self._mirror else {})


class QueueFeed:
    """The Experiment Manager's published queue: running, waiting and finished tasks."""

    #: The manager bumps ``alive`` every 2 s; silence for longer means it is down or hung.
    STALE_AFTER_S = 5.0
    HISTORY_SHOWN = 20

    def __init__(self):
        self._mirror: SyncMirror | None = None

    def start(self) -> None:
        host, port = sync_address()
        self._mirror = SyncMirror(host, port, NOTIFIER_NAME)

    def stop(self) -> None:
        if self._mirror is not None:
            self._mirror.close()

    def latest(self) -> dict:
        """The queue without the points, and whether the manager has gone quiet."""
        snapshot = self._mirror.read(self._queue_only) if self._mirror else None
        if snapshot is None:
            return {"connected": False, "stale": True}
        alive = snapshot.pop("alive", None)
        snapshot["connected"] = True
        snapshot["stale"] = alive is None or time.time() - alive > self.STALE_AFTER_S
        return snapshot

    def held_points(self) -> dict[int, list[dict]]:
        """The points the manager holds: each running task's, and each pipeline's last."""

        def read(data):
            points = (data or {}).get("points")
            if not isinstance(points, dict):
                return {}
            return {
                int(rid): copy.deepcopy(rows)
                for rid, rows in points.items()
                if str(rid).isdigit() and isinstance(rows, list)
            }

        return self._mirror.read(read) if self._mirror else {}

    def _queue_only(self, data) -> dict | None:
        if data is None:
            return None
        return copy.deepcopy(
            {
                "simulated": data.get("simulated"),
                "alive": data.get("alive"),
                "running": data.get("running") or [],
                "queue": data.get("queue") or [],
                "history": (data.get("history") or [])[: self.HISTORY_SHOWN],
            }
        )
