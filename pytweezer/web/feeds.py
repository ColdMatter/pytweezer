"""What the web app reads from the lab: Device Status, image streams and the queue.

Each feed keeps only the newest state on a daemon thread, so a browser that is
slow or gone never backs anything up. The web handlers read it at their own pace.
"""

import copy
import threading
import time
from dataclasses import dataclass

import numpy as np
import zmq

from pytweezer.configuration.config import get_config
from pytweezer.experiment.client import NOTIFIER_NAME, sync_address
from pytweezer.servers.clients import ImageClient
from pytweezer.servers.device_status import SERVER_NAME as DEVICE_STATUS
from pytweezer.servers.sync import SyncMirror

RECV_TIMEOUT_MS = 500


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


@dataclass(frozen=True)
class Frame:
    number: int
    received: float
    header: dict
    image: np.ndarray


class ImageFeed(_Feed):
    """The newest frame of every stream on the Imagehub.

    ``Frame.number`` counts frames across all streams, so a handler can tell a
    new frame from one it has already sent.
    """

    def __init__(self):
        super().__init__("web image feed")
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
            with self._lock:
                self._count += 1
                self._latest[stream] = Frame(self._count, time.time(), header, image)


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
