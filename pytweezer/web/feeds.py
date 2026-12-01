"""What the web app reads from the lab: Device Status snapshots and image streams.

Each feed runs its blocking ZMQ socket on a daemon thread and keeps only the
newest message, so a browser that is slow or gone never backs anything up. The
web handlers read the newest message at their own pace.
"""

import threading
import time
from dataclasses import dataclass

import numpy as np
import zmq

from pytweezer.configuration.config import get_config
from pytweezer.servers.clients import ImageClient
from pytweezer.servers.device_status import SERVER_NAME as DEVICE_STATUS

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
