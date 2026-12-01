"""The phone web app's HTTP server.

Listens on this PC's loopback only; ``tailscale serve`` proxies the tailnet to
it, and :class:`~pytweezer.web.auth.TailscaleLoginGate` lets in only the logins
listed in ``configuration/web_allowed_logins.txt``. The page is static files
under ``static/``; live data reaches it over websockets.
"""

import argparse
import asyncio
import functools
import json
import shutil
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from pytweezer.configuration import config
from pytweezer.configuration.config import LOCALHOST, get_config, machine_name
from pytweezer.configuration.paths import web_logins_filename
from pytweezer.GUI.theme import state_style
from pytweezer.logging_utils import get_logger
from pytweezer.servers.device_status import SERVER_NAME as DEVICE_STATUS
from pytweezer.web.auth import TailscaleLoginGate
from pytweezer.web.feeds import DeviceStatusFeed, ImageFeed
from pytweezer.web.images import COLOUR_MAPS, render_jpeg

logger = get_logger("Web")

SERVER_NAME = "Web"
STATIC_DIR = Path(__file__).parent / "static"
FRAME_INTERVAL_S = 0.5
DEVICE_INTERVAL_S = 0.5
#: Device Status counts as down after this many of its poll intervals without a snapshot.
STALE_AFTER_INTERVALS = 3


def read_allowed_logins(path: str = web_logins_filename) -> list[str]:
    """Logins from the file, one per line; blank lines and ``#`` comments skipped."""
    try:
        with open(path) as file:
            lines = [line.split("#", 1)[0].strip() for line in file]
    except FileNotFoundError:
        logger.warning("No %s: the web app will refuse everyone", path)
        return []
    return [line for line in lines if line]


@functools.cache
def tailnet_host() -> str | None:
    """This PC's full Tailscale name (``beast.tailxxxx.ts.net``), or None if unknown.

    A page opened by its short name (``http://beast/``) moves itself here, since
    the HTTPS certificate covers only the full name.
    """
    tailscale = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        status = subprocess.run(
            [tailscale, "status", "--json"],
            capture_output=True,
            check=True,
            timeout=5,
        )
        return json.loads(status.stdout)["Self"]["DNSName"].rstrip(".") or None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        logger.warning("Could not read this PC's Tailscale name", exc_info=True)
        return None


def create_app(allowed_logins: list[str]) -> FastAPI:
    device_feed = DeviceStatusFeed()
    image_feed = ImageFeed()

    @asynccontextmanager
    async def lifespan(_app):
        device_feed.start()
        image_feed.start()
        yield
        device_feed.stop()
        image_feed.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TailscaleLoginGate, allowed_logins=allowed_logins)

    @app.get("/api/session")
    def session(request: Request):
        return {
            "login": request.headers.get("tailscale-user-login"),
            "name": request.headers.get("tailscale-user-name"),
            "simulating": config.SIMULATING,
            "colour_maps": COLOUR_MAPS,
            "https_host": tailnet_host(),
        }

    @app.get("/api/image-streams")
    def image_streams():
        return image_feed.streams()

    @app.websocket("/ws/devices")
    async def devices(websocket: WebSocket):
        await websocket.accept()
        sent = None
        try:
            while True:
                status = device_status(device_feed)
                if status != sent:
                    await websocket.send_json(status)
                    sent = status
                await asyncio.sleep(DEVICE_INTERVAL_S)
        except WebSocketDisconnect:
            pass

    @app.websocket("/ws/image")
    async def image(websocket: WebSocket):
        """Sends a stream's newest frame at most every FRAME_INTERVAL_S.

        The page sends ``{"stream", "colour_map", "levels"}`` whenever the
        viewer changes them; each frame goes as a JSON message, then the JPEG.
        """
        await websocket.accept()
        view = {"stream": None, "colour_map": COLOUR_MAPS[0], "levels": None}
        sent_number = None
        try:
            while True:
                try:
                    view |= await asyncio.wait_for(
                        websocket.receive_json(), FRAME_INTERVAL_S
                    )
                    sent_number = None
                except TimeoutError:
                    pass
                frame = image_feed.latest(view["stream"]) if view["stream"] else None
                if frame is None or frame.number == sent_number:
                    continue
                jpeg, levels = await asyncio.to_thread(
                    render_jpeg, frame.image, view["colour_map"], view["levels"]
                )
                await websocket.send_json(
                    {
                        "stream": view["stream"],
                        "shape": frame.image.shape,
                        "levels": levels,
                        "received": frame.received,
                        "header": _scalar_fields(frame.header),
                    }
                )
                await websocket.send_bytes(jpeg)
                sent_number = frame.number
        except WebSocketDisconnect:
            pass

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def device_status(feed: DeviceStatusFeed) -> dict:
    """What the Devices page shows: each device's state, grouped by PC.

    ``stale`` means Device Status itself has gone quiet, so the states shown
    are its last word rather than the current picture.
    """
    snapshot = feed.latest()
    poll_interval = get_config()["Servers"][DEVICE_STATUS].get("poll_interval", 2.0)
    stale = (
        snapshot is None
        or time.time() - snapshot.received > STALE_AFTER_INTERVALS * poll_interval
    )
    devices = []
    for name, entry in (snapshot.devices if snapshot else {}).items():
        colour, label = state_style(entry["state"])
        devices.append(
            {
                "name": name,
                "state": entry["state"],
                "label": label,
                "colour": colour,
                "pc": machine_name(entry.get("host")) or entry.get("host"),
                "parent": entry.get("parent"),
            }
        )
    return {
        "stale": stale,
        "updated": snapshot.received if snapshot else None,
        "devices": devices,
    }


def _scalar_fields(header: dict) -> dict:
    return {
        key: value
        for key, value in header.items()
        if isinstance(value, (str, int, float, bool)) and key not in ("dtype",)
    }


def main():
    parser = argparse.ArgumentParser(description="Run the phone web app")
    parser.add_argument("name", nargs="?", default=SERVER_NAME)
    parser.add_argument("--port", type=int, default=None, help="override the port")
    args, _unknown = parser.parse_known_args()
    port = args.port or get_config()["Servers"][args.name]["http_port"]
    logger.info("Web app on http://%s:%s", LOCALHOST, port)
    uvicorn.run(
        create_app(read_allowed_logins()),
        host=LOCALHOST,
        port=port,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
