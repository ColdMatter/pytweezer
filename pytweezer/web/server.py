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
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pytweezer.configuration import config
from pytweezer.configuration.config import LOCALHOST, get_config, machine_name
from pytweezer.configuration.paths import web_logins_filename
from pytweezer.experiment.archive import ArchiveUnavailable
from pytweezer.experiment.task import TaskRequest
from pytweezer.GUI.theme import state_style
from pytweezer.logging_utils import get_logger
from pytweezer.servers.device_status import SERVER_NAME as DEVICE_STATUS
from pytweezer.web.auth import TailscaleLoginGate
from pytweezer.web.commands import (
    ManagerCommands,
    ManagerError,
    ManagerUnavailable,
    form_request,
    request_summary,
)
from pytweezer.web.feeds import (
    ActiveStreamsFeed,
    DeviceSnapshot,
    DeviceStatusFeed,
    HubFeed,
    ImageFeed,
    QueueFeed,
    ServerStatusFeed,
    StreamStats,
)
from pytweezer.web.images import COLOUR_MAPS, frame_summary, render_jpeg
from pytweezer.web.liveplot import LivePlot, LivePlotSettings
from pytweezer.web.optimisers import Optimisers
from pytweezer.web.results import Results

logger = get_logger("Web")

SERVER_NAME = "Web"
STATIC_DIR = Path(__file__).parent / "static"
FRAME_INTERVAL_S = 0.5
PUSH_INTERVAL_S = 0.5
STREAMS_INTERVAL_S = 1.0
LIVE_PLOT_INTERVAL_S = 1.0
RUNS_PER_PAGE = 30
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


class RecipeChoice(BaseModel):
    experiment: str
    class_name: str
    name: str


class ExperimentChoice(BaseModel):
    experiment: str
    class_name: str


class Acceptance(BaseModel):
    module: str
    class_name: str
    rid: int
    keys: list[str]


def create_app(allowed_logins: list[str]) -> FastAPI:
    device_feed = DeviceStatusFeed()
    server_feed = ServerStatusFeed(SERVER_NAME)
    stream_stats = StreamStats()
    live_plot = LivePlot()
    hub_feed = HubFeed(stream_stats, on_data=live_plot.on_data)
    image_feed = ImageFeed(stream_stats)
    queue_feed = QueueFeed()
    active_feed = ActiveStreamsFeed()
    manager = ManagerCommands()
    results = Results()
    optimisers = Optimisers(manager, queue_feed)

    @asynccontextmanager
    async def lifespan(_app):
        device_feed.start()
        server_feed.start()
        hub_feed.start()
        image_feed.start()
        queue_feed.start()
        active_feed.start()

        async def collect_points():
            while True:
                live_plot.on_points(queue_feed.held_points())
                await asyncio.sleep(PUSH_INTERVAL_S)

        collecting = asyncio.create_task(collect_points())
        yield
        collecting.cancel()
        device_feed.stop()
        server_feed.stop()
        hub_feed.stop()
        image_feed.stop()
        queue_feed.stop()
        active_feed.stop()
        manager.close()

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
        """Image streams sent in the last day, with the shape of any frame held now."""
        held = {stream["name"]: stream for stream in image_feed.streams()}
        active = active_feed.entries("Image")
        return [
            held.get(name)
            or {"name": name, "received": active[name]["timestamp"], "shape": None}
            for name in sorted(set(held) | set(active))
        ]

    @app.websocket("/ws/devices")
    async def devices(websocket: WebSocket):
        await _push_changes(
            websocket, lambda: lab_status(device_feed.latest(), server_feed.latest())
        )

    @app.websocket("/ws/queue")
    async def queue(websocket: WebSocket):
        await _push_changes(websocket, queue_feed.latest)

    @app.websocket("/ws/streams")
    async def streams(websocket: WebSocket):
        """Every stream's rate and newest header each second, and new log records."""
        await websocket.accept()
        last_log = 0
        try:
            while True:
                logs = hub_feed.logs_after(last_log)
                if logs:
                    last_log = logs[-1][0]
                await websocket.send_json(
                    {
                        "streams": stream_stats.summary(),
                        "logs": [record for _number, record in logs],
                    }
                )
                await asyncio.sleep(STREAMS_INTERVAL_S)
        except WebSocketDisconnect:
            pass

    @app.get("/api/optimisers")
    async def optimiser_list():
        async with _optimiser_errors():
            return await optimisers.overview()

    @app.get("/api/optimisers/detail")
    async def optimiser_detail(module: str, class_name: str):
        async with _optimiser_errors():
            return await optimisers.detail(module, class_name)

    @app.post("/api/optimisers/accept")
    async def accept_optimiser(acceptance: Acceptance, request: Request):
        async with _optimiser_errors():
            return await optimisers.accept(
                acceptance.module,
                acceptance.class_name,
                acceptance.rid,
                acceptance.keys,
                _submitter(request),
            )

    @app.get("/api/last-request")
    async def last_request(experiment: str, class_name: str, request: Request):
        """What "run again with the last settings" would queue, or 404 if never run."""
        async with _manager_errors():
            last = await manager.last_request(experiment, class_name)
            if last is None:
                raise HTTPException(404, f"{class_name} has never been run.")
            schemas = await manager.argument_schemas()
        return request_summary(last, schemas.get((experiment, class_name)))

    @app.post("/api/last-request/submit")
    async def submit_last_request(choice: ExperimentChoice, request: Request):
        async with _manager_errors():
            last = await manager.last_request(choice.experiment, choice.class_name)
            if last is None:
                raise HTTPException(404, f"{choice.class_name} has never been run.")
            again = last.model_copy(update={"submitter": _submitter(request)})
            return {"rid": await manager.submit(again)}

    @app.websocket("/ws/live-plot")
    async def live_plot_view(websocket: WebSocket):
        await _push_changes(websocket, live_plot.view, LIVE_PLOT_INTERVAL_S)

    @app.get("/api/live-plot/settings")
    def live_plot_settings():
        return live_plot.settings

    @app.put("/api/live-plot/settings")
    def set_live_plot_settings(settings: LivePlotSettings):
        live_plot.set_settings(settings)
        return live_plot.settings

    @app.get("/api/live-plot/choices")
    def live_plot_choices():
        return live_plot.choices(active_feed.entries("Data"))

    @app.post("/api/live-plot/clear")
    def clear_live_plot():
        live_plot.clear_history()
        return {"ok": True}

    @app.post("/api/tasks/{rid}/{action}")
    async def task_action(rid: int, action: str):
        async with _manager_errors():
            await manager.task_action(rid, action)
        return {"ok": True}

    @app.get("/api/recipes")
    async def recipes():
        async with _manager_errors():
            return await manager.recipes()

    @app.get("/api/experiments")
    async def experiments():
        async with _manager_errors():
            return await manager.experiments()

    @app.post("/api/experiments/submit")
    async def submit_defaults(choice: ExperimentChoice, request: Request):
        async with _manager_errors():
            rid = await manager.submit_defaults(
                choice.experiment, choice.class_name, _submitter(request)
            )
        return {"rid": rid}

    @app.get("/api/experiments/form")
    async def experiment_form(experiment: str, class_name: str):
        """What the submit form needs for one class: its schema, saved values, pipelines, last request."""
        async with _manager_errors():
            schema = await manager.class_schema(experiment, class_name)
            saved = await manager.saved_values()
            last = await manager.last_request(experiment, class_name)
        snapshot = queue_feed.latest()
        pipelines = {
            task.get("pipeline") or "main"
            for part in ("running", "queue", "history")
            for task in snapshot.get(part, [])
        } | {"main"}
        wanted = {a.get("saved") for a in schema["arguments"].values()} - {None}
        return {
            "schema": schema,
            "saved": {key: saved[key] for key in wanted if key in saved},
            "pipelines": sorted(pipelines),
            "last": form_request(last) if last else None,
        }

    @app.post("/api/request/summary")
    async def summarise_request(task_request: TaskRequest):
        """What the review sheet shows for a request from the form."""
        async with _manager_errors():
            schemas = await manager.argument_schemas()
        return request_summary(
            task_request,
            schemas.get((task_request.experiment, task_request.class_name)),
        )

    @app.post("/api/submit")
    async def submit_request(task_request: TaskRequest, request: Request):
        async with _manager_errors():
            rid = await manager.submit(
                task_request.model_copy(update={"submitter": _submitter(request)})
            )
        return {"rid": rid}

    @app.get("/api/runs")
    async def runs(before: int | None = None):
        async with _manager_errors():
            return await manager.history(before, RUNS_PER_PAGE)

    @app.get("/api/runs/{rid}")
    async def run(rid: int):
        async with _archive_errors():
            return await asyncio.to_thread(results.overview, rid)

    @app.get("/api/runs/{rid}/resubmission")
    async def resubmission_preview(rid: int, request: Request):
        async with _archive_errors():
            again = await asyncio.to_thread(
                results.resubmission, rid, _submitter(request)
            )
        async with _manager_errors():
            schemas = await manager.argument_schemas()
        return request_summary(again, schemas.get((again.experiment, again.class_name)))

    @app.post("/api/runs/{rid}/resubmit")
    async def resubmit(rid: int, request: Request):
        async with _archive_errors():
            again = await asyncio.to_thread(
                results.resubmission, rid, _submitter(request)
            )
        async with _manager_errors():
            return {"rid": await manager.submit(again)}

    @app.get("/api/runs/{rid}/curve")
    async def curve(rid: int, y: str, x: str):
        async with _archive_errors():
            return await asyncio.to_thread(results.curve, rid, y, x)

    @app.post("/api/recipes/submit")
    async def submit_recipe(choice: RecipeChoice, request: Request):
        async with _manager_errors():
            rid = await manager.submit_recipe(
                choice.experiment, choice.class_name, choice.name, _submitter(request)
            )
        return {"rid": rid}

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
                (jpeg, levels), summary = await asyncio.gather(
                    asyncio.to_thread(
                        render_jpeg, frame.image, view["colour_map"], view["levels"]
                    ),
                    asyncio.to_thread(frame_summary, frame.image),
                )
                await websocket.send_json(
                    {
                        "stream": view["stream"],
                        "shape": frame.image.shape,
                        "levels": levels,
                        "received": frame.received,
                        "header": _scalar_fields(frame.header),
                        **summary,
                    }
                )
                await websocket.send_bytes(jpeg)
                sent_number = frame.number
        except WebSocketDisconnect:
            pass

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


async def _push_changes(
    websocket: WebSocket, read, interval_s: float = PUSH_INTERVAL_S
) -> None:
    """Send ``read()`` now and again whenever it changes, until the page goes."""
    await websocket.accept()
    sent = None
    try:
        while True:
            state = read()
            if state != sent:
                await websocket.send_json(state)
                sent = state
            await asyncio.sleep(interval_s)
    except WebSocketDisconnect:
        pass


def _submitter(request: Request) -> str:
    return f"{request.headers.get('tailscale-user-login')} (web)"


@asynccontextmanager
async def _archive_errors():
    """A measurement that can't be read as an HTTP error the page can show."""
    try:
        yield
    except ArchiveUnavailable:
        raise HTTPException(503, "The Experiment Manager isn't answering.") from None
    except (FileNotFoundError, KeyError):
        raise HTTPException(404, "No such measurement or result.") from None
    except OSError:
        raise HTTPException(409, "Can't read this measurement yet.") from None


@asynccontextmanager
async def _optimiser_errors():
    """The manager's or archive's failures, or an unknown optimiser, as HTTP errors."""
    async with _manager_errors(), _archive_errors():
        try:
            yield
        except KeyError as error:
            raise HTTPException(404, str(error).strip("'")) from None


@asynccontextmanager
async def _manager_errors():
    """The manager's refusals and silences as HTTP errors the page can show."""
    try:
        yield
    except ManagerUnavailable:
        raise HTTPException(503, "The Experiment Manager isn't answering.") from None
    except (ManagerError, ValueError) as error:
        raise HTTPException(409, str(error)) from None


def lab_status(snapshot: DeviceSnapshot | None, servers: dict[str, str]) -> dict:
    """What the Status page shows: each server's state, and each device's by PC.

    ``stale`` means Device Status itself has gone quiet, so the device states
    shown are its last word rather than the current picture.
    """
    poll_interval = get_config()["Servers"][DEVICE_STATUS].get("poll_interval", 2.0)
    stale = (
        snapshot is None
        or time.time() - snapshot.received > STALE_AFTER_INTERVALS * poll_interval
    )
    devices = [
        {
            **_state_fields(entry["state"]),
            "name": name,
            "pc": machine_name(entry.get("host")) or entry.get("host"),
            "parent": entry.get("parent"),
        }
        for name, entry in (snapshot.devices if snapshot else {}).items()
    ]
    return {
        "stale": stale,
        "updated": snapshot.received if snapshot else None,
        "servers": [
            {**_state_fields(state), "name": name}
            for name, state in sorted(servers.items())
        ],
        "devices": devices,
    }


def _state_fields(state: str) -> dict:
    colour, label = state_style(state)
    return {"state": state, "label": label, "colour": colour}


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
