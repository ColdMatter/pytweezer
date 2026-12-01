---
name: pytweezer-web
description: Use when working on pytweezer's phone web app (pytweezer/web/, the "Web" entry in CONFIG["Servers"], the page at ph-beast/pytweezer) — adding or changing a page, endpoint or websocket, its Tailscale login check, its Image Monitor or Live Plot, trying it on a laptop, or getting it onto the server PC; also when someone asks to see or control the experiment from a phone or browser, or a phone page shows 403, stays empty or won't update.
---

# The phone web app

A FastAPI server (`pytweezer/web/server.py`) on the server PC that phones reach
over Tailscale. Python reads the lab and serves JSON and websockets; plain
ES-module JavaScript under `pytweezer/web/static/` draws it. No build step, no
Node, no frontend framework. Design and history:
`docs/superpowers/specs/2026-12-01-phone-web-app-design.md`.

## Access: the rules every change keeps

- **Loopback only.** The app binds `127.0.0.1:WEB_PORT` (7276, fixed in
  `config.py` rather than taken from `get_next_port()`, so nothing renumbers).
  `tailscale serve` on the server PC proxies the tailnet to it and adds
  `Tailscale-User-Login`. Never bind another address: the login check trusts
  that header only because nothing but `serve` can reach the port.
- **Logins** come from `configuration/web_allowed_logins.txt`, one per line,
  gitignored and per-PC. **The repo is public:** never put a login or email
  in code, config, docs, commits or PR text. No file → everyone refused.
- **`TailscaleLoginGate` (`auth.py`)** also enforces the cross-site rules,
  because access follows the device, not a cookie:
  - any method but GET/HEAD needs the `X-Pytweezer-Command` header; the
    page's `command()` (`static/net.js`) sends it, so use `command()` for
    POST, and send the header yourself for PUT/DELETE;
  - a websocket needs an `Origin` whose host matches the request's host.
- There is one access level: an allowed login can do everything. Don't add a
  read-only tier or a dev bypass; on a laptop, go through `tailscale serve`
  too.

## How the server is built

| File | Holds |
| --- | --- |
| `server.py` | `create_app()`: feeds started in `lifespan`, every route, `_push_changes()`, error mappers `_manager_errors()` / `_archive_errors()`, `_submitter()` |
| `feeds.py` | Daemon threads that keep only the newest upstream state: `DeviceStatusFeed`, `ServerStatusFeed`, `ImageFeed`, `HubFeed` (Data/Command/Message hubs, logs), `StreamStats`, `QueueFeed` (the manager's sync mirror, `held_points()`) |
| `commands.py` | `ManagerCommands`: Experiment Manager calls on a worker thread under one lock (its REQ socket is blocking and single-user) |
| `results.py` | Reading measurement files for the Results page |
| `images.py` | Frame → binned, colour-mapped JPEG; full-resolution stats and projections |
| `liveplot.py` | The one web Live Plot: settings, the histories it keeps, curves |
| `optimisers.py` | The Optimisers page: each optimiser's state, a run's plots (from `experiment/optimiser_curves.py`) and proposals, accepting and applying |

Patterns to follow:

- **One upstream subscription, however many phones.** A feed subscribes once
  and keeps the newest state; a websocket handler reads it at its own pace.
  Use `_push_changes(websocket, read, interval_s)` for "send when it
  changes". Never open a hub subscription or manager socket per browser.
- **Blocking calls never run on the event loop**: wrap them in
  `asyncio.to_thread`, with a lock if the client isn't thread-safe.
- **JSON has no NaN**: send `None` (see `_json_floats`, `_finite_or_none`).
- **Keep phone payloads small**: frames as JPEG (shot noise makes PNG ~40×
  larger), ≤ 2 frames/s, curves thinned to ≤ 600 points.
- **Submitter** is `_submitter(request)`, i.e. `<login> (web)`.
- **No Qt imports.** Logic the desktop GUI also needs moves to the framework
  (as `resubmission()` went to `experiment/summary.py` and `ResultHistory` to
  `experiment/point_history.py`), and Qt keeps only its widgets.
- **Stream pickers list the streams sent in the last 24 h** (the loggers'
  list, read through `ActiveStreamsFeed`, a read-only mirror of the
  Properties tree), plus anything the web app has seen itself.
- **Never write Properties.** The phone's applets are its own: one Image
  Monitor (settings in the phone's `localStorage`) and one Live Plot
  (settings in the gitignored `configuration/web_live_plot.json`, shared,
  because the server keeps the histories it draws).

## How the page is built

- `index.html` holds one `<section id="…" class="page">` per page and the
  `<nav id="sidebar">` that picks them (a drawer opened by ☰ on a phone,
  always open from 900 px wide). A page is a module exporting
  `{ start(), stop() }`, registered in `app.js`'s `pages` and given a sidebar
  button; `start` opens its websocket and `stop` closes it (also when the
  phone hides the page). A button with `data-goto="<page>"` opens a page.
- `net.js`: `liveSocket(path, {onOpen, onMessage, onClose})` reconnects with
  backoff after the phone sleeps; `command(path, body)` POSTs with the
  header; `toast(message, {error})`.
- `plot.js`: `plot({curves, xLabel, yLabel, vline})` and `scatterPlot(...)`,
  small SVG plots; colours from `PALETTE` (the GUI theme's stream colours).
- `review.js`: `reviewSubmission(what, summary)`, the sheet every submission
  goes through (the server's `request_summary()`); resolves true only on
  "Queue it", which stays inactive for 0.7 s so a double tap can't queue.
- `submit.js`: the Submit page, built from the catalogue's argument schemas
  (`/api/experiments/form`): values in display units, converted to SI (and
  rounded to 12 significant figures) before sending; saved-backed arguments
  left blank use the saved value; any scannable argument as a range or list.
- **Every URL is relative** (`fetch("api/…")`, `liveSocket("ws/…")`), and new
  absolute ones are built from `document.baseURI`: the app is served under
  `/pytweezer`, and `index.html` sets `<base>` so a missing trailing slash
  still works.
- Styling: `style.css` tokens follow `pytweezer/GUI/theme.py`'s dark theme;
  state colours come from `theme.state_style()` server-side. Lay out for a
  ~400 px wide phone first.

## Trying it on a laptop

1. `QT_QPA_PLATFORM=offscreen uv run pytweezer-server` (background). Off
   PH-BEAST the whole session simulates, the Web entry included: hubs on
   localhost, `sim.`-prefixed streams, measurement files and saved parameters
   under `<data_root>/simulated`, so nothing touches the lab. To restart
   only the web app after a Python change:
   `PYTWEEZER_ROLE=server uv run python pytweezer/web/server.py Web`.
   Static files are read per request: no restart for HTML/JS/CSS.
2. Put your login in `configuration/web_allowed_logins.txt`.
3. Check `tailscale serve status` first, then add only `/pytweezer`:
   `tailscale serve --bg --set-path /pytweezer http://127.0.0.1:7276` and,
   for the short name, `tailscale serve --bg --http=80 --set-path /pytweezer
   http://127.0.0.1:7276`. When done remove both:
   `tailscale serve --https=443 --set-path /pytweezer off` and
   `tailscale serve --http=80 --set-path /pytweezer off`.
4. Feed it: a script that sets `PYTWEEZER_SIMULATION=1` before importing
   pytweezer and sends from `ImageClient` / `DataClient` (simulated streams
   carry the `sim.` prefix, stripped on receipt); queue the device-free
   `RabiDemo` with `save_recipe` / `submit_recipe`.
5. Look at it at phone size through the Tailscale URL, collecting console
   errors; write the script in the scratchpad and run it with
   `uv run --with playwright python shots.py`:

   ```python
   import asyncio
   from playwright.async_api import async_playwright

   async def main():
       async with async_playwright() as p:
           page = await (await p.chromium.launch()).new_page(
               viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True)
           errors = []
           page.on("console", lambda m: m.type == "error" and errors.append(m.text))
           page.on("pageerror", lambda e: errors.append(str(e)))
           page.on("dialog", lambda d: asyncio.ensure_future(d.accept()))  # confirm() prompts
           await page.goto("https://<laptop>.<tailnet>.ts.net/pytweezer/")
           await page.click("#menu-button")
           await page.click("#sidebar button[data-page=queue]")
           await page.wait_for_selector("#queue-running h2")
           await page.screenshot(path="queue.png", full_page=True)
           print("errors:", errors)

   asyncio.run(main())
   ```

   Read the screenshot. Talking to `127.0.0.1:7276` directly (`curl`, a
   websockets client) gets 403 unless it sends `Tailscale-User-Login` with a
   login from the file; a POST/PUT/DELETE also needs `X-Pytweezer-Command: 1`,
   and a websocket `origin=` matching the host.
6. Tests: there are none for `pytweezer/web/` yet; follow `write-tests` if
   the user asks for some (the login gate is the part most worth covering).

## Getting it onto the server PC

- Only when nothing is running in the queue, and with the user's go-ahead (it
  restarts the lab's GUI): `uv run pytweezer-machines stop PH-BEAST`,
  `update PH-BEAST --branch <branch>`, `start PH-BEAST`. PH-BEAST may run a
  feature branch while its PR is open; once it merges, put it back with
  `update PH-BEAST --branch main` (same stop/start).
- A change to static files alone needs no restart, only the files:
  `ssh tweez@10.59.3.1 "cd C:\Users\tweez\ColdMatter\pytweezer && git pull --ff-only"`.
- PH-BEAST's `tailscale serve` already has `/pytweezer` (HTTPS and HTTP :80)
  and an unrelated `/` route (port 8080): never reset or overwrite it.
- Check from here with the Playwright script at `http://ph-beast/pytweezer`.

## Gotchas

- **`pkill -f <pattern>` kills your own shell** when the pattern appears in
  the command line: find PIDs with `ps` first, then `kill` them.
- A simulated run on Linux copies measurement files into a folder literally
  named `\\10.59.0.1\g\pytweezer-data` in the repo (the copier's Windows share
  path); delete it after testing.
- Grafana links point at PH-BEAST's lab address, so off-site they work only
  if the tailnet routes the lab subnet.
