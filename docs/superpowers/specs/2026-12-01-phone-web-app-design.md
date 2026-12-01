# Phone web app — design

## Intent

Check on, and lightly steer, the experiment from a phone without maintaining
iOS/Android apps: a web app served from the server PC (`PH-BEAST`) over
Tailscale. It is mainly for twalker away from the lab (overnight runs, a quick look
between meetings), and for staff and the lab account.

## Goals (v1)

- **Queue**: running and waiting tasks with live point progress; pause,
  resume, terminate, hold, release, delete.
- **Submit**: submit a saved recipe in one tap.
- **Results**: recent runs (rid, experiment, status, time); a run's scalar
  results plotted against its scanned argument; a link to its Grafana run
  dashboard (`pytweezer/GUI/grafana.py: run_url`).
- **Status**: every device (sub-devices included) and every server, up/down.
- **Streams**: every active stream on the hubs with message rate and newest
  header; the log feed (Message hub, topic `Logs`).
- **Applets**: web Image Monitor and web Live Plot (below).
- Usable on a phone screen over mobile data.

## Non-goals (v1)

- Editing experiment arguments before submitting (the argument editor). Later.
- Web versions of any applet other than Image Monitor and Live Plot.
- The Results-tab analyses' own views (cloud fit, tweezer histogram, trap
  frequency, CaF tweezer sites). Later: render them server-side with
  matplotlib from `pytweezer/analyses/default/`.
- Starting/stopping devices and servers, editing saved parameters, ROIs.
- Native apps, offline use, push notifications.

## Anti-goals

- **The phone must never change the lab's applets.** Properties are shared by
  every PC, so the web app only ever *reads* Properties.
- **Students (`ccm-student@`) must not get in**, nor must anyone able to reach
  PH-BEAST's LAN address.
- **It must not load the experiment**: a phone watching images must not slow
  the hubs, the Experiment Manager or Device Status. All rate-limiting happens
  in the web server, which subscribes once per stream however many browsers
  watch it.
- No Node toolchain, no frontend build step.

## Access

One rule: allowed logins get everything; anyone else gets 403. No read-only
tier.

- The app binds **127.0.0.1 only**. `tailscale serve` on PH-BEAST proxies
  HTTPS on the tailnet to it, and adds the `Tailscale-User-Login` header for
  requests from user-owned devices.
- A middleware checks that header against the logins in
  `configuration/web_allowed_logins.txt` (one per line, matched exactly). The
  file is per-PC and gitignored: ColdMatter/pytweezer is public, so the logins
  (the `twalker94`, `ccm-staff` and `tweezers-pc` accounts) must not be
  committed. No file → everyone refused. Missing header (a tagged device, or a
  local process hitting the port) → 403. Websocket upgrades go through the
  same check.
- No development bypass: on a laptop the app is reached through
  `tailscale serve` too (`--set-path /pytweezer`), so the page uses relative
  URLs only.
- Short address: `tailscale serve` also proxies plain HTTP on port 80, so
  typing `bay3/` (the server PC's Tailscale machine name, renamed from
  `ph-beast`) works; the page then moves itself to the full HTTPS name, read
  from `tailscale status --json`, since only that has a certificate.
- Access follows the device, not a cookie, so any other page open in an
  allowed phone's browser could send requests too. Requests that change
  anything must carry `X-Pytweezer-Command` (a cross-site page can't add it
  without a preflight the server refuses), and websockets must come from a
  page this server served (Origin matches Host).
- Because only `serve` can reach the port, the header can be trusted; `serve`
  strips any client-supplied copy.

## Approaches considered

- **A. NiceGUI** — whole UI in Python, server-held page state, ~38 new
  packages, >1 MB JS first load, frequent breaking major versions. Best if
  other lab members will write views.
- **B. FastAPI + hand-written JS (chosen)** — Python serves data over HTTP and
  websockets; plain ES-module JS draws it, uPlot for plots. ~8 new packages,
  ~60 KB page, stable for years, reconnects cleanly after a phone sleeps.
  Chosen because views will be written mostly by twalker and Claude, so the
  "physicists only write Python" advantage of A does not apply.
- Dropped: React/Vite (Node toolchain on lab PCs), Streamlit (rerun-per-update
  model fights live streams), Grafana alone (no images, no queue control).

## Architecture

A new process on PH-BEAST, one asyncio event loop (uvicorn + FastAPI),
launched like every other managed process.

```
phone ──https (tailnet)──> tailscale serve ──http 127.0.0.1──> pytweezer web
                                                                 │
     Imagehub/Datahub/Messagehub (ZMQ SUB) ◄── HubBridge ────────┤
     Experiment Manager sync "experiment"  ◄── QueueBridge ──────┤ (SyncMirror)
     Experiment Manager REQ/REP            ◄── commands ─────────┤ (ExperimentManagerClient, in a thread)
     Experiment Manager results RPC        ◄── results ──────────┤ (RemoteArchive, in a thread)
     Device Status PUB + server port probes◄── StatusBridge ─────┤
     Properties (read-only mirror)         ◄── applet configs ───┘
```

### Package layout

`pytweezer/web/` (framework, singular):

- `server.py` — `main(name)` in the usual dual mode (config-driven from a GUI
  tile, flags for manual use); builds the app, runs uvicorn.
- `auth.py` — the Tailscale login middleware.
- `bridges/` — `hubs.py`, `queue.py`, `status.py`, `results.py`; each owns one
  upstream connection and exposes async iterators / latest-value getters to
  the routes. Blocking clients (`ExperimentManagerClient`, `RemoteArchive`)
  run via `asyncio.to_thread`.
- `routes/` — one module per tab: REST for snapshots and commands, a websocket
  per live view.
- `images.py` — frame → binned, colour-mapped JPEG (numpy + matplotlib
  colour maps + Pillow). JPEG because shot noise makes PNG ~40x larger
  (~12 KB vs ~470 KB for a 1600x1200 frame).
- `static/` — `index.html`, one JS module per tab, `style.css`, vendored
  `uPlot` (pinned file in the repo, no CDN), a web-app manifest and icon so
  the page can be added to the home screen.

Console script `pytweezer-web`; a `CONFIG["Servers"]["Web"]` entry with
`host: SERVER_HOST`, `script`, `run_at_startup`, and `http_port` (not
`port`, so client GUIs don't probe a loopback-only port they can't reach).

### Pages

Single page, bottom tab bar: **Queue · Results · Status · Streams · Applets**.
Each tab opens its websocket when shown and closes it when hidden. On
reconnect (phone woke up) the server sends a full snapshot first, then
changes, so the page never shows half-stale state.

- **Queue** — from the `"experiment"` sync mirror: running tasks with point
  `n / N` progress bars, then waiting tasks by priority. Each row's actions
  (pause/resume/terminate/hold/release/delete) behind a confirm tap for
  terminate and delete. "Submit recipe" sheet: experiment → recipe → submit;
  shows the rid returned.
- **Results** — newest runs first, paged (`ExperimentManagerClient.history`).
  Tap a run: header (rid, class, status, times, error if any), scalar results
  plotted against the first scanned argument (uPlot), Grafana link.
- **Status** — devices from Device Status's PUB feed (grouped under their
  composite parent), servers from `is_reachable` probes of each
  `CONFIG["Servers"]` entry's port every few seconds. Green/red/grey (unknown).
- **Streams** — HubBridge subscribes to all topics on each hub and keeps, per
  stream: rate (msgs/s over the last 10 s), last-seen time, newest header.
  Log feed: last N records from `Logs`, filter by level.
- **Applets** — list of the lab's Image Monitor and LivePlot instances (from
  the applet catalogue in Properties), plus "pick a stream" for a one-off view.

### Web Image Monitor

- Shows the newest frame of one image stream: subscriptions come from the
  chosen applet instance's `imagestreams` property, or the one-off pick.
- HubBridge keeps only the latest frame per stream. Per websocket, the server
  sends at most 2 frames/s, binned to ≤ 1024 px on the long side.
- Colour map and levels: the applet instance's colour map; levels auto
  (percentile) by default, with a min/max override on the phone that is local
  to the phone. Tap/hold shows pixel value. No ROIs, no histogram LUT.
- A frame's header fields (shot number, time) shown under the image.

### Web Live Plot

- Same three curve kinds as `LivePlotApplet`, read from the chosen instance's
  `plots`, `<plot>/datastreams`, `<plot>/fields`, `<plot>/experimentresults`,
  `history`: data-stream arrays (1-D vs index, 2xN as coords/values), header
  field histories, experiment results from the Experiment Manager's published
  points.
- History buffers live in the web server (per applet instance, newest
  `history`), so opening the page shows recent history immediately rather than
  starting empty.
- Plots stacked vertically on a phone (ignoring `columns`). uPlot, redrawn at
  most ~4 Hz.

## Constraints

- Runs on Windows (PH-BEAST); started from the server GUI like other servers,
  and by `pytweezer-machines`.
- New dependencies: `fastapi`, `uvicorn` (with websockets). Nothing else new.
- `tailscale serve --bg --https=443 http://127.0.0.1:<port>` on PH-BEAST,
  once, by hand; documented in the skill below. The HTTPS URL is
  `https://ph-beast.<tailnet>.ts.net/`.
- Must work under `SIMULATING` (server GUI on a laptop), so it can be developed
  and screenshotted off the lab.

## Build order

Built: the server, the login gate, the Devices page, a web Image Monitor
that picks any stream on the Imagehub, the Queue page (controls and
recipe submission; submitter recorded as `<login> (web)`), servers on the
Status page (port probes, as client GUIs do), the Streams page (rates,
newest headers, the log feed), the Results page (finished runs; a scalar
result against a scanned argument with standard errors, the run's
description, a Grafana link), a "Defaults" submission for every experiment
class, full-resolution stats and x/y projections on the Image page, Resubmit
on a run, and the Live Plot.

Since then: an Optimisers page (as the desktop tab: plots, proposals,
Accept with apply, run again), a Submit page with the full argument form
(arguments in display units, saved-backed blanks, scans, queue options;
the MOTMaster script-parameter box is not on the phone yet), and a sidebar
(drawer on a phone) in place of the bottom tabs.

The phone's applets are fixed and independent of the desktop ones: one Image
Monitor (settings kept on each phone) and one Live Plot (settings kept on the
server PC in the untracked `configuration/web_live_plot.json`, shared by
everyone, since the server keeps the histories it draws). Neither reads or
writes Properties, so nothing about the lab's applet windows (their list or
their settings) carries over. The applet-instance
lookup, Queue, Results, Streams and Live Plot follow on top.

## Decided by twalker

- Approach B.
- Applets: Image Monitor and Live Plot only.
- Access: `twalker94@`, `ccm-staff@`, `tweezers-pc@` allowed; `ccm-student@`
  and everyone else refused; no read/write split.
- Submitting may wait; in v1 it's recipes only (Claude's proposal, not
  objected to).

## Claude's calls (correct if wrong)

- **Fixed port, not `get_next_port()`.** A new `Servers` entry would renumber
  every device port and force a restart of every PC. The web entry gets a
  fixed port constant next to `GUI_LOCK_PORT` (e.g. 7276) instead.
- Phone never writes Properties; level/colour tweaks are local to the page
  (`localStorage`).
- Results analyses' own views deferred; v1 shows a generic scalar-vs-scan plot.
- Terminate and delete need a confirm tap; pause/hold don't.
- Vendored uPlot rather than a CDN.
- Styling follows `pytweezer/GUI/theme.py`'s colours, dark by default.

## Left to the builder

- Exact websocket message schemas and REST paths.
- How HubBridge enumerates hubs/topics (StreamMonitor in
  `pytweezer/GUI/streammonitor.py` shows how the GUI does it).
- Image encoding details beyond JPEG at quality 85.
- Where the applet catalogue lives in Properties and how instances are named.
- Tests: follow `write-tests`; at minimum the auth middleware and the bridges'
  rate-limiting/latest-only behaviour.

## Docs and skills

- New skill `pytweezer-web` (scope: the web app's structure, adding a web
  view, the auth rule, `tailscale serve` setup). Proposed, to be created with
  the code.
- `pytweezer-architecture`: one line on the Web server entry (minor edit).
