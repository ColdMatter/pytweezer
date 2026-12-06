# Web dashboard — design

## Intent

Let people run and monitor experiments from a browser on any PC, with nothing
installed, so that only the PCs that run devices need pytweezer. The phone web
app (`2026-12-01-phone-web-app-design.md`) already does most of this: Queue,
Submit, Results, Optimisers, Status, Streams, Image Monitor and Live Plot. This
design grows it into a dashboard that is as good on a desktop monitor as on a
phone, with any number of applets arranged on named dashboards.

## Goals

- **Dashboards**: named, saved tabs of applets (e.g. "Rb loading", "CaF
  overnight") laid out like the desktop GUI's docks. Anyone can add,
  configure, split, tab together and resize applets; everyone sees the same
  dashboard.
- **Any number of applets of a fixed set of types**, each pointed at whatever
  streams it is set to: Image Monitor and Live Plot to start, more types
  ported one at a time (see Open questions).
- **Desktop layouts** for the existing pages: they are laid out for a ~400 px
  phone today.
- **Saved parameters**: a read-only page, with current values and history.
- **Results-tab analyses** on the web Results page (tweezer histogram, cloud
  fit and temperature, trap frequency, trap lifetime, CaF tweezer sites).

## Non-goals

- **Applets written by users for the web.** The applet types are framework
  code (Python on the server plus a JS view each); a new type is a framework
  change. Considered and dropped: a Python `WebApplet` class whose
  `figure()` one generic renderer draws, and Plotly figures (~3.5 MB of JS).
- **Retiring the Qt applets or the Applet Launcher.** Desktop applets stay as
  they are; a web type is a separate port, made when someone wants that
  viewer on the web.
- Starting/stopping devices, servers and loggers, NI Cards, Properties, the
  Analysis Manager: operator work on the lab PCs, which keep the desktop GUI.
- Editing saved parameters from the web, until there is a decision on access
  levels.
- A second access level.

## Anti-goals

- **Never write Properties.** Dashboards are the web's own; desktop applet
  windows, their list and their settings are untouched.
- **No extra load on the lab.** The hubs are still subscribed once
  (`HubFeed`, `ImageFeed`), however many panels or browsers there are; every
  panel reads in-process state the feeds keep.
- No Node toolchain, no frontend build step, no JS layout library.

## What this rests on

- `HubFeed` already subscribes to every stream on the Data, Command and
  Message hubs and hands each Data message to `on_data`; `ImageFeed` keeps the
  newest frame of every image stream. Panels need no new subscriptions.
- `LivePlot` (`web/liveplot.py`) is one instance whose settings live in
  `configuration/web_live_plot.json`; histories are kept server-side from web
  app start. It becomes a per-instance class with little change.
- The Image Monitor keeps its settings in each phone's `localStorage`;
  `/ws/image` already takes the stream, colour map and levels from the page.
- `experiment/client.py` already reads saved parameters and their history
  (`saved_parameters()`, `saved_parameter_history()`).
- Results analyses are computed on PH-BEAST by the Results Analysis server
  and returned as Qt-free dataclasses over `experiment/wire.py`;
  `analyses/default/analyser.py` provides `RemoteAnalyser`. The web server can
  ask it exactly as a GUI does.
- `pytweezer.web.server` imports PyQt6 today, through
  `servers/device_status.py` (it holds the Qt `DeviceStatusClient` next to
  `SERVER_NAME`). Moving `DeviceStatusClient` under `GUI/` restores the
  "no Qt imports" rule (shared with the slim-install spec).

## Design

### Dashboards

- Stored in `configuration/web_dashboards.json` on PH-BEAST (gitignored, like
  `web_live_plot.json`, which it replaces):
  `{"version": n, "dashboards": {name: {"panels": {id: {"type",
  "settings"}}, "layout": <tree, see Layout>}}}`.
- Panel settings are validated by the type's pydantic model. Saving checks
  `version`: a save from a page that read an older version is refused (409)
  and the page reloads the dashboard, so two people editing never silently
  overwrite each other.
- Migration: `web_live_plot.json`, if present, becomes a dashboard "Live
  Plot" with one Live Plot panel; a phone's Image Monitor settings in
  `localStorage` are dropped.

### Applet instances on the server

- Each panel is one server-side instance of its type, created when the web
  app starts or the panel is added, and removed with the panel. Stateful
  types (Live Plot) keep their histories from web-app start, so a dashboard
  opened at 2 am shows the night so far; instances run whether or not anyone
  is watching, bounded by their `history` settings.
- A dispatcher passes `HubFeed`'s Data messages and `QueueFeed`'s held
  points to the instances that want them (Live Plot's existing
  `on_data`/`on_points`). Image types read `ImageFeed.latest()`.
- One websocket per panel (`ws/panels/{dashboard}/{id}`), using
  `_push_changes`; the existing payload rules hold: JPEG frames at most
  2 frames/s, curves thinned to 600 points, `None` for NaN.

### Applet types

- **Image Monitor**: stream, colour map and levels saved with the panel;
  a viewer can still drag levels for themselves, unsaved.
- **Live Plot**: as today, per panel.
- Further types: see Open questions. Each is a pydantic settings model plus
  server state in `pytweezer/web/applets/<type>.py`, and a view module in
  `static/applets/<type>.js` exporting `{ mount(element, settings), update(message), unmount() }`.
  Logic the desktop viewer also needs moves to the framework, as
  `ResultHistory` did.

### Layout: tabs with split panes, like the desktop docks

- **Each dashboard is a tab.** The Dashboards page has a tab bar of
  dashboards; the sidebar's "Image Monitor" and "Live Plot" entries become
  one "Dashboards" entry.
- **Inside a dashboard, regions split side by side or stacked**, with
  draggable dividers, and a region can hold several applets as tabs, as
  desktop docks tabify. The layout is a tree saved with the dashboard: a
  split node is `{"split": "row" | "column", "sizes": [...], "children":
  [...]}`, a region is `{"tabs": [panel ids], "active": id}`.
- **Rearranging** happens in an "Edit" mode, so a stray drag can't change a
  shared dashboard: drag an applet's tab onto a region's edge to split it,
  onto another region's tab bar to tab it there; drag dividers to resize.
  Divider positions are saved as fractions, so a dashboard fits any screen.
- **Only visible applets stream**: an applet in a background tab closes its
  websocket (its server-side instance keeps running).
- **Below 900 px wide** regions stack full height in tree order; tabs within a
  region stay tabs; no editing.
- Hand-written in plain JS, like the rest of the page (no build step).

### Desktop layouts for the existing pages

From 1200 px wide: Queue as a table with columns; Results as a list beside the
selected run; Submit's form in two columns; Optimisers as a list beside the
selected optimiser. Phone layouts unchanged.

### Saved parameters

A page listing every saved parameter: name, value in display units, unit, when
and by whom it last changed; tap for its history as a plot and a table. Read
only.

### Results analyses

- The Results page gets the analysis selector and the per-analysis controls
  the desktop has (e.g. Image, Shots from, Camera, Detection step).
- The server asks `RemoteAnalyser` in a thread, with at most one request in
  flight per viewer and the desktop's throttle while a run is in progress.
- One JS view per kind of drawing in `pytweezer/GUI/views/`: histogram, image
  with overlays, line plot, tweezer loading.

## Decided by twalker

- Only specific, framework-written applet types on the web; any number of
  instances of each.
- Dashboards are named and shared, saved on the server.
- Qt applets stay; web types are ported on demand.
- One access level, as today.
- Layout: tabs with split panes, like the desktop docks (not a grid, one
  applet per tab, or separate browser windows).
- Saved parameters view-only on the web for now.

## Claude's calls (correct if wrong)

- Image levels saved with the panel; a viewer's own drag is unsaved.
- Dashboard edits guarded by a version number rather than per-panel locking.
- Image frame rate stays at most 2 frames/s, on desktop too.
- Phones show the same dashboards, regions stacked; no separate phone
  dashboards.

## Open questions

- **Which applet types first, after Image Monitor and Live Plot?** Desktop
  viewers that could be ported: Scalar History, ROI Monitor, Tweezer Loading,
  Tweezer Monitor, CaF Tweezer Monitor, Background Monitor, Image Plot
  Monitor, Stacked Plotter, SLM Monitor, Tweezer Layout; the Camera applet
  drives its camera, so on the web it would be view-only or left out. Also
  worth considering: small Queue (running task progress) and Status (what's
  down) panels, which reuse existing feeds.

## Build order

1. `DeviceStatusClient` out of `servers/device_status.py`.
2. Dashboards: file, API, tabbed split layout; Image Monitor and Live Plot as
   per-panel types; migration from `web_live_plot.json`.
3. Desktop layouts for Queue, Results, Submit, Optimisers.
4. Saved-parameters page.
5. Further applet types, one per change, in the order agreed.
6. Results analyses on the web Results page.

## Docs and skills

- `pytweezer-web` skill: dashboards, adding an applet type, the panel
  websocket and the layout (significant change: to be agreed with the code).
- `add-applet` skill: one line saying web applet types are separate and where
  they live (minor).
