// Every stream on the hubs with its rate and newest header, and the log feed.
import { liveSocket } from "./net.js";

const banner = document.getElementById("streams-banner");
const filter = document.getElementById("streams-filter");
const streamList = document.getElementById("streams-list");
const levelSelect = document.getElementById("logs-level");
const logList = document.getElementById("logs-list");
const views = { streams: document.getElementById("streams-view"), logs: document.getElementById("logs-view") };

const LOGS_KEPT = 200;
const LEVELS = { DEBUG: 10, INFO: 20, WARNING: 30, ERROR: 40, CRITICAL: 50 };
const LEVEL_COLOUR = { WARNING: "#f5a623", ERROR: "#e74c3c", CRITICAL: "#e74c3c" };
const QUIET_AFTER_S = 30;

let socket = null;
let streams = [];
let logs = [];
const expanded = new Set();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function ago(seconds) {
  if (seconds < 60) return `${Math.round(seconds)} s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  return `${Math.round(seconds / 3600)} h ago`;
}

function fieldList(fields) {
  const list = el("dl");
  for (const [key, value] of Object.entries(fields)) list.append(el("dt", null, key), el("dd", null, String(value)));
  return list;
}

function renderStreams() {
  const wanted = filter.value.trim().toLowerCase();
  const now = Date.now() / 1000;
  const byHub = new Map();
  for (const stream of streams) {
    if (wanted && !stream.name.toLowerCase().includes(wanted)) continue;
    if (!byHub.has(stream.hub)) byHub.set(stream.hub, []);
    byHub.get(stream.hub).push(stream);
  }
  if (!byHub.size) {
    streamList.replaceChildren(el("p", "empty", streams.length ? "No stream matches." : "No messages on the hubs yet."));
    return;
  }
  const groups = [...byHub].map(([hub, items]) => {
    const group = el("div", "pc");
    group.append(el("h2", null, `${hub} hub`));
    for (const stream of items) {
      const key = `${stream.hub}/${stream.name}`;
      const row = el("details", "stream");
      row.open = expanded.has(key);
      row.addEventListener("toggle", () => (row.open ? expanded.add(key) : expanded.delete(key)));
      const summary = el("summary");
      const age = now - stream.last_seen;
      const rate = age > QUIET_AFTER_S ? ago(age) : `${stream.rate_hz} Hz`;
      summary.append(el("span", "name", stream.name), el("span", age > QUIET_AFTER_S ? "muted small" : "small", rate));
      row.append(summary, fieldList(stream.header));
      group.append(row);
    }
    return group;
  });
  streamList.replaceChildren(...groups);
}

function renderLogs() {
  const minimum = LEVELS[levelSelect.value] ?? 0;
  const shown = logs.filter((record) => (LEVELS[record.level] ?? 20) >= minimum);
  if (!shown.length) {
    logList.replaceChildren(el("p", "empty", logs.length ? "Nothing at this level." : "No log records yet."));
    return;
  }
  logList.replaceChildren(...shown.slice().reverse().map((record) => {
    const row = el("details", "log");
    const summary = el("summary");
    const level = el("span", "level", record.level);
    level.style.color = LEVEL_COLOUR[record.level] ?? "var(--muted)";
    const time = (record.timestamp || "").slice(11, 19);
    summary.append(el("span", "muted small", time), level, el("span", "message", record.message));
    row.append(summary, el("div", "muted small", `${record.host ?? ""} · ${record.logger ?? record.module ?? ""}`));
    if (record.exception) row.append(el("pre", "exception", record.exception));
    return row;
  }));
}

function show(view) {
  for (const [name, node] of Object.entries(views)) node.hidden = name !== view;
  for (const button of document.querySelectorAll("#streams .segment button")) {
    button.classList.toggle("on", button.dataset.view === view);
  }
  try { localStorage.setItem("streams.view", view); } catch {}
}

for (const button of document.querySelectorAll("#streams .segment button")) {
  button.addEventListener("click", () => show(button.dataset.view));
}
filter.addEventListener("input", renderStreams);
levelSelect.addEventListener("change", renderLogs);
let savedView = null;
try { savedView = localStorage.getItem("streams.view"); } catch {}
show(savedView in views ? savedView : "streams");

export const streamsPage = {
  start() {
    logs = [];
    socket = liveSocket("ws/streams", {
      onOpen: () => { banner.hidden = true; logs = []; renderLogs(); },
      onMessage: (data) => {
        const update = JSON.parse(data);
        streams = update.streams;
        if (update.logs.length) {
          logs = logs.concat(update.logs).slice(-LOGS_KEPT);
          renderLogs();
        }
        renderStreams();
      },
      onClose: () => {
        banner.textContent = "Lost the connection to the web app. Reconnecting…";
        banner.hidden = false;
      },
    });
  },
  stop() {
    socket?.close();
    socket = null;
  },
};
