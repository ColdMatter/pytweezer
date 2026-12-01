// Optimisers, as the desktop Optimisers tab shows them: each one's state; tap one
// for its last run's plots and proposals, to accept them, or to run it again.
import { command, toast } from "./net.js";
import { PALETTE, plot } from "./plot.js";
import { reviewSubmission } from "./review.js";

const listView = document.getElementById("optimisers-list-view");
const list = document.getElementById("optimisers-list");
const detailView = document.getElementById("optimisers-detail-view");
const detail = document.getElementById("optimisers-detail");
const POLL_MS = 2000;
// Same traffic lights as the desktop tab.
const STATE_COLOUR = {
  running: "#2ecc71",
  queued: "#6b6c76",
  "never run": "#6b6c76",
  accepted: "#6b6c76",
  "not accepted": "#f5a623",
  partial: "#f5a623",
  failed: "#e74c3c",
};
const ROLE_STYLE = {
  shots: { colour: "#9aa0b4", markers: true, line: false },
  line: { colour: "#9aa0b4", markers: false, line: true },
  chosen: { colour: PALETTE[0], markers: true, line: false, radius: 5 },
};

let open = null; // {module, class_name} shown in detail
let pollTimer = null;
const ticks = new Map(); // key -> ticked, kept while the same run is shown
let ticksRid = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function getJson(path) {
  const response = await fetch(path);
  const reply = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(reply.detail ?? response.statusText);
  return reply;
}

function query(o) {
  return `module=${encodeURIComponent(o.module)}&class_name=${encodeURIComponent(o.class_name)}`;
}

function discarded() {
  try { return JSON.parse(localStorage.getItem("optimisers.discarded") || "[]"); } catch { return []; }
}
function discard(rid) {
  const kept = discarded().filter((r) => r !== rid).concat([rid]).slice(-200);
  try { localStorage.setItem("optimisers.discarded", JSON.stringify(kept)); } catch {}
}

function stateLine(state) {
  const line = el("div", "task-status");
  const dot = el("span", "dot");
  dot.style.background = STATE_COLOUR[state.state] ?? "#6b6c76";
  line.append(dot, el("span", null, state.text));
  if (state.rid !== null) line.append(el("span", "muted", `· RID ${state.rid}`));
  return line;
}

async function showList() {
  try {
    const rows = await getJson("api/optimisers");
    list.replaceChildren(...(rows.length ? rows.map((row) => {
      const card = el("button", "task run");
      const top = el("div", "task-title");
      top.append(el("span", "class-name", row.class_name), el("span", "tag", row.kind));
      card.append(top, stateLine(row));
      card.addEventListener("click", () => openOptimiser(row));
      return card;
    }) : [el("p", "empty", "The Experiment Manager lists no optimisers.")]));
  } catch (error) {
    list.replaceChildren(el("p", "error-text", error.message));
  }
}

function plotBox(p) {
  const box = el("div", "plot-box");
  box.append(el("div", "plot-title", p.title));
  const curves = p.curves.map((c) => ({ ...c, ...ROLE_STYLE[c.role] }));
  box.append(plot({ curves, xLabel: p.x_label, yLabel: p.y_label, vline: p.vline, empty: "No points measured yet" }));
  return box;
}

function format(value) {
  if (value === null || value === undefined) return "—";
  if (Array.isArray(value)) return `array (${value.length})`;
  if (typeof value === "number") return String(Number(value.toPrecision(6)));
  return String(value);
}

function proposalsBox(page) {
  const shown = page.shown;
  const box = el("div", "task");
  box.append(el("h3", "section-title", `Proposals from RID ${shown.rid}`));
  const proposals = shown.proposals;
  if (!proposals.acceptable) {
    const why = shown.status === "running" || shown.status === "paused"
      ? "Proposals come when the run finishes." : "This run proposes nothing.";
    box.append(el("p", "muted small", why));
    return box;
  }
  if (shown.accepted) box.append(el("p", "muted small", "Accepted already; accepting again logs it again."));
  if (ticksRid !== shown.rid) { ticks.clear(); ticksRid = shown.rid; }
  const table = el("div", "proposals");
  for (const row of proposals.rows) {
    const line = el("label", "proposal");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = proposals.together || (ticks.get(row.key) ?? true);
    box.disabled = proposals.together;
    box.addEventListener("change", () => ticks.set(row.key, box.checked));
    const unit = row.unit ? ` ${row.unit}` : "";
    const values = el("span", "proposal-values");
    values.append(el("span", "muted", row.saved ? format(row.current) + unit : "not saved"),
      el("span", "muted", " → "), el("strong", null, format(row.new) + unit));
    line.append(box, el("span", "proposal-key", row.key), values);
    table.append(line);
  }
  box.append(table);
  if (proposals.together) box.append(el("p", "muted small", "A fit's values are saved together."));
  const actions = el("div", "actions");
  const accept = el("button", "primary", "Accept");
  accept.addEventListener("click", async () => {
    const keys = proposals.rows.filter((r) => proposals.together || (ticks.get(r.key) ?? true)).map((r) => r.key);
    if (!keys.length) { toast("Tick something to accept.", { error: true }); return; }
    if (!confirm(`Save ${keys.length} value${keys.length === 1 ? "" : "s"} from RID ${shown.rid} for the whole lab?`)) return;
    accept.disabled = true;
    try {
      const result = await command("api/optimisers/accept", { ...open, rid: shown.rid, keys });
      toast(result.text, { error: result.state === "error" });
      refreshDetail();
    } catch (error) {
      toast(error.message, { error: true });
      accept.disabled = false;
    }
  });
  const hide = el("button", "action", "Discard");
  hide.title = "Hide these proposals on this phone; nothing is saved or deleted";
  hide.addEventListener("click", () => { discard(shown.rid); refreshDetail(); });
  actions.append(hide, accept);
  box.append(actions);
  return box;
}

function runBox(page, recipes) {
  const box = el("div", "task");
  box.append(el("h3", "section-title", "Run"));
  const actions = el("div", "actions");
  const again = el("button", "action", "Last run's settings");
  again.addEventListener("click", async () => {
    try {
      const summary = await getJson(`api/last-request?experiment=${encodeURIComponent(open.module)}&class_name=${encodeURIComponent(open.class_name)}`);
      if (!(await reviewSubmission("as it last ran", { ...summary, points: "set by the optimiser", repetitions: 1 }))) return;
      const { rid } = await command("api/last-request/submit", { experiment: open.module, class_name: open.class_name });
      toast(`Queued as RID ${rid}`);
      refreshDetail();
    } catch (error) { toast(error.message, { error: true }); }
  });
  const defaults = el("button", "action", "Defaults");
  defaults.addEventListener("click", async () => {
    const summary = { class_name: open.class_name, points: "set by the optimiser", repetitions: 1, defaults: true };
    if (!(await reviewSubmission("defaults", summary))) return;
    try {
      const { rid } = await command("api/experiments/submit", { experiment: open.module, class_name: open.class_name });
      toast(`Queued as RID ${rid}`);
      refreshDetail();
    } catch (error) { toast(error.message, { error: true }); }
  });
  actions.append(again, defaults);
  box.append(actions);
  for (const recipe of recipes) {
    const button = el("button", "recipe");
    button.append(el("span", null, recipe.name));
    if (recipe.label) button.append(el("span", "muted small", recipe.label));
    button.addEventListener("click", async () => {
      if (!(await reviewSubmission(`preset "${recipe.name}"`, { ...recipe, points: "set by the optimiser", repetitions: 1 }))) return;
      try {
        const { rid } = await command("api/recipes/submit", { experiment: recipe.experiment, class_name: recipe.class_name, name: recipe.name });
        toast(`Queued as RID ${rid}`);
        refreshDetail();
      } catch (error) { toast(error.message, { error: true }); }
    });
    box.append(button);
  }
  return box;
}

async function refreshDetail() {
  if (!open) return;
  const showing = open;
  let page, recipes;
  try {
    [page, recipes] = await Promise.all([
      getJson(`api/optimisers/detail?${query(showing)}`),
      getJson("api/recipes").catch(() => []),
    ]);
  } catch (error) {
    detail.replaceChildren(el("p", "error-text", error.message));
    return;
  }
  if (open !== showing) return;
  const head = el("div", "task");
  const top = el("div", "task-title");
  top.append(el("span", "class-name", page.class_name), el("span", "tag", page.kind));
  head.append(top, stateLine(page.latest));
  if (page.doc) head.append(el("p", "muted small", page.doc));
  if (page.applying) {
    const note = el("p", page.applying.state === "error" ? "error-text" : "small", page.applying.text);
    head.append(note);
  }
  if (page.live_rid !== null) {
    const actions = el("div", "actions");
    const stop = el("button", "action danger", "Terminate");
    stop.addEventListener("click", async () => {
      if (!confirm(`Terminate RID ${page.live_rid} after its current point?`)) return;
      try { await command(`api/tasks/${page.live_rid}/terminate`); toast(`Terminate: RID ${page.live_rid}`); }
      catch (error) { toast(error.message, { error: true }); }
    });
    actions.append(stop);
    head.append(actions);
  }
  const children = [head];
  const shown = page.shown;
  if (shown?.error) {
    children.push(el("p", "error-text", `RID ${shown.rid}'s file can't be read: ${shown.error}`));
  } else if (shown) {
    if (page.kind === "fit") children.push(el("p", "muted small", "The fit's image is shown on the desktop Optimisers tab."));
    children.push(...shown.plots.map(plotBox));
    if (!discarded().includes(shown.rid)) children.push(proposalsBox(page));
    else children.push(el("p", "muted small", `RID ${shown.rid}'s proposals are discarded on this phone.`));
  }
  const mine = recipes.filter((r) => r.experiment === page.module && r.class_name === page.class_name);
  children.push(runBox(page, mine));
  detail.replaceChildren(...children);
  clearTimeout(pollTimer);
  if (page.live_rid !== null || page.applying?.state === "busy") pollTimer = setTimeout(refreshDetail, POLL_MS);
}

function openOptimiser(row) {
  open = { module: row.module, class_name: row.class_name };
  listView.hidden = true;
  detailView.hidden = false;
  window.scrollTo(0, 0);
  detail.replaceChildren(el("p", "muted", "Loading…"));
  refreshDetail();
}

document.getElementById("optimisers-back").addEventListener("click", () => {
  open = null;
  clearTimeout(pollTimer);
  detailView.hidden = true;
  listView.hidden = false;
  showList();
});

export const optimisersPage = {
  start() {
    if (open) refreshDetail();
    else showList();
  },
  stop() {
    clearTimeout(pollTimer);
  },
};
