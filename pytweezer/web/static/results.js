// Finished runs, newest first; tap one for what it was and a plot of a scalar result.
import { scatterPlot } from "./plot.js";
import { command, toast } from "./net.js";
import { reviewSubmission } from "./review.js";

const listView = document.getElementById("results-list-view");
const runList = document.getElementById("results-runs");
const moreButton = document.getElementById("results-more");
const detailView = document.getElementById("results-detail-view");
const detail = document.getElementById("results-detail");
const STATUS_COLOUR = { completed: "#6b6c76", failed: "#e74c3c", crashed: "#e74c3c" };

let runs = [];
let openRid = null;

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

function when(iso) {
  if (!iso) return "";
  const moment = new Date(iso);
  return new Date().toDateString() === moment.toDateString()
    ? moment.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : moment.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

function runRow(task) {
  const row = el("button", "task run");
  const top = el("div", "task-title");
  top.append(el("span", "rid", String(task.rid)), el("span", "class-name", task.class_name), el("span", "when", when(task.t_end || task.t_start)));
  const status = el("div", "task-status");
  const dot = el("span", "dot");
  dot.style.background = STATUS_COLOUR[task.status] ?? "#f5a623";
  status.append(dot, el("span", null, task.status));
  if (task.points_total) status.append(el("span", "muted", `· ${task.points_done}/${task.points_total} points`));
  if (task.label) status.append(el("span", "muted", `· ${task.label}`));
  row.append(top, status);
  row.addEventListener("click", () => openRun(task));
  return row;
}

async function loadRuns(more = false) {
  const before = more && runs.length ? `?before=${runs[runs.length - 1].rid}` : "";
  try {
    const page = await getJson(`api/runs${before}`);
    runs = more ? runs.concat(page) : page;
    moreButton.hidden = page.length === 0;
    runList.replaceChildren(...(runs.length ? runs.map(runRow) : [el("p", "empty", "No finished runs yet.")]));
  } catch (error) {
    runList.replaceChildren(el("p", "error-text", error.message));
  }
}

function select(options, chosen) {
  const box = document.createElement("select");
  box.replaceChildren(...options.map((o) => new Option(o, o)));
  if (chosen && options.includes(chosen)) box.value = chosen;
  return box;
}

async function openRun(task) {
  openRid = task.rid;
  listView.hidden = true;
  detailView.hidden = false;
  window.scrollTo(0, 0);
  detail.replaceChildren(el("p", "muted", "Loading…"));
  let run;
  try {
    run = await getJson(`api/runs/${task.rid}`);
  } catch (error) {
    detail.replaceChildren(el("p", "error-text", error.message));
    return;
  }
  if (openRid !== task.rid) return;

  const head = el("div", "task");
  const top = el("div", "task-title");
  top.append(el("span", "rid", String(task.rid)), el("span", "class-name", task.class_name));
  head.append(top, el("div", "muted small", `${task.status} · ${when(task.t_start)} to ${when(task.t_end)} · ${task.submitter || "?"}`));
  if (task.label) head.append(el("div", "small", task.label));
  if (task.error) head.append(el("pre", "exception", task.error.trim()));
  const again = el("button", "action", "Resubmit");
  again.addEventListener("click", async () => {
    again.disabled = true;
    try {
      const summary = await getJson(`api/runs/${task.rid}/resubmission`);
      if (!(await reviewSubmission(`as RID ${task.rid} ran`, summary))) {
        again.disabled = false;
        return;
      }
      const { rid } = await command(`api/runs/${task.rid}/resubmit`);
      toast(`Queued as RID ${rid}`);
    } catch (error) {
      toast(error.message, { error: true });
    }
    again.disabled = false;
  });
  const headActions = el("div", "actions");
  headActions.append(again);
  head.append(headActions);

  const plotBox = el("div", "plot-box");
  const children = [head];
  if (run.scalars.length) {
    let remembered = null;
    try { remembered = localStorage.getItem(`results.y.${task.class_name}`); } catch {}
    const ySelect = select(run.scalars, remembered);
    const xSelect = select(run.axes, run.axes[0]);
    const controls = el("div", "controls");
    controls.append(ySelect, el("span", "muted", "vs"), xSelect);
    const draw = async () => {
      try { localStorage.setItem(`results.y.${task.class_name}`, ySelect.value); } catch {}
      plotBox.replaceChildren(el("p", "muted small", "Loading…"));
      try {
        const curve = await getJson(`api/runs/${task.rid}/curve?y=${encodeURIComponent(ySelect.value)}&x=${encodeURIComponent(xSelect.value)}`);
        const unit = (u) => (u ? ` (${u})` : "");
        plotBox.replaceChildren(scatterPlot({
          x: curve.x, y: curve.mean, error: curve.sem, xLabels: curve.x_labels,
          xLabel: xSelect.value + unit(curve.x_unit), yLabel: ySelect.value + unit(curve.y_unit),
        }));
      } catch (error) {
        plotBox.replaceChildren(el("p", "error-text", error.message));
      }
    };
    ySelect.addEventListener("change", draw);
    xSelect.addEventListener("change", draw);
    children.push(controls, plotBox);
    draw();
  } else {
    children.push(el("p", "muted small", "No scalar results to plot."));
  }
  const about = el("details");
  about.append(el("summary", null, "Arguments, scan and results"), el("pre", "description", run.description));
  children.push(about);
  if (run.grafana) {
    const link = el("a", "grafana", "Open in Grafana");
    link.href = run.grafana;
    link.target = "_blank";
    link.rel = "noopener";
    children.push(link);
  }
  detail.replaceChildren(...children);
}

document.getElementById("results-back").addEventListener("click", () => {
  openRid = null;
  detailView.hidden = true;
  listView.hidden = false;
});
moreButton.addEventListener("click", () => loadRuns(true).catch((e) => toast(e.message, { error: true })));

export const resultsPage = {
  start() {
    if (detailView.hidden) loadRuns();
  },
  stop() {},
};
