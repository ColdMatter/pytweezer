// The Experiment Manager's queue: running tasks with their controls, waiting
// tasks, recently finished ones, and submitting a saved recipe.
import { command, liveSocket, toast } from "./net.js";
import { reviewSubmission } from "./review.js";

const banner = document.getElementById("queue-banner");
const summary = document.getElementById("queue-summary");
const running = document.getElementById("queue-running");
const waiting = document.getElementById("queue-waiting");
const finished = document.getElementById("queue-finished");
const recipeDialog = document.getElementById("recipe-dialog");
const recipeList = document.getElementById("recipe-list");
let socket = null;

// Same traffic lights as the Experiments tab (queue_view._STATUS_STATE).
const STATUS_COLOUR = {
  running: "#2ecc71",
  paused: "#f5a623",
  terminated: "#f5a623",
  interrupted: "#f5a623",
  aborted: "#f5a623",
  queued: "#6b6c76",
  held: "#6b6c76",
  completed: "#6b6c76",
  failed: "#e74c3c",
  crashed: "#e74c3c",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function title(task) {
  const box = el("div", "task-title");
  box.append(el("span", "rid", String(task.rid)), el("span", "class-name", task.class_name));
  if (task.pipeline && task.pipeline !== "main") box.append(el("span", "tag", task.pipeline));
  return box;
}

function statusText(task) {
  if (task.waiting_for && Object.keys(task.waiting_for).length) {
    const devices = Object.entries(task.waiting_for).map(([device, rid]) => `${device} (RID ${rid})`);
    return `waiting for ${devices.join(", ")}`;
  }
  const alreadyDone = task.requested === "pause" && task.status === "paused";
  if (task.requested && !alreadyDone && ["running", "paused"].includes(task.status)) {
    return `${task.status}, ${task.requested} requested`;
  }
  return task.status;
}

function statusLine(task) {
  const line = el("div", "task-status");
  const dot = el("span", "dot");
  dot.style.background = STATUS_COLOUR[task.status] ?? "#6b6c76";
  line.append(dot, el("span", null, statusText(task)));
  if (task.label) line.append(el("span", "muted", `· ${task.label}`));
  return line;
}

function shortTime(iso) {
  if (!iso) return "";
  const when = new Date(iso);
  const today = new Date().toDateString() === when.toDateString();
  return today
    ? when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : when.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

function actionButton(task, action, text, { danger = false, confirmText = null } = {}) {
  const button = el("button", danger ? "action danger" : "action", text);
  button.addEventListener("click", async () => {
    if (confirmText && !confirm(confirmText)) return;
    button.disabled = true;
    try {
      await command(`api/tasks/${task.rid}/${action}`);
      toast(`${text}: RID ${task.rid}`);
    } catch (error) {
      toast(error.message, { error: true });
      button.disabled = false;
    }
  });
  return button;
}

function runningCard(task) {
  const card = el("div", "task");
  card.append(title(task), statusLine(task));
  if (task.points_total) {
    const bar = el("div", "progress");
    const fill = el("div", "fill");
    fill.style.width = `${(100 * task.points_done) / task.points_total}%`;
    bar.append(fill);
    card.append(bar, el("div", "muted small", `${task.points_done} of ${task.points_total} points`));
  } else {
    card.append(el("div", "muted small", `${task.points_done} points`));
  }
  const actions = el("div", "actions");
  if (task.status === "paused" || task.requested === "pause") {
    actions.append(actionButton(task, "resume", "Resume"));
  } else {
    actions.append(actionButton(task, "pause", "Pause"));
  }
  if (task.requested !== "terminate") {
    actions.append(actionButton(task, "terminate", "Terminate", {
      confirmText: `Terminate RID ${task.rid} after its current point?`,
    }));
  }
  actions.append(actionButton(task, "abort", "Abort", {
    danger: true,
    confirmText: `Abort RID ${task.rid} now? Its current point is lost.`,
  }));
  card.append(actions);
  return card;
}

function waitingRow(task) {
  const row = el("div", "task");
  row.append(title(task), statusLine(task));
  const actions = el("div", "actions");
  if (task.status === "held") actions.append(actionButton(task, "release", "Release"));
  else actions.append(actionButton(task, "hold", "Hold"));
  actions.append(actionButton(task, "delete", "Cancel", {
    danger: true,
    confirmText: `Remove RID ${task.rid} from the queue?`,
  }));
  row.append(actions);
  return row;
}

function finishedRow(task) {
  const row = el("div", "task compact");
  const top = title(task);
  top.append(el("span", "when", shortTime(task.t_end || task.t_start)));
  row.append(top, statusLine(task));
  if (task.error) {
    const lines = task.error.trim().split("\n");
    row.append(el("div", "error-text", lines[lines.length - 1]));
  }
  return row;
}

function section(container, heading, tasks, render, emptyText) {
  const children = [el("h2", null, heading)];
  if (tasks.length) children.push(...tasks.map(render));
  else children.push(el("p", "muted small", emptyText));
  container.replaceChildren(...children);
}

function render(state) {
  if (!state.connected) banner.textContent = "Not connected to the Experiment Manager yet.";
  else if (state.stale) banner.textContent = "The Experiment Manager has gone quiet: this may be out of date.";
  banner.hidden = state.connected && !state.stale;
  if (!state.connected) return;

  const run = [...state.running].sort((a, b) => a.rid - b.rid);
  summary.textContent = [
    run.length ? `${run.length} running` : "Nothing running",
    state.queue.length ? `${state.queue.length} waiting` : "nothing waiting",
  ].join(", ");
  section(running, "Running", run, runningCard, "Nothing running.");
  section(waiting, "Waiting", state.queue, waitingRow, "Nothing waiting.");
  section(finished, "Recently finished", state.history, finishedRow, "Nothing yet.");
}

async function getJson(path) {
  const response = await fetch(path);
  const reply = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(reply.detail ?? response.statusText);
  return reply;
}

function choiceButton(title, subtitle, onClick) {
  const button = el("button", "recipe");
  button.append(el("span", null, title));
  if (subtitle) button.append(el("span", "muted small", subtitle));
  button.addEventListener("click", onClick);
  return button;
}

// Every experiment class, each with "Defaults" first and then its saved recipes.
async function openRecipes() {
  recipeList.replaceChildren(el("p", "muted", "Loading…"));
  recipeDialog.showModal();
  let recipes, experiments;
  try {
    [recipes, experiments] = await Promise.all([getJson("api/recipes"), getJson("api/experiments")]);
  } catch (error) {
    recipeList.replaceChildren(el("p", "error-text", error.message));
    return;
  }
  const groups = experiments.map((experiment) => {
    const group = el("div", "recipe-group");
    const heading = el("div", "recipe-heading");
    const defaults = el("button", "action small", "Defaults");
    defaults.title = "Run with every argument at its default";
    defaults.addEventListener("click", () => submitDefaults(experiment));
    heading.append(el("h3", null, experiment.class_name), defaults);
    group.append(heading);
    for (const recipe of recipes.filter((r) => r.experiment === experiment.experiment && r.class_name === experiment.class_name)) {
      group.append(choiceButton(recipe.name, recipe.label, () => submit(recipe)));
    }
    return group;
  });
  recipeList.replaceChildren(...(groups.length ? groups : [el("p", "muted", "The Experiment Manager lists no experiments.")]));
}

async function submitDefaults(experiment) {
  const summary = { class_name: experiment.class_name, points: 1, repetitions: 1, defaults: true };
  if (!(await reviewSubmission("defaults", summary))) return;
  try {
    const { rid } = await command("api/experiments/submit", {
      experiment: experiment.experiment,
      class_name: experiment.class_name,
    });
    recipeDialog.close();
    toast(`Queued as RID ${rid}`);
  } catch (error) {
    toast(error.message, { error: true });
  }
}

async function submit(recipe) {
  if (!(await reviewSubmission(`recipe "${recipe.name}"`, recipe))) return;
  try {
    const { rid } = await command("api/recipes/submit", {
      experiment: recipe.experiment,
      class_name: recipe.class_name,
      name: recipe.name,
    });
    recipeDialog.close();
    toast(`Queued as RID ${rid}`);
  } catch (error) {
    toast(error.message, { error: true });
  }
}

document.getElementById("queue-submit").addEventListener("click", openRecipes);
document.getElementById("recipe-close").addEventListener("click", () => recipeDialog.close());

export const queuePage = {
  start() {
    socket = liveSocket("ws/queue", {
      onMessage: (data) => render(JSON.parse(data)),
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
