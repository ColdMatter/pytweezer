// Submitting an experiment with its arguments, as the desktop Experiments tab's
// form does: pick a class, start from its defaults, last submission or a recipe,
// edit arguments (in display units), scan any scannable one, set the queue
// options, then review and queue it.
import { command, toast } from "./net.js";
import { reviewSubmission } from "./review.js";

const classSelect = document.getElementById("submit-class");
const doc = document.getElementById("submit-doc");
const startDefaults = document.getElementById("submit-defaults");
const startLast = document.getElementById("submit-last");
const recipeSelect = document.getElementById("submit-recipe");
const argsBox = document.getElementById("submit-args");
const repetitions = document.getElementById("submit-repetitions");
const order = document.getElementById("submit-order");
const repeatBy = document.getElementById("submit-repeat");
const pointCount = document.getElementById("submit-points");
const priority = document.getElementById("submit-priority");
const pipeline = document.getElementById("submit-pipeline");
const pipelines = document.getElementById("submit-pipelines");
const label = document.getElementById("submit-label");
const startAt = document.getElementById("submit-start-at");
const submitButton = document.getElementById("submit-go");
const errorLine = document.getElementById("submit-error");

let form = null; // {experiment, class_name, schema, saved, last, rows: {name: row}}
let loading = 0; // the newest chooseClass call; an older one's answer is dropped
let recipes = [];
let goTo = () => {};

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

function remember(key, value) { try { localStorage.setItem(`submit.${key}`, value); } catch {} }
function recall(key) { try { return localStorage.getItem(`submit.${key}`); } catch { return null; } }

const isNumeric = (schema) => schema.kind === "number" || schema.kind === "integer";
const scale = (schema) => (schema.kind === "number" && schema.scale) || 1;
const toDisplay = (schema, value) => (isNumeric(schema) && value !== null ? Number((value / scale(schema)).toPrecision(12)) : value);
// Rounded to 12 significant figures, so 40 µs is 4e-05 s, not 3.9999999999999996e-05.
const toSI = (schema, value) => (schema.kind === "number" ? Number((value * scale(schema)).toPrecision(12)) : value);

function input(type, attributes = {}) {
  const node = document.createElement("input");
  node.type = type;
  for (const [key, value] of Object.entries(attributes)) if (value !== null && value !== undefined) node[key] = value;
  return node;
}

// One argument's value editor; read() returns the SI value, null for "use saved", or throws.
function valueEditor(name, schema, saved) {
  const box = el("div", "arg-value");
  let read;
  if (isNumeric(schema)) {
    const integer = schema.kind === "integer";
    const field = input("number", {
      step: integer ? "1" : "any",
      inputMode: integer ? "numeric" : "decimal",
      min: schema.min !== null && schema.min !== undefined ? toDisplay(schema, schema.min) : null,
      max: schema.max !== null && schema.max !== undefined ? toDisplay(schema, schema.max) : null,
    });
    if (schema.saved) {
      const current = saved[schema.saved];
      field.placeholder = current ? `saved: ${toDisplay(schema, current.value)}` : "saved value";
    }
    box.append(field);
    if (schema.unit) box.append(el("span", "unit", schema.unit));
    read = () => {
      if (field.value.trim() === "") {
        if (schema.saved) return null;
        throw new Error(`${name} needs a value`);
      }
      const value = Number(field.value);
      if (!Number.isFinite(value)) throw new Error(`${name}: "${field.value}" is not a number`);
      if (integer && !Number.isInteger(value)) throw new Error(`${name} must be a whole number`);
      if (field.min !== "" && value < Number(field.min)) throw new Error(`${name} must be at least ${field.min}`);
      if (field.max !== "" && value > Number(field.max)) throw new Error(`${name} must be at most ${field.max}`);
      return toSI(schema, value);
    };
    return { box, read, set: (v) => { field.value = v === null || v === undefined ? "" : toDisplay(schema, v); } };
  }
  if (schema.kind === "bool") {
    const field = input("checkbox");
    box.append(field);
    return { box, read: () => field.checked, set: (v) => { field.checked = Boolean(v); } };
  }
  if (schema.kind === "choice") {
    const field = document.createElement("select");
    field.replaceChildren(...schema.options.map((o) => new Option(o, o)));
    box.append(field);
    return { box, read: () => field.value, set: (v) => { field.value = v; } };
  }
  const field = input("text");
  box.append(field);
  return { box, read: () => field.value, set: (v) => { field.value = v ?? ""; } };
}

function parseList(name, schema, text) {
  const parts = text.split(",").map((p) => p.trim()).filter((p) => p !== "");
  if (!parts.length) throw new Error(`${name}: give the values to scan, separated by commas`);
  return parts.map((part) => {
    if (isNumeric(schema)) {
      const value = Number(part);
      if (!Number.isFinite(value)) throw new Error(`${name}: "${part}" is not a number`);
      if (schema.kind === "integer" && !Number.isInteger(value)) throw new Error(`${name}: ${part} is not whole`);
      return toSI(schema, value);
    }
    if (schema.kind === "bool") return ["true", "1", "yes", "on"].includes(part.toLowerCase());
    if (schema.kind === "choice" && !schema.options.includes(part)) throw new Error(`${name}: "${part}" is not one of ${schema.options.join(", ")}`);
    return part;
  });
}

// One argument's scan editor: a range (numbers only) or a list; axis() returns the scan axis.
function scanEditor(name, schema) {
  const box = el("div", "arg-scan");
  const mode = document.createElement("select");
  const numeric = isNumeric(schema);
  mode.replaceChildren(...(numeric ? ["range", "list"] : ["list"]).map((m) => new Option(m, m)));
  const start = input("number", { step: "any", inputMode: "decimal", placeholder: "from" });
  const stop = input("number", { step: "any", inputMode: "decimal", placeholder: "to" });
  const steps = input("number", { step: "1", min: "1", inputMode: "numeric", value: "11" });
  const range = el("div", "scan-range");
  range.append(start, el("span", "muted", "to"), stop, el("span", "unit", schema.unit || ""), el("span", "muted", "n"), steps);
  const list = input("text", { placeholder: "comma-separated values" });
  box.append(mode, range, list);
  const show = () => { range.hidden = mode.value !== "range"; list.hidden = mode.value !== "list"; };
  mode.addEventListener("change", () => { show(); updateCount(); });
  for (const field of [start, stop, steps, list]) field.addEventListener("input", updateCount);
  show();
  const axis = () => {
    if (mode.value === "range") {
      if (start.value === "" || stop.value === "") throw new Error(`${name}: give the range to scan`);
      const n = Number(steps.value);
      if (!Number.isInteger(n) || n < 1) throw new Error(`${name}: the number of steps must be a whole number ≥ 1`);
      return { kind: "linear", argument: name, start: toSI(schema, Number(start.value)), stop: toSI(schema, Number(stop.value)), n };
    }
    return { kind: "list", argument: name, values: parseList(name, schema, list.value) };
  };
  const count = () => {
    if (mode.value === "range") return Math.max(0, Number(steps.value) || 0);
    try { return axis().values.length; } catch { return 0; }
  };
  const set = (a) => {
    if (a.kind === "linear" && numeric) {
      mode.value = "range";
      start.value = toDisplay(schema, a.start);
      stop.value = toDisplay(schema, a.stop);
      steps.value = a.n;
    } else {
      mode.value = "list";
      list.value = a.values.map((v) => toDisplay(schema, v)).join(", ");
    }
    show();
  };
  return { box, axis, count, set };
}

function argumentRow(name, schema, saved) {
  const row = el("div", "arg");
  const head = el("div", "arg-head");
  head.append(el("span", "arg-name", name));
  if (schema.saved) head.append(el("span", "tag", `saved: ${schema.saved}`));
  const value = valueEditor(name, schema, saved);
  const scan = schema.scannable ? scanEditor(name, schema) : null;
  let scanning = false;
  let setScanning = () => {};
  if (scan) {
    const toggle = el("button", "action small", "Scan");
    toggle.type = "button";
    toggle.addEventListener("click", () => setScanning(!scanning));
    head.append(toggle);
    setScanning = (on) => {
      scanning = on;
      toggle.classList.toggle("on", on);
      toggle.textContent = on ? "Scanning" : "Scan";
      value.box.hidden = on;
      scan.box.hidden = !on;
      updateCount();
    };
    scan.box.hidden = true;
  }
  row.append(head);
  if (schema.tooltip) row.append(el("div", "muted small", schema.tooltip));
  row.append(value.box);
  if (scan) row.append(scan.box);
  return {
    row,
    get scanning() { return scanning; },
    value,
    scan,
    load(v, axis) {
      value.set(v);
      if (scan) {
        if (axis) scan.set(axis);
        setScanning(Boolean(axis));
      }
    },
  };
}

function updateCount() {
  if (!form) return;
  let count = Math.max(1, Number(repetitions.value) || 1);
  for (const row of Object.values(form.rows)) if (row.scanning) count *= row.scan.count();
  pointCount.textContent = `${count} point${count === 1 ? "" : "s"}`;
}

// Fill the form from a request's {args, scan, priority, pipeline, label, due_time};
// arguments it doesn't name take their defaults.
function load(request) {
  const axes = Object.fromEntries((request?.scan?.axes ?? []).map((a) => [a.argument, a]));
  for (const [name, row] of Object.entries(form.rows)) {
    const schema = form.schema.arguments[name];
    const args = request?.args ?? {};
    const v = name in args ? args[name] : schema.default;
    row.load(v, axes[name]);
  }
  const scan = request?.scan ?? {};
  repetitions.value = scan.repetitions ?? 1;
  order.value = scan.order ?? "nested";
  repeatBy.value = scan.repeat ?? "point";
  priority.value = request?.priority ?? 0;
  pipeline.value = request?.pipeline ?? "main";
  label.value = request?.label ?? "";
  startAt.value = "";
  errorLine.textContent = "";
  updateCount();
}

function request() {
  const args = {};
  const axes = [];
  for (const [name, row] of Object.entries(form.rows)) {
    if (row.scanning) axes.push(row.scan.axis());
    else args[name] = row.value.read();
  }
  const reps = Number(repetitions.value);
  if (!Number.isInteger(reps) || reps < 1) throw new Error("Repetitions must be a whole number ≥ 1");
  const prio = Number(priority.value || 0);
  if (!Number.isInteger(prio)) throw new Error("Priority must be a whole number");
  return {
    experiment: form.experiment,
    class_name: form.class_name,
    args,
    scan: { axes, repetitions: reps, order: order.value, repeat: repeatBy.value },
    priority: prio,
    pipeline: pipeline.value.trim() || "main",
    label: label.value,
    due_time: startAt.value ? new Date(startAt.value).toISOString() : null,
  };
}

async function chooseClass(key) {
  if (!key) return;
  const [experiment, class_name] = key.split("|");
  remember("class", key);
  const call = ++loading;
  argsBox.replaceChildren(el("p", "muted", "Loading…"));
  let page;
  try {
    page = await getJson(`api/experiments/form?experiment=${encodeURIComponent(experiment)}&class_name=${encodeURIComponent(class_name)}`);
  } catch (error) {
    if (call === loading) argsBox.replaceChildren(el("p", "error-text", error.message));
    return;
  }
  if (call !== loading) return;
  form = { experiment, class_name, schema: page.schema, saved: page.saved, last: page.last, rows: {} };
  doc.textContent = (page.schema.doc || "").trim().split("\n\n")[0];
  pipelines.replaceChildren(...page.pipelines.map((p) => new Option(p, p)));
  startLast.disabled = !page.last;
  const mine = recipes.filter((r) => r.experiment === experiment && r.class_name === class_name);
  recipeSelect.replaceChildren(new Option(mine.length ? "Recipe…" : "No recipes", ""), ...mine.map((r, i) => new Option(r.name, String(i))));
  recipeSelect.disabled = !mine.length;
  recipeSelect.onchange = () => {
    const recipe = mine[Number(recipeSelect.value)];
    if (recipe) load(recipe.request);
    recipeSelect.value = "";
  };
  const groups = new Map();
  for (const [name, schema] of Object.entries(page.schema.arguments)) {
    const group = schema.group || "";
    if (!groups.has(group)) groups.set(group, []);
    const row = argumentRow(name, schema, page.saved);
    form.rows[name] = row;
    groups.get(group).push(row.row);
  }
  const sections = [...groups].map(([group, rows]) => {
    const section = el("div", "arg-group");
    if (group) section.append(el("h3", "section-title", group));
    section.append(...rows);
    return section;
  });
  argsBox.replaceChildren(...(sections.length ? sections : [el("p", "muted small", "This experiment has no arguments.")]));
  load(page.last);
}

async function submit() {
  errorLine.textContent = "";
  let body;
  try {
    body = request();
  } catch (error) {
    errorLine.textContent = error.message;
    return;
  }
  submitButton.disabled = true;
  try {
    const summary = await command("api/request/summary", body);
    if (!(await reviewSubmission("this form", summary))) return;
    const { rid } = await command("api/submit", body);
    toast(`Queued as RID ${rid}`);
    goTo("queue");
  } catch (error) {
    errorLine.textContent = error.message;
  } finally {
    submitButton.disabled = false;
  }
}

classSelect.addEventListener("change", () => chooseClass(classSelect.value));
// An edit clears the last complaint; the next Review checks again.
document.getElementById("submit").addEventListener("input", () => { errorLine.textContent = ""; });
startDefaults.addEventListener("click", () => form && load(null));
startLast.addEventListener("click", () => form?.last && load(form.last));
for (const field of [repetitions]) field.addEventListener("input", updateCount);
submitButton.addEventListener("click", submit);

export const submitPage = {
  init(navigate) { goTo = navigate; },
  async start() {
    if (classSelect.options.length) return;
    let classes;
    try {
      [classes, recipes] = await Promise.all([getJson("api/experiments"), getJson("api/recipes").catch(() => [])]);
    } catch (error) {
      argsBox.replaceChildren(el("p", "error-text", error.message));
      return;
    }
    const byModule = new Map();
    for (const c of classes) {
      const module = c.experiment.split(".").pop();
      if (!byModule.has(module)) byModule.set(module, []);
      byModule.get(module).push(c);
    }
    classSelect.replaceChildren(new Option("Choose an experiment…", ""), ...[...byModule].sort().map(([module, items]) => {
      const group = document.createElement("optgroup");
      group.label = module;
      group.append(...items.map((c) => new Option(c.class_name, `${c.experiment}|${c.class_name}`)));
      return group;
    }));
    const saved = recall("class");
    if (saved && [...classSelect.options].some((o) => o.value === saved)) {
      classSelect.value = saved;
      chooseClass(saved);
    }
  },
  stop() {},
};
