// The web app's one Live Plot: plots stacked down the page, as the server draws
// them from its settings, and a sheet to change those settings.
import { command, liveSocket, toast } from "./net.js";
import { PALETTE, plot } from "./plot.js";

const banner = document.getElementById("plot-banner");
const plotList = document.getElementById("plot-list");
const settingsDialog = document.getElementById("plot-settings");
const settingsBody = document.getElementById("plot-settings-body");
let socket = null;
let draft = null;
let choices = null;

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

function render(view) {
  if (!view.plots.length) {
    plotList.replaceChildren(el("p", "empty", "No plots. Add one in Settings."));
    return;
  }
  plotList.replaceChildren(...view.plots.map((p, index) => {
    const box = el("div", "plot-box");
    if (p.title) box.append(el("div", "plot-title", p.title));
    const curves = p.curves.map((c, i) => ({ ...c, colour: PALETTE[i % PALETTE.length], line: !c.markers }));
    box.append(plot({ curves, xLabel: p.x_label, empty: `Plot ${index + 1}: nothing to draw yet` }));
    if (curves.length) {
      const legend = el("div", "legend");
      for (const c of curves) {
        const item = el("span", "legend-item");
        const swatch = el("span", "swatch");
        swatch.style.background = c.colour;
        item.append(swatch, el("span", null, c.name));
        legend.append(item);
      }
      box.append(legend);
    }
    return box;
  }));
}

function checkboxGroup(title, options, chosen, onChange) {
  const group = el("fieldset", "choices");
  group.append(el("legend", null, title));
  const names = [...new Set([...options, ...chosen])].sort();
  if (!names.length) group.append(el("p", "muted small", "None seen yet."));
  for (const name of names) {
    const label = el("label", "choice");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = chosen.includes(name);
    box.addEventListener("change", () => onChange(name, box.checked));
    label.append(box, el("span", null, name));
    group.append(label);
  }
  return group;
}

function toggle(list, name, on) {
  const index = list.indexOf(name);
  if (on && index < 0) list.push(name);
  if (!on && index >= 0) list.splice(index, 1);
}

function renderSettings() {
  const sections = draft.plots.map((p, index) => {
    const section = el("div", "plot-settings");
    const heading = el("div", "recipe-heading");
    heading.append(el("h3", null, `Plot ${index + 1}`));
    if (draft.plots.length > 1) {
      const remove = el("button", "action small danger", "Remove");
      remove.addEventListener("click", () => { draft.plots.splice(index, 1); renderSettings(); });
      heading.append(remove);
    }
    const fieldsSeen = p.datastreams.flatMap((s) => choices.fields[s] ?? []);
    section.append(
      heading,
      checkboxGroup("Data streams", choices.datastreams, p.datastreams, (name, on) => { toggle(p.datastreams, name, on); renderSettings(); }),
      checkboxGroup("Header fields (plotted over time, instead of arrays)", fieldsSeen, p.fields, (name, on) => toggle(p.fields, name, on)),
      checkboxGroup("Experiment results", choices.experimentresults, p.experimentresults, (name, on) => toggle(p.experimentresults, name, on)),
    );
    return section;
  });
  const add = el("button", "action wide", "Add plot");
  add.addEventListener("click", () => {
    draft.plots.push({ datastreams: [], fields: [], experimentresults: [] });
    renderSettings();
  });
  const history = el("label", "choice");
  const historyInput = document.createElement("input");
  historyInput.type = "number";
  historyInput.min = "2";
  historyInput.value = draft.history;
  historyInput.addEventListener("change", () => { draft.history = Math.max(2, Number(historyInput.value) || 2); });
  history.append(el("span", null, "Points kept per curve"), historyInput);
  const save = el("button", "primary wide", "Save");
  save.addEventListener("click", saveSettings);
  settingsBody.replaceChildren(...sections, add, history, save);
}

async function openSettings() {
  settingsBody.replaceChildren(el("p", "muted", "Loading…"));
  settingsDialog.showModal();
  try {
    [draft, choices] = await Promise.all([getJson("api/live-plot/settings"), getJson("api/live-plot/choices")]);
  } catch (error) {
    settingsBody.replaceChildren(el("p", "error-text", error.message));
    return;
  }
  if (!draft.plots.length) draft.plots.push({ datastreams: [], fields: [], experimentresults: [] });
  renderSettings();
}

async function saveSettings() {
  try {
    const response = await fetch("api/live-plot/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json", "X-Pytweezer-Command": "1" },
      body: JSON.stringify(draft),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail ?? response.statusText);
    settingsDialog.close();
    toast("Live Plot settings saved");
  } catch (error) {
    toast(String(error.message ?? error), { error: true });
  }
}

document.getElementById("plot-open-settings").addEventListener("click", openSettings);
document.getElementById("plot-settings-close").addEventListener("click", () => settingsDialog.close());
document.getElementById("plot-clear").addEventListener("click", async () => {
  if (!confirm("Clear the Live Plot's histories? This clears them for everyone.")) return;
  try {
    await command("api/live-plot/clear");
  } catch (error) {
    toast(error.message, { error: true });
  }
});

export const livePlotPage = {
  start() {
    socket = liveSocket("ws/live-plot", {
      onOpen: () => { banner.hidden = true; },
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
