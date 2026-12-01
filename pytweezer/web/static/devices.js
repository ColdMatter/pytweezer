// The servers' states, then every device's from Device Status, grouped by PC with
// sub-devices under their rig.
import { liveSocket } from "./net.js";

const banner = document.getElementById("devices-banner");
const summary = document.getElementById("devices-summary");
const list = document.getElementById("devices-list");
let socket = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function deviceRow(device) {
  const row = el("div", device.parent ? "device child" : "device");
  const dot = el("span", "dot");
  dot.style.background = device.colour;
  const state = el("span", "state", device.label);
  state.style.color = device.colour;
  row.append(dot, el("span", "name", device.name), state);
  return row;
}

function render(status) {
  const devices = status.devices;
  if (status.updated === null) {
    banner.textContent = "No word from Device Status yet. Is it running on the server PC?";
  } else if (status.stale) {
    const ago = Math.round(Date.now() / 1000 - status.updated);
    banner.textContent = `Device Status has been quiet for ${ago} s: these are its last known states.`;
  }
  banner.hidden = !(status.updated === null || status.stale);

  const top = devices.filter((d) => !d.parent);
  const up = top.filter((d) => d.state === "up").length;
  const probed = status.servers.filter((s) => s.state !== "unprobeable");
  const serversUp = probed.filter((s) => s.state === "up").length;
  summary.textContent = [
    `${serversUp} of ${probed.length} servers`,
    devices.length ? `${up} of ${top.length} devices running` : "",
  ].filter(Boolean).join(", ");

  const servers = el("div", "pc");
  servers.append(el("h2", null, "Servers"), ...status.servers.map(deviceRow));

  const byPc = new Map();
  for (const device of top) {
    if (!byPc.has(device.pc)) byPc.set(device.pc, []);
    byPc.get(device.pc).push(device);
  }
  const groups = [...byPc.keys()].sort().map((pc) => {
    const group = el("div", "pc");
    group.append(el("h2", null, pc));
    for (const device of byPc.get(pc).sort((a, b) => a.name.localeCompare(b.name))) {
      group.append(deviceRow(device));
      for (const child of devices.filter((d) => d.parent === device.name)) {
        group.append(deviceRow(child));
      }
    }
    return group;
  });
  list.replaceChildren(servers, ...groups);
}

export const devicesPage = {
  start() {
    socket = liveSocket("ws/devices", {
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
