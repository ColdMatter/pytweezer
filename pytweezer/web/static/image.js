// The newest frame of one image stream, pushed by the server at most twice a second.
import { liveSocket } from "./socket.js";

const streamSelect = document.getElementById("image-stream");
const colourSelect = document.getElementById("image-colour-map");
const auto = document.getElementById("image-auto");
const low = document.getElementById("image-low");
const high = document.getElementById("image-high");
const picture = document.getElementById("image-picture");
const empty = document.getElementById("image-empty");
const info = document.getElementById("image-info");
const header = document.getElementById("image-header");

let socket = null;
let streamTimer = null;
let streamListTimer = null;
let pendingMeta = null;
let lastReceived = null;
let sentStream = null;

function remember(key, value) {
  try { localStorage.setItem(`image.${key}`, value); } catch {}
}
function recall(key) {
  try { return localStorage.getItem(`image.${key}`); } catch { return null; }
}

function view() {
  const levels = auto.checked ? null : [Number(low.value), Number(high.value)];
  return { stream: streamSelect.value || null, colour_map: colourSelect.value, levels };
}

function sendView() {
  remember("stream", streamSelect.value);
  remember("colour_map", colourSelect.value);
  if (socket?.send(view())) sentStream = streamSelect.value;
}

async function refreshStreams() {
  const streams = await (await fetch("api/image-streams")).json();
  const listed = JSON.stringify(streams.map((s) => [s.name, s.shape]));
  if (listed !== streamSelect.dataset.listed) {
    streamSelect.dataset.listed = listed;
    const wanted = streamSelect.value || recall("stream");
    const options = streams.map((s) => new Option(`${s.name}  (${s.shape.join("×")})`, s.name));
    if (wanted && !streams.some((s) => s.name === wanted)) {
      options.unshift(new Option(`${wanted}  (not seen yet)`, wanted));
    }
    if (!options.length) options.push(new Option("No image streams yet", ""));
    streamSelect.replaceChildren(...options);
    if (wanted) streamSelect.value = wanted;
  }
  if (streamSelect.value !== sentStream) sendView();
}

function showMeta(meta) {
  const [lo, hi] = meta.levels;
  if (auto.checked) {
    low.value = Number(lo.toPrecision(4));
    high.value = Number(hi.toPrecision(4));
  }
  lastReceived = meta.received;
  const fields = Object.entries(meta.header).map(([key, value]) => {
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    dd.textContent = String(value);
    return [dt, dd];
  });
  header.replaceChildren(...fields.flat());
  updateAge(meta);
}

function updateAge(meta) {
  if (lastReceived === null) return;
  const age = Math.max(0, Date.now() / 1000 - lastReceived);
  const ageText = age < 60 ? `${age.toFixed(1)} s ago` : `${Math.round(age / 60)} min ago`;
  const shape = meta?.shape ? `${meta.shape.join("×")} · ` : (info.dataset.shape ?? "");
  if (meta?.shape) info.dataset.shape = shape;
  info.textContent = `${shape}frame from ${ageText}`;
}

function showPicture(blob) {
  const old = picture.src;
  picture.src = URL.createObjectURL(blob);
  if (old) URL.revokeObjectURL(old);
  empty.hidden = true;
}

export const imagePage = {
  init(session) {
    colourSelect.replaceChildren(...session.colour_maps.map((name) => new Option(name, name)));
    colourSelect.value = recall("colour_map") || session.colour_maps[0];
    streamSelect.addEventListener("change", sendView);
    colourSelect.addEventListener("change", sendView);
    auto.addEventListener("change", () => {
      low.disabled = high.disabled = auto.checked;
      sendView();
    });
    for (const input of [low, high]) input.addEventListener("change", sendView);
  },
  start() {
    socket = liveSocket("ws/image", {
      onOpen: () => { sentStream = null; sendView(); },
      onMessage: (data) => {
        if (typeof data === "string") pendingMeta = JSON.parse(data);
        else {
          showPicture(data);
          if (pendingMeta) showMeta(pendingMeta);
        }
      },
    });
    refreshStreams();
    streamTimer = setInterval(updateAge, 1000);
    streamListTimer = setInterval(refreshStreams, 5000);
  },
  stop() {
    socket?.close();
    socket = null;
    clearInterval(streamTimer);
    clearInterval(streamListTimer);
  },
};
