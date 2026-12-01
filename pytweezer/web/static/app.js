// Tabs; each page keeps its websocket open only while it is on screen.
import { devicesPage } from "./devices.js";
import { imagePage } from "./image.js";
import { livePlotPage } from "./liveplot.js";
import { optimisersPage } from "./optimisers.js";
import { queuePage } from "./queue.js";
import { resultsPage } from "./results.js";
import { streamsPage } from "./streams.js";

const pages = {
  queue: queuePage,
  results: resultsPage,
  optimisers: optimisersPage,
  devices: devicesPage,
  image: imagePage,
  liveplot: livePlotPage,
  streams: streamsPage,
};
let current = null;

function show(name) {
  if (current) pages[current].stop();
  current = name;
  for (const section of document.querySelectorAll(".page")) section.hidden = section.id !== name;
  for (const button of document.querySelectorAll("nav button")) {
    if (button.dataset.page === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  try { localStorage.setItem("page", name); } catch {}
  if (!document.hidden) pages[name].start();
}

document.addEventListener("visibilitychange", () => {
  if (!current) return;
  if (document.hidden) pages[current].stop();
  else pages[current].start();
});

for (const button of document.querySelectorAll("nav button")) {
  button.addEventListener("click", () => show(button.dataset.page));
}

const session = await (await fetch("api/session")).json();
if (location.protocol === "http:" && session.https_host) {
  // Opened by the short name (http://beast/): only the full name has a certificate.
  location.replace(`https://${session.https_host}${location.pathname}${location.search}`);
}
document.getElementById("who").textContent = session.name || session.login || "";
document.getElementById("simulating").hidden = !session.simulating;
imagePage.init(session);

let saved = null;
try { saved = localStorage.getItem("page"); } catch {}
show(saved in pages ? saved : "queue");
