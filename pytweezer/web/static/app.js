// Pages chosen from the sidebar; each keeps its websocket open only while on screen.
import { devicesPage } from "./devices.js";
import { imagePage } from "./image.js";
import { livePlotPage } from "./liveplot.js";
import { optimisersPage } from "./optimisers.js";
import { queuePage } from "./queue.js";
import { resultsPage } from "./results.js";
import { streamsPage } from "./streams.js";
import { submitPage } from "./submit.js";

const pages = {
  queue: queuePage,
  submit: submitPage,
  results: resultsPage,
  optimisers: optimisersPage,
  devices: devicesPage,
  image: imagePage,
  liveplot: livePlotPage,
  streams: streamsPage,
};
let current = null;

const sidebar = document.getElementById("sidebar");
const backdrop = document.getElementById("sidebar-backdrop");
const menuButton = document.getElementById("menu-button");

function openSidebar(open) {
  sidebar.classList.toggle("open", open);
  backdrop.hidden = !open;
  menuButton.setAttribute("aria-expanded", String(open));
}

function show(name) {
  if (current) pages[current].stop();
  current = name;
  for (const section of document.querySelectorAll(".page")) section.hidden = section.id !== name;
  for (const button of sidebar.querySelectorAll("button[data-page]")) {
    if (button.dataset.page === name) {
      button.setAttribute("aria-current", "page");
      document.getElementById("page-title").textContent = button.textContent;
    } else button.removeAttribute("aria-current");
  }
  openSidebar(false);
  window.scrollTo(0, 0);
  try { localStorage.setItem("page", name); } catch {}
  if (!document.hidden) pages[name].start();
}

document.addEventListener("visibilitychange", () => {
  if (!current) return;
  if (document.hidden) pages[current].stop();
  else pages[current].start();
});

for (const button of sidebar.querySelectorAll("button[data-page]")) {
  button.addEventListener("click", () => show(button.dataset.page));
}
for (const button of document.querySelectorAll("[data-goto]")) {
  button.addEventListener("click", () => show(button.dataset.goto));
}
menuButton.addEventListener("click", () => openSidebar(!sidebar.classList.contains("open")));
backdrop.addEventListener("click", () => openSidebar(false));
document.addEventListener("keydown", (event) => { if (event.key === "Escape") openSidebar(false); });
submitPage.init(show);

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
