// The review step before anything is queued: what will run, and a "Queue it"
// button away from where the user just tapped, inactive for a moment so a
// double tap can't confirm it.
const dialog = document.getElementById("review-dialog");
const body = document.getElementById("review-body");
const queueButton = document.getElementById("review-queue");
const ARM_DELAY_MS = 700;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function row(list, name, value) {
  list.append(el("dt", null, name), el("dd", null, value));
}

// `what` says where the settings come from ("recipe X", "defaults", "RID n's");
// `summary` is the server's request_summary(). Resolves true only on "Queue it".
export function reviewSubmission(what, summary) {
  const facts = el("dl", "review-facts");
  row(facts, "Experiment", summary.class_name);
  row(facts, "Settings", what);
  if (summary.label) row(facts, "Label", summary.label);
  if (summary.pipeline && summary.pipeline !== "main") row(facts, "Pipeline", summary.pipeline);
  const reps = summary.repetitions > 1 ? ` (${summary.repetitions} repetitions)` : "";
  row(facts, "Points", `${summary.points}${reps}`);
  const children = [facts];
  if (summary.axes?.length) {
    children.push(el("h3", null, "Scan"), ...summary.axes.map((axis) => el("div", "small", axis)));
  }
  const args = Object.entries(summary.args ?? {});
  if (args.length) {
    const list = el("dl", "review-args");
    for (const [name, value] of args) row(list, name, typeof value === "object" ? JSON.stringify(value) : String(value));
    children.push(el("h3", null, "Arguments"), list);
  } else if (summary.defaults) {
    children.push(el("p", "muted small", "Every argument at its default."));
  }
  if (summary.from_saved?.length) {
    children.push(el("p", "muted small", `From saved parameters when it runs: ${summary.from_saved.join(", ")}`));
  }
  body.replaceChildren(...children);

  queueButton.disabled = true;
  dialog.showModal();
  dialog.querySelector(".dialog-scroll").scrollTop = 0;
  const arm = setTimeout(() => { queueButton.disabled = false; }, ARM_DELAY_MS);

  return new Promise((resolve) => {
    const finish = (answer) => {
      clearTimeout(arm);
      queueButton.removeEventListener("click", onQueue);
      dialog.removeEventListener("close", onClose);
      if (dialog.open) dialog.close();
      resolve(answer);
    };
    const onQueue = () => finish(true);
    const onClose = () => finish(false);
    queueButton.addEventListener("click", onQueue);
    dialog.addEventListener("close", onClose);
  });
}

for (const button of dialog.querySelectorAll("[data-review-cancel]")) {
  button.addEventListener("click", () => dialog.close());
}
