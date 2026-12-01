// Small SVG line and marker plots: one or more curves, optional ±1 standard-error bars.
const WIDTH = 360;
const HEIGHT = 220;
const MARGIN = { left: 52, right: 12, top: 10, bottom: 38 };
const SVG = "http://www.w3.org/2000/svg";
// pytweezer/GUI/theme.py's stream colours.
export const PALETTE = ["#5b8def", "#f0a35e", "#4fd1a5", "#d98ae0", "#e8dc6d", "#6fd3ef", "#ef7a85", "#a8b0c0"];

function node(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function ticks(low, high, count = 5) {
  if (low === high) return [low];
  const step = 10 ** Math.floor(Math.log10((high - low) / count));
  const nice = [1, 2, 5, 10].map((m) => m * step).find((s) => (high - low) / s <= count) ?? step * 10;
  const values = [];
  for (let v = Math.ceil(low / nice) * nice; v <= high + nice * 1e-9; v += nice) values.push(Number(v.toPrecision(12)));
  return values;
}

function format(value) {
  const magnitude = Math.abs(value);
  return magnitude !== 0 && (magnitude < 1e-3 || magnitude >= 1e5) ? value.toExponential(1) : String(Number(value.toPrecision(4)));
}

function finitePoints(curve) {
  return curve.x.map((x, i) => [x, curve.y[i], curve.error?.[i] ?? 0]).filter(([x, y]) => x !== null && y !== null);
}

// Each curve: {x, y, error?, colour, markers (draw points), line (join them), radius?}.
// A null y breaks the line, as a NaN does on the desktop. `vline` draws a dashed
// vertical line at that x (an optimiser's chosen value).
export function plot({ curves, xLabel = "", yLabel = "", xLabels = null, vline = null, empty = "No finite values" }) {
  const svg = node("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: "plot", role: "img" });
  const all = curves.flatMap(finitePoints);
  if (!all.length) {
    svg.append(node("text", { x: WIDTH / 2, y: HEIGHT / 2, "text-anchor": "middle", class: "plot-empty" }, empty));
    return svg;
  }
  const xs = all.map((p) => p[0]).concat(vline === null ? [] : [vline]);
  let [xMin, xMax] = [Math.min(...xs), Math.max(...xs)];
  let [yMin, yMax] = [Math.min(...all.map((p) => p[1] - p[2])), Math.max(...all.map((p) => p[1] + p[2]))];
  if (xMin === xMax) { xMin -= 1; xMax += 1; }
  if (yMin === yMax) { yMin -= Math.abs(yMin) || 1; yMax += Math.abs(yMax) || 1; }
  const yPad = (yMax - yMin) * 0.05;
  yMin -= yPad; yMax += yPad;

  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const sx = (v) => MARGIN.left + ((v - xMin) / (xMax - xMin)) * plotWidth;
  const sy = (v) => MARGIN.top + (1 - (v - yMin) / (yMax - yMin)) * plotHeight;

  const axes = node("g", { class: "plot-axes" });
  axes.append(node("rect", { x: MARGIN.left, y: MARGIN.top, width: plotWidth, height: plotHeight }));
  const xTicks = xLabels ? xLabels.map((_, i) => i) : ticks(xMin, xMax);
  for (const t of xTicks) {
    axes.append(node("line", { x1: sx(t), x2: sx(t), y1: MARGIN.top + plotHeight, y2: MARGIN.top + plotHeight + 4 }));
    axes.append(node("text", { x: sx(t), y: MARGIN.top + plotHeight + 15, "text-anchor": "middle" }, xLabels ? String(xLabels[t]) : format(t)));
  }
  for (const t of ticks(yMin, yMax)) {
    axes.append(node("line", { x1: MARGIN.left - 4, x2: MARGIN.left, y1: sy(t), y2: sy(t) }));
    axes.append(node("text", { x: MARGIN.left - 6, y: sy(t) + 3, "text-anchor": "end" }, format(t)));
  }
  axes.append(node("text", { x: MARGIN.left + plotWidth / 2, y: HEIGHT - 4, "text-anchor": "middle", class: "plot-label" }, xLabel));
  axes.append(node("text", { x: 12, y: MARGIN.top + plotHeight / 2, "text-anchor": "middle", class: "plot-label",
    transform: `rotate(-90 12 ${MARGIN.top + plotHeight / 2})` }, yLabel));
  svg.append(axes);
  if (vline !== null) {
    svg.append(node("line", { x1: sx(vline), x2: sx(vline), y1: MARGIN.top, y2: MARGIN.top + plotHeight,
      stroke: PALETTE[0], "stroke-width": 1.2, "stroke-dasharray": "4 3" }));
  }

  for (const curve of curves) {
    const group = node("g", { stroke: curve.colour, fill: curve.colour });
    if (curve.line !== false) {
      let run = [];
      const flush = () => {
        if (run.length > 1) group.append(node("polyline", { fill: "none", "stroke-width": 1.5, points: run.join(" ") }));
        run = [];
      };
      curve.x.forEach((x, i) => {
        const y = curve.y[i];
        if (x === null || y === null) flush();
        else run.push(`${sx(x)},${sy(y)}`);
      });
      flush();
    }
    for (const [x, y, e] of finitePoints(curve)) {
      if (e > 0) group.append(node("line", { x1: sx(x), x2: sx(x), y1: sy(y - e), y2: sy(y + e), "stroke-width": 1.5 }));
      if (curve.markers) group.append(node("circle", { cx: sx(x), cy: sy(y), r: curve.radius ?? 3 }));
    }
    svg.append(group);
  }
  return svg;
}

export function scatterPlot({ x, y, error = [], xLabel = "", yLabel = "", xLabels = null }) {
  return plot({ curves: [{ x, y, error, colour: PALETTE[0], markers: true }], xLabel, yLabel, xLabels });
}
