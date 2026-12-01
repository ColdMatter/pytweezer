// A small SVG scatter plot with a joining line and ±1 standard-error bars.
const WIDTH = 360;
const HEIGHT = 240;
const MARGIN = { left: 52, right: 12, top: 10, bottom: 38 };
const COLOUR = "#5b8def";
const SVG = "http://www.w3.org/2000/svg";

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

export function scatterPlot({ x, y, error = [], xLabel = "", yLabel = "", xLabels = null }) {
  const points = x.map((xi, i) => [xi, y[i], error[i] ?? 0]).filter(([xi, yi]) => xi !== null && yi !== null);
  const svg = node("svg", { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: "plot", role: "img" });
  if (!points.length) {
    svg.append(node("text", { x: WIDTH / 2, y: HEIGHT / 2, "text-anchor": "middle", class: "plot-empty" }, "No finite values"));
    return svg;
  }
  const xs = points.map((p) => p[0]);
  const lows = points.map((p) => p[1] - p[2]);
  const highs = points.map((p) => p[1] + p[2]);
  let [xMin, xMax] = [Math.min(...xs), Math.max(...xs)];
  let [yMin, yMax] = [Math.min(...lows), Math.max(...highs)];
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

  const data = node("g", { stroke: COLOUR, fill: COLOUR });
  data.append(node("polyline", { fill: "none", "stroke-width": 1.5, points: points.map(([a, b]) => `${sx(a)},${sy(b)}`).join(" ") }));
  for (const [a, b, e] of points) {
    if (e > 0) data.append(node("line", { x1: sx(a), x2: sx(a), y1: sy(b - e), y2: sy(b + e), "stroke-width": 1.5 }));
    data.append(node("circle", { cx: sx(a), cy: sy(b), r: 3 }));
  }
  svg.append(axes, data);
  return svg;
}
