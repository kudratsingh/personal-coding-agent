const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.3"/><rect x="14" y="3" width="7" height="7" rx="1.3"/><rect x="3" y="14" width="7" height="7" rx="1.3"/><rect x="14" y="14" width="7" height="7" rx="1.3"/>',
  flask: '<path d="M9 3h6m-5 0v6l-6 9a2 2 0 0 0 1.6 3h12.8a2 2 0 0 0 1.6-3l-6-9V3M7 14h10"/>',
  activity: '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12v7c0 1.7 3.6 3 8 3s8-1.3 8-3v-7"/>',
  pulse: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M6 12h3l2-4 3 8 2-4h2"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9" y="9" width="6" height="6" rx=".8"/><path d="M9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  search: '<circle cx="10.5" cy="10.5" r="5.5"/><path d="m15 15 4 4"/>',
  refresh: '<path d="M20 11.5a8 8 0 1 0-2 5.8M20 5v6.5h-6.5"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  close: '<path d="m6 6 12 12m0-12L6 18"/>',
  external: '<path d="M13 5h6v6m0-6-8 8m8 0v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
  book: '<path d="M4 4.5h7a3 3 0 0 1 3 3v13a3 3 0 0 0-3-3H4V4.5Zm16 0h-6m0 16a3 3 0 0 1 3-3h3V4.5"/>',
  code: '<path d="m8 6-5 6 5 6m8-12 5 6-5 6m-3-14-2 16"/>',
  link: '<path d="M10 13a4 4 0 0 0 5.6 0l3-3A4 4 0 0 0 13 4.4l-1.7 1.7M14 11a4 4 0 0 0-5.6 0l-3 3A4 4 0 0 0 11 19.6l1.7-1.7"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8v.1"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
  box: '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm0 9 8-4.5M4 7.5l8 4.5v9"/>',
  filter: '<path d="M3 6h18M6 12h12m-8 6h4"/>',
};
export const COLORS = ["#65e5bf", "#aaa4ff", "#f1ca84", "#82beff", "#f6a6cf", "#b9dc82"];

export function icon(name, size = 19) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ICONS.info}</svg>`;
}

export function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

export function number(value, digits = 3) {
  return Number.isFinite(value) ? value.toLocaleString("en-US", { maximumFractionDigits: digits }) : "—";
}

export function compact(value) {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e9) return `${number(value / 1e9, 2)}B`;
  if (abs >= 1e6) return `${number(value / 1e6, 2)}M`;
  if (abs >= 1e3) return `${number(value / 1e3, 2)}k`;
  return number(value, 4);
}

export function usd(value, precision = 2) {
  return Number.isFinite(value) ? `$${value.toFixed(precision)}` : "—";
}

export function pct(fraction, digits = 1) {
  return Number.isFinite(fraction) ? `${number(fraction * 100, digits)}%` : "—";
}

export function words(value) {
  return String(value ?? "").replace(/[_-]+/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

export function points(input) {
  if (!Array.isArray(input)) return [];
  const values = new Map();
  for (const point of input) {
    if (Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1])) {
      values.set(point[0], point[1]);
    }
  }
  return [...values].sort((a, b) => a[0] - b[0]);
}

function nearest(values, target, project = (value) => value) {
  let lo = 0;
  let hi = values.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (project(values[mid]) < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && target - project(values[lo - 1]) <= project(values[lo]) - target) return lo - 1;
  return lo;
}

function range(values, pad = 0) {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    min = Math.min(v, min);
    max = Math.max(v, max);
  }
  let span = max - min;
  if (span === 0) {
    span = Math.max(Math.abs(min) * 0.15, 0.02);
    return [min - span, max + span];
  }
  return [min - span * pad, max + span * pad];
}

function axisValue(value) {
  if (Math.abs(value) >= 1000) return compact(value);
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(1);
  return number(value, 4);
}

export function metricValue(value) {
  if (!Number.isFinite(value)) return "—";
  if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(3);
  return number(value, 5);
}

export function miniLine(values, color = COLORS[0]) {
  const series = points(values);
  if (series.length < 2) return "";
  const [x0, x1] = range(series.map(([x]) => x));
  const [y0, y1] = range(series.map(([, y]) => y), 0.13);
  const shape = series.map(([x, y]) => `${(2 + ((x - x0) / (x1 - x0)) * 96).toFixed(1)},${(28 - ((y - y0) / (y1 - y0)) * 26).toFixed(1)}`).join(" ");
  return `<svg width="100" height="31" viewBox="0 0 100 31" aria-hidden="true"><polyline points="${shape}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}

export function lineChart(root, datasets, { label, xLabel = "Recorded step", tight = false } = {}) {
  const series = datasets.map(({ title, values, color }, index) => ({
    title, values: points(values), color: color ?? COLORS[index % COLORS.length],
  })).filter((item) => item.values.length);
  if (series.length === 0) {
    root.innerHTML = '<div class="empty"><strong>No values recorded</strong><p>Choose a metric and a run with samples in the local records.</p></div>';
    return;
  }
  const steps = [...new Set(series.flatMap(({ values }) => values.map(([x]) => x)))].sort((a, b) => a - b);
  const [x0, x1] = range(steps);
  const [y0, y1] = range(series.flatMap(({ values }) => values.map(([, y]) => y)), 0.08);
  const width = Math.max(275, root.clientWidth || 720);
  const height = tight ? 162 : 292;
  const inset = { l: width < 410 ? 55 : 72, r: 14, t: 13, b: 37 };
  const plotWidth = width - inset.l - inset.r;
  const plotHeight = height - inset.t - inset.b;
  const x = (value) => inset.l + ((value - x0) / (x1 - x0)) * plotWidth;
  const y = (value) => inset.t + ((y1 - value) / (y1 - y0)) * plotHeight;
  const bottom = height - inset.b;
  const right = width - inset.r;
  const yTicks = [0, 1, 2, 3, 4].map((i) => {
    const v = y0 + ((y1 - y0) * i) / 4;
    return `<line x1="${inset.l}" x2="${right}" y1="${y(v)}" y2="${y(v)}" class="plot-grid"/>
      <text x="${inset.l - 8}" y="${y(v) + 3.5}" text-anchor="end">${axisValue(v)}</text>`;
  }).join("");
  const tickCount = width < 450 ? 3 : 5;
  const tickSteps = steps.length <= tickCount ? steps : [...new Set(Array.from({ length: tickCount }, (_, i) => (
    steps[nearest(steps, x0 + ((x1 - x0) * i) / (tickCount - 1))]
  )))];
  const xTicks = tickSteps.map((v, i, values) => {
    const anchor = i === 0 && values.length > 1 ? "start" : i === values.length - 1 && values.length > 1 ? "end" : "middle";
    return `<text x="${x(v)}" y="${bottom + 17}" text-anchor="${anchor}">${axisValue(v)}</text>`;
  }).join("");
  const lines = series.map(({ values, color }, i) => {
    const coords = values.map(([step, value]) => `${x(step).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
    const dots = values.length <= 12 ? values.map(([step, value]) => (
      `<circle cx="${x(step)}" cy="${y(value)}" r="3.3" fill="${color}"/>`
    )).join("") : "";
    return `<polyline points="${coords}" stroke="${color}" stroke-width="2.3" fill="none" ${i % 2 ? 'stroke-dasharray="6 4"' : ""} vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>${dots}`;
  }).join("");
  const legend = series.map(({ title, color }) => `<li><span class="legend-key" style="--swatch:${color}"></span>${esc(title)}</li>`).join("");
  root.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label || "Training metric by step")}">
    ${yTicks}<line class="plot-axis" x1="${inset.l}" x2="${right}" y1="${bottom}" y2="${bottom}"/>
    ${xTicks}${lines}<line class="plot-marker" y1="${inset.t}" y2="${bottom}" x1="0" x2="0"/>
    <text x="${inset.l + plotWidth / 2}" y="${height - 3}" text-anchor="middle">${esc(xLabel)}</text></svg>
    <ul class="plot-legend" aria-label="Series">${legend}</ul>
    <div class="chart-readout"><div class="chart-values"></div>
    ${steps.length > 1 ? `<label>Inspect <input type="range" min="0" max="${steps.length - 1}" value="${steps.length - 1}" aria-label="Inspect recorded metric step"></label>` : ""}</div>`;
  const svg = root.querySelector("svg");
  const marker = root.querySelector(".plot-marker");
  const readout = root.querySelector(".chart-values");
  const input = root.querySelector("input");
  function inspect(index) {
    const step = steps[index];
    root.dataset.inspectedStep = String(step);
    marker.setAttribute("x1", x(step));
    marker.setAttribute("x2", x(step));
    if (input) input.value = String(index);
    const details = series.map(({ values, title }) => {
      if (step < values[0][0] || step > values.at(-1)[0]) return "";
      const [actual, value] = values[nearest(values, step, ([k]) => k)];
      return `${esc(title)} ${metricValue(value)}${actual === step ? "" : ` (at ${axisValue(actual)})`}`;
    }).filter(Boolean);
    readout.innerHTML = `<strong>${esc(xLabel)} ${axisValue(step)}</strong> · ${details.join(" · ")}`;
  }
  const previous = Number(root.dataset.inspectedStep);
  inspect(Number.isFinite(previous) ? nearest(steps, previous) : steps.length - 1);
  input?.addEventListener("input", () => inspect(Number(input.value)));
  svg.addEventListener("pointermove", (event) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = ((event.clientX - rect.left) * width / rect.width - inset.l) / plotWidth;
    inspect(nearest(steps, x0 + ratio * (x1 - x0)));
  });
}
