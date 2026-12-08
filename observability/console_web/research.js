import { COLORS, compact, esc, lineChart, metricValue, number, pct, points, usd } from "./visuals.js";

const PANELS = [
  { title: "Training loss", fields: [["loss", "Training loss"]] },
  { title: "Validation loss", fields: [
    ["validation/dev/loss", "Combined"],
    ["validation/code/loss", "Code"],
    ["validation/language/loss", "Language"],
  ] },
  { title: "Gradient norm", fields: [["gradient_norm", "Gradient norm"]] },
  { title: "Learning rate", fields: [["learning_rate", "Learning rate"]] },
  { title: "Token throughput", fields: [["tokens_per_second", "Tokens/s"]] },
  { title: "Time per update", fields: [["step_seconds", "Seconds"]] },
];

const duration = (value) => {
  if (!Number.isFinite(value)) return "—";
  const seconds = Math.round(value);
  if (seconds >= 60) return `${number(Math.floor(seconds / 60), 0)}m ${seconds % 60}s`;
  return `${number(seconds, 0)}s`;
};

function percentile(input, fraction) {
  if (!input.length) return undefined;
  const sorted = [...input].sort((a, b) => a - b);
  const index = (sorted.length - 1) * fraction;
  const lower = sorted[Math.floor(index)];
  const upper = sorted[Math.ceil(index)];
  return lower + (upper - lower) * (index % 1);
}

function period(rows, limit) {
  return limit ? rows.slice(-limit) : rows;
}

function slowUpdates(metrics, limit, updateLabel) {
  const timings = period(points(metrics.step_seconds), limit).filter(([, seconds]) => seconds > 0);
  const median = percentile(timings.map(([, seconds]) => seconds), 0.5);
  const slowest = timings.sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 5);
  const throughput = new Map(points(metrics.tokens_per_second));
  const gradients = new Map(points(metrics.gradient_norm));
  const unavailable = '<span aria-hidden="true">—</span><span class="sr-only">Unavailable</span>';
  const context = (value) => value >= 0 ? metricValue(value) : unavailable;

  return `<section class="card panel">
    <div class="card-head"><div><h2 id="slow-updates-heading">Slowest recorded ${updateLabel.toLowerCase()}s</h2>
      ${timings.length ? `<p>Window median ${metricValue(median)} s across ${number(timings.length, 0)} timing ${timings.length === 1 ? "sample" : "samples"}</p>` : ""}</div></div>
    ${slowest.length ? `<table class="data-table slow-updates-table" aria-labelledby="slow-updates-heading" aria-describedby="slow-updates-note">
      <thead><tr><th scope="col">${updateLabel}</th><th scope="col" class="num">Duration</th>
        <th scope="col" class="num">Tokens/s</th><th scope="col" class="num">Gradient norm</th></tr></thead>
      <tbody>${slowest.map(([step, seconds]) => {
        const multiple = seconds / median;
        return `<tr><th scope="row" class="mono">${number(step, 0)}</th>
          <td class="num mono">${metricValue(seconds)} s${Number.isFinite(multiple) && multiple > 0 ? `<small>${metricValue(multiple)}× median</small>` : ""}</td>
          <td class="num mono">${context(throughput.get(step))}</td>
          <td class="num mono">${context(gradients.get(step))}</td></tr>`;
      }).join("")}</tbody></table>
      <p id="slow-updates-note" class="source-note">Ranked by positive duration within the selected window. Throughput and gradient norm use retained readings at the same ${updateLabel.toLowerCase()} when available.</p>` :
      `<p class="source-note">No positive durations are recorded in this window.</p>`}
  </section>`;
}

export function diagnosticGrid(entry, limit) {
  const panels = PANELS.map((panel) => ({
    ...panel,
    series: panel.fields.map(([key, title], index) => ({
      title,
      color: COLORS[index % COLORS.length],
      values: period(points(entry.metrics[key]), limit),
    })).filter(({ values }) => values.length),
  })).filter(({ series }) => series.length);
  const updateLabel = entry.metric_step_unit === "updates" ? "Update" : "Step";
  const totals = [
    ["Median throughput", "tokens_per_second", 0.5, "tokens/s"],
    ["P90 update time", "step_seconds", 0.9, "seconds"],
    ["Peak gradient norm", "gradient_norm", 1, ""],
  ];
  const summary = totals.flatMap(([label, key, fraction, suffix]) => {
    const scalars = period(points(entry.metrics[key]), limit).map(([, value]) => value);
    return scalars.length ? [`<div><dt>${label}</dt><dd>${metricValue(percentile(scalars, fraction))} <small>${suffix}</small></dd><dd class="sample-count">${number(scalars.length, 0)} samples</dd></div>`] : [];
  }).join("");
  const html = `
    ${summary ? `<dl class="diagnostic-summary card">${summary}</dl>` : ""}
    <div class="diagnostic-grid">${panels.map(({ title, series }, index) => {
      const latest = series[0].values.at(-1);
      return `<section class="card panel diagnostic-card">
        <div class="card-head"><div><h2>${title}</h2><p>${series.length > 1 ? `${esc(series[0].title)} · ` : ""}${number(series[0].values.length, 0)} samples</p></div>
          <div class="diagnostic-latest"><strong>${metricValue(latest[1])}</strong><small>${updateLabel} ${number(latest[0], 0)}</small></div></div>
        <div class="plot" data-diagnostic-index="${index}"></div>
      </section>`;
    }).join("")}</div>
    ${slowUpdates(entry.metrics, limit, updateLabel)}`;
  return {
    html,
    draw(parent) {
      for (const target of parent.querySelectorAll("[data-diagnostic-index]")) {
        const { title, series } = panels[Number(target.dataset.diagnosticIndex)];
        lineChart(target, series, { label: title, xLabel: updateLabel, tight: true });
      }
    },
  };
}

export const launchTime = (value) => new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium", timeStyle: "short",
}).format(new Date(value));

export function budgetChart(budget, recorded = []) {
  if (!Number.isFinite(budget?.estimated_usd) && !recorded.length) return "";
  budget ??= {};
  const stages = budget.stages ?? [];
  const summary = [
    ["Estimated total", usd(budget.estimated_usd, 4)],
    ["Worker cost stop", usd(budget.cost_stop_usd)],
    ["Watchdog stop", usd(budget.watchdog_usd)],
    ["Pod self-destruct", duration(budget.self_destruct_seconds)],
  ];
  return `<section class="card panel budget-card">
    <div class="card-head"><div><h2>${Number.isFinite(budget.estimated_usd) ? "Run 1c budget" : "Run 1c timings"}</h2>
      ${Number.isFinite(budget.estimated_usd) ? "<p>Planned stages and bound limits</p>" : ""}</div></div>
    ${Number.isFinite(budget.estimated_usd) ? `<dl class="budget-summary">${summary.map(([label, value]) =>
      `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}</dl>` : ""}
    ${budget.total_seconds > 0 ? `
      <div class="budget-track" aria-hidden="true">${stages.map((stage, index) =>
        `<span style="--swatch:${COLORS[index % COLORS.length]};width:${100 * stage.seconds / budget.total_seconds}%"></span>`
      ).join("")}</div>
      <dl class="budget-stages">${stages.map((stage, index) => `<div>
        <dt><i class="legend-key" aria-hidden="true" style="--swatch:${COLORS[index % COLORS.length]}"></i>${esc(stage.label)}</dt>
        <dd>${duration(stage.seconds)}</dd><dd>${usd(stage.usd, 3)}</dd></div>`).join("")}</dl>
      <p class="source-note">Estimated wall time ${duration(budget.total_seconds)} · Hard wall ${duration(budget.wall_seconds)}</p>`
    : ""}
    ${recorded.length ? `<div class="section-top"><h3>Recorded stage timings</h3>
      <dl class="budget-stages">${recorded.map((stage) => `<div><dt>${esc(stage.label)}</dt>
        <dd>${duration(stage.seconds)}</dd></div>`).join("")}</dl></div>` : ""}
    ${Number.isFinite(budget.speed_check_update) && Number.isFinite(budget.speed_floor_slots_per_second) ?
      `<p class="source-note">SFT speed gate at update ${number(budget.speed_check_update, 0)} · Minimum ${compact(budget.speed_floor_slots_per_second)} slots/s</p>` : ""}
  </section>`;
}

export function probeChart(entry) {
  const { batches, passed } = entry.probe;
  const max = Math.max(1, ...batches.flatMap((row) => [row.tokens_per_second, row.floor_tokens_per_second ?? 0]));
  const share = (value) => 100 * value / max;
  const memory = (value) => Number.isFinite(value) ? `${number(value / 1024 ** 3, 2)} GiB` : "—";
  const prefill = (value) => Number.isFinite(value) ? `${number(1000 * value, 1)} ms` : "—";
  return `<section class="card panel">
    <div class="card-head"><div><h2>Generation probe</h2><p>${esc(entry.title)} · Saved batch throughput</p></div>
      <span class="badge ${passed ? "good" : "issue"}">${passed ? "Passed" : "Failed"}</span></div>
    <div class="probe-grid">
      <div class="probe-bars" aria-label="Aggregate throughput by batch size">
        ${batches.map((row) => `<div class="probe-row">
          <span>Batch ${row.batch}</span>
          <div class="bar-track probe-track">
            <i aria-hidden="true" style="width:${share(row.tokens_per_second)}%"></i>
            ${Number.isFinite(row.floor_tokens_per_second) ? `<b role="img" aria-label="Floor ${number(row.floor_tokens_per_second, 0)} tokens/s"
              style="left:${share(row.floor_tokens_per_second)}%"></b>` : ""}
          </div>
          <strong class="mono">${number(row.tokens_per_second, 0)} <small>tok/s</small></strong>
        </div>`).join("")}
        <p class="source-note">Vertical marks show the speed floors from this probe.</p>
      </div>
      <div class="table-wrap probe-table"><table class="data-table"><thead><tr>
        <th scope="col">Batch</th><th scope="col" class="num">Peak CUDA</th>
        <th scope="col" class="num">Prefill</th><th scope="col" class="num">Padding</th>
      </tr></thead><tbody>${batches.map((row) => `<tr>
        <td class="mono">${row.batch}</td><td class="num mono">${memory(row.peak_allocated_bytes)}</td>
        <td class="num mono">${prefill(row.prefill_seconds)}</td><td class="num mono">${pct(row.prompt_padding_fraction, 1)}</td>
      </tr>`).join("")}</tbody></table></div>
    </div>
    <p class="source-note">Throughput and prefill are measured for the whole batch. Peak CUDA is the allocator’s recorded maximum.</p>
  </section>`;
}

const FAILURE_CLASSES = [
  ["formatting", "Formatting"],
  ["tool_interface", "Tool interface"],
  ["model_capability", "Model capability"],
  ["action_selection", "Action selection"],
  ["context", "Context"],
  ["grading", "Grading"],
];

export function agentBreakdown(entries) {
  const records = entries.filter((entry) => entry.diagnostics);
  if (!records.length) return "";
  const classes = FAILURE_CLASSES.map(([key, label], index) => ({ key, label, color: COLORS[index] }))
    .filter(({ key }) => records.some((entry) => entry.diagnostics.failure_classes?.[key] > 0));
  const effort = records.filter((entry) => Number.isFinite(entry.diagnostics.generated_tokens)
    || Number.isFinite(entry.diagnostics.sandbox_calls));
  const failureRows = records.filter((entry) => entry.diagnostics.failure_classes).map((entry) => {
    const failed = entry.counts.total - entry.counts.passed;
    const totals = classes.map(({ key, label, color }) => ({
      label, color, count: entry.diagnostics.failure_classes[key] ?? 0,
    })).filter(({ count }) => count > 0);
    const classified = totals.reduce((sum, item) => sum + item.count, 0);
    if (classified < failed) totals.push({ label: "Unclassified", color: "var(--muted)", count: failed - classified });
    return `<div class="failure-row"><h4>${esc(entry.displayLabel ?? entry.split)} · ${number(failed, 0)} failed attempts</h4>
      <div class="budget-track" aria-hidden="true">${totals.map(({ color, count }) =>
        `<span style="--swatch:${color};width:${100 * count / failed}%"></span>`
      ).join("")}</div><ul class="plot-legend">${totals.map(({ color, label, count }) =>
        `<li><i class="legend-key" aria-hidden="true" style="--swatch:${color}"></i>${label} <strong>${number(count, 0)}</strong></li>`
      ).join("")}</ul></div>`;
  }).join("");
  return `<div class="agent-breakdown section-top">
    ${failureRows ? `<section><h3>Failure classes</h3>${failureRows}</section>` : ""}
    ${effort.length ? `<section><h3>Effort per scored attempt</h3><dl class="effort-list">${effort.map((entry) => `<div>
      <dt>${esc(entry.displayLabel ?? entry.split)}</dt>
      ${Number.isFinite(entry.diagnostics.generated_tokens) ? `<dd>${number(entry.diagnostics.generated_tokens / entry.counts.total, 0)} generated tokens</dd>` : ""}
      ${Number.isFinite(entry.diagnostics.sandbox_calls) ? `<dd>${number(entry.diagnostics.sandbox_calls / entry.counts.total, 2)} sandbox calls</dd>` : ""}
    </div>`).join("")}</dl></section>` : ""}
  </div>`;
}

export function wilson(passed, total) {
  const rate = passed / total;
  const z = 1.96;
  const weight = 1 + z ** 2 / total;
  const center = (rate + z ** 2 / (2 * total)) / weight;
  const margin = z * Math.sqrt((rate * (1 - rate) + z ** 2 / (4 * total)) / total) / weight;
  return [Math.max(0, center - margin), Math.min(1, center + margin)];
}
