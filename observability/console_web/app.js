import { renderArchitecture } from "./architecture.js";
import { agentBreakdown, budgetChart, diagnosticGrid, launchTime, probeChart, wilson } from "./research.js";
import { COLORS, compact, esc, icon, lineChart, metricValue, miniLine, number, pct, points, usd, words } from "./visuals.js";

const PROJECT = "https://github.com/kudratsingh/personal-coding-agent";
const DOCS = `${PROJECT}/blob/main/docs`;
const NAV = [
  ["Workspace", [
    ["overview", "Overview", "grid"],
    ["experiments", "Experiments", "flask"],
    ["metrics", "Metrics", "activity"],
    ["diagnostics", "Diagnostics", "cpu"],
  ]],
  ["Model", [
    ["architecture", "Architecture", "layers"],
    ["evaluation", "Evaluation", "target"],
    ["data", "Data & artifacts", "database"],
  ]],
  ["System", [["observability", "Observability", "pulse"]]],
];
const PAGES = new Map(NAV.flatMap(([, pages]) => pages.map((page) => [page[0], page])));
const METRICS = {
  loss: ["Training loss", "Cross-entropy over supervised targets. Lower is better when evaluated under the same training setup."],
  gradient_norm: ["Gradient norm", "Magnitude of the reported gradient. Watch for transient spikes and drift across updates."],
  learning_rate: ["Learning rate", "The optimizer’s recorded step size after the schedule was applied."],
  step_seconds: ["Step duration", "Wall-clock seconds per recorded update."],
  tokens: ["Tokens", "Token count reported by the training logger."],
  tokens_per_second: ["Token throughput", "Recorded tokens per wall-clock second. Compare runs with the same hardware and token accounting."],
  "validation/english/bpb": ["English validation · bits per byte", "Encoding cost on held-back English text. Lower is better under the same evaluation data."],
  "validation/python/bpb": ["Python validation · bits per byte", "Encoding cost on held-back Python text. Lower is better under the same evaluation data."],
  "validation/english/loss": ["English validation loss", "Mean next-token loss on held-back English."],
  "validation/python/loss": ["Python validation loss", "Mean next-token loss on held-back Python."],
  "validation/dev/loss": ["Validation loss · development", "Recorded loss on the development set."],
  "validation/code/loss": ["Validation loss · code", "Recorded loss on the code development set."],
  "validation/language/loss": ["Validation loss · language", "Recorded loss on the language development set."],
};
const STAGES = {
  pretraining: "Pretraining", sft: "Supervised fine-tuning", rl: "Reinforcement learning", smoke: "Smoke test", training: "Training",
  benchmark: "Published benchmark", development: "Development pool", agent: "Agent development",
};
const AXES = { tokens: "Training tokens", updates: "Updates", steps: "Recorded steps" };

const view = document.querySelector("#view");
const navigation = document.querySelector("#navigation");
const notice = document.querySelector("#data-notice");
const dialog = document.querySelector("#search-dialog");
const globalQuery = document.querySelector("#global-query");
const globalResults = document.querySelector("#global-results");
const refresh = document.querySelector("#refresh");
const menu = document.querySelector("#menu-toggle");
const sidebar = document.querySelector("#sidebar");
const scrim = document.querySelector("#nav-scrim");
const sidebarClose = document.querySelector("#sidebar-close");
const workspace = document.querySelector(".workspace");
const skipLink = document.querySelector(".skip-link");
const mobileWidth = matchMedia("(max-width: 680px)");

let snapshot = { runs: [], benchmarks: [], gates: [], artifacts: [], dataset: null };
let lastRead = null;
const state = {
  runQuery: "", runStage: "", runStatus: "", sort: "recent",
  axis: null, metric: null, comparison: new Set(), evaluation: "all", funnelMode: "repair-3", funnelSplit: null,
  diagnosticRun: null, diagnosticWindow: 0,
};
const runs = () => snapshot.runs;
const run = (id) => runs().find((entry) => entry.id === id);
const currentStage = (entry) => STAGES[entry?.stage] || words(entry?.stage || "Run");
const metricLabel = (key) => METRICS[key]?.[0] ?? key.split("/").map(words).join(" · ");
const metricUnit = (entry) => entry.metric_step_unit || "steps";
const values = (entry, key) => points(entry?.metrics?.[key]);
const last = (entry, key) => values(entry, key).at(-1)?.[1];
const routeTo = (page, id) => `#${page}${id ? `/${encodeURIComponent(id)}` : ""}`;
const metricKeys = (entries) => [...new Set(entries.flatMap((entry) => (
  Object.keys(entry.metrics ?? {}).filter((key) => values(entry, key).length)
)))].sort((a, b) => metricLabel(a).localeCompare(metricLabel(b)));
const dateOf = (entry) => entry.date || "—";
const actual = (entry) => Number.isFinite(entry.cost_usd) ? usd(entry.cost_usd) : (
  Number.isFinite(entry.estimate_usd) ? `${usd(entry.estimate_usd, 4)} est.` : "—"
);
const placeholder = (title, message) => `<div class="empty"><strong>${esc(title)}</strong><p>${esc(message)}</p></div>`;

function statusStyle(status) {
  const code = String(status ?? "").toLowerCase();
  if (["completed", "passed", "produced", "verified", "ready", "success"].includes(code)) return "good";
  if (["staged", "planned", "pending", "queued", "prepared"].includes(code)) return "pending";
  if (["blocked", "failed", "stopped", "error", "failed gate", "capacity-unavailable"].includes(code)) return "issue";
  return code === "running" ? "active" : "";
}

function badge(status) {
  return `<span class="badge ${statusStyle(status)}"><span class="dot" aria-hidden="true"></span>${esc(words(status || "Unknown"))}</span>`;
}

function renderNav() {
  navigation.innerHTML = NAV.map(([label, pages]) => `<div class="nav-group"><div class="nav-label">${label}</div>
    ${pages.map(([name, title, glyph]) => `<a class="nav-link" data-page="${name}" href="#${name}">${icon(glyph)}${title}</a>`).join("")}</div>`).join("");
  refresh.innerHTML = icon("refresh");
  menu.innerHTML = icon("menu");
  sidebarClose.innerHTML = icon("close");
  document.querySelector("#close-search").innerHTML = icon("close");
  document.querySelectorAll("[data-icon]").forEach((entry) => { entry.innerHTML = icon(entry.dataset.icon); });
}

function heading(title, description, actions = "") {
  return `<div class="page-heading"><div><h1>${esc(title)}</h1><p>${esc(description)}</p></div>
    ${actions ? `<div class="page-actions">${actions}</div>` : ""}</div>`;
}

function stat(label, value, note, glyph) {
  return `<div class="card stat"><span class="stat-label">${icon(glyph)}${esc(label)}</span>
    <strong>${esc(value)}</strong><small>${esc(note)}</small></div>`;
}

function linkButton(href, text, glyph = "", kind = "") {
  return `<a class="button ${kind}" href="${esc(href)}">${glyph ? icon(glyph) : ""}${esc(text)}</a>`;
}

function resource(label, description, href, glyph = "book") {
  return `<a class="resource" href="${esc(href)}" target="_blank" rel="noopener">
    ${icon(glyph)}<strong>${esc(label)}</strong><small>${esc(description)}</small></a>`;
}

function footer() {
  const stamp = lastRead ? new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(lastRead) : "—";
  return `<footer class="status-footer">${icon("clock", 14)}<span>Local records read ${esc(stamp)}</span>
    <span aria-hidden="true">·</span><span>${runs().length} run records</span>
    <span aria-hidden="true">·</span><a class="text-link" href="${PROJECT}" target="_blank" rel="noopener">Project repository</a></footer>`;
}

function sortedRuns(entries = runs(), mode = "recent") {
  return [...entries].sort((a, b) => {
    if (mode === "name") return a.title.localeCompare(b.title);
    if (mode === "cost") return (b.cost_usd ?? b.estimate_usd ?? -1) - (a.cost_usd ?? a.estimate_usd ?? -1);
    if (!a.date && !b.date) return a.title.localeCompare(b.title);
    return (b.date ?? "").localeCompare(a.date ?? "") || b.title.localeCompare(a.title);
  });
}

function runTable(entries, selected = null) {
  if (entries.length === 0) return placeholder("No matching experiments", "Change the filters or refresh the local records.");
  return `<div class="table-wrap"><table class="data-table"><thead><tr>
    <th scope="col">Experiment</th><th scope="col">Stage</th><th scope="col">State</th>
    <th scope="col">Recorded</th><th scope="col" class="num">Compute</th>
    </tr></thead><tbody>${entries.map((entry) => `<tr${entry.id === selected ? ' class="selected"' : ""}>
      <td class="sticky-name"><a class="table-link" href="${routeTo("experiments", entry.id)}">${esc(entry.title)}</a><small class="mono">${esc(entry.id)}</small></td>
      <td>${esc(currentStage(entry))}</td><td>${badge(entry.status)}</td><td class="mono">${esc(dateOf(entry))}</td>
      <td class="num mono">${esc(actual(entry))}</td></tr>`).join("")}</tbody></table></div>`;
}

function pretrainingComparison() {
  const pairs = [
    ["English web text", "validation/english/bpb"],
    ["Python code", "validation/python/bpb"],
  ];
  const entries = [run("run-a"), run("run-b")].filter(Boolean);
  return entries.length ? `<div class="bar-pairs">${pairs.map(([title, key]) => `<div class="bar-pair"><div class="bar-pair-label">${title}</div>
    ${entries.map((entry) => {
      const y = last(entry, key);
      const color = COLORS[entry.id === "run-b" ? 0 : 1];
      const text = Number.isFinite(y) ? y.toFixed(4) : "—";
      return `<div class="bar-row"><span>${entry.id === "run-b" ? "Mixed" : "Two-stage"}</span>
        <div class="bar-track" aria-hidden="true"><i style="width:${Number.isFinite(y) ? Math.min(100, Math.max(0, y / 1.2 * 100)) : 0}%;background:${color}"></i></div>
        <strong>${text}</strong></div>`;
    }).join("")}</div>`).join("")}</div>` : placeholder("Pretraining comparison unavailable", "The local checkout needs the documented rehearsal results.");
}

function sums(records) {
  const usable = records.filter((record) => Number.isFinite(record.counts?.passed) && Number.isFinite(record.counts?.total));
  return usable.length ? usable.reduce(([passed, total], record) => (
    [passed + record.counts.passed, total + record.counts.total]
  ), [0, 0]) : null;
}

function overview() {
  const repair = sums(snapshot.benchmarks.filter((b) => b.stage === "agent" && b.run_id === "sft-1b" && /repair/.test(b.id)));
  const measuredTokens = Math.max(0, ...["validation/english/bpb", "validation/python/bpb"].flatMap((key) => (
    values(run("run-b"), key).map(([step]) => step)
  )));
  const proposed = run("sft-1c");
  const capacity = proposed?.operations?.attempts?.[0];
  const visibleGates = snapshot.gates.filter((gate) => gate.run_id === proposed?.id || gate.id === "rl-admission").slice(0, 4);
  const modelStatus = proposed ? badge(proposed.status) : badge("record unavailable");
  const lastExperiments = sortedRuns().slice(0, 5);
  view.innerHTML = `<section class="console-intro"><div class="intro-copy">
    <h1>Research overview</h1>
    <p>Follow the S model from the mixed-pretraining checkpoint to code edits and repair on development cases.</p>
    <div class="intro-actions">${linkButton("#experiments", "Browse experiments", "flask", "primary")}
      ${linkButton("#diagnostics", "Training diagnostics", "activity", "plain")}</div>
  </div><div class="intro-lineage" aria-label="Current experiment lineage">
    <a href="#experiments/run-b"><span class="lineage-node"></span><div><strong>Mixed base</strong><small>Pretraining · 2B tokens</small></div></a>
    <a href="#experiments/sft-1b"><span class="lineage-node"></span><div><strong>SFT-1b</strong><small>Code and language fine-tuning</small></div></a>
    <a href="#observability"><span class="lineage-node next"></span><div><strong>SFT-1c</strong><small>${esc(
      proposed?.status === "staged" && capacity ? "Staged · last request had no capacity" : proposed ? words(proposed.status) : "Status unavailable"
    )}</small></div></a>
  </div></section><section class="overview-stats" aria-label="Project statistics">
    ${stat("Model parameters", "135.3M", "S decoder · 12 layers", "cpu")}
    ${stat("Pretraining tokens", measuredTokens ? compact(measuredTokens) : "—", "Mixed base checkpoint", "database")}
    ${stat("Context window", "1,024", "Tokens per sequence", "layers")}
    ${stat("Agent repair baseline", repair ? `${repair[0]}/${repair[1]}` : "—", "SFT-1b · repair-3 attempts", "target")}
  </section>
  <div class="overview-grid">
    <section class="card panel">
      <div class="card-head"><div><h2>Pretraining comparison</h2><p>Final held-back loss by domain · bits per byte</p></div><span class="badge">Lower is better</span></div>
      ${pretrainingComparison()}
      <p class="source-note">Both runs used the same token multiset. <a href="${DOCS}/rehearsal-runs.md" target="_blank" rel="noopener">Read the comparison protocol</a></p>
    </section>
    <section class="card panel">
      <div class="card-head"><div><h2>Run readiness</h2><p>${proposed ? esc(proposed.title + " · Agent fine-tuning") : "Agent fine-tuning record"}</p></div>${modelStatus}</div>
      ${proposed ? `<div class="summary-line">
        ${Number.isFinite(proposed.updates) ? `<span class="badge"><strong>${number(proposed.updates)}</strong> updates</span>` : ""}
        ${Number.isFinite(proposed.estimate_usd) ? `<span class="badge"><strong>${usd(proposed.estimate_usd, 4)}</strong> estimated</span>` : ""}
        ${Number.isFinite(proposed.cost_limit_usd) ? `<span class="badge"><strong>${usd(proposed.cost_limit_usd)}</strong> stop</span>` : ""}
      </div>` : ""}
      ${visibleGates.length ? `<ul class="divider-list">${visibleGates.map((gate) => `<li><div><strong>${esc(gate.title)}</strong>
        ${gate.counts ? `<small>${esc(number(gate.counts.eligible))} / ${esc(number(gate.counts.floor))} eligible tasks</small>` : ""}</div>${badge(gate.status)}</li>`).join("")}</ul>`
        : placeholder("No gate records yet", "Gate and staging records appear when present in the selected checkout.")}
      ${proposed ? `<div class="inline-actions">${linkButton(routeTo("experiments", proposed.id), "Inspect run", "", "small plain")}</div>` : ""}
    </section>
  </div>
  <section class="card panel">
    <div class="card-head"><div><h2>Recent experiments</h2><p>Recorded runs and prepared training specifications</p></div><a class="card-link" href="#experiments">All experiments</a></div>
    ${runTable(lastExperiments)}
  </section>
  <div class="resource-grid">
    <a class="resource" href="#architecture">${icon("layers")}<strong>Model architecture</strong><small>Follow a token through the transformer and inspect its parameter budget.</small></a>
    <a class="resource" href="#evaluation">${icon("target")}<strong>Evaluation scorecards</strong><small>See pass counts, agent attempts, and a baseline you can compare.</small></a>
    <a class="resource" href="#observability">${icon("pulse")}<strong>Observability</strong><small>Inspect readiness gates and open the existing training dashboard.</small></a>
  </div>${footer()}`;
}

function selectionOptions(values, current, labeler = (value) => value) {
  return values.map((value) => `<option value="${esc(value)}"${value === current ? " selected" : ""}>${esc(labeler(value))}</option>`).join("");
}

const RECIPE_LABELS = {
  batch_size: "Batch size", accumulation_steps: "Gradient accumulation", sequence_length: "Sequence length",
  passes: "Passes", seed: "Seed", learning_rate: "Peak learning rate", warmup_fraction: "Warmup",
  min_lr_ratio: "LR floor ratio", weight_decay: "Weight decay", gradient_clip: "Gradient clipping",
  precision: "Precision", schedule: "Schedule", attention: "Attention", kept_weights: "Checkpoint selection", compile: "Compilation",
};

function recipeValue(key, value) {
  if (value == null) return "—";
  if (typeof value === "boolean") return value ? "Enabled" : "Disabled";
  if (key === "warmup_fraction" || key === "min_lr_ratio") return pct(value);
  return typeof value === "number" ? metricValue(value) : value;
}

function recipeView(entry) {
  const settings = entry.settings;
  if (!settings || !Object.keys(settings).length) return "";
  const keys = Object.entries(RECIPE_LABELS).filter(([key]) => Object.hasOwn(settings, key));
  const peers = runs().filter((peer) => peer.id !== entry.id && peer.stage === entry.stage && peer.settings);
  return `<section class="section-top">
    <div class="card-head"><h3>Training recipe</h3><span class="badge">${["planned", "staged"].includes(entry.status) ? "Bound plan" : "Recorded"}</span></div>
    ${peers.length ? `<label class="control recipe-compare">Compare with<select id="recipe-peer"><option value="">Choose another run</option>
      ${selectionOptions(peers.map((peer) => peer.id), "", (id) => run(id).title)}</select></label>` : ""}
    <div id="recipe-diff" aria-live="polite"><dl class="recipe-rows">${keys.map(([key, label]) => `<div><dt>${label}</dt><dd>${esc(recipeValue(key, settings[key]))}</dd></div>`).join("")}</dl></div>
  </section>`;
}

function bindRecipeComparison(entry) {
  const selector = document.querySelector("#recipe-peer");
  if (!selector) return;
  const output = document.querySelector("#recipe-diff");
  const original = output.innerHTML;
  selector.addEventListener("change", () => {
    const peer = run(selector.value);
    if (!peer?.settings) {
      output.innerHTML = original;
      return;
    }
    const keys = Object.entries(RECIPE_LABELS).filter(([key]) => Object.hasOwn(entry.settings, key) || Object.hasOwn(peer.settings, key));
    const changed = keys.filter(([key]) => entry.settings[key] !== peer.settings[key]).length;
    output.innerHTML = `<div class="table-wrap"><table class="data-table recipe-table"><thead><tr>
      <th scope="col">Setting</th><th scope="col">${esc(entry.title)}</th><th scope="col">${esc(peer.title)}</th></tr></thead><tbody>
      ${keys.map(([key, label]) => {
        const differs = entry.settings[key] !== peer.settings[key];
        return `<tr${differs ? ' class="recipe-changed"' : ""}><td>${label}${differs ? '<small>Different</small>' : ""}</td>
          <td class="mono">${esc(recipeValue(key, entry.settings[key]))}</td><td class="mono">${esc(recipeValue(key, peer.settings[key]))}</td></tr>`;
      }).join("")}</tbody></table></div><p class="source-note">${number(changed, 0)} of ${number(keys.length, 0)} settings differ or are absent from one record.</p>`;
  });
}

function runDetails(entry) {
  if (!entry) return `<aside id="run-detail" class="card panel"><div class="card-head"><h2>Run details</h2></div>
    ${placeholder("Select an experiment", "Inspect its status, compute budget, recorded metrics, and artifact references.")}</aside>`;
  const details = [
    ["Stage", currentStage(entry)], ["Recorded", dateOf(entry)], ["Compute billed", usd(entry.cost_usd, 4)],
    ["Compute estimate", usd(entry.estimate_usd, 4)], ["Cost stop", usd(entry.cost_limit_usd)],
    ["Updates", number(entry.updates, 0)], ["Training rows", number(entry.rows, 0)],
    ["Throughput", Number.isFinite(entry.slots_per_second) ? `${number(entry.slots_per_second, 0)} slots/s` : "—"],
  ].filter(([, value]) => value !== "—");
  if (entry.seed != null) details.push(["Seed", number(entry.seed, 0)]);
  if (entry.commit) details.push(["Commit", entry.commit]);
  if (entry.selected_update != null) details.push(["Selected update", number(entry.selected_update, 0)]);
  const artifacts = snapshot.artifacts.filter((artifact) => artifact.run_id === entry.id);
  const keys = metricKeys([entry]);
  const highlighted = ["loss", "validation/english/bpb", "validation/python/bpb", "tokens_per_second"].filter((key) => keys.includes(key));
  const displayed = [...new Set([...highlighted, ...keys])].slice(0, 4);
  return `<aside id="run-detail" class="card panel">
    <div class="card-head"><div><h2>${esc(entry.title)}</h2><p class="mono">${esc(entry.id)}</p></div>${badge(entry.status)}</div>
    <p class="run-description">${esc(entry.description || "Numeric records found for this experiment.")}</p>
    <dl class="run-info">${details.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl>
    ${displayed.length ? `<div class="section-top"><h3>Latest recorded values</h3><ul class="divider-list">${displayed.map((key) => (
      `<li><div><strong>${esc(metricLabel(key))}</strong><small class="mono">${metricValue(last(entry, key))} · ${values(entry, key).length} samples</small></div>${miniLine(values(entry, key))}</li>`
    )).join("")}</ul></div>` : `<p class="source-note">Metric series will appear when updates are recorded for this run.</p>`}
    ${artifacts.length ? `<div class="section-top"><h3>Artifacts</h3><ul class="divider-list">${artifacts.map((item) => (
      `<li><div><strong>${esc(item.title)}</strong><small class="mono">${esc(item.sha256 || "Hash unavailable")}</small></div>${badge(item.status)}</li>`
    )).join("")}</ul></div>` : ""}
    ${recipeView(entry)}
    <div class="inline-actions">${keys.length ? `<button class="button small" type="button" id="focus-run-metrics">${icon("activity", 16)}Open metrics</button>` : ""}
    ${artifacts.length ? linkButton("#data", "View data & artifacts", "", "small plain") : ""}</div>
    <p class="source-note">Source: ${esc(entry.source || "Local run record")}</p>
  </aside>`;
}

function experiments(id) {
  const mode = run(id) ?? sortedRuns()[0];
  const stageNames = [...new Set(runs().map((entry) => entry.stage))];
  const statuses = [...new Set(runs().map((entry) => entry.status))];
  view.innerHTML = heading("Experiments", "Browse recorded runs and staged work. Open a run to inspect its metrics, checkpoints, and provenance.",
    linkButton("#metrics", "Compare metrics", "activity", "primary")
  ) + `<div class="run-layout">
    <section class="card panel">
      <div class="card-head"><div><h2>Run registry</h2><p id="run-count">${runs().length} recorded runs</p></div></div>
      <div class="filters">
        <label class="control search">Search<input id="run-query" type="search" placeholder="Name or run ID" value="${esc(state.runQuery)}"></label>
        <label class="control">Stage<select id="stage-filter"><option value="">All stages</option>${selectionOptions(stageNames, state.runStage, (key) => STAGES[key] || words(key))}</select></label>
        <label class="control">State<select id="status-filter"><option value="">All states</option>${selectionOptions(statuses, state.runStatus, words)}</select></label>
        <label class="control">Sort by<select id="sort-filter">${selectionOptions(["recent", "name", "cost"], state.sort, words)}</select></label>
      </div>
      <div id="run-results"></div>
    </section>${runDetails(mode)}</div>${footer()}`;
  function filter() {
    const query = state.runQuery.trim().toLowerCase();
    const selected = sortedRuns(runs().filter((entry) => (
      (!state.runStage || entry.stage === state.runStage) &&
      (!state.runStatus || entry.status === state.runStatus) &&
      (!query || `${entry.title} ${entry.id} ${entry.description ?? ""}`.toLowerCase().includes(query))
    )), state.sort);
    document.querySelector("#run-count").textContent = `${selected.length} of ${runs().length} recorded runs`;
    document.querySelector("#run-results").innerHTML = runTable(selected, mode?.id);
  }
  for (const [selector, key, event] of [
    ["#run-query", "runQuery", "input"], ["#stage-filter", "runStage", "change"],
    ["#status-filter", "runStatus", "change"], ["#sort-filter", "sort", "change"],
  ]) {
    document.querySelector(selector).addEventListener(event, (evt) => {
      state[key] = evt.currentTarget.value;
      filter();
    });
  }
  filter();
  bindRecipeComparison(mode);
  document.querySelector("#focus-run-metrics")?.addEventListener("click", () => {
    state.axis = metricUnit(mode);
    state.comparison = new Set([mode.id]);
    state.metric = mode.metrics.loss ? "loss" : metricKeys([mode])[0];
    location.hash = "#metrics";
  });
}

function suitableDefault(entries, keys) {
  const axis = entries[0] ? metricUnit(entries[0]) : "";
  const priority = axis === "tokens" ? ["validation/english/bpb", "validation/python/bpb", "loss"] : ["loss", "tokens_per_second"];
  return priority.find((key) => keys.includes(key)) || keys[0];
}

function exportCsv(key, series) {
  const field = (name) => {
    const source = String(name);
    const safe = /^[=+\-@\t\r]/.test(source) ? "'" + source : source;
    return '"' + safe.replaceAll('"', '""') + '"';
  };
  const rows = ["run,axis,step,metric,value"];
  for (const entry of series) for (const [step, value] of values(entry, key)) {
    rows.push([field(entry.id), field(metricUnit(entry)), step, field(key), value].join(","));
  }
  const url = URL.createObjectURL(new Blob([rows.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "scratchcoder-metrics.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}

function metrics() {
  const available = runs().filter((entry) => metricKeys([entry]).length);
  const axes = [...new Set(available.map(metricUnit))];
  if (!axes.includes(state.axis)) state.axis = axes.includes("updates") ? "updates" : axes[0];
  const compatible = available.filter((entry) => metricUnit(entry) === state.axis);
  const keys = metricKeys(compatible);
  if (!keys.includes(state.metric)) state.metric = suitableDefault(compatible, keys);
  const selectedKey = state.metric;
  const selectable = compatible.filter((entry) => values(entry, selectedKey).length);
  const defaultRuns = selectable.filter((entry) => entry.stage !== "smoke");
  if (!state.comparison.size || !selectable.some((entry) => state.comparison.has(entry.id))) {
    state.comparison = new Set((defaultRuns.length ? defaultRuns : selectable).slice(0, 3).map((entry) => entry.id));
  }
  const selected = selectable.filter((entry) => state.comparison.has(entry.id));
  const legendColor = (entry) => COLORS[selectable.indexOf(entry) % COLORS.length];
  const xLabel = AXES[state.axis] || words(state.axis);
  const label = selectedKey ? metricLabel(selectedKey) : "Metric";
  view.innerHTML = heading("Metrics", "Overlay recorded values from comparable runs. Inspect samples, track learning dynamics, and export the series you’re viewing.",
    linkButton("#observability", "Open observability", "pulse")
  ) + (axes.length ? `<section class="card panel">
    <div class="card-head"><div><h2>Metric explorer</h2><p>Compare series on the same horizontal axis</p></div>
      <button class="button small" type="button" id="download-series" ${selected.length ? "" : "disabled"}>${icon("download", 16)}Export CSV</button></div>
    <div class="metric-controls">
      <label class="control">Horizontal axis<select id="metric-axis">${selectionOptions(axes, state.axis, (axis) => AXES[axis] || words(axis))}</select></label>
      <label class="control">Metric<select id="metric-key">${selectionOptions(keys, selectedKey, metricLabel)}</select></label>
    </div>
    <p class="controls-note">${esc(METRICS[selectedKey]?.[1] || "Values use the units found in the recorded metric series.")}</p>
    <div class="run-pickers" aria-label="Runs to compare">${selectable.map((entry) => `
      <button class="run-chip" type="button" data-run-chip="${esc(entry.id)}" aria-pressed="${state.comparison.has(entry.id)}"><span class="legend-key" style="--swatch:${legendColor(entry)}"></span>${esc(entry.title)}</button>`).join("")}</div>
    <div class="plot" id="metric-chart"></div>
    <p class="source-note">Each point is a recorded value. Rehearsal checkpoints and smoke-test telemetry have different protocols. Use sample counts and source labels to interpret comparisons.</p>
  </section>
  <section class="card panel">
    <div class="card-head"><div><h2>Series summary</h2><p>${esc(label)} · ${esc(xLabel)}</p></div></div>
    ${selected.length ? `<div class="table-wrap"><table class="data-table"><thead><tr><th scope="col">Experiment</th>
        <th class="num" scope="col">Samples</th><th class="num" scope="col">Last position</th><th class="num" scope="col">Latest</th>
        <th class="num" scope="col">Min</th><th class="num" scope="col">Max</th></tr></thead><tbody>
      ${selected.map((entry) => {
        const series = values(entry, selectedKey);
        const scalars = series.map(([, value]) => value);
        const [step, value] = series.at(-1);
        return `<tr><td><a class="table-link" href="${routeTo("experiments", entry.id)}">${esc(entry.title)}</a><small>${esc(entry.source)}</small></td>
          <td class="num mono">${number(series.length, 0)}</td><td class="num mono">${number(step, 0)}</td><td class="num mono">${metricValue(value)}</td>
          <td class="num mono">${metricValue(Math.min(...scalars))}</td><td class="num mono">${metricValue(Math.max(...scalars))}</td></tr>`;
      }).join("")}</tbody></table></div>` : placeholder("No selected series", "Select a run to see sample counts and recorded ranges.")}
  </section>` : `<section class="card panel">${placeholder("No metric series detected", "Add existing run records to the selected checkout to populate this view.")}</section>`) + footer();

  const chart = document.querySelector("#metric-chart");
  if (!chart) return;
  function plot() {
    lineChart(chart, selected.map((entry) => ({
      title: entry.title, values: values(entry, selectedKey), color: legendColor(entry),
    })), { label, xLabel });
  }
  plot();
  chartRedraw = plot;
  document.querySelector("#metric-axis").addEventListener("change", (event) => {
    state.axis = event.currentTarget.value;
    state.metric = null;
    state.comparison.clear();
    metrics();
    document.querySelector("#metric-axis").focus();
  });
  document.querySelector("#metric-key").addEventListener("change", (event) => {
    state.metric = event.currentTarget.value;
    metrics();
    document.querySelector("#metric-key").focus();
  });
  document.querySelector("#download-series").addEventListener("click", () => exportCsv(selectedKey, selected));
  document.querySelectorAll("[data-run-chip]").forEach((button) => button.addEventListener("click", () => {
    const id = button.dataset.runChip;
    if (state.comparison.has(id)) {
      if (selected.length <= 1) return;
      state.comparison.delete(id);
    } else state.comparison.add(id);
    metrics();
    [...document.querySelectorAll("[data-run-chip]")].find((element) => element.dataset.runChip === id)?.focus();
  }));
}

function countText(record) {
  const { passed, total, covered } = record.counts ?? {};
  if (Number.isFinite(passed) && Number.isFinite(total)) return `${number(passed, 0)} / ${number(total, 0)}`;
  if (Number.isFinite(covered) && Number.isFinite(total)) return `${number(covered, 0)} covered / ${number(total, 0)}`;
  return "—";
}

function diagnostics(id) {
  const available = runs().filter((entry) => ["updates", "steps"].includes(metricUnit(entry))
    && ["loss", "validation/dev/loss", "gradient_norm", "learning_rate", "tokens_per_second", "step_seconds"]
      .some((key) => values(entry, key).length));
  const entry = available.find((item) => item.id === id)
    || available.find((item) => item.id === state.diagnosticRun)
    || available.find((item) => item.stage !== "smoke")
    || available[0];
  const title = heading("Training diagnostics", "Inspect loss, optimizer behavior, and update timing for one recorded run.",
    linkButton("#metrics", "Compare runs", "activity"));
  if (!entry) {
    view.innerHTML = title + `<section class="card panel">${placeholder(
      "No update telemetry", "Training and smoke-test logs appear here when supported records are present."
    )}</section>` + footer();
    return;
  }
  state.diagnosticRun = entry.id;
  const grid = diagnosticGrid(entry, state.diagnosticWindow);
  view.innerHTML = title + `<div class="card diagnostic-controls">
    <label class="control">Training run<select id="diagnostic-run">${selectionOptions(
      available.map((item) => item.id), entry.id, (key) => run(key).title
    )}</select></label>
    <label class="control">Samples per metric<select id="diagnostic-window">${selectionOptions(
      [0, 25, 100], state.diagnosticWindow, (value) => value ? `Last ${value} recorded values` : "All retained values"
    )}</select></label>
    ${linkButton(routeTo("experiments", entry.id), "Run details", "flask", "small plain")}
  </div>${grid.html}<p class="source-note">${esc(entry.source)}. Panels use retained samples and their recorded units. Validation can be sampled at different updates from the training metrics.</p>${footer()}`;
  chartRedraw = () => grid.draw(view);
  chartRedraw();
  document.querySelector("#diagnostic-run").addEventListener("change", (event) => {
    state.diagnosticRun = event.currentTarget.value;
    history.replaceState(null, "", routeTo("diagnostics", state.diagnosticRun));
    diagnostics(state.diagnosticRun);
    document.querySelector("#diagnostic-run").focus();
  });
  document.querySelector("#diagnostic-window").addEventListener("change", (event) => {
    state.diagnosticWindow = Number(event.currentTarget.value);
    diagnostics(entry.id);
    document.querySelector("#diagnostic-window").focus();
  });
}

function passRate(record) {
  const { passed, total } = record.counts ?? {};
  if (Number.isFinite(passed) && Number.isFinite(total) && total > 0) return passed / total;
  return record.rates?.full_pass_share;
}

function scoreRows(entries) {
  if (!entries.length) return placeholder("No scorecards in this view", "Completed evaluation records appear as they are saved locally.");
  return `<div class="table-wrap"><table class="data-table"><thead><tr>
      <th scope="col">Scorecard</th><th scope="col">Checkpoint</th><th scope="col">Split</th>
      <th scope="col" class="num">Count</th><th scope="col" class="num">Pass rate</th></tr></thead><tbody>
      ${entries.map((record) => {
        const sourceRun = run(record.run_id);
        return `<tr><td class="sticky-name"><strong>${esc(record.title)}</strong><small>${esc(record.description || record.source)}</small></td>
          <td>${sourceRun ? `<a class="table-link" href="${routeTo("experiments", sourceRun.id)}">${esc(sourceRun.title)}</a>` : "—"}</td>
          <td>${esc(record.split || STAGES[record.stage] || words(record.stage))}</td>
          <td class="num mono">${esc(countText(record))}</td><td class="num mono">${pct(passRate(record), 2)}</td></tr>`;
      }).join("")}</tbody></table></div>`;
}

function benchmarkIntervals() {
  const entries = snapshot.benchmarks.filter((record) => (
    record.stage === "benchmark" || record.id === "pool-dev-v2-greedy"
  ) && record.counts?.total > 0 && Number.isFinite(record.counts.passed)).map((record) => ({
    ...record,
    rate: passRate(record),
    limits: wilson(record.counts.passed, record.counts.total),
  }));
  if (!entries.length) return placeholder("No greedy scorecards", "Greedy verdicts with task counts appear here when saved locally.");
  const names = [...new Set(entries.map((record) => record.title))];
  const scale = Math.min(1, Math.max(0.1, Math.ceil(Math.max(...entries.map((record) => record.limits[1])) * 10) / 10));
  const position = (value) => Math.min(100, 100 * value / scale);
  return `<div class="interval-axis" aria-hidden="true"><span>0%</span><span>${pct(scale / 2, 0)}</span><span>${pct(scale, 0)}</span></div>
    <div class="interval-groups">${names.map((name) => `<div class="interval-group">
    <h3>${esc(name)}</h3>${entries.filter((record) => record.title === name).map((record) => {
      const [low, high] = record.limits;
      const short = record.run_id === "run-b" ? "Base (B)" : run(record.run_id)?.title || record.run_id || "—";
      return `<div class="interval-row"><span>${esc(short)}</span>
        <div class="interval-rail" aria-hidden="true" style="--low:${position(low)}%;--high:${position(high)}%;--mean:${position(record.rate)}%">
          <i></i><b></b></div>
        <strong class="mono" title="95% Wilson interval ${pct(low, 2)}–${pct(high, 2)}">${pct(record.rate, 2)}
          <span class="sr-only">, 95% Wilson interval ${pct(low, 2)} to ${pct(high, 2)}</span></strong>
      </div>`;
    }).join("")}</div>`).join("")}</div><p class="source-note">Dots show measured pass rates and lines show 95% Wilson intervals. Each interval describes its own scorecard.</p>`;
}

const FUNNEL = [
  ["instances", "Attempts"], ["closed_or_recovered", "Closed code block"], ["parseable", "Parsed edit"],
  ["one_shown_function", "One shown function"], ["target_function", "Target function"], ["applied_target_edit", "Applied target edit"],
  ["public_passed", "Public tests passed"], ["solved", "Solved"],
];

const AGENT_MODELS = [["sft-1b", "Run 1b"], ["sft-1c", "Run 1c"]];

function evaluationFunnel(entries) {
  const records = entries.filter((row) => row.funnel?.instances > 0);
  if (!records.length) return placeholder("No recorded funnel", "This scorecard provides solve counts only.");
  return `<div class="funnel-table" role="table" aria-label="Agent outcome counts per attempt">
    <div class="funnel-row funnel-head" role="row" style="--funnel-series:${records.length}">
      <span role="columnheader">Stage reached</span>
      ${records.map((row, index) => `<span role="columnheader"><i class="legend-key" aria-hidden="true" style="--swatch:${COLORS[index % COLORS.length]}"></i> ${esc(row.displayLabel)}</span>`).join("")}
    </div>
    ${FUNNEL.map(([key, title]) => `<div class="funnel-row" role="row" style="--funnel-series:${records.length}">
      <span role="rowheader">${title}</span>
      ${records.map((row, index) => {
        const value = row.funnel[key];
        const max = row.funnel.instances;
        if (!Number.isFinite(value)) return '<span role="cell" class="mono">—</span>';
        const width = Math.max(0, Math.min(100, value / max * 100));
        return `<span role="cell" class="funnel-cell"><span class="bar-track" aria-hidden="true"><i style="width:${width}%;background:${COLORS[index % COLORS.length]}"></i></span>
          <span class="mono">${number(value, 0)} / ${number(max, 0)}</span></span>`;
      }).join("")}</div>`).join("")}
    </div>`;
}

function evaluation() {
  const categories = ["all", "benchmark", "development", "agent"];
  const group = snapshot.benchmarks.filter((entry) => state.evaluation === "all" || entry.stage === state.evaluation);
  const agent = snapshot.benchmarks.filter((entry) => entry.stage === "agent");
  const splits = [...new Set(agent.map((entry) => entry.split))].sort();
  if (!splits.includes(state.funnelSplit)) state.funnelSplit = splits[0];
  const selected = AGENT_MODELS.flatMap(([id, displayLabel]) => agent
    .filter((entry) => entry.run_id === id && entry.split === state.funnelSplit && entry.condition === state.funnelMode)
    .map((entry) => ({ ...entry, displayLabel })));
  const admission = snapshot.gates.find((entry) => entry.id === "rl-admission");
  const modes = [["single", "Single attempt"], ["repair-3", "Repair-3"]];
  const coverage = (id, mode) => {
    const entries = agent.filter((entry) => entry.run_id === id && entry.condition === mode);
    const counts = sums(entries);
    return counts ? `<strong class="mono">${number(counts[0], 0)} / ${number(counts[1], 0)}</strong>
      <small>${esc(entries.map((entry) => entry.split).join(", "))}</small>` : "—";
  };
  view.innerHTML = heading("Evaluation", "Inspect functional correctness across published benchmarks, the development pool, and repository-editing cases.") + `
    <div class="row-grid">
      <section class="card panel">
        <div class="card-head"><div><h2>Greedy coding scores</h2><p>Pass rates and uncertainty by checkpoint</p></div>${icon("target")}</div>
        ${benchmarkIntervals()}
      </section>
      <section class="card panel">
        <div class="card-head"><div><h2>Agent development solves</h2><p>Count of solved attempts across recorded cases</p></div></div>
        <div class="table-wrap"><table class="data-table"><thead><tr><th scope="col">Checkpoint</th>
          ${modes.map(([, label]) => `<th scope="col">${label}</th>`).join("")}</tr></thead><tbody>
          ${AGENT_MODELS.map(([id, label]) => `<tr><th scope="row">${label}</th>
            ${modes.map(([mode]) => `<td>${coverage(id, mode)}</td>`).join("")}</tr>`).join("")}
        </tbody></table></div>
        <p class="source-note">The same case and decoding settings are used in each matched cohort. Repair-3 allows up to three edit turns with test feedback.</p>
        ${admission ? `<div class="section-top health-item"><div class="health-title"><h3>RL task admission</h3>${badge(admission.status)}</div>
          <p>${number(admission.counts?.eligible, 0)} eligible against a floor of ${number(admission.counts?.floor, 0)} for the planned comparison.</p></div>` : ""}
      </section>
    </div>
    <section class="card panel">
      <div class="card-head"><div><h2>Agent edit funnel</h2><p>Compare where attempts reached each stage by checkpoint</p></div></div>
      <div class="filters"><div class="segmented" role="group" aria-label="Funnel condition">${modes.map(([key, label]) => `
        <button type="button" class="segment" data-funnel="${key}" aria-pressed="${key === state.funnelMode}">${label}</button>`).join("")}</div>
        ${splits.length > 1 ? `<div class="segmented" role="group" aria-label="Development cohort">${splits.map((split) => `
          <button type="button" class="segment" data-funnel-split="${esc(split)}" aria-pressed="${split === state.funnelSplit}">${esc(split)}</button>`).join("")}</div>` : ""}</div>
      ${evaluationFunnel(selected)}
      <p class="source-note">Each value counts attempts that reached the stage at least once. Repeated model turns within an attempt count toward the same denominator.</p>
      ${agentBreakdown(selected)}
    </section>
    <section class="card panel">
      <div class="card-head"><div><h2>Scorecards</h2><p>Recorded denominators and protocols</p></div></div>
      <div class="filters"><div class="segmented" role="group" aria-label="Filter scorecards">${categories.map((key) => `
        <button type="button" class="segment" data-eval="${key}" aria-pressed="${key === state.evaluation}">${STAGES[key] || "All"}</button>`).join("")}</div></div>
      ${scoreRows(group)}
    </section>${footer()}`;
  document.querySelectorAll("[data-funnel]").forEach((button) => button.addEventListener("click", () => {
    state.funnelMode = button.dataset.funnel;
    evaluation();
    document.querySelector(`[data-funnel="${state.funnelMode}"]`).focus();
  }));
  document.querySelectorAll("[data-funnel-split]").forEach((button) => button.addEventListener("click", () => {
    state.funnelSplit = button.dataset.funnelSplit;
    evaluation();
    document.querySelector(`[data-funnel-split="${state.funnelSplit}"]`).focus();
  }));
  document.querySelectorAll("[data-eval]").forEach((button) => button.addEventListener("click", () => {
    state.evaluation = button.dataset.eval;
    evaluation();
    document.querySelector(`[data-eval="${state.evaluation}"]`).focus();
  }));
}

function dataView() {
  const mix = Number.isFinite(snapshot.dataset?.rows) ? snapshot.dataset : null;
  const fmtBytes = (value) => Number.isFinite(value)
    ? value >= 1048576 ? `${number(value / 1048576, 1)} MiB` : `${number(value / 1024, 1)} KiB` : "—";
  const tokenCount = (mix?.agent_loss_tokens ?? 0) + (mix?.replay_loss_tokens ?? 0);
  const ratio = tokenCount > 0 ? mix.agent_loss_tokens / tokenCount : null;
  const chips = [
    ["Agent rows", mix?.agent_rows], ["Replay rows", mix?.replay_rows], ["Templates", mix?.agent_templates],
    ["Task families", mix?.agent_families], ["Distinct replies", mix?.distinct_replies], ["Loss tokens", tokenCount || null],
  ].filter(([, value]) => Number.isFinite(value));
  view.innerHTML = heading("Data & artifacts", "Inspect training mix composition and follow the checkpoint and tokenizer references used by each run.") + `
    <div class="row-grid">
      <section class="card panel">
        <div class="card-head"><div><h2>Agent fine-tuning mix</h2><p>Rows and assistant loss tokens</p></div>
          ${mix?.rows != null ? `<span class="badge">${number(mix.rows, 0)} rows</span>` : ""}</div>
        ${mix ? `<dl class="run-info">${chips.map(([label, value]) => `<div><dt>${label}</dt><dd class="mono">${number(value, 0)}</dd></div>`).join("")}</dl>
          ${Number.isFinite(ratio) ? `<div class="stat-band" aria-hidden="true">
            <span style="width:${ratio * 100}%;background:${COLORS[0]}"></span><span style="width:${(1 - ratio) * 100}%;background:${COLORS[1]}"></span></div>
            <ul class="plot-legend"><li><span class="legend-key"></span>Agent ${pct(ratio, 2)}</li><li><span class="legend-key" style="--swatch:${COLORS[1]}"></span>Replay ${pct(1 - ratio, 2)}</li></ul>` : ""}
          <p class="source-note">Source: ${esc(mix.source || "Local mix record")}</p>`
          : placeholder("No mix record found", "The selected checkout needs its local training mix manifest.")}
      </section>
      <section class="card panel">
        <div class="card-head"><div><h2>Model lineage</h2><p>From mixed pretraining to agent fine-tuning</p></div>${icon("layers")}</div>
        <ol class="lineage-list">
          <li><a href="${routeTo("experiments", "run-b")}"><strong>Mixed base model</strong></a><small>Trains the S decoder on mixed English and Python.</small></li>
          <li><a href="${routeTo("experiments", "sft-1b")}"><strong>Supervised checkpoint</strong></a><small>Adapts the base model to the project’s chat and code format.</small></li>
          <li><a href="${routeTo("experiments", "sft-1c")}"><strong>Agent fine-tuning</strong></a><small>Continues the selected SFT checkpoint with edit and repair supervision.</small></li>
        </ol>
        <p class="source-note"><a href="#architecture">Inspect parameter shapes and inference</a></p>
      </section>
    </div>
    <section class="card panel">
      <div class="card-head"><div><h2>Artifact registry</h2><p>Safe identifiers and provenance from local receipts</p></div><span class="badge">${snapshot.artifacts.length} records</span></div>
      ${snapshot.artifacts.length ? `<div class="table-wrap"><table class="data-table"><thead><tr><th scope="col">Artifact</th>
        <th scope="col">Experiment</th><th scope="col">State</th><th scope="col">SHA-256 prefix</th><th scope="col" class="num">Size</th></tr></thead><tbody>
        ${snapshot.artifacts.map((artifact) => `<tr><td class="sticky-name"><strong>${esc(artifact.title)}</strong><small>${esc(artifact.source)}</small></td>
          <td><a class="table-link" href="${routeTo("experiments", artifact.run_id)}">${esc(run(artifact.run_id)?.title || artifact.run_id)}</a></td>
          <td>${badge(artifact.status)}</td><td class="mono">${esc(artifact.sha256 || "—")}</td><td class="num mono">${fmtBytes(artifact.bytes)}</td></tr>`).join("")}
        </tbody></table></div>` : placeholder("No artifact receipts", "Artifact identities appear when the local records include them.")}
    </section>
    <div class="resource-grid">
      ${resource("Tokenizer freeze", "Vocabulary, special tokens, and compression measurements.", `${DOCS}/tokenizer-freeze.md`)}
      ${resource("Data preparation", "Rehearsal corpus mix, provenance, and exclusions.", `${DOCS}/rehearsal-data.md`)}
      ${resource("Training recipe", "Optimizer, packing, validation, and checkpoint policy.", `${DOCS}/training-recipe.md`)}
    </div>${footer()}`;
}

function observability() {
  const costRecords = runs().filter((entry) => Number.isFinite(entry.cost_usd));
  const knownSpend = costRecords.reduce((total, entry) => total + entry.cost_usd, 0);
  const launch = run("sft-1c");
  const attempts = launch?.operations?.attempts ?? [];
  const budget = budgetChart(launch?.operations?.budget, launch?.operations?.recorded_stages);
  const probes = runs().filter((entry) => entry.probe?.batches?.length);
  view.innerHTML = heading("Observability", "Inspect launch evidence, compute limits, and saved health checks.",
    `<a href="/legacy" class="button" target="_blank" rel="noopener">${icon("external", 16)} Open original dashboard</a>`
  ) + `
  <div class="operations-grid">
    <section class="card panel">
      <div class="card-head"><div><h2>Run 1c launch record</h2><p>Saved controller receipts</p></div>${launch ? badge(launch.status) : ""}</div>
      ${attempts.length ? `<ol class="attempt-list">${attempts.map((attempt) => `<li>
        <div class="attempt-header"><time datetime="${esc(attempt.at)}">${esc(launchTime(attempt.at))}</time>${badge(attempt.status)}</div>
        <p>The provider could not allocate the requested Secure A40. The receipt records zero matching Pods.</p>
        ${attempt.requires_approval ? '<small>Another request requires owner approval.</small>' : ""}
      </li>`).join("")}</ol>` : placeholder("No capacity refusals recorded", "The controller’s saved capacity receipts appear here.")}
      ${launch ? `<div class="inline-actions">${linkButton("#experiments/sft-1c", "Inspect Run 1c", "flask", "small plain")}</div>` : ""}
      <p class="source-note">Historical receipts. Current GPU availability is unknown.</p>
    </section>
    ${budget}
    <section class="card panel">
      <div class="card-head"><div><h2>Recorded gates</h2><p>Readiness and validation evidence</p></div></div>
      ${snapshot.gates.length ? snapshot.gates.map((gate) => `<div class="health-item"><div class="health-title">
        <h3>${esc(gate.title)}</h3>${badge(gate.status)}</div><p>${esc(gate.description)}</p>
        ${gate.counts?.floor > 0 ? `<progress class="gate-progress" aria-label="RL task admission" value="${Math.min(gate.counts.eligible, gate.counts.floor)}" max="${gate.counts.floor}"></progress>
          <small>${number(gate.counts.eligible, 0)} eligible / ${number(gate.counts.floor, 0)} required · ${number(gate.counts.shortfall, 0)} short</small>` : ""}
      </div>`).join("") : placeholder("No recorded gates", "Gate results appear when verification receipts are available.")}
    </section>
    <section class="card panel">
      <div class="card-head"><div><h2>Recorded compute spend</h2><p>Billed amounts with available evidence</p></div>
        <strong class="mono">${costRecords.length ? usd(knownSpend) : "—"}</strong></div>
      ${costRecords.length ? `<ul class="divider-list">${costRecords.map((entry) => `<li>
        <a class="table-link" href="${routeTo("experiments", entry.id)}">${esc(entry.title)}</a><span class="mono">${usd(entry.cost_usd, 4)}</span></li>`).join("")}</ul>`
        : placeholder("No billing receipts", "Saved billed amounts appear here when available.")}
    </section>
  </div>
  ${probes.map(probeChart).join("")}
  <details class="card panel legacy-panel">
    <summary><strong>Original training dashboard</strong></summary>
    <iframe class="legacy-frame" title="Original coding agent observability dashboard" src="/legacy" loading="lazy" sandbox="allow-scripts"></iframe>
    <p class="source-note">This viewer reads the original event-log layout. The <a href="#metrics">metric explorer</a> also reads supported rehearsal and post-training records.</p>
  </details>${footer()}`;
}

function route() {
  const [page, rawId] = location.hash.slice(1).split("/", 2);
  let id = "";
  try { id = decodeURIComponent(rawId ?? ""); } catch { /* An invalid deep link keeps the page usable. */ }
  return { page: PAGES.has(page) ? page : "overview", id };
}

let chartRedraw = null;
let resizeTimer;
const handlers = { overview, experiments, metrics, diagnostics, architecture: () => renderArchitecture(view), evaluation, data: dataView, observability };

function render() {
  const { page, id } = route();
  const [, title] = PAGES.get(page);
  document.querySelector("#breadcrumb-current").textContent = title;
  document.title = `${title} · Scratchcoder Console`;
  for (const link of document.querySelectorAll(".nav-link")) {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  chartRedraw = null;
  handlers[page](id);
}

function showMenu(open) {
  sidebar.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", String(open));
  scrim.hidden = !open;
  workspace.inert = open;
  skipLink.inert = open;
  if (open) sidebar.querySelector('[aria-current]')?.focus();
}

function closeMenu() {
  showMenu(false);
  menu.focus();
}

function updateSearch() {
  const query = globalQuery.value.trim().toLowerCase();
  const pages = [...PAGES].map(([page, [, title, glyph]]) => ({
    title, glyph, type: "Page", href: routeTo(page),
  }));
  const candidates = [...pages, ...sortedRuns().map((entry) => ({
    title: entry.title, glyph: "flask", type: "Run", href: routeTo("experiments", entry.id), query: entry.id,
  })), ...metricKeys(runs()).map((key) => ({
    title: metricLabel(key), glyph: "activity", type: "Metric", href: "#metrics", query: key, key,
  }))];
  const matching = query ? candidates.filter((entry) => (
    `${entry.title} ${entry.query || ""} ${entry.type}`.toLowerCase().includes(query)
  )).slice(0, 14) : candidates.slice(0, 11);
  globalResults.innerHTML = matching.length ? matching.map((entry) => `<a class="search-result" href="${entry.href}"${entry.key ? ` data-metric="${esc(entry.key)}"` : ""}>
    ${icon(entry.glyph, 16)}<span>${esc(entry.title)}</span><small>${entry.type}</small></a>`).join("")
    : placeholder("No results", "Try a run ID, a metric name, or a page title.");
}

async function read() {
  refresh.disabled = true;
  refresh.setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/api/snapshot", { cache: "no-store" });
    if (!response.ok) throw new Error("Snapshot unavailable");
    const data = await response.json();
    for (const key of ["runs", "benchmarks", "gates", "artifacts"]) {
      if (!Array.isArray(data[key])) throw new Error("Invalid snapshot");
    }
    snapshot = data;
    lastRead = new Date();
    notice.hidden = true;
  } catch {
    notice.textContent = lastRead ? "Local refresh failed. Showing the last loaded records." : "The local records couldn’t be loaded. Try Refresh to check the selected checkout again.";
    notice.hidden = false;
  } finally {
    refresh.disabled = false;
    refresh.removeAttribute("aria-busy");
    render();
  }
}

renderNav();
refresh.addEventListener("click", read);
skipLink.addEventListener("click", (event) => { event.preventDefault(); view.focus(); });
window.addEventListener("hashchange", () => {
  render();
  showMenu(false);
  window.scrollTo(0, 0);
  view.focus({ preventScroll: true });
});
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => chartRedraw?.(), 150);
});
menu.addEventListener("click", () => showMenu(true));
sidebarClose.addEventListener("click", closeMenu);
sidebar.addEventListener("click", (event) => {
  if (sidebar.classList.contains("open") && event.target.closest("a")) closeMenu();
});
scrim.addEventListener("click", closeMenu);
mobileWidth.addEventListener("change", () => showMenu(false));
document.querySelector("#close-search").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
globalQuery.addEventListener("input", updateSearch);
globalQuery.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown") { event.preventDefault(); globalResults.querySelector("a")?.focus(); }
  if (event.key === "Enter") { event.preventDefault(); globalResults.querySelector("a")?.click(); }
});
globalResults.addEventListener("click", (event) => {
  const selected = event.target.closest("a");
  if (!selected) return;
  if (selected.dataset.metric) {
    const metric = selected.dataset.metric;
    const entry = runs().find((item) => item.stage !== "smoke" && values(item, metric).length)
      || runs().find((item) => values(item, metric).length);
    if (entry) {
      state.axis = metricUnit(entry);
      state.metric = metric;
      state.comparison.clear();
    }
    if (route().page === "metrics") render();
  }
  dialog.close();
});
function searchDialog() {
  if (dialog.open) return;
  globalQuery.value = "";
  updateSearch();
  dialog.showModal();
  globalQuery.focus();
}
document.querySelector("#open-search").addEventListener("click", searchDialog);
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
    event.preventDefault();
    searchDialog();
  } else if (event.key === "Escape" && sidebar.classList.contains("open")) {
    closeMenu();
  }
});
read();
