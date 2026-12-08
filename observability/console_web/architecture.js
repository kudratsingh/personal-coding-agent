const REPOSITORY = "https://github.com/kudratsingh/personal-coding-agent/blob/main";
const S = { vocabulary: 65536, width: 768, context: 1024, layers: 12, heads: 12 };
const HEAD_WIDTH = S.width / S.heads;
const MLP_WIDTH = 4 * S.width;
const number = new Intl.NumberFormat("en-US");

const icons = {
  arrow: '<path d="M5 12h14m-7-7 7 7-7 7"/>',
  external: '<path d="M13 5h6v6m0-6-9 9"/><path d="M19 13v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
  bytes: '<path d="m9 6-6 6 6 6m6-12 6 6-6 6"/>',
  grid: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18M3 15h18M9 3v18m6-18v18"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  output: '<path d="M4 20h16M7 16v-4m5 4V4m5 12V8"/>',
  spark: '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8Z"/>',
  shield: '<path d="M12 22s7-3 7-10V5l-7-3-7 3v7c0 7 7 10 7 10Z"/><path d="m9 12 2 2 4-4"/>',
};

function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round">${icons[name]}</svg>`;
}

function source(path, label) {
  return `<a class="architecture-source" href="${REPOSITORY}/${path}" target="_blank" rel="noopener noreferrer">${label}${icon("external")}</a>`;
}

const stages = [
  {
    id: "tokens",
    icon: "bytes",
    label: "Byte-level BPE",
    shape: "[B, T]",
    title: "Text becomes token IDs",
    description: "The tokenizer splits text into chunks, starts from UTF-8 bytes and applies learned byte-pair merges within each chunk. Code indentation and valid Unicode round-trip. Special token IDs are inserted explicitly by the caller.",
    details: [
      ["Vocabulary", "256 bytes + 16 special IDs + 65,264 merges"],
      ["Token IDs", "0–65,535 · uint16 in shards"],
      ["Sequence", `[B, T] · up to ${number.format(S.context)} tokens per row`],
    ],
    path: "docs/walkthroughs/tokenizer.md",
    link: "Tokenizer walkthrough",
    visual: `<div class="architecture-token-visual" role="img" aria-label="Illustrative single byte pair merge for the word def. Bytes 100, 101, 102 become de, f if d and e have a learned merge.">
      <div class="architecture-visual-label">Illustrative byte-pair merge</div>
      <div class="architecture-token-row"><span>d <small>100</small></span><span>e <small>101</small></span><span>f <small>102</small></span></div>
      <div class="architecture-token-arrow">${icon("arrow")} <span>Merge d + e</span></div>
      <div class="architecture-token-row"><span class="architecture-token-merged">de <small>merged token</small></span><span>f <small>102</small></span></div>
    </div>`,
  },
  {
    id: "embedding",
    icon: "grid",
    label: "Embedding",
    shape: `[B, T, ${S.width}]`,
    title: "Each ID selects one vector",
    description: "The embedding table supplies a learned vector for every token position. Those vectors start the residual stream that passes through the whole decoder. Attention incorporates position later through rotary rotations.",
    details: [
      ["Weight table", `[${number.format(S.vocabulary)}, ${S.width}]`],
      ["Residual stream", `[B, T, ${S.width}]`],
      ["Weight tying", "The output multiplies by this table transposed."],
    ],
    path: "docs/walkthroughs/transformer.md",
    link: "Transformer walkthrough",
    visual: `<div class="architecture-embedding-visual" role="img" aria-label="One token ID selects its row from the embedding matrix, producing one vector with ${S.width} features.">
      <div class="architecture-visual-label">Token ID → row lookup</div>
      <div class="architecture-embedding-matrix" aria-hidden="true">
        ${Array.from({ length: 5 }, (_, row) => `<div class="${row === 2 ? "architecture-embedding-selected" : ""}">${"<i></i>".repeat(8)}</div>`).join("")}
      </div>
      <code>1 token → ${S.width} features</code>
    </div>`,
  },
  {
    id: "blocks",
    icon: "layers",
    label: "Decoder blocks",
    shape: `×${S.layers} · [B, T, ${S.width}]`,
    title: "Attention mixes positions. The MLP mixes features.",
    description: "Each block applies RMSNorm before both branches, then adds each branch’s output to its input. Rotary position encoding rotates query and key feature pairs. The causal mask lets each query read its own and earlier positions.",
    details: [
      ["Queries, keys, values", `[B, ${S.heads}, T, ${HEAD_WIDTH}] each`],
      ["Attention scores", `[B, ${S.heads}, T, T] · scaled by 1/√${HEAD_WIDTH}`],
      ["Exact GELU MLP", `${S.width} → ${number.format(MLP_WIDTH)} → ${S.width} features`],
    ],
    path: "docs/walkthroughs/transformer.md",
    link: "Transformer walkthrough",
    visual: `<div class="architecture-block-visual" role="img" aria-label="One block adds causal attention of the RMS-normalized input, then adds the GELU MLP of the RMS-normalized result. A five-token attention mask allows keys at or before the query position.">
      <div class="architecture-visual-label">Inside one block</div>
      <div class="architecture-block-branch"><code>x + Attn(RMSNorm(x))</code><span>→ y</span></div>
      <div class="architecture-block-branch"><code>y + MLP(RMSNorm(y))</code><span>→ z</span></div>
      <div class="architecture-mask" aria-hidden="true">
        <div class="architecture-mask-grid">${Array.from({ length: 25 }, (_, cell) => `<i class="${cell % 5 <= Math.floor(cell / 5) ? "is-visible" : ""}"></i>`).join("")}</div>
        <div><strong>Causal mask</strong><span>Query rows · key columns</span></div>
      </div>
    </div>`,
  },
  {
    id: "logits",
    icon: "output",
    label: "Tied output",
    shape: "[B, T, V]",
    title: "Project back to the vocabulary",
    description: "The final RMSNorm normalizes the residual stream. Multiplying by the transposed embedding table gives one logit per vocabulary entry. Pretraining scores the next token at each position. Cached decoding projects only the last slot.",
    details: [
      ["Projection", `[B, T, ${S.width}] × [${S.width}, ${number.format(S.vocabulary)}]`],
      ["Training logits", `[B, T, ${number.format(S.vocabulary)}]`],
      ["Cached logits", `[B, ${number.format(S.vocabulary)}]`],
    ],
    path: "src/scratchcoder/model/gpt.py",
    link: "Transformer implementation",
    visual: `<div class="architecture-output-visual" role="img" aria-label="One normalized hidden vector times the transposed embedding table gives one vocabulary-wide vector of logits.">
      <div class="architecture-visual-label">Per-position projection</div>
      <div class="architecture-projection"><code>[1, ${S.width}]</code><span>×</span><code>embeddingᵀ</code></div>
      <div class="architecture-token-arrow">${icon("arrow")}</div>
      <div class="architecture-projection architecture-projection-result"><code>[1, ${number.format(S.vocabulary)}]</code><span>logits</span></div>
    </div>`,
  },
];

const breakdown = [
  { key: "embedding", label: "Shared input / output", rule: `${number.format(S.vocabulary)} × ${S.width}`, count: S.vocabulary * S.width },
  { key: "attention", label: "Attention projections", rule: `${S.layers} × 4 × ${S.width}²`, count: S.layers * 4 * S.width ** 2 },
  { key: "mlp", label: "GELU MLP projections", rule: `${S.layers} × 8 × ${S.width}²`, count: S.layers * 8 * S.width ** 2 },
  { key: "norms", label: "RMSNorm gains", rule: `(2 × ${S.layers} + 1) × ${S.width}`, count: (2 * S.layers + 1) * S.width },
];
const total = breakdown.reduce((sum, { count }) => sum + count, 0);

const training = [
  ["Data preparation", "Record source provenance, split training and validation, then encode approved documents into token shards.", "docs/data.md", "Data policy"],
  ["Base pretraining", "Predict the next token on English and Python with AdamW. The selected recipe mixes the two domains on one schedule.", "docs/rehearsal-runs.md", "Recipe comparison"],
  ["Supervised fine-tuning", "Train on chat-formatted examples and compute cross-entropy on assistant targets.", "docs/walkthroughs/sft-batching.md", "SFT walkthrough"],
  ["On-policy RL", "Sample several completions per task from the current model, grade them in isolation, and update using each reward minus its task group’s mean.", "docs/walkthroughs/rl-update.md", "RL walkthrough"],
];

function parameterChart() {
  let offset = 0;
  const segments = breakdown.map(({ key, count }) => {
    const width = 100 * count / total;
    const segment = `<rect class="architecture-parameter-${key}" x="${offset}" width="${width}" height="1"/>`;
    offset += width;
    return segment;
  });
  return `<svg class="architecture-parameter-bar" viewBox="0 0 100 1" preserveAspectRatio="none" aria-hidden="true">${segments.join("")}</svg>`;
}

const tensorPaths = {
  forward: "The uncached forward pass scores every query against the full sequence, applies a causal mask, and returns logits for every position.",
  prefill: "Prefill processes the whole prompt together and fills each layer’s key and value buffers. The vocabulary projection runs only for the last prompt position.",
  decode: "One new token queries the filled key and value slots, including its own. The attention score matrix has one query row per head.",
};

function tensorExplorer() {
  return `<section class="architecture-card" aria-labelledby="architecture-tensor-title">
    <div class="architecture-section-heading">
      <h2 id="architecture-tensor-title">Tensor shapes by model path</h2>
      ${source("src/scratchcoder/model/gpt.py", "Transformer implementation")}
    </div>
    <div class="architecture-tensor-controls">
      <label class="control">Model path<select id="tensor-path">
        <option value="forward">Uncached forward</option>
        <option value="prefill">Cached prefill</option>
        <option value="decode">Cached decode</option>
      </select></label>
      <label class="control">Batch size<select id="tensor-batch">
        ${[1, 2, 4, 8, 16, 32, 64, 128, 256].map((batch) => `<option>${batch}</option>`).join("")}
      </select></label>
      <div class="architecture-tensor-context">
        <label for="tensor-context">Context tokens</label>
        <span id="tensor-context-value" aria-hidden="true"></span>
        <input id="tensor-context" type="range" min="1" max="${S.context}" value="128">
      </div>
    </div>
    <p id="tensor-path-detail" class="architecture-tensor-detail"></p>
    <table class="architecture-tensor-table" aria-label="Tensor shapes and payload sizes" aria-describedby="tensor-size-note">
      <thead><tr><th scope="col">Tensor</th><th scope="col">Shape</th><th scope="col">Payload</th></tr></thead>
      <tbody id="tensor-rows"></tbody>
    </table>
    <p id="tensor-size-note" class="architecture-parameter-note">Payload is the size of one tensor using int64 token IDs and FP32 floating-point elements. Attention scores describe the reference attention implementation. Total runtime memory depends on dtype, kernel, and allocation behavior.</p>
    <p id="tensor-status" class="sr-only" role="status"></p>
  </section>`;
}

function tensorPayload(shape, itemBytes) {
  const bytes = shape.reduce((size, dimension) => size * dimension, itemBytes);
  const [unit, divisor] = [["GiB", 1024 ** 3], ["MiB", 1024 ** 2], ["KiB", 1024], ["B", 1]]
    .find(([, scale]) => bytes >= scale);
  return `${number.format(bytes / divisor)} ${unit}`;
}

export function describeTensors(mode, batchSize, tokens) {
  const queries = mode === "decode" ? 1 : tokens;
  const logits = mode === "forward" ? [batchSize, queries, S.vocabulary] : [batchSize, S.vocabulary];
  return [
    ["Token IDs", [batchSize, queries], 8],
    ["Residual stream", [batchSize, queries, S.width], 4],
    ["Combined QKV projection", [batchSize, queries, 3 * S.width], 4],
    ["Queries", [batchSize, S.heads, queries, HEAD_WIDTH], 4],
    ["Keys or values (each)", [batchSize, S.heads, tokens, HEAD_WIDTH], 4],
    ["Attention scores", [batchSize, S.heads, queries, tokens], 4],
    ["MLP expansion", [batchSize, queries, MLP_WIDTH], 4],
    ["Output logits", logits, 4],
  ].map(([label, dimensions, itemBytes]) => ({
    label,
    shape: dimensions.map((dimension) => number.format(dimension)).join(" × "),
    payload: tensorPayload(dimensions, itemBytes),
  }));
}

function bindTensorExplorer(container) {
  const path = container.querySelector("#tensor-path");
  const batch = container.querySelector("#tensor-batch");
  const context = container.querySelector("#tensor-context");
  const contextValue = container.querySelector("#tensor-context-value");
  const detail = container.querySelector("#tensor-path-detail");
  const tbody = container.querySelector("#tensor-rows");
  const status = container.querySelector("#tensor-status");

  function update() {
    const mode = path.value;
    context.min = mode === "decode" ? "2" : "1";
    const tokens = Number(context.value);
    const batchSize = Number(batch.value);
    contextValue.textContent = number.format(tokens);
    detail.textContent = tensorPaths[mode];
    tbody.innerHTML = describeTensors(mode, batchSize, tokens).map(({ label, shape, payload }) => `<tr>
      <th scope="row">${label}</th>
      <td><code>${shape}</code></td>
      <td>${payload}</td>
    </tr>`).join("");
  }

  for (const control of [path, batch, context]) {
    control.addEventListener("input", update);
    control.addEventListener("change", () => {
      const logits = tbody.lastElementChild.cells;
      status.textContent = `${path.selectedOptions[0].textContent}, batch ${batch.value}, ${number.format(Number(context.value))} context tokens. Output logits ${logits[1].textContent}, ${logits[2].textContent}.`;
    });
  }
  update();
}

function cacheEstimator() {
  return `<section class="architecture-card" aria-labelledby="architecture-cache-title">
    <div class="architecture-section-heading"><h2 id="architecture-cache-title">Inference memory estimate</h2>
      ${source("docs/walkthroughs/kv-cache.md", "KV cache walkthrough")}</div>
    <div class="cache-layout">
      <div class="cache-controls">
        <label class="control">Batch size<select id="cache-batch">
          ${[1, 8, 32, 64, 128, 256].map((batch) => `<option>${batch}</option>`).join("")}</select></label>
        <label class="control">Weights / cache dtype<select id="cache-dtype">
          <option value="4/2">FP32 / BF16</option><option value="4/4">FP32 / FP32</option>
          <option value="2/2">BF16 / BF16</option></select></label>
        <label class="cache-slider" for="cache-slots">Cache slots per row <output id="cache-slot-value">512</output></label>
        <input class="cache-range" id="cache-slots" type="range" min="1" max="${2 * S.context - 1}" value="512">
      </div>
      <div class="cache-results" aria-live="polite">
        <div id="cache-total"></div>
        <div class="budget-track cache-track" aria-hidden="true">
          <span style="--swatch:var(--arch-accent)" id="cache-weight-bar"></span>
          <span style="--swatch:var(--arch-purple)" id="cache-kv-bar"></span>
        </div>
        <dl><div><dt>Model weights</dt><dd id="cache-weights"></dd></div>
          <div><dt>Key and value buffers</dt><dd id="cache-kv"></dd></div></dl>
      </div>
    </div>
    <p class="architecture-parameter-note">The runner reserves the padded prompt width plus its largest decode budget minus one slot.
      Each layer stores keys and values for every batch row. The estimate covers weights and those two buffers.
      <a href="#observability">See measured peak CUDA allocation</a> for the full recorded probe.</p>
  </section>`;
}

function bindCacheEstimator(container) {
  const batch = container.querySelector("#cache-batch");
  const dtype = container.querySelector("#cache-dtype");
  const slots = container.querySelector("#cache-slots");
  const gib = (bytes) => `${(bytes / 1024 ** 3).toFixed(3)} GiB`;
  function update() {
    const [weightBytes, cacheBytes] = dtype.value.split("/").map(Number);
    const weights = total * weightBytes;
    const kv = 2 * S.layers * S.heads * HEAD_WIDTH * Number(batch.value) * Number(slots.value) * cacheBytes;
    const combined = weights + kv;
    container.querySelector("#cache-slot-value").textContent = number.format(Number(slots.value));
    container.querySelector("#cache-total").textContent = gib(combined);
    container.querySelector("#cache-weights").textContent = gib(weights);
    container.querySelector("#cache-kv").textContent = gib(kv);
    container.querySelector("#cache-weight-bar").style.width = `${100 * weights / combined}%`;
    container.querySelector("#cache-kv-bar").style.width = `${100 * kv / combined}%`;
  }
  for (const field of [batch, dtype, slots]) field.addEventListener("input", update);
  update();
}

function stagePanel(stage) {
  return `<div class="architecture-decoder-detail">
    <h3>${stage.title}</h3>
    <p>${stage.description}</p>
    <dl class="architecture-stage-details">
      ${stage.details.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("")}
    </dl>
    ${source(stage.path, stage.link)}
  </div>
  <div class="architecture-visual">${stage.visual}</div>`;
}

export function renderArchitecture(container) {
  const initialStage = stages[2];
  container.innerHTML = `<div class="architecture-view">
    <header class="architecture-header">
      <div>
        <h1>Architecture</h1>
        <p>From UTF-8 text to next-token logits in the S decoder.</p>
      </div>
      ${source("docs/model.md", "S model specification")}
    </header>

    <section class="architecture-card architecture-decoder" aria-labelledby="architecture-decoder-title">
      <div class="architecture-section-heading">
        <h2 id="architecture-decoder-title">Decoder flow</h2>
        <span>${S.layers} layers · ${S.heads} heads · ${number.format(S.context)} context</span>
      </div>
      <div class="architecture-flow" role="tablist" aria-label="Decoder stages">
        ${stages.map((stage, index) => `<button type="button" role="tab" id="architecture-tab-${stage.id}" aria-controls="architecture-stage" aria-selected="${stage === initialStage}" tabindex="${stage === initialStage ? 0 : -1}">
          <span class="architecture-icon-tile">${icon(stage.icon)}</span>
          <span class="architecture-flow-text"><strong>${stage.label}</strong><code>${stage.shape}</code></span>
          ${index < stages.length - 1 ? `<span class="architecture-flow-arrow">${icon("arrow")}</span>` : ""}
        </button>`).join("")}
      </div>
      <div class="architecture-stage" id="architecture-stage" role="tabpanel" aria-labelledby="architecture-tab-${initialStage.id}" tabindex="0">
        ${stagePanel(initialStage)}
      </div>
      <p class="architecture-shape-key"><code>B</code> batch size <span>·</span> <code>T</code> sequence length <span>·</span> <code>V</code> vocabulary size</p>
    </section>

    ${tensorExplorer()}

    <section class="architecture-card architecture-parameters" aria-labelledby="architecture-parameters-title">
      <div class="architecture-section-heading">
        <h2 id="architecture-parameters-title">Parameter breakdown</h2>
        <span class="architecture-parameter-total"><strong>${number.format(total)}</strong> parameters</span>
      </div>
      ${parameterChart()}
      <dl class="architecture-parameter-grid">
        ${breakdown.map(({ key, label, rule, count }) => `<div>
          <dt><i class="architecture-parameter-${key}" aria-hidden="true"></i>${label}</dt>
          <dd><strong>${number.format(count)}</strong><code>${rule}</code></dd>
        </div>`).join("")}
      </dl>
      <p class="architecture-parameter-note">The total counts the tied matrix once. Projections are bias-free, RoPE adds no weights, and optional query/key RMSNorm is off in this shape.</p>
    </section>

    ${cacheEstimator()}

    <section class="architecture-card" aria-labelledby="architecture-training-title">
      <div class="architecture-section-heading"><h2 id="architecture-training-title">Training pipeline</h2></div>
      <ol class="architecture-training-grid" role="list">
        ${training.map(([label, detail, path, link]) => `<li><h3>${label}</h3><p>${detail}</p>${source(path, link)}</li>`).join("")}
      </ol>
    </section>

    <div class="architecture-runtime-grid">
      <section class="architecture-card" aria-labelledby="architecture-inference-title">
        <div class="architecture-runtime-heading"><span class="architecture-icon-tile">${icon("spark")}</span><h2 id="architecture-inference-title">Cached generation</h2></div>
        <p>Prefill stores the prompt’s keys and values in each layer. Each new position reuses that cache, computes fresh logits and selects a token by greedy or filtered sampling. A stop token or token budget ends decoding.</p>
        ${source("docs/walkthroughs/kv-cache.md", "Generation walkthrough")}
      </section>
      <section class="architecture-card" aria-labelledby="architecture-isolation-title">
        <div class="architecture-runtime-heading"><span class="architecture-icon-tile">${icon("shield")}</span><h2 id="architecture-isolation-title">Isolated execution</h2></div>
        <p>Generated programs run in a disposable Linux container with network access disabled, no inherited secrets, and bounded time, memory, process count and output. The development runner fails closed when its runtime is unavailable.</p>
        ${source("docs/sandbox.md", "Sandbox guide")}
      </section>
    </div>
  </div>`;

  const tabs = Array.from(container.querySelectorAll(".architecture-flow [role='tab']"));
  const panel = container.querySelector("#architecture-stage");
  bindTensorExplorer(container);
  bindCacheEstimator(container);

  function selectStage(index) {
    tabs.forEach((tab, current) => {
      tab.setAttribute("aria-selected", String(current === index));
      tab.tabIndex = current === index ? 0 : -1;
    });
    panel.setAttribute("aria-labelledby", tabs[index].id);
    panel.innerHTML = stagePanel(stages[index]);
    tabs[index].focus();
  }

  for (const [index, tab] of tabs.entries()) {
    tab.addEventListener("click", () => selectStage(index));
    tab.addEventListener("keydown", (event) => {
      const destinations = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (Object.hasOwn(destinations, event.key)) {
        event.preventDefault();
        selectStage(destinations[event.key]);
      }
    });
  }
}
