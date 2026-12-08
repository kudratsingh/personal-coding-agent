import assert from "node:assert/strict";
import test from "node:test";

import { describeTensors } from "../observability/console_web/architecture.js";
import { agentBreakdown, diagnosticGrid } from "../observability/console_web/research.js";

test("reports the uncached forward tensor shapes and FP32 payload sizes", () => {
  const tensors = describeTensors("forward", 1, 128);
  assert.deepEqual(tensors, [
    { label: "Token IDs", shape: "1 × 128", payload: "1 KiB" },
    { label: "Residual stream", shape: "1 × 128 × 768", payload: "384 KiB" },
    { label: "Combined QKV projection", shape: "1 × 128 × 2,304", payload: "1.125 MiB" },
    { label: "Queries", shape: "1 × 12 × 128 × 64", payload: "384 KiB" },
    { label: "Keys or values (each)", shape: "1 × 12 × 128 × 64", payload: "384 KiB" },
    { label: "Attention scores", shape: "1 × 12 × 128 × 128", payload: "768 KiB" },
    { label: "MLP expansion", shape: "1 × 128 × 3,072", payload: "1.5 MiB" },
    { label: "Output logits", shape: "1 × 128 × 65,536", payload: "32 MiB" },
  ]);
  assert.equal(describeTensors("forward", 256, 1024).at(-1).payload, "64 GiB");
});

test("cached paths project one position and only decode has a one-token query", () => {
  const tensor = (mode, label) => describeTensors(mode, 8, 1024).find((entry) => entry.label === label);
  assert.equal(tensor("prefill", "Attention scores").shape, "8 × 12 × 1,024 × 1,024");
  assert.equal(tensor("decode", "Attention scores").shape, "8 × 12 × 1 × 1,024");
  assert.equal(tensor("decode", "Attention scores").payload, "384 KiB");
  assert.deepEqual(tensor("decode", "Keys or values (each)"), tensor("prefill", "Keys or values (each)"));
  assert.deepEqual(tensor("decode", "Output logits"), tensor("prefill", "Output logits"));
  assert.equal(tensor("decode", "Output logits").shape, "8 × 65,536");
  assert.equal(tensor("decode", "Token IDs").payload, "64 B");
});

function timingTable(html) {
  const match = html.match(/<table class="data-table slow-updates-table"[\s\S]+?<\/table>/);
  assert.ok(match, "Expected a table of the slowest recorded updates");
  return match[0];
}

test("ranks timing samples in the selected window with exact-step context", () => {
  const { html } = diagnosticGrid({
    metric_step_unit: "steps",
    metrics: {
      step_seconds: [[4, 4], [1, 100], [2, 8], [3, 9], [3, 4]],
      tokens_per_second: [[2, 40], [3.5, 1234], [4, 20]],
      gradient_norm: [[1, 99], [3, 0], [4, 2]],
    },
  }, 3);
  const table = timingTable(html);

  assert.match(html, /Slowest recorded steps/);
  assert.match(html, /Window median 4 s across 3 timing samples/);
  assert.deepEqual([...table.matchAll(/scope="row" class="mono">(\d+)/g)].map((row) => row[1]), ["2", "3", "4"]);
  assert.match(table, /8 s<small>2× median<\/small>/);
  assert.match(table, /<td class="num mono">40<\/td>\s*<td class="num mono"><span aria-hidden="true">—<\/span><span class="sr-only">Unavailable<\/span><\/td>/);
  assert.match(table, /<td class="num mono">0<\/td>/);
  assert.doesNotMatch(table, /1,234|>99</);
});

test("uses all positive timings for the median and displays at most five", () => {
  const { html } = diagnosticGrid({
    metric_step_unit: "updates",
    metrics: { step_seconds: [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 0], [8, -1]] },
  }, 0);

  assert.match(html, /Slowest recorded updates/);
  assert.match(html, /Window median 3\.5 s across 6 timing samples/);
  assert.deepEqual([...timingTable(html).matchAll(/scope="row" class="mono">(\d+)/g)].map((row) => row[1]), ["6", "5", "4", "3", "2"]);
});

test("explains missing timings in a selected window", () => {
  const { html } = diagnosticGrid({
    metric_step_unit: "updates",
    metrics: { step_seconds: [[1, 6], [2, 0]], tokens_per_second: [[2, 10]] },
  }, 1);

  assert.match(html, /No positive durations are recorded in this window/);
  assert.doesNotMatch(html, /slow-updates-table|NaN|Infinity/);
});

test("agent failure and effort sections use the caller's escaped cohort label", () => {
  const [labeled, fallback] = ["SFT-1c <D06–D10>", undefined].map((displayLabel) => agentBreakdown([{
    displayLabel,
    split: "D06–D10",
    counts: { passed: 0, total: 2 },
    diagnostics: { failure_classes: { formatting: 1 }, generated_tokens: 200 },
  }]));

  assert.match(labeled, /<h4>SFT-1c &lt;D06–D10&gt; · 2 failed attempts<\/h4>/);
  assert.match(labeled, /<dt>SFT-1c &lt;D06–D10&gt;<\/dt>/);
  assert.match(fallback, /<dt>D06–D10<\/dt>/);
});
