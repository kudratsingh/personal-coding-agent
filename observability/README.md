# Coding agent offline observability

## Local project console

From the repository root, start the read-only console using Python 3.12:

```sh
python3 -m observability.console
```

Open [the local console](http://127.0.0.1:8765/) or follow the address printed by the server. The console listens on loopback. It includes the existing training metric explorer at `/legacy`. Press Ctrl+C to stop the server.

The console reads the current directory by default. To run its code from a separate checkout and read local project status and run records from another checkout, pass that checkout's path using `--project-root`. Use `--port` to choose another port or pass `--port 0` to let the operating system choose one.

```sh
python3 -m observability.console --project-root /path/to/project-checkout --port 8765
```

### Reading the console

- **Overview and experiments** show the recorded model size, pretraining comparison,
  run states, planned or billed compute, safe recipe settings, and artifact references.
- **Metrics** shows step or token series with run toggles, sample inspection, and
  a CSV export for the current selection. SFT updates and standard rank-zero events
  appear as separate sources. The A/B rehearsal chart shows published checkpoint
  values when raw curves are unavailable.
- **Diagnostics** shows training and validation loss, gradient norm, learning rate,
  token throughput, and update duration for a selected run. Use the window selector
  to inspect recent retained values. The slowest recorded steps show their duration relative
  to the window median and throughput or gradient readings from the same step.
- **Architecture** explains tensor shapes, the tied embedding, parameter counts,
  and the training, inference, and sandbox pipelines. The tensor explorer covers full
  sequences, cached prefill, and single-token decode. The inference estimator shows
  how weight and KV-buffer memory change with batch size and precision.
- **Evaluation and data** show exact denominators, individual Wilson intervals for
  greedy scores, edit and repair funnels, failure classes, and per-attempt resource use.
  Select a cohort and edit budget to compare strictly matched Run 1b and Run 1c results.
  Data views show the agent mix by supervised loss tokens and verified artifact digest prefixes.
- **Observability** shows saved launch outcomes, planned time and cost by stage,
  recorded spend, and readiness gates. Saved generation probes show batch throughput,
  prefill time, padding, and peak CUDA allocation when available. Expand the original
  training dashboard to inspect its compatible SFT update series.

Use the refresh button to reread local records. The console shows missing measurements
as unavailable and distinguishes staged runs, CPU smoke tests, and completed training.
Launch history is based on saved receipts. Resource availability and billing
updates require separate provider checks.
Snapshot JSON includes allowlisted metrics and metadata. Raw logs, task text, sealed
inputs, environment files, credentials, and checkpoint bytes are outside its routes.
The console has no launch controls and does not contact cloud services.

## Offline HTML dashboard

This first slice is a **read-only, offline** training and validation dashboard built from existing local `runs/<run_id>/record.json` and `events-rank0.jsonl` or `events.jsonl`. Nothing in this change touches the trainer, checkpointing, model, sandbox, RunPod monitoring or paid infrastructure.

Run from the repository root:

```sh
uv run --locked python -m observability.dashboard \
  --runs-root runs \
  --output runs/observability/index.html
# Open the generated HTML in your browser.
```

The dashboard shows line plots for existing scalar training metrics (loss, learning rate, gradient norm, throughput) and domain-specific held-out validation, plus basic run status, truncated commit and recorded cost. Use the legend to compare experiments. It does not assert benchmark coding capability and does not modify log files. A partially appended JSONL row is skipped. Nonfinite and nonnumeric values, sensitive fields, and arbitrary log text are ignored.

The generated HTML is self-contained and does not load CDNs or upload metrics. It is placed in the ignored `runs/` directory by default, and **must not be committed or shared without review**. Only regular files in immediate run directories are read; symlinked run folders and symlinked event files are rejected. Maximum 40 runs, 120 metric types and 2,400 sampled points per metric per run; files over 32 MiB are skipped.

**Not in scope:** W&B or MLflow uploads, automatic tracking hooks in existing training processes, real-time provider billing, tracing untrusted code execution, GPUs, metrics ingestion services, or deployment. Future additions should be separate PRs and remain opt-in.
