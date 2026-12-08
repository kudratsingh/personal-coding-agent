"""Build the local project console snapshot from an explicit artifact allowlist."""

from __future__ import annotations

import json
import math
import re
import stat
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from observability.dashboard import METRIC_FIELDS, _read_events, load_runs

MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_POINTS = 2400
MAX_SAFE_INTEGER = 2**53 - 1
RUN_1B = "runs/posttrain-shared-1b"
RUN_1C = "runs/posttrain-shared-1c"
AGENT_E1 = "runs/agent-dev-20261207-e1"
AGENT_CONDITIONS = ("single", "repair-3")
SMOKE_1C = "runs/posttrain-smoke-1c/run/runs/posttrain-1c-sft"
RUN_STATUS = ("running", "completed", "failed", "stopped")
SHA256 = re.compile(r"[a-f0-9]{64}")
VALIDATION_METRICS = {
    "validation/english/bits_per_byte": "validation/english/bpb",
    "validation/python/bits_per_byte": "validation/python/bpb",
    "validation/english/loss": "validation/english/loss",
    "validation/python/loss": "validation/python/loss",
    "validation/dev/loss": "validation/dev/loss",
}
REHEARSAL_ROWS = {
    "Run A, end of stage 1": ("A", 1_000_000_000),
    "Run A, end of stage 2 (final)": ("A", 2_000_000_000),
    "Run B, mixed (final)": ("B", 2_000_000_000),
}
STAGED_INPUTS = {
    "sft-train": "Training mix",
    "sft-weights": "SFT-1b parent weights",
    "tokenizer": "Tokenizer",
}
SUITES = {"humaneval": "HumanEval", "humaneval-plus": "HumanEval+", "mbpp-plus": "MBPP+"}
FUNNEL_FIELDS = (
    "instances",
    "closed_or_recovered",
    "parseable",
    "one_shown_function",
    "target_function",
    "applied_target_edit",
    "public_passed",
    "solved",
)
AGENT_FAILURE_CLASSES = (
    "grading",
    "tool_interface",
    "context",
    "formatting",
    "action_selection",
    "model_capability",
)
COUNT_SETTINGS = ("batch_size", "accumulation_steps", "sequence_length", "passes", "seed")
SCALAR_SETTINGS = (
    "learning_rate",
    "warmup_fraction",
    "min_lr_ratio",
    "weight_decay",
    "gradient_clip",
)
ENUM_SETTINGS = {
    "precision": ("float32", "bfloat16"),
    "schedule": ("constant", "cosine"),
    "attention": ("fused", "reference"),
    "kept_weights": ("final", "best-dev"),
}
MAX_EVENT_RUNS = 12
MAX_EVENT_SAMPLES = 480
LAUNCH_DIRECTORY = re.compile(r"launch-\d{10}")
LAUNCH_STAGES = {
    "setup": "Setup",
    "probe": "Probe",
    "sft": "Fine-tuning",
    "format-gate": "Format gate",
    "eval-sft": "Generate eval samples",
    "finalization": "Finalization reserve",
}


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _array(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= MAX_SAFE_INTEGER else None


def _number(value: object) -> int | float | None:
    if type(value) is int:
        return value if abs(value) <= MAX_SAFE_INTEGER else None
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _amount(value: object) -> float | None:
    result = _number(value)
    return float(result) if result is not None and result >= 0 else None


def _date(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:T.*)?", value):
        try:
            return date.fromisoformat(value[:10]).isoformat()
        except ValueError:
            pass
    return None


def _timestamp(value: object) -> str | None:
    if isinstance(value, str) and len(value) <= 40:
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is not None:
                return parsed.astimezone(UTC).isoformat(timespec="seconds")
        except (OverflowError, ValueError):
            pass
    return None


def _safe_path(root: Path, relative: str, *, directory: bool = False) -> Path | None:
    """Reject symlinked components and nonregular files beneath the project root."""
    parts = Path(relative).parts
    path = root
    try:
        if not stat.S_ISDIR(path.lstat().st_mode):
            return None
        for index, part in enumerate(parts):
            if part in ("..", ".", "/"):
                return None
            path = path / part
            mode = path.lstat().st_mode
            want_directory = directory or index < len(parts) - 1
            if not (stat.S_ISDIR(mode) if want_directory else stat.S_ISREG(mode)):
                return None
    except OSError:
        return None
    return path


def _text(root: Path, relative: str) -> str | None:
    path = _safe_path(root, relative)
    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            content = stream.read(MAX_RECORD_BYTES + 1)
        if len(content) <= MAX_RECORD_BYTES:
            return content.decode("utf-8")
    except (OSError, UnicodeError):
        pass
    return None


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _record(root: Path, relative: str) -> dict[str, Any]:
    return _object(_json(_text(root, relative) or ""))


def _add(target: dict[str, Any], **values: object) -> None:
    target.update({key: value for key, value in values.items() if value is not None})


def _run(
    run_id: str,
    title: str,
    stage: str,
    status: str,
    description: str,
    source: str,
    metric_step_unit: str = "updates",
) -> dict[str, Any]:
    return {
        "id": run_id,
        "title": title,
        "stage": stage,
        "status": status,
        "description": description,
        "source": source,
        "metric_step_unit": metric_step_unit,
        "metrics": {},
    }


def _rehearsals(root: Path) -> list[dict[str, Any]]:
    """Read the published full-validation table when raw A/B curves are off-machine."""
    doc = _text(root, "docs/rehearsal-runs.md") or ""
    section = re.search(
        r"^## Measured results \((\d{4}-\d{2}-\d{2})\)\s*$([\s\S]*?)(?=^## |\Z)",
        doc,
        re.MULTILINE,
    )
    if section is None:
        return []
    rows: dict[str, dict[int, tuple[float, ...]]] = {"A": {}, "B": {}}
    costs: dict[str, float] = {}
    estimate = None
    for line in section[2].splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] in REHEARSAL_ROWS:
            run_id, tokens = REHEARSAL_ROWS[cells[0]]
            values = [re.fullmatch(r"(\d+\.\d+) / (\d+\.\d+)", cell) for cell in cells[-2:]]
            numbers = tuple(float(item) for match in values if match for item in match.groups())
            if len(numbers) == 4 and all(math.isfinite(value) for value in numbers):
                rows[run_id][tokens] = numbers
        elif len(cells) == 3 and cells[0].startswith("Billed by Runpod ("):
            for run_id, cell in zip(("A", "B"), cells[1:], strict=True):
                if (
                    re.fullmatch(r"\$\d+\.\d{2}", cell)
                    and (cost := _amount(float(cell[1:]))) is not None
                ):
                    costs[run_id] = cost
        if match := re.search(r"cost estimate \$(\d+\.\d{2}) per run", line):
            estimate = _amount(float(match[1]))

    result = []
    for run_id, recipe, description in (
        ("A", "two-stage", "English first, then Python with English replay."),
        ("B", "mixed", "The same training tokens shuffled together."),
    ):
        if 2_000_000_000 not in rows[run_id]:
            continue
        run = _run(
            f"run-{run_id.lower()}",
            f"Run {run_id} · {recipe}",
            "pretraining",
            "completed",
            description,
            "Published rehearsal results",
            "tokens",
        )
        for index, metric in enumerate(
            (
                "validation/english/loss",
                "validation/english/bpb",
                "validation/python/loss",
                "validation/python/bpb",
            )
        ):
            run["metrics"][metric] = [
                [step, values[index]] for step, values in sorted(rows[run_id].items())
            ]
        _add(run, date=_date(section[1]), cost_usd=costs.get(run_id), estimate_usd=estimate)
        result.append(run)
    return result


def _metric_points(series: dict[str, Any], step: object, values: dict[str, Any]) -> None:
    index = _count(step)
    if index is None:
        return
    for key, item in values.items():
        value = _number(item)
        if value is None:
            continue
        points = series.setdefault(key, [])
        points.append([index, value])
        if len(points) > MAX_POINTS:
            points[:] = points[::2] + [points[-1]]


def _sft_metrics(root: Path, base: str, report: dict[str, Any]) -> dict[str, Any]:
    series: dict[str, Any] = {}
    for line in (_text(root, f"{base}/artifacts/sft/updates.jsonl") or "").splitlines():
        row = _object(_json(line))
        _metric_points(
            series, row.get("update"), {key: row.get(key) for key in sorted(METRIC_FIELDS)}
        )
    for item in _array(report.get("quarters")):
        quarter = _object(item)
        sets = _object(quarter.get("by_set"))
        _metric_points(
            series,
            quarter.get("update"),
            {
                "validation/dev/loss": quarter.get("dev_loss"),
                "validation/code/loss": _object(sets.get("sft-code-dev")).get("loss"),
                "validation/language/loss": _object(sets.get("sft-language-dev")).get("loss"),
            },
        )
    return series


def _smoke(root: Path) -> dict[str, Any] | None:
    record = _record(root, f"{SMOKE_1C}/record.json")
    status = record.get("status")
    if status not in RUN_STATUS:
        return None
    run = _run(
        "sft-1c-smoke",
        "SFT-1c CPU smoke",
        "smoke",
        status,
        "Synthetic prelaunch pipeline check.",
        "Local CPU smoke",
    )
    rank_zero = _safe_path(root, f"{SMOKE_1C}/events-rank0.jsonl")
    path = rank_zero or _safe_path(root, f"{SMOKE_1C}/events.jsonl")
    if path is not None:
        series: dict[str, list[list[float]]] = {}
        try:
            _read_events(path, series)
        except (OSError, OverflowError, RecursionError):
            pass
        run["metrics"] = {
            VALIDATION_METRICS.get(key, key): [
                [step, value] for step, value in points if step <= MAX_SAFE_INTEGER
            ]
            for key, points in series.items()
            if key in METRIC_FIELDS or key in VALIDATION_METRICS
        }
    return run


def _posttrain_record(record: dict[str, Any], run: str, kind: str) -> bool:
    return (
        type(record.get("schema_version")) is int
        and record["schema_version"] == 1
        and record.get("kind") == kind
        and record.get("run") == run
    )


def _posttrain_final(
    root: Path,
    run: str,
    stage_record: dict[str, Any],
) -> tuple[dict[str, Any], float | None]:
    pod = stage_record.get("pod_id")
    if not isinstance(pod, str) or re.fullmatch(r"[a-z0-9]{13,16}", pod) is None:
        return {}, None
    controller = f"runs/posttrain-controller/{run}/{pod}"
    report = _record(root, f"{controller}/supervisor/final/report.json")
    binding = stage_record.get("binding_sha256")
    if (
        not _posttrain_record(report, run, "posttrain-run-report")
        or report.get("pod_id") != pod
        or not isinstance(binding, str)
        or SHA256.fullmatch(binding) is None
        or report.get("binding_sha256") != binding
    ):
        return {}, None
    folder = _safe_path(root, controller, directory=True)
    if folder is None:
        return report, None
    try:
        names = sorted(
            (
                path.name
                for path in folder.iterdir()
                if re.fullmatch(r"billing-\d{10}\.json", path.name)
            ),
            reverse=True,
        )[:2]
    except OSError:
        return report, None
    settled = []
    for name in names:
        receipt = _record(root, f"{controller}/{name}")
        if receipt.get("pod_id") == pod and receipt.get("schema_version") == 1:
            settled.append(_amount(_object(receipt.get("totals")).get("totalAmount")))
    return report, settled[0] if len(settled) == 2 and settled[0] == settled[1] else None


def _artifact(
    artifact_id: str,
    run_id: str,
    title: str,
    status: str,
    source: str,
    description: str,
    sha: object,
    size: object,
) -> dict[str, Any] | None:
    size_bytes = _count(size)
    if not isinstance(sha, str) or SHA256.fullmatch(sha) is None or size_bytes is None:
        return None
    return {
        "id": artifact_id,
        "run_id": run_id,
        "title": title,
        "status": status,
        "source": source,
        "description": description,
        "sha256": sha[:12],
        "bytes": size_bytes,
    }


def _training_settings(spec: dict[str, Any]) -> dict[str, Any]:
    """Show only known scalar recipe settings, never adjacent environment fields."""
    settings = _object(spec.get("sft"))
    output: dict[str, Any] = {}
    for key in COUNT_SETTINGS:
        if (value := _count(settings.get(key))) is not None:
            output[key] = value
    for key in SCALAR_SETTINGS:
        if (amount := _amount(settings.get(key))) is not None:
            output[key] = amount
    for key, allowed in ENUM_SETTINGS.items():
        if (item := settings.get(key)) in allowed:
            output[key] = item
    if type(settings.get("compile")) is bool:
        output["compile"] = settings["compile"]
    return output


def _event_log_runs(root: Path) -> list[dict[str, Any]]:
    """Bridge standard rank-zero event logs into the console's metric explorer."""
    records: list[dict[str, Any]] = []
    if (directory := _safe_path(root, "runs", directory=True)) is None:
        return records
    try:
        local = load_runs(directory)
    except (OSError, OverflowError, RecursionError):
        return records
    for item in local:
        metrics = {}
        for raw_key, points in item["series"].items():
            if raw_key not in METRIC_FIELDS and raw_key not in VALIDATION_METRICS:
                continue
            stride = max(1, (len(points) - 1) // MAX_EVENT_SAMPLES + 1)
            samples = points[:-1:stride] + points[-1:]
            if samples:
                metrics[VALIDATION_METRICS.get(raw_key, raw_key)] = samples
        if not metrics:
            continue
        record = _run(
            f"event/{item['id']}",
            item["id"],
            "training",
            item["status"],
            "Scalar events from a standard local training record.",
            "Rank-zero metrics dashboard",
            "steps",
        )
        record["metrics"] = metrics
        _add(record, commit=item["commit"], seed=item["seed"], cost_usd=item["cost_usd"])
        records.append(record)
        if len(records) >= MAX_EVENT_RUNS:
            break
    return records


def _generation_probe(root: Path, base: str, run: str) -> dict[str, Any]:
    record = _record(root, f"{base}/artifacts/probe/record.json")
    report = _record(root, f"{base}/artifacts/probe/generation-benchmark.json")
    recorded_probe = _object(record.get("probe"))
    measured = _object(report.get("measured_tokens_per_second"))
    floors = _object(report.get("minimum_tokens_per_second"))
    passed = report.get("passed")
    if (
        not _posttrain_record(record, run, "posttrain-run-report")
        or type(passed) is not bool
        or recorded_probe.get("passed") is not passed
        or recorded_probe.get("measured_tokens_per_second") != measured
        or recorded_probe.get("minimum_tokens_per_second") != floors
    ):
        return {}
    results: dict[int, dict[str, Any]] = {}
    for item in _array(report.get("results")):
        row = _object(item)
        batch = _count(row.get("batch_size"))
        speed = _amount(row.get("tokens_per_second"))
        if batch is None or batch not in (1, 64, 128, 256) or speed is None or batch in results:
            return {}
        if speed != _amount(measured.get(str(batch))):
            return {}
        projected: dict[str, Any] = {"batch": batch, "tokens_per_second": speed}
        padding = _amount(row.get("prompt_padding_fraction"))
        _add(
            projected,
            floor_tokens_per_second=_amount(floors.get(str(batch))),
            prefill_seconds=_amount(row.get("prefill_seconds")),
            peak_allocated_bytes=_count(row.get("peak_memory_bytes"))
            if row.get("peak_memory_kind") == "cuda-max-allocated"
            else None,
            prompt_padding_fraction=padding if padding is not None and padding <= 1 else None,
        )
        results[batch] = projected
    return (
        {"passed": passed, "batches": [results[batch] for batch in sorted(results)]}
        if results
        else {}
    )


def _one_b(
    root: Path,
    artifacts: list[dict[str, Any]],
    gates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    record = _record(root, f"{RUN_1B}/artifacts/sft/record.json")
    sft = _record(root, f"{RUN_1B}/artifacts/sft/sft.json")
    if not _posttrain_record(record, "1b", "posttrain-run-report") or not sft:
        return None
    final, cost = _posttrain_final(root, "1b", record)
    selected = _object(sft.get("selected"))
    update = _count(selected.get("update"))
    status = final.get("status")
    if status not in RUN_STATUS:
        status = "recorded"
    run = _run(
        "sft-1b",
        "SFT-1b",
        "sft",
        status,
        "Code and language supervised fine-tuning with an output-format gate.",
        "SFT training and controller records",
    )
    run["metrics"] = _sft_metrics(root, RUN_1B, sft)
    if probe := _generation_probe(root, RUN_1B, "1b"):
        run["probe"] = probe
    if settings := _training_settings(_object(record.get("specification"))):
        run["settings"] = settings
    _add(
        run,
        date=_date(final.get("ended_at") or record.get("created_at")),
        cost_usd=cost,
        updates=_count(sft.get("planned_updates")),
        selected_update=update,
        slots_per_second=_amount(sft.get("slots_per_second")),
    )
    selected_weights = _artifact(
        "sft-1b-weights",
        "sft-1b",
        "Selected SFT-1b weights",
        "produced",
        "SFT training record",
        "Checkpoint selected on validation loss.",
        selected.get("sha256"),
        selected.get("bytes"),
    )
    if selected_weights:
        artifacts.append(selected_weights)

    gate = _record(root, f"{RUN_1B}/artifacts/format-gate/gate.json")
    passed = gate.get("passed")
    if type(passed) is bool:
        gates.append(
            {
                "id": "sft-1b-format",
                "title": "SFT-1b output format",
                "status": "passed" if passed else "failed",
                "description": "Chat output format and special-token checks.",
                "source": "Format gate report",
                "run_id": "sft-1b",
            }
        )
    return run


def _capacity_attempts(root: Path) -> list[dict[str, Any]]:
    controller = _safe_path(root, "runs/posttrain-controller/1c", directory=True)
    if controller is None:
        return []
    try:
        directories = sorted(
            (item for item in controller.iterdir() if LAUNCH_DIRECTORY.fullmatch(item.name)),
            reverse=True,
        )[:12]
    except OSError:
        return []
    attempts = []
    for directory in directories:
        receipt = _record(
            root, f"runs/posttrain-controller/1c/{directory.name}/create-disposition.json"
        )
        if (
            receipt.get("run") != "1c"
            or receipt.get("reason") != "requested_secure_a40_unavailable"
            or receipt.get("pod_id", False) is not None
            or _count(receipt.get("matching_pods_after_request")) != 0
            or _count(receipt.get("http_status")) != 400
            or not (recorded_at := _timestamp(receipt.get("recorded_at")))
        ):
            continue
        attempts.append(
            {
                "at": recorded_at,
                "status": "capacity-unavailable",
                "requires_approval": receipt.get("new_request_requires_owner_go") is True,
            }
        )
    return sorted(attempts, key=lambda item: item["at"], reverse=True)


def _launch_budget(root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    feasibility = _record(root, f"{RUN_1C}/feasibility.json")
    expected = _object(spec.get("limits"))
    limits = _object(feasibility.get("limits"))
    cost = _amount(expected.get("cost_limit_usd"))
    estimate = _amount(expected.get("gate_estimate_usd"))
    if (
        not _posttrain_record(feasibility, "1c", "posttrain-feasibility")
        or cost is None
        or estimate is None
        or cost != _amount(limits.get("limit_usd"))
        or estimate != _amount(limits.get("gate_estimate_usd"))
    ):
        return {}
    budget: dict[str, Any] = {}
    _add(
        budget,
        estimated_usd=estimate,
        cost_stop_usd=cost,
        watchdog_usd=_amount(limits.get("watchdog_cost_stop_usd")),
        wall_seconds=_count(limits.get("wall_seconds")),
        self_destruct_seconds=_count(limits.get("self_destruct_seconds")),
    )
    normal = _object(_object(feasibility.get("scenarios")).get("1x generation"))
    parts = _object(normal.get("stages"))
    stages: list[dict[str, Any]] = []
    for key, label in LAUNCH_STAGES.items():
        entry = _object(parts.get(key))
        seconds, usd = _amount(entry.get("seconds")), _amount(entry.get("usd"))
        if seconds is not None and usd is not None:
            stages.append({"label": label, "seconds": seconds, "usd": usd})
    if len(stages) == len(LAUNCH_STAGES):
        elapsed = sum(stage["seconds"] for stage in stages)
        if math.isclose(sum(stage["usd"] for stage in stages), estimate, abs_tol=0.005):
            if math.isclose(elapsed, _amount(normal.get("total_seconds")) or -1, abs_tol=1):
                budget.update(stages=stages, total_seconds=elapsed)
    sft = _object(spec.get("sft"))
    pace = _amount(sft.get("reference_slots_per_second"))
    fraction = _amount(sft.get("minimum_speed_fraction"))
    if pace and fraction is not None and 0 < fraction <= 1:
        _add(
            budget,
            speed_floor_slots_per_second=pace * fraction,
            speed_check_update=_count(sft.get("speed_check_updates")),
        )
    return budget


def _one_c(
    root: Path,
    artifacts: list[dict[str, Any]],
    gates: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    spec = _record(root, f"{RUN_1C}/rehearsal-a40-s-post-1c-launch.json")
    if not _posttrain_record(spec, "1c", "posttrain-run-specification"):
        return None, {}
    stage = _record(root, f"{RUN_1C}/stage-receipt.json")
    roundtrip = _record(root, f"{RUN_1C}/r2-roundtrip-receipt.json")
    image = _record(root, f"{RUN_1C}/image-check-advance-20261116.json")
    binding = stage.get("binding_sha256")
    planned_inputs = _object(spec.get("inputs"))
    input_records = [_object(item) for item in _array(roundtrip.get("inputs"))]
    fetched = {name: entry for entry in input_records if isinstance(name := entry.get("name"), str)}
    verified = (
        _posttrain_record(roundtrip, "1c", "posttrain-input-fetch")
        and isinstance(binding, str)
        and SHA256.fullmatch(binding) is not None
        and roundtrip.get("binding_sha256") == binding
        and bool(planned_inputs)
        and fetched.keys() == planned_inputs.keys()
        and len(fetched) == len(input_records)
        and all(
            isinstance(digest := entry.get("sha256"), str)
            and SHA256.fullmatch(digest) is not None
            and digest == _object(planned_inputs[name]).get("sha256")
            and _count(entry.get("size_bytes"))
            == _count(_object(planned_inputs[name]).get("size_bytes"))
            and _count(entry.get("size_bytes")) is not None
            for name, entry in fetched.items()
        )
    )
    image_passed = image.get("kind") == "posttrain-image-check" and image.get("status") == "passed"
    record = _record(root, f"{RUN_1C}/artifacts/sft/record.json")
    final, cost = (
        _posttrain_final(root, "1c", record)
        if _posttrain_record(record, "1c", "posttrain-run-report")
        else ({}, None)
    )
    status = final.get("status")
    if status not in RUN_STATUS:
        status = "staged" if verified else "planned"
    sft = _object(spec.get("sft"))
    limits = _object(spec.get("limits"))
    run = _run(
        "sft-1c",
        "SFT-1c",
        "sft",
        status,
        "Agent-focused supervised fine-tuning with replay from the prior run.",
        "SFT training and controller records"
        if final
        else "Bound launch plan and prelaunch receipts",
    )
    if settings := _training_settings(spec):
        run["settings"] = settings
    run["operations"] = {
        "attempts": _capacity_attempts(root),
        "budget": _launch_budget(root, spec),
    }
    final_sft = _object(final.get("sft"))
    selected = _object(final_sft.get("selected"))
    gate = _object(final.get("format_gate"))
    passed = gate.get("passed")
    checkpoint = selected.get("sha256")
    if (
        type(passed) is bool
        and isinstance(checkpoint, str)
        and SHA256.fullmatch(checkpoint) is not None
        and gate.get("checkpoint_sha256") == checkpoint
    ):
        gates.append(
            {
                "id": "sft-1c-format",
                "title": "SFT-1c output format",
                "status": "passed" if passed else "failed",
                "description": "Chat format and special-token checks on the selected weights.",
                "source": "Final controller report",
                "run_id": "sft-1c",
            }
        )
    timings = []
    for item in _array(final.get("stages")):
        step = _object(item)
        name = step.get("name")
        if (
            isinstance(name, str)
            and name in ("probe", "sft", "format-gate", "eval-sft")
            and step.get("status") == "completed"
            and (seconds := _amount(step.get("seconds"))) is not None
        ):
            timings.append({"label": LAUNCH_STAGES[name], "seconds": seconds})
    if timings:
        run["operations"]["recorded_stages"] = timings
    if status in RUN_STATUS:
        run["metrics"] = _sft_metrics(root, RUN_1C, final_sft)
    if probe := _generation_probe(root, RUN_1C, "1c"):
        run["probe"] = probe
    _add(
        run,
        date=_date(final.get("ended_at") or stage.get("created_at")),
        cost_usd=cost,
        estimate_usd=_amount(limits.get("gate_estimate_usd")),
        cost_limit_usd=_amount(limits.get("cost_limit_usd")),
        ceiling_usd=_amount(limits.get("ceiling_usd")),
        updates=_count(sft.get("planned_updates")),
        rows=_count(sft.get("train_rows")),
        selected_update=_count(selected.get("update")),
        slots_per_second=_amount(final_sft.get("slots_per_second")),
    )
    for gate_id, title, passed, description in (
        (
            "sft-1c-inputs",
            "SFT-1c input verification",
            verified,
            "Staging and download verification receipts for the same binding.",
        ),
        (
            "sft-1c-image",
            "SFT-1c image pin",
            image_passed,
            "Advance image check against the pinned runtime digests.",
        ),
    ):
        gates.append(
            {
                "id": gate_id,
                "title": title,
                "status": "passed" if passed else "unverified",
                "description": description,
                "source": "Prelaunch receipts",
                "run_id": "sft-1c",
            }
        )
    if verified:
        for name, entry in fetched.items():
            if name not in STAGED_INPUTS:
                continue
            artifact = _artifact(
                f"sft-1c-{name}",
                "sft-1c",
                STAGED_INPUTS[name],
                "staged",
                "Input round-trip verification",
                "Verified input for SFT-1c.",
                entry.get("sha256"),
                entry.get("size_bytes"),
            )
            if artifact:
                artifacts.append(artifact)
    if status == "completed" and (
        artifact := _artifact(
            "sft-1c-weights",
            "sft-1c",
            "Selected SFT-1c weights",
            "produced",
            "SFT training record",
            "Checkpoint selected on validation loss.",
            selected.get("sha256"),
            selected.get("bytes"),
        )
    ):
        artifacts.append(artifact)
    return run, _dataset(
        root, _count(sft.get("train_rows")), _object(planned_inputs.get("sft-train")).get("sha256")
    )


def _dataset(root: Path, expected_rows: int | None, expected_digest: object) -> dict[str, Any]:
    record = _record(root, "runs/agent-sft1-20261115/mix-v3/mix-record.json")
    if (
        not isinstance(expected_digest, str)
        or SHA256.fullmatch(expected_digest) is None
        or record.get("mix_sha256") != expected_digest
    ):
        return {}
    agent, replay = _object(record.get("agent")), _object(record.get("replay"))
    agent_rows, replay_rows = _count(agent.get("rows")), _count(replay.get("rows"))
    if agent_rows is None or replay_rows is None or agent_rows + replay_rows != expected_rows:
        return {}
    data: dict[str, Any] = {
        "rows": expected_rows,
        "agent_rows": agent_rows,
        "replay_rows": replay_rows,
        "source": "SFT training mix record",
    }
    _add(
        data,
        agent_loss_tokens=_count(agent.get("loss_tokens")),
        replay_loss_tokens=_count(replay.get("loss_tokens")),
        agent_templates=_count(agent.get("distinct_templates")),
        agent_families=_count(agent.get("distinct_families")),
        distinct_replies=_count(agent.get("kept_distinct_replies")),
    )
    return data


def _benchmark(
    row_id: str,
    title: str,
    stage: str,
    description: str,
    source: str,
    counts: dict[str, int],
    run_id: str | None = None,
) -> dict[str, Any]:
    row = {
        "id": row_id,
        "title": title,
        "stage": stage,
        "status": "completed",
        "description": description,
        "source": source,
        "counts": counts,
    }
    _add(row, run_id=run_id)
    return row


def _paired_counts(passed: object, total: object) -> dict[str, int]:
    good, size = _count(passed), _count(total)
    return {"passed": good, "total": size} if good is not None and size and good <= size else {}


def _public_benchmarks(root: Path) -> list[dict[str, Any]]:
    rows = []
    for base, variant, run_id in (
        ("runs/posttrain-shared", "base", "run-b"),
        (RUN_1B, "sft", "sft-1b"),
    ):
        for suite, title in SUITES.items():
            folder = f"{base}/benchmarks-results/eval-{variant}-{suite}-greedy"
            path = _safe_path(root, folder, directory=True)
            if path is None:
                continue
            try:
                names = [
                    item.name
                    for item in path.iterdir()
                    if re.fullmatch(rf"benchmark-{suite}-[a-f0-9]{{64}}\.json", item.name)
                ]
            except OSError:
                continue
            if len(names) != 1:
                continue
            report = _record(root, f"{folder}/{names[0]}")
            if (
                report.get("kind") != "benchmark-results"
                or report.get("suite") != suite
                or report.get("status") != "completed"
            ):
                continue
            summary = _object(report.get("summary"))
            counts = _paired_counts(summary.get("passed_attempts"), summary.get("tasks"))
            if not counts or _count(summary.get("attempts")) != counts["total"]:
                continue
            description = "Greedy model evaluation on the published benchmark."
            if suite == "humaneval-plus":
                description = "Greedy evaluation on the recorded HumanEval+ subset."
            rows.append(
                _benchmark(
                    f"{run_id}-{suite}",
                    title,
                    "benchmark",
                    description,
                    "Published-suite evaluation report",
                    counts,
                    run_id,
                )
            )
    return rows


def _agent_diagnostics(group: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    classes = _object(group.get("failure_classes"))
    failures = {
        key: value
        for key in AGENT_FAILURE_CLASSES
        if (value := _count(classes.get(key))) is not None
    }
    if failures and sum(failures.values()) <= counts["total"] - counts["passed"]:
        diagnostics["failure_classes"] = failures
    if _count(group.get("instances")) == counts["total"]:
        _add(
            diagnostics,
            sandbox_calls=_count(group.get("sandbox_calls")),
            generated_tokens=_count(group.get("generated_tokens")),
        )
    return diagnostics


def _comparison_counts(row: dict[str, Any]) -> dict[str, int]:
    greedy = _array(row.get("greedy_solved"))
    sampled = _array(row.get("sampled_solved"))
    if len(greedy) != 2 or len(sampled) != 2:
        return {}
    if any(_count(value) is None for value in greedy + sampled):
        return {}
    return _paired_counts(greedy[0] + sampled[0], greedy[1] + sampled[1])


def _agent_e1_match(
    report: dict[str, Any], baseline: dict[str, Any], candidate: dict[str, Any]
) -> bool:
    if (
        report.get("schema") != "agent-dev-comparison-v4"
        or report.get("comparable") is not True
        or report.get("varied") != ["checkpoint"]
    ):
        return False
    for scorecard, factors in ((baseline, []), (candidate, ["checkpoint"])):
        identity = _object(scorecard.get("identity"))
        digest = identity.get("checkpoint_sha256")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            return False
        groups = _object(scorecard.get("groups"))
        for mode in AGENT_CONDITIONS:
            group = _object(_object(groups.get(f"model/{mode}")).get("all"))
            counts = _paired_counts(group.get("solved"), group.get("scored"))
            if not counts or _count(group.get("unscored")) != 0:
                return False
            if not any(
                row.get("condition") == mode
                and row.get("checkpoint_sha256") == digest
                and row.get("comparable") is True
                and row.get("factors_changed") == factors
                and _count(row.get("scored")) == counts["total"]
                and _count(row.get("unscored")) == 0
                and _comparison_counts(row) == counts
                for item in _array(report.get("rows"))
                if (row := _object(item))
            ):
                return False
    return True


def _agent_benchmarks(
    scorecard: dict[str, Any], split: str, cases: str, run_id: str
) -> list[dict[str, Any]]:
    if scorecard.get("schema") != "agent-dev-scorecard-v1":
        return []
    rows = []
    groups = _object(scorecard.get("groups"))
    for mode in AGENT_CONDITIONS:
        group = _object(_object(groups.get(f"model/{mode}")).get("all"))
        counts = _paired_counts(group.get("solved"), group.get("scored"))
        if not counts:
            continue
        row = _benchmark(
            f"agent-{split}-{mode}",
            f"Agent {cases} · {mode}",
            "agent",
            f"Solved instances on development cases {cases}.",
            "Agent development scorecard",
            counts,
            run_id,
        )
        row.update(split=cases, condition=mode)
        if diagnostics := _agent_diagnostics(group, counts):
            row["diagnostics"] = diagnostics
        instances = _object(_object(group.get("funnel")).get("per_instance"))
        if (total := _count(instances.get("instances"))) is not None and total:
            funnel = {
                key: value
                for key in FUNNEL_FIELDS
                if (value := _count(instances.get(key))) is not None and value <= total
            }
            if funnel.get("solved") == counts["passed"] and len(funnel) > 2:
                row["funnel"] = funnel
        rows.append(row)
    return rows


def _development_benchmarks(root: Path) -> list[dict[str, Any]]:
    rows = []
    baseline = _record(root, "runs/posttrain-shared/results/pool-dev-baseline.json")
    if baseline.get("kind") == "constant-baseline" and baseline.get("split") == "dev":
        summary = _object(baseline.get("summary"))
        total, covered = _count(summary.get("tasks")), _count(summary.get("covered"))
        rate = _amount(summary.get("full_pass_share"))
        if total and covered is not None and covered <= total and rate is not None and rate <= 1:
            row = _benchmark(
                "pool-dev-constant",
                "Pool dev constant baseline",
                "development",
                "Full-pass share over tasks covered by the constant-answer baseline.",
                "Development baseline report",
                {"total": total, "covered": covered},
            )
            row["rates"] = {"full_pass_share": rate}
            rows.append(row)

    admitted = _record(root, "runs/admission-20261114/derived-run1b-scores.json")
    if admitted.get("format") == "derived-scores-v1":
        scores = _object(admitted.get("on_dev_v2_admitted_1618"))
        for mode in ("greedy", "n8"):
            text = scores.get(mode)
            match = (
                re.fullmatch(r"(\d{1,8})/(\d{1,8}) \(\d{1,3}\.\d{2}%\)", text)
                if isinstance(text, str)
                else None
            )
            if match and (counts := _paired_counts(int(match[1]), int(match[2]))):
                if counts["passed"] != _count(
                    _object(admitted.get("passes_on_admitted")).get(mode)
                ):
                    continue
                rows.append(
                    _benchmark(
                        f"pool-dev-v2-{mode}",
                        f"Pool dev v2 · {mode}",
                        "development",
                        "Passing attempts on the admitted development subset.",
                        "Derived development scores",
                        counts,
                        "sft-1b",
                    )
                )

    for split, base, cohort in (
        ("r4-c", "runs/agent-dev-20261115-r4-C", "D01-D05"),
        ("e0", "runs/agent-dev-20261116-e0-C-e2", "D06-D10"),
    ):
        cases = cohort.replace("-", "–")
        baseline = _record(root, f"{base}/scorecard.json")
        rows.extend(_agent_benchmarks(baseline, split, cases, "sft-1b"))
        candidate = _record(root, f"{AGENT_E1}/{cohort}/scorecard.json")
        comparison = _record(root, f"{AGENT_E1}/{cohort}-comparison.json")
        if _agent_e1_match(comparison, baseline, candidate):
            rows.extend(_agent_benchmarks(candidate, f"e1-{cohort.lower()}", cases, "sft-1c"))
    return rows


def _rl_admission(root: Path) -> dict[str, Any] | None:
    report = _record(root, "runs/pilot1-20261115/stages/report/report.json")
    if report.get("format") != "pilot-report-v1":
        return None
    eligible = _count(report.get("P_combined_pool"))
    floor = _count(report.get("floor"))
    if eligible is None or not floor:
        return None
    return {
        "id": "rl-admission",
        "title": "RL task admission",
        "status": "blocked" if eligible < floor else "threshold-met",
        "description": "Eligible tasks counted across the remainder and Pilot-1 screening.",
        "source": "RL screening report",
        "counts": {"eligible": eligible, "floor": floor, "shortfall": max(0, floor - eligible)},
    }


def build_snapshot(project_root: Path) -> dict[str, Any]:
    """Return normalized local evidence without exposing raw artifact payloads."""
    runs = _rehearsals(project_root)
    artifacts: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    if one_b := _one_b(project_root, artifacts, gates):
        runs.append(one_b)
    one_c, dataset = _one_c(project_root, artifacts, gates)
    if one_c:
        runs.append(one_c)
    if smoke := _smoke(project_root):
        runs.append(smoke)
    if admission := _rl_admission(project_root):
        gates.append(admission)
    runs.extend(_event_log_runs(project_root))
    benchmarks = _public_benchmarks(project_root) + _development_benchmarks(project_root)
    return {
        "runs": runs,
        "benchmarks": benchmarks,
        "gates": gates,
        "artifacts": artifacts,
        "dataset": dataset,
        "summary": {
            "runs": len(runs),
            "completed_runs": sum(run["status"] == "completed" for run in runs),
            "benchmark_records": len(benchmarks),
            "artifact_records": len(artifacts),
        },
    }
