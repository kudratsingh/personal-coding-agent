"""Project console snapshot tests using authored data and temporary checkouts."""

import json
from pathlib import Path
from typing import Any

from observability.console_data import build_snapshot

RUN_1B = "runs/posttrain-shared-1b"
RUN_1C = "runs/posttrain-shared-1c"
SMOKE = "runs/posttrain-smoke-1c/run/runs/posttrain-1c-sft"
CONTROLLER = "runs/posttrain-controller/1b/mockpod123456"
BINDING = "b" * 64
CHECKPOINT = "c" * 64


def _write(root: Path, name: str, data: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


def _json(root: Path, path: str, **data: object) -> Path:
    return _write(root, path, json.dumps(data))


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in rows}


def test_empty_checkout(tmp_path: Path) -> None:
    assert build_snapshot(tmp_path) == {
        "runs": [],
        "benchmarks": [],
        "gates": [],
        "artifacts": [],
        "dataset": {},
        "summary": {"runs": 0, "completed_runs": 0, "benchmark_records": 0, "artifact_records": 0},
    }


def test_rehearsal_compares_full_validation_at_equal_token_budgets(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "docs/rehearsal-runs.md",
        """# Rehearsal
## Measured results (2001-01-02)
| Run A, end of stage 1 | stage tokens | LR | 2.0 / 1.5 | 3.0 / 2.0 |
| Run A, end of stage 2 (final) | stage tokens | LR | 1.2 / 0.8 | 2.0 / 1.2 |
| Run B, mixed (final) | stage tokens | LR | 1.1 / 0.7 | 2.1 / 1.3 |
| Billed by Runpod (a receipt) | $0.08 | $0.09 |
Compared with the cost estimate $0.10 per run.
## Earlier numbers
| Run B, mixed (final) | planned tokens | LR | 9.9 / 9.9 | 9.9 / 9.9 |
""",
    )
    runs = _by_id(build_snapshot(tmp_path)["runs"])
    assert set(runs) == {"run-a", "run-b"}
    assert runs["run-a"]["metrics"]["validation/english/bpb"] == [
        [1_000_000_000, 1.5],
        [2_000_000_000, 0.8],
    ]
    assert runs["run-b"]["metrics"]["validation/python/bpb"] == [[2_000_000_000, 1.3]]
    assert runs["run-a"]["metric_step_unit"] == "tokens"
    assert runs["run-a"]["cost_usd"] == 0.08
    assert runs["run-b"]["estimate_usd"] == 0.10


def _one_b(tmp_path: Path) -> None:
    record = {
        "schema_version": 1,
        "kind": "posttrain-run-report",
        "run": "1b",
        "binding_sha256": BINDING,
        "pod_id": "mockpod123456",
    }
    _json(
        tmp_path,
        f"{RUN_1B}/artifacts/sft/record.json",
        **record,
        status="running",
        config={"credentials": "PRIVATE CONFIG"},
    )
    _json(tmp_path, f"{CONTROLLER}/supervisor/final/report.json", **record, status="completed")
    for timestamp, total in (("1000000000", 0.04), ("1000000001", 0.25), ("1000000002", 0.25)):
        _json(
            tmp_path,
            f"{CONTROLLER}/billing-{timestamp}.json",
            pod_id=record["pod_id"],
            schema_version=1,
            totals={"totalAmount": total},
        )
    _json(
        tmp_path,
        f"{RUN_1B}/artifacts/sft/sft.json",
        planned_updates=4,
        slots_per_second=29.8,
        selected={"update": 4, "sha256": CHECKPOINT, "bytes": 128, "path": "PRIVATE PATH"},
        quarters=[
            {
                "update": 4,
                "dev_loss": 1.5,
                "by_set": {"sft-code-dev": {"loss": 0.75}, "some/private/run-name": {"loss": 0.3}},
            }
        ],
    )
    _write(
        tmp_path,
        f"{RUN_1B}/artifacts/sft/updates.jsonl",
        '{"update":1,"loss":2.5,"tokens":128,"prompt":"PRIVATE PROMPT"}\n'
        '{"update":2,"loss":2.0,"z_loss":Infinity,"gradient_norm":true}\n'
        '{"update":3,"loss":9007199254740992}\n{"update":',
    )
    _json(
        tmp_path,
        f"{RUN_1B}/artifacts/format-gate/gate.json",
        passed=True,
        rows=[{"input": "PRIVATE FORMAT SAMPLE"}],
    )


def test_run_1b_projects_only_allowlisted_fields(tmp_path: Path) -> None:
    _one_b(tmp_path)
    snapshot = build_snapshot(tmp_path)
    run = _by_id(snapshot["runs"])["sft-1b"]
    assert run["status"] == "completed"
    assert run["cost_usd"] == 0.25
    assert run["updates"] == 4
    assert run["metrics"] == {
        "loss": [[1, 2.5], [2, 2.0]],
        "tokens": [[1, 128]],
        "validation/dev/loss": [[4, 1.5]],
        "validation/code/loss": [[4, 0.75]],
    }
    assert _by_id(snapshot["gates"])["sft-1b-format"]["status"] == "passed"
    artifact = _by_id(snapshot["artifacts"])["sft-1b-weights"]
    assert (artifact["status"], artifact["sha256"], artifact["bytes"]) == (
        "produced",
        "c" * 12,
        128,
    )
    serialized = json.dumps(snapshot, allow_nan=False)
    assert all(item not in serialized for item in ("PRIVATE", "mockpod123456", BINDING, CHECKPOINT))


def test_run_1b_requires_matching_final_receipt_and_billing(tmp_path: Path) -> None:
    _one_b(tmp_path)
    _json(
        tmp_path,
        f"{CONTROLLER}/billing-1000000002.json",
        pod_id="mockpod123456",
        schema_version=1,
        totals={"totalAmount": 0.21},
    )
    run = _by_id(build_snapshot(tmp_path)["runs"])["sft-1b"]
    assert run["status"] == "completed"
    assert "cost_usd" not in run
    _json(
        tmp_path,
        f"{CONTROLLER}/supervisor/final/report.json",
        schema_version=1,
        kind="posttrain-run-report",
        run="1b",
        status="completed",
        pod_id="mockpod123456",
        binding_sha256="d" * 64,
    )
    run = _by_id(build_snapshot(tmp_path)["runs"])["sft-1b"]
    assert run["status"] == "recorded"
    assert "cost_usd" not in run


def test_generation_probe_requires_matching_summary_and_rejects_private_fields(
    tmp_path: Path,
) -> None:
    _one_b(tmp_path)
    base = f"{RUN_1B}/artifacts/probe"
    report = {
        "passed": True,
        "measured_tokens_per_second": {"128": 5400.0},
        "minimum_tokens_per_second": {"128": 5000.0},
    }
    record = {
        "schema_version": 1,
        "kind": "posttrain-run-report",
        "run": "1b",
        "probe": report,
        "device": "private device name",
    }
    observations = [
        {
            "batch_size": 128,
            "tokens_per_second": 5400,
            "peak_memory_kind": "cuda-max-allocated",
            "peak_memory_bytes": 8000,
            "prefill_seconds": 0.08,
            "prompt_padding_fraction": 0.12,
            "prompt": "private prompt",
        }
    ]
    _json(tmp_path, f"{base}/record.json", **record)
    _json(tmp_path, f"{base}/generation-benchmark.json", **report, results=observations)

    run = _by_id(build_snapshot(tmp_path)["runs"])["sft-1b"]
    assert run["probe"] == {
        "passed": True,
        "batches": [
            {
                "batch": 128,
                "tokens_per_second": 5400,
                "floor_tokens_per_second": 5000,
                "peak_allocated_bytes": 8000,
                "prefill_seconds": 0.08,
                "prompt_padding_fraction": 0.12,
            }
        ],
    }
    assert "private" not in json.dumps(run["probe"])

    observations[0]["tokens_per_second"] = 9000
    _json(tmp_path, f"{base}/generation-benchmark.json", **report, results=observations)
    assert "probe" not in _by_id(build_snapshot(tmp_path)["runs"])["sft-1b"]


def test_run_1c_staging_and_cpu_smoke_have_distinct_evidence(tmp_path: Path) -> None:
    _json(
        tmp_path,
        f"{RUN_1C}/rehearsal-a40-s-post-1c-launch.json",
        schema_version=1,
        kind="posttrain-run-specification",
        run="1c",
        sft={"train_rows": 7, "planned_updates": 3},
        limits={"gate_estimate_usd": 0.1},
        inputs={"sft-train": {"size_bytes": 64, "sha256": CHECKPOINT}},
    )
    _json(
        tmp_path,
        f"{RUN_1C}/stage-receipt.json",
        binding_sha256=BINDING,
        created_at="2002-01-01T03:02:01Z",
    )
    _json(
        tmp_path,
        f"{RUN_1C}/r2-roundtrip-receipt.json",
        schema_version=1,
        kind="posttrain-input-fetch",
        run="1c",
        binding_sha256=BINDING,
        inputs=[
            {"name": "sft-train", "size_bytes": 64, "sha256": CHECKPOINT},
        ],
    )
    _json(
        tmp_path,
        f"{RUN_1C}/image-check-advance-20261116.json",
        kind="posttrain-image-check",
        status="passed",
    )
    _json(
        tmp_path,
        "runs/agent-sft1-20261115/mix-v3/mix-record.json",
        mix_sha256=CHECKPOINT,
        agent={"rows": 4, "loss_tokens": 200},
        replay={"rows": 3, "loss_tokens": 180},
    )
    _json(tmp_path, f"{SMOKE}/record.json", status="completed")
    _write(
        tmp_path,
        f"{SMOKE}/events-rank0.jsonl",
        '{"event":"metrics","fields":{"step":1,"metrics":{"loss":8.0,"validation/company/secretname":2.0,"validation/project-id/loss":7.0}}}\n',
    )
    _write(
        tmp_path,
        f"{SMOKE}/events-rank1.jsonl",
        '{"event":"metrics","fields":{"step":2,"metrics":{"loss":99}}}\n',
    )
    snapshot = build_snapshot(tmp_path)
    runs = _by_id(snapshot["runs"])
    assert runs["sft-1c"]["status"] == "staged"
    assert runs["sft-1c"]["metrics"] == {}
    assert runs["sft-1c"]["estimate_usd"] == 0.1
    assert "cost_usd" not in runs["sft-1c"]
    assert runs["sft-1c-smoke"]["stage"] == "smoke"
    assert runs["sft-1c-smoke"]["metrics"] == {"loss": [[1.0, 8.0]]}
    assert snapshot["artifacts"][0]["status"] == "staged"
    assert len(snapshot["artifacts"]) == 1
    assert snapshot["dataset"]["rows"] == 7
    assert snapshot["dataset"]["replay_loss_tokens"] == 180
    assert "pool-test" not in json.dumps(snapshot)


def test_run_1c_operations_projects_capacity_and_matched_budget(tmp_path: Path) -> None:
    _json(
        tmp_path,
        f"{RUN_1C}/rehearsal-a40-s-post-1c-launch.json",
        schema_version=1,
        kind="posttrain-run-specification",
        run="1c",
        limits={"gate_estimate_usd": 0.12, "cost_limit_usd": 0.14},
        sft={
            "reference_slots_per_second": 1000,
            "minimum_speed_fraction": 0.9,
            "speed_check_updates": 50,
        },
    )
    controller = "runs/posttrain-controller/1c"
    receipt = {
        "run": "1c",
        "recorded_at": "2030-01-02T03:04:05-08:00",
        "reason": "requested_secure_a40_unavailable",
        "pod_id": None,
        "http_status": 400,
        "matching_pods_after_request": 0,
        "new_request_requires_owner_go": True,
        "body": "private response",
    }
    name = "create-disposition.json"
    _json(tmp_path, f"{controller}/launch-1000000001/{name}", **receipt)
    _json(
        tmp_path,
        f"{controller}/launch-1000000002/{name}",
        **(receipt | {"matching_pods_after_request": False}),
    )
    _json(
        tmp_path,
        f"{controller}/launch-1000000003/{name}",
        **(receipt | {"pod_id": "private-pod"}),
    )
    other = _json(tmp_path, f"unlisted/{name}", **receipt)
    (tmp_path / controller / "launch-1000000004").symlink_to(other.parent, target_is_directory=True)
    _json(tmp_path, f"{controller}/unlisted/{name}", **receipt)

    feasibility_limits = {
        "gate_estimate_usd": 0.12,
        "limit_usd": 0.14,
        "watchdog_cost_stop_usd": 0.13,
        "wall_seconds": 1000,
        "self_destruct_seconds": 960,
    }
    stages = {
        stage: {"usd": 0.02, "seconds": 100}
        for stage in ("setup", "probe", "sft", "format-gate", "eval-sft", "finalization")
    }
    report = {
        "kind": "posttrain-feasibility",
        "run": "1c",
        "schema_version": 1,
        "limits": feasibility_limits,
        "scenarios": {"1x generation": {"stages": stages, "total_seconds": 600}},
    }
    path = f"{RUN_1C}/feasibility.json"
    _json(tmp_path, path, **report)

    entry = _by_id(build_snapshot(tmp_path)["runs"])["sft-1c"]
    ops = entry["operations"]
    assert entry["status"] == "planned"
    assert "cost_usd" not in entry
    assert ops["attempts"] == [
        {
            "at": "2030-01-02T11:04:05+00:00",
            "status": "capacity-unavailable",
            "requires_approval": True,
        }
    ]
    budget = ops["budget"]
    assert budget["estimated_usd"] == 0.12
    assert budget["watchdog_usd"] == 0.13
    assert budget["total_seconds"] == 600
    assert len(budget["stages"]) == 6
    assert budget["speed_floor_slots_per_second"] == 900
    assert budget["speed_check_update"] == 50
    assert "private response" not in json.dumps(ops)
    assert "private-pod" not in json.dumps(ops)

    _json(tmp_path, path, **(report | {"limits": feasibility_limits | {"limit_usd": 1}}))
    assert _by_id(build_snapshot(tmp_path)["runs"])["sft-1c"]["operations"]["budget"] == {}


def test_run_1c_completion_requires_the_matching_controller_report(tmp_path: Path) -> None:
    _json(
        tmp_path,
        f"{RUN_1C}/rehearsal-a40-s-post-1c-launch.json",
        schema_version=1,
        kind="posttrain-run-specification",
        run="1c",
        sft={"planned_updates": 3},
    )
    record = {
        "schema_version": 1,
        "kind": "posttrain-run-report",
        "run": "1c",
        "pod_id": "mockpod123456",
        "binding_sha256": BINDING,
    }
    _json(tmp_path, f"{RUN_1C}/artifacts/sft/record.json", **record, status="running")
    snapshot = build_snapshot(tmp_path)
    assert _by_id(snapshot["runs"])["sft-1c"]["status"] == "planned"
    assert snapshot["artifacts"] == []
    _json(
        tmp_path,
        "runs/posttrain-controller/1c/mockpod123456/supervisor/final/report.json",
        **record,
        status="completed",
        sft={
            "selected": {"sha256": CHECKPOINT, "bytes": 333, "update": 3},
            "quarters": [{"update": 3, "dev_loss": 1.0}],
        },
        format_gate={"passed": True, "checkpoint_sha256": CHECKPOINT},
        stages=[
            {"name": "probe", "status": "completed", "seconds": 11},
            {"name": "sft", "status": "completed", "seconds": 22},
            {"name": "unlisted", "status": "completed", "seconds": 88},
        ],
    )
    snapshot = build_snapshot(tmp_path)
    run = _by_id(snapshot["runs"])["sft-1c"]
    assert run["status"] == "completed"
    assert run["metrics"] == {"validation/dev/loss": [[3, 1.0]]}
    assert _by_id(snapshot["artifacts"])["sft-1c-weights"]["status"] == "produced"
    assert _by_id(snapshot["gates"])["sft-1c-format"]["status"] == "passed"
    assert run["operations"]["recorded_stages"] == [
        {"label": "Probe", "seconds": 11},
        {"label": "Fine-tuning", "seconds": 22},
    ]


def test_counts_are_limited_to_named_evidence_and_valid_numbers(tmp_path: Path) -> None:
    _json(
        tmp_path,
        "runs/pilot1-20261115/stages/report/report.json",
        format="pilot-report-v1",
        P_combined_pool=13,
        floor=42,
        name="PRIVATE PILOT",
    )
    _json(
        tmp_path,
        "runs/agent-dev-20261116-e0-C-e2/scorecard.json",
        schema="agent-dev-scorecard-v1",
        groups={
            "model/single": {"all": {"solved": 0, "scored": 12}},
            "model/repair-3": {"all": {"solved": 15, "scored": 12}},
        },
        instances=[{"prompt": "PRIVATE INSTANCE"}],
    )
    _json(
        tmp_path,
        "runs/agent-dev-20261115-r4-C/scorecard.json",
        schema="agent-dev-scorecard-v1",
        groups={"model/single": {"all": {"solved": 1, "scored": 12}}},
    )
    suite = "runs/posttrain-shared/benchmarks-results/eval-base-humaneval-greedy"
    _json(
        tmp_path,
        f"{suite}/benchmark-humaneval-{'a' * 64}.json",
        kind="benchmark-results",
        suite="humaneval",
        status="completed",
        summary={"passed_attempts": 3, "tasks": 25, "attempts": 25},
        attempts=[{"completion": "PRIVATE COMPLETION"}],
    )
    _json(
        tmp_path,
        f"{suite}/unrelated.json",
        payload="PRIVATE UNRELATED",
    )
    snapshot = build_snapshot(tmp_path)
    assert _by_id(snapshot["gates"])["rl-admission"]["counts"] == {
        "eligible": 13,
        "floor": 42,
        "shortfall": 29,
    }
    assert _by_id(snapshot["gates"])["rl-admission"]["status"] == "blocked"
    rows = _by_id(snapshot["benchmarks"])
    assert rows["agent-e0-single"]["counts"] == {"passed": 0, "total": 12}
    assert rows["agent-e0-single"]["split"] == "D06–D10"
    assert rows["agent-r4-c-single"]["counts"] == {"passed": 1, "total": 12}
    assert rows["agent-r4-c-single"]["split"] == "D01–D05"
    assert rows["run-b-humaneval"]["counts"] == {"passed": 3, "total": 25}
    assert "agent-e0-repair-3" not in rows
    assert "PRIVATE" not in json.dumps(snapshot)


def test_agent_checkpoint_comparison_requires_matching_scorecards(tmp_path: Path) -> None:
    modes = ("single", "repair-3")
    baseline_digest, candidate_digest = "a" * 64, "f" * 64
    e1 = "runs/agent-dev-20261207-e1"
    candidate_id = "agent-e1-d06-d10-repair-3"
    for path, digest, solves in (
        ("runs/agent-dev-20261116-e0-C-e2", baseline_digest, 0),
        (f"{e1}/D06-D10", candidate_digest, 1),
    ):
        _json(
            tmp_path,
            f"{path}/scorecard.json",
            schema="agent-dev-scorecard-v1",
            identity={"checkpoint_sha256": digest},
            groups={
                f"model/{mode}": {"all": {"solved": solves, "scored": 30, "unscored": 0}}
                for mode in modes
            },
            instances=[{"prompt": "PRIVATE INSTANCE"}],
        )
    assert candidate_id not in _by_id(build_snapshot(tmp_path)["benchmarks"])
    comparison = {
        "schema": "agent-dev-comparison-v4",
        "comparable": True,
        "varied": ["checkpoint"],
        "rows": [
            {
                "condition": mode,
                "checkpoint_sha256": digest,
                "factors_changed": factors,
                "comparable": True,
                "scored": 30,
                "unscored": 0,
                "greedy_solved": [0, 5],
                "sampled_solved": [solves, 25],
                "run": "PRIVATE PATH",
            }
            for mode in modes
            for digest, factors, solves in (
                (baseline_digest, [], 0),
                (candidate_digest, ["checkpoint"], 1),
            )
        ],
    }
    path = f"{e1}/D06-D10-comparison.json"
    _json(tmp_path, path, **comparison)
    snapshot = build_snapshot(tmp_path)
    rows = _by_id(snapshot["benchmarks"])
    assert rows[candidate_id]["run_id"] == "sft-1c"
    assert rows[candidate_id]["counts"] == {"passed": 1, "total": 30}
    assert rows[candidate_id]["split"] == "D06–D10"
    assert rows["agent-e0-repair-3"]["counts"] == {"passed": 0, "total": 30}
    assert "PRIVATE" not in json.dumps(snapshot)
    comparison["rows"][-1]["sampled_solved"] = [0, 25]
    _json(tmp_path, path, **comparison)
    assert candidate_id not in _by_id(build_snapshot(tmp_path)["benchmarks"])


def test_symlinked_paths_and_unlisted_logs_are_ignored(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    outside = tmp_path / "outside"
    checkout.mkdir()
    _one_b(outside)
    (checkout / "runs").symlink_to(outside / "runs", target_is_directory=True)
    assert build_snapshot(checkout)["runs"] == []
    (checkout / "runs").unlink()
    _json(checkout, "runs/unlisted/record.json", status="completed")
    _json(checkout, f"{SMOKE}/record.json", status="completed")
    event = '{"event":"metrics","fields":{"step":1,"metrics":{"loss":2.0}}}\n'
    target = _write(outside, "outside-events.jsonl", event)
    path = checkout / SMOKE / "events-rank0.jsonl"
    path.symlink_to(target)
    _write(checkout, f"{SMOKE}/events.jsonl", event.replace("2.0", "3.0"))
    runs = _by_id(build_snapshot(checkout)["runs"])
    assert set(runs) == {"sft-1c-smoke"}
    assert runs["sft-1c-smoke"]["metrics"] == {"loss": [[1.0, 3.0]]}
    (checkout / "docs").symlink_to(outside, target_is_directory=True)
    assert set(_by_id(build_snapshot(checkout)["runs"])) == {"sft-1c-smoke"}


def test_standard_event_logs_join_native_explorer_without_arbitrary_keys(tmp_path: Path) -> None:
    _json(
        tmp_path, "runs/train-fixture/record.json", status="running", seed=7, credentials="PRIVATE"
    )
    _write(
        tmp_path,
        "runs/train-fixture/events-rank0.jsonl",
        '{"event":"metrics","fields":{"step":15,"metrics":{"loss":1.2,"validation/other/id":7}}}\n',
    )
    _write(
        tmp_path,
        "runs/train-fixture/events-rank1.jsonl",
        '{"event":"metrics","fields":{"step":15,"metrics":{"loss":9}}}\n',
    )
    snapshot = build_snapshot(tmp_path)
    run = _by_id(snapshot["runs"])["event/train-fixture"]
    assert run["metric_step_unit"] == "steps"
    assert run["status"] == "running"
    assert run["seed"] == 7
    assert run["metrics"] == {"loss": [[15, 1.2]]}
    assert "PRIVATE" not in json.dumps(snapshot)


def test_run_settings_and_agent_funnel_expose_safe_named_scalars(tmp_path: Path) -> None:
    _json(
        tmp_path,
        f"{RUN_1C}/rehearsal-a40-s-post-1c-launch.json",
        schema_version=1,
        kind="posttrain-run-specification",
        run="1c",
        sft={
            "learning_rate": 0.001,
            "batch_size": 4,
            "compile": False,
            "precision": "bfloat16",
            "schedule": "private-training-data",
            "seed": True,
            "password": "PRIVATE",
        },
    )
    group = {
        "scored": 10,
        "solved": 2,
        "instances": 10,
        "failure_classes": {"formatting": 5, "model_capability": 2, "PRIVATE": 1},
        "generated_tokens": 255,
        "sandbox_calls": 12,
        "funnel": {
            "per_instance": {
                "instances": 10,
                "parseable": 7,
                "solved": 2,
                "public_passed": 11,
                "other": 4,
            }
        },
    }
    _json(
        tmp_path,
        "runs/agent-dev-20261116-e0-C-e2/scorecard.json",
        schema="agent-dev-scorecard-v1",
        groups={"model/repair-3": {"all": group}},
    )
    snapshot = build_snapshot(tmp_path)
    assert _by_id(snapshot["runs"])["sft-1c"]["settings"] == {
        "batch_size": 4,
        "compile": False,
        "learning_rate": 0.001,
        "precision": "bfloat16",
    }
    row = _by_id(snapshot["benchmarks"])["agent-e0-repair-3"]
    assert row["funnel"] == {"instances": 10, "parseable": 7, "solved": 2}
    assert row["diagnostics"] == {
        "failure_classes": {"formatting": 5, "model_capability": 2},
        "generated_tokens": 255,
        "sandbox_calls": 12,
    }
    assert "PRIVATE" not in json.dumps(snapshot)
