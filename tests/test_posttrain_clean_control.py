"""Exercise the clean control's launch and worker checks without training or network I/O."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from scratchcoder.train.pilot import PilotStop
from scratchcoder.train.trainer import Trainer
from tools import posttrain_approved, posttrain_ops, posttrain_run
from tools import posttrain_clean_control as clean
from tools.posttrain_run import (
    PosttrainWorker,
    Specification,
    check_policy,
    check_self_destruct,
    launch_fit,
)
from tools.rehearsal_run import quarter_updates
from tools.runpod_watchdog import Policy


@pytest.fixture
def synthetic_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Any]]:
    """Use synthetic digest pins so the tests never require the owner's private packet."""
    parent = posttrain_approved.run1b_specification()["inputs"]["b-mixed-final"]
    request = {
        "budget_proposed": {"hourly_gpu_max_usd": 0.59, "hourly_total_max_usd": 0.60},
        "parent": {"key": parent["key"], "sha256": parent["sha256"], "size": parent["size_bytes"]},
        "runtime": posttrain_approved.run1c_specification()["runtime"],
        "validation": {"code": {"loss_tokens": 20}, "language": {"loss_tokens": 3}},
        "stages": {
            "first_sft": {
                "worker_stop_usd": 0.60,
                "planning_usd": 0.50516,
                "loader": {"updates": 179},
                "settings": {"train_rows": 2861, "warmup_fraction": 6 / 179},
                "training": {"sha256": "c" * 64, "bytes": 11},
            },
        },
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(
        clean, "CONTROL_REQUEST_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    raw = clean.clean_1b_specification(path)
    monkeypatch.setattr(clean, "CLEAN_1B_SPEC_SHA256", clean.specification_sha256(raw))
    return path, raw


def test_scope_and_cost_are_derived_without_modifying_historical_runs(
    synthetic_projection: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    request, raw = synthetic_projection
    old_first = posttrain_approved.run1b_specification()
    old_agent = posttrain_approved.run1c_specification()
    output = tmp_path / "first-launch.json"
    assert clean.main(["--request", str(request), "--output", str(output)]) == 0
    spec = Specification.load(output)
    assert spec.to_dict() == raw
    assert spec.run == posttrain_ops.CLEAN_1B
    assert posttrain_ops.run_prefix(spec.run, "pod123") == "posttrain-runs/clean-1b/pod123/"
    assert [(stage.name, stage.kind) for stage in spec.stages] == [
        ("probe", "probe"),
        ("sft", "sft"),
        ("format-gate", "format-gate"),
        ("eval-sft", "eval"),
    ]
    assert set(spec.inputs) == {
        "b-mixed-final",
        "tokenizer",
        "sft-train",
        "sft-code-dev",
        "sft-language-dev",
        "pool-dev",
        "humaneval",
        "humaneval-plus",
        "mbpp-plus",
    }
    assert spec.stage("probe").settings["checkpoint"] == "b-mixed-final"
    assert spec.stage("sft").settings["parent"] == "b-mixed-final"
    assert spec.sft_updates == spec.sft["planned_updates"] == 179
    assert round(spec.sft_updates * spec.sft["warmup_fraction"]) == 6
    files = spec.stage("eval-sft").settings["files"]
    assert len(files) == 4 and {entry.split for entry in files} == {"dev", "eval"}
    assert all(entry.samples == 1 and entry.temperature == 0.0 for entry in files)
    assert spec.ceiling.worker_cost_stop_usd == 0.60
    assert spec.ceiling.watchdog_cost_stop_usd == 0.59
    assert spec.ceiling.wall_seconds == 3600
    assert spec.ceiling.self_destruct_seconds == 3420
    assert launch_fit(spec, remaining_seconds=2340)["fits_at_planning"] is True
    assert launch_fit(spec, remaining_seconds=1900)["fits_at_planning"] is False
    assert posttrain_approved.run1b_specification() == old_first
    assert posttrain_approved.run1c_specification() == old_agent
    original = output.read_bytes()
    assert clean.main(["--request", str(request), "--output", str(output)]) == 1
    assert output.read_bytes() == original


def test_tampered_owner_request_cannot_create_a_spec(
    synthetic_projection: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    request, _ = synthetic_projection
    request.write_bytes(request.read_bytes() + b"\n")
    output = tmp_path / "first-launch.json"
    assert clean.main(["--request", str(request), "--output", str(output)]) == 1
    assert not output.exists()


@pytest.mark.parametrize(
    ("key", "name", "value"),
    [
        ("limits", "cost_limit_usd", 0.61),
        ("sft", "planned_updates", 178),
        ("sft", "kept_weights", "final"),
        ("sft", "warmup_fraction", 0.03),
        ("inputs", "pool-test", {}),
        ("inputs", "rl-candidates", {}),
        ("sft_loader", "signature_sha256", "9" * 64),
        ("runtime", "expected", {}),
        ("r2", "incremental_artifact_cap_bytes", 1_000_000_000),
    ],
)
def test_mutated_projection_is_refused(
    synthetic_projection: tuple[Path, dict[str, Any]], key: str, name: str, value: object
) -> None:
    raw = deepcopy(synthetic_projection[1])
    raw[key][name] = value
    with pytest.raises(ValueError, match="approved dev-only projection"):
        Specification.from_dict(raw)


def test_quarter_selection_keeps_earliest_lowest_loss_without_training(
    synthetic_projection: tuple[Path, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = Specification.from_dict(synthetic_projection[1])
    stage = spec.stage("sft")
    quarters = dict(quarter_updates(spec.sft_updates)) | {4: spec.sft_updates}
    assert list(quarters.values()) == [45, 90, 134, 179]
    trainer = SimpleNamespace(model=object())
    losses = iter((0.7, 0.5, 0.5, 0.8))
    save = Mock(
        side_effect=lambda path, *_args, **_kwargs: hashlib.sha256(path.read_bytes()).hexdigest()
    )
    artifact_path = tmp_path / "weights.pt"
    artifact_path.write_bytes(b"mock selected weights")
    worker = SimpleNamespace(
        plan=spec,
        sft_dev_loss=lambda *_: {"dev_loss": next(losses), "update": trainer.step},
        artifact_path=lambda *_: artifact_path,
        tokenizer=SimpleNamespace(sha256="a" * 64),
        clock=lambda: 0.0,
        publish=Mock(),
    )
    monkeypatch.setattr(posttrain_run, "save_weights", save)
    best: dict[str, Any] = {}
    record: dict[str, Any] = {"quarters": []}
    for quarter, update in quarters.items():
        trainer.step = update
        PosttrainWorker.sft_quarter(
            cast(PosttrainWorker, worker), stage, cast(Trainer, trainer), record, {}, quarter, best
        )
    assert (best["quarter"], best["update"], best["dev_loss"]) == (2, 90, 0.5)
    assert [row.get("saved", False) for row in record["quarters"]] == [True, True, False, False]
    assert save.call_count == 2


def test_weaker_shutdown_controls_are_refused(
    synthetic_projection: tuple[Path, dict[str, Any]],
) -> None:
    spec = Specification.from_dict(synthetic_projection[1])
    policy = Policy(
        max_wall_seconds=3600,
        max_cost_usd=0.59,
        max_idle_seconds=600,
        quoted_total_hourly=0.60,
        max_transfer_seconds=900,
        mode="posttrain",
    )
    check_policy(policy, spec)
    for change in (
        {"max_wall_seconds": 3601},
        {"max_cost_usd": 0.60},
        {"quoted_total_hourly": 0.59},
        {"max_transfer_seconds": 901},
    ):
        with pytest.raises(ValueError, match="watchdog"):
            check_policy(replace(policy, **change), spec)

    heartbeat = "heartbeat.json"
    live = {
        "self_destruct_dry_run": False,
        "self_destruct_idle": {"idle_seconds": 900, "activity_files": [heartbeat]},
    }
    check_self_destruct(live, spec, heartbeat=heartbeat)
    with pytest.raises(ValueError, match="dry run"):
        check_self_destruct({**live, "self_destruct_dry_run": True}, spec, heartbeat=heartbeat)
    with pytest.raises(ValueError, match="heartbeat"):
        check_self_destruct(live, spec, heartbeat="wrong.json")


def test_artifact_ceiling_stops_before_upload(tmp_path: Path) -> None:
    source = tmp_path / "new-weights.pt"
    source.write_bytes(b"0123456789")
    record_writes = posttrain_ops.REPORT_MAX_BYTES + 9
    uploader = Mock()
    worker = SimpleNamespace(
        root=tmp_path,
        plan=SimpleNamespace(r2={"incremental_artifact_cap_bytes": record_writes}),
        report={},
        artifacts=[],
        write_json=lambda target, value: target.write_text(json.dumps(value), encoding="utf-8"),
        uploader=uploader,
    )
    with pytest.raises(PilotStop, match="incremental_artifact_cap"):
        PosttrainWorker.export_label(
            cast(PosttrainWorker, worker), "new-label", [("checkpoint.pt", source)]
        )
    assert not (tmp_path / "exports" / "new-label").exists()
    uploader.submit.assert_not_called()
