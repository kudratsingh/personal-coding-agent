"""Verify the completed clean 1b artifacts and prepare a local clean 1c parent pin."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scratchcoder.data.shards import file_sha256
from tools import posttrain_ops
from tools.posttrain_clean_control import check_clean_1b
from tools.posttrain_revision import FULL_COMMIT
from tools.r2_store import SHA256_HEX
from tools.rehearsal_binding import _write_new

QUARTER_UPDATES = (45, 90, 134, 179)
BILLING_WAIT_SECONDS = 30 * 60
EXPECTED_STAGES = ("probe", "sft", "format-gate", "eval-sft")


def _record(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} is not a regular local evidence file")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _amount(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("billing or timing evidence has an invalid numeric value")
    return float(value)


def _settled_cost(files: Sequence[Path], *, pod_id: str, deleted_at: float) -> float:
    if len(files) != 2:
        raise ValueError("two post-delete billing snapshots are required")
    seen = []
    for path in files:
        record = _record(path)
        rows = record.get("records")
        if (
            record.get("schema_version") != 1
            or record.get("bucket_size") != "hour"
            or record.get("pod_id") != pod_id
            or not isinstance(rows, list)
            or not rows
        ):
            raise ValueError("billing snapshots must contain provider records for the first Pod")
        if any(row.get("podId") != pod_id for row in rows):
            raise ValueError("a billing line belongs to another Pod")
        total = _amount(record["totals"]["totalAmount"])
        if not math.isclose(
            total, math.fsum(_amount(row["totalAmount"]) for row in rows), rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError("provider billing totals differ from the detailed records")
        seen.append((_amount(record["fetched_at_unix"]), total))
    (early, before), (late, after) = sorted(seen)
    if early < deleted_at or late - early < BILLING_WAIT_SECONDS or before != after:
        raise ValueError("billing must agree in two post-delete snapshots at least 30 min apart")
    if after > 0.60:
        raise ValueError("clean 1b exceeded its approved compute allowance")
    return after


def verify_handoff(
    *,
    specification: Path,
    launch_commit: str,
    launch_binding_sha256: str,
    report_path: Path,
    verification_path: Path,
    checkpoint: Path,
    mac_gate_path: Path,
    closing_path: Path,
    billing_paths: Sequence[Path],
) -> dict[str, Any]:
    """Bind clean 1c's prospective parent after verifying clean 1b's closing evidence."""
    if not FULL_COMMIT.fullmatch(launch_commit) or not SHA256_HEX.fullmatch(launch_binding_sha256):
        raise ValueError("handoff requires the full launch commit and binding SHA-256")
    spec = _record(specification)
    check_clean_1b(spec)
    report = _record(report_path)
    revision = report.get("code_revision") or {}
    run, pod_id = posttrain_ops.CLEAN_1B, report.get("pod_id")
    if not isinstance(pod_id, str):
        raise ValueError("the completed report has no Pod identity")
    prefix = posttrain_ops.run_prefix(run, pod_id)
    inputs = {key: pin["sha256"] for key, pin in spec["inputs"].items()}
    if (
        report.get("kind") != posttrain_ops.REPORT_KIND
        or report.get("run") != run
        or report.get("status") != "completed"
        or report.get("specification_sha256") != file_sha256(specification)
        or report.get("binding_sha256") != launch_binding_sha256
        or revision.get("git_commit") != launch_commit
        or revision.get("clean") is not True
        or report.get("inputs") != inputs
    ):
        raise ValueError("the completed report differs from the clean 1b launch identity")
    stages = [(row["name"], row["status"]) for row in report["stages"]]
    if stages != [(name, "completed") for name in EXPECTED_STAGES]:
        raise ValueError("every registered clean 1b stage must be complete")

    listed = posttrain_ops.report_artifacts(report, prefix=prefix)
    verification = _record(verification_path)
    report_pin = {
        "key": f"{prefix}report.json",
        "bytes": report_path.stat().st_size,
        "sha256": file_sha256(report_path),
    }
    heads = {item["key"]: _object_pin(item) for item in listed}
    gate_key = f"{prefix}format-gate/gate.json"
    if (
        verification.get("kind") != "posttrain-r2-final-verification"
        or verification.get("status") != "verified"
        or verification.get("report_status") != "completed"
        or verification.get("run") != run
        or verification.get("pod_id") != pod_id
        or verification.get("prefix") != prefix
        or verification.get("report") != report_pin
        or gate_key not in heads
        or len(verification.get("artifacts", [])) != len(heads)
        or {item["key"]: item for item in verification["artifacts"]} != heads
    ):
        raise ValueError(
            "the R2 verification does not cover the exact completed report and artifacts"
        )

    sft = report["sft"]
    quarters, chosen = sft["quarters"], sft["selected"]
    if (
        sft.get("parent_sha256") != inputs["b-mixed-final"]
        or sft.get("loader_signature") != spec["sft_loader"]["signature_sha256"]
        or sft.get("order_sha256") != spec["sft_loader"]["order_sha256"]
        or sft.get("warmup_updates") != 6
        or sft.get("planned_updates") != 179
        or sft["ticket"].get("complete") is not True
        or sft["ticket"].get("updates") != 179
        or sft["ticket"].get("targets") != 940_740
        or sft["ticket"].get("rows") != 5_722
        or sft["ticket"].get("order_sha256") != spec["sft_loader"]["order_sha256"]
        or sft["ticket"].get("dropped") != {}
        or tuple(row["update"] for row in quarters) != QUARTER_UPDATES
        or [row["quarter"] for row in quarters] != [1, 2, 3, 4]
    ):
        raise ValueError("the clean 1b report does not show the full registered SFT schedule")
    best = min(quarters, key=lambda row: _amount(row["dev_loss"]))
    if any(chosen.get(field) != best[field] for field in ("quarter", "update", "dev_loss")):
        raise ValueError("the selected checkpoint differs from the earliest lowest dev loss")
    key = f"{prefix}sft-weights/checkpoint.pt"
    expected = heads.get(key)
    if (
        expected is None
        or expected["sha256"] != chosen.get("sha256")
        or expected["bytes"] != chosen.get("bytes")
        or expected["bytes"] > posttrain_ops.S_WEIGHTS_LABEL_BYTES
        or checkpoint.is_symlink()
        or not checkpoint.is_file()
        or checkpoint.stat().st_size != expected["bytes"]
        or file_sha256(checkpoint) != expected["sha256"]
    ):
        raise ValueError("the local weights differ from the selected R2 checkpoint pin")

    pod_gate = report["format_gate"]
    mac_gate = _record(mac_gate_path)
    mac_inputs = mac_gate.get("inputs") or {}
    if (
        pod_gate.get("passed") is not True
        or pod_gate.get("checkpoint_sha256") != expected["sha256"]
        or mac_gate.get("format") != "scratchcoder-sft-format-gate"
        or mac_gate.get("device") != "cpu"
        or mac_gate.get("passed") is not True
        or mac_inputs.get("checkpoint_sha256") != expected["sha256"]
        or mac_inputs.get("checkpoint_bytes") != expected["bytes"]
        or mac_inputs.get("tokenizer_sha256") != inputs["tokenizer"]
        or mac_inputs.get("rows_sha256") != inputs["sft-code-dev"]
        or mac_inputs.get("tasks_sha256") != inputs["pool-dev"]
        or mac_inputs.get("benchmarks_sha256")
        != {name: inputs[name] for name in ("humaneval", "mbpp-plus")}
    ):
        raise ValueError("passing Pod and Mac format gates must cover the same selected weights")

    closing = _record(closing_path)
    deletion = closing.get("shutdown_receipt") or {}
    if (
        closing.get("kind") != "posttrain-supervisor-closing"
        or closing.get("run") != run
        or closing.get("pod_id") != pod_id
        or closing.get("shutdown_ready") is not True
        or deletion.get("pod_id") != pod_id
        or deletion.get("state") != "absent"
        or deletion.get("reason") != "pod_get_404"
    ):
        raise ValueError("a supervisor receipt must confirm first-Pod deletion")
    cost = _settled_cost(
        billing_paths, pod_id=pod_id, deleted_at=_amount(deletion["checked_at_unix"])
    )
    files = (report_path, verification_path, mac_gate_path, closing_path, *billing_paths)
    return {
        "kind": "posttrain-clean-1c-parent-handoff",
        "status": "verified",
        "source_run": run,
        "source_pod_id": pod_id,
        "selected_update": chosen["update"],
        "parent": expected,
        "clean_1b_compute_usd": cost,
        "evidence": {str(path): file_sha256(path) for path in files},
        "paid_launch_authorized": False,
    }


def _object_pin(item: Mapping[str, Any]) -> dict[str, Any]:
    return {name: item[name] for name in ("key", "sha256", "bytes")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "specification",
        "report-path",
        "verification-path",
        "checkpoint",
        "mac-gate-path",
        "closing-path",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--launch-commit", required=True)
    parser.add_argument("--launch-binding-sha256", required=True)
    parser.add_argument("--billing-paths", nargs=2, type=Path, required=True)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    try:
        receipt = verify_handoff(**args)
        _write_new(output, (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"clean 1b handoff refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
