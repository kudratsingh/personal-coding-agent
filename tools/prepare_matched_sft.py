"""Prepare common, local SFT inputs for a paired pretraining comparison.

This command filters rendered rows against reviewed, hash-bound exclusion IDs.
It does not start training, fetch data, or change the historical inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scratchcoder.common.records import atomic_json
from scratchcoder.data.sft import fits, loss_tokens, row_from_json

STAGES = ("first_sft", "agent_sft")
SHA256 = re.compile(r"[a-f0-9]{64}")
EXCLUDED_NAMES = {"heldout", "heldout-results", "holdout", "pool-test", "sealed", "seals"}


def _local(path: Path) -> Path:
    resolved = path.resolve()
    for item in (*path.parts, *resolved.parts):
        name = item.lower()
        if name in EXCLUDED_NAMES or name.startswith(("sealed-", "pool-test-", "heldout-")):
            raise ValueError(f"sealed or held-out path refused: {path.name}")
    return resolved


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bound(root: Path, record: dict[str, Any]) -> tuple[bytes, str]:
    relative = Path(record["path"])
    expected = record["sha256"]
    if relative.is_absolute() or ".." in relative.parts or not SHA256.fullmatch(expected):
        raise ValueError("invalid artifact binding")
    path = _local(root / relative)
    if not path.is_relative_to(root):
        raise ValueError("artifact escaped the input root")
    data = path.read_bytes()
    digest = _digest(data)
    if digest != expected:
        raise ValueError(f"digest mismatch for {relative.name}")
    return data, digest


def _ids(raw: object) -> set[str]:
    if not isinstance(raw, list) or any(not isinstance(x, str) or not x for x in raw):
        raise ValueError("exclusion IDs must be nonempty strings")
    if len(raw) != len(set(raw)):
        raise ValueError("duplicate exclusion IDs")
    return set(raw)


def _positive(raw: object) -> int:
    if type(raw) is not int or raw < 1:
        raise ValueError("batch and schedule values must be positive integers")
    return raw


def _rows(data: bytes, denied: set[str], sequence_length: int) -> tuple[bytes, dict[str, Any]]:
    seen: set[str] = set()
    removed = []
    kept = []
    tokens = 0
    for line in data.splitlines(keepends=True):
        row = row_from_json(json.loads(line))
        if row.id in seen or not line.endswith(b"\n") or not fits(row, sequence_length):
            raise ValueError("duplicate, unterminated, or oversize SFT row")
        seen.add(row.id)
        if row.id in denied:
            removed.append(row.id)
        else:
            kept.append(line)
            tokens += loss_tokens(row)
    if not kept or tokens <= 0:
        raise ValueError("filtered stage has no supervised data")
    result = b"".join(kept)
    return result, {
        "rows": len(kept),
        "loss_tokens_per_pass": tokens,
        "removed_ids": sorted(removed),
    }


def prepare(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    root = _local(root)
    spec_data = _local(spec_path).read_bytes()
    spec = json.loads(spec_data)
    output = _local(output)
    if spec["schema"] != "matched-sft-input-request-v1" or set(spec["stages"]) != set(STAGES):
        raise ValueError("unsupported matched-control request")
    review_data, review_hash = _bound(root, spec["review"])
    review = json.loads(review_data)
    if review["schema"] != "matched-sft-exclusion-review-v1":
        raise ValueError("unsupported exclusion review")
    evidence = {name: _bound(root, pin)[1] for name, pin in review["evidence"].items()}
    if not evidence or not review["excluded"]:
        raise ValueError("bound evidence and exclusion classes are required")
    categories = {reason: _ids(ids) for reason, ids in review["excluded"].items()}
    denied = set().union(*categories.values())
    quarantine = _ids(review["required_quarantines"])
    if not quarantine or not quarantine <= denied:
        raise ValueError("required quarantines are missing from the decision")

    prepared = {}
    report: dict[str, Any] = {
        "schema": "matched-sft-input-result-v1",
        "request_sha256": _digest(spec_data),
        "review_sha256": review_hash,
        "evidence_sha256": evidence,
        "excluded_by_reason": {reason: len(ids) for reason, ids in categories.items()},
        "unique_exclusions": len(denied),
        "stages": {},
    }
    for stage in STAGES:
        entry = spec["stages"][stage]
        source, source_hash = _bound(root, entry["source"])
        passes = _positive(entry["passes"])
        update_rows = _positive(entry["update_rows"])
        warmup = _positive(entry["warmup_updates"])
        data, facts = _rows(source, denied, _positive(entry["sequence_length"]))
        removed = set(facts["removed_ids"])
        if stage == "first_sft" and (removed != denied or not quarantine <= removed):
            raise ValueError("first-stage review IDs do not match the bound training input")
        if stage == "agent_sft" and removed:
            raise ValueError("agent-stage source contains excluded rows; rebuild its mix")
        updates = (facts["rows"] * passes + update_rows - 1) // update_rows
        if warmup >= updates:
            raise ValueError("stage does not have updates after warmup")
        report["stages"][stage] = {
            **facts,
            "input_sha256": source_hash,
            "common_train_sha256": _digest(data),
            "passes": passes,
            "update_rows": update_rows,
            "updates": updates,
            "warmup_updates": warmup,
            "total_loss_tokens": facts["loss_tokens_per_pass"] * passes,
            "file": f"{stage}.jsonl",
        }
        prepared[stage] = data

    output.mkdir(mode=0o700)
    for stage, data in prepared.items():
        with (output / f"{stage}.jsonl").open("xb") as stream:
            stream.write(data)
    atomic_json(output / "record.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not any(part in {"runs", "private"} for part in args.out.resolve().parts):
        parser.error("write artifacts under an ignored runs or private directory")
    receipt = prepare(args.input_root, args.request, args.out)
    print(json.dumps({key: val["rows"] for key, val in receipt["stages"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
