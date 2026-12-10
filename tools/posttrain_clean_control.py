"""Bind the approved clean first SFT stage without changing any historical specification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tools import posttrain_approved, posttrain_ops

CONTROL_REQUEST_SHA256 = "233c83e595690adfee906471b17067a0f7c70c7e420a6d2b13cc0771d2c7a897"
CLEAN_1B_LAUNCH_BRANCH = "codex/s4-clean-1b-launch"
CLEAN_1B_SPEC_SHA256 = "b13005cb9c476d7833b4a3e0ade7673630790fd4268470cfa5a2898d7bed9ac5"
"""Digest of the public worker projection. The private owner packet stays on the Mac."""
INCREMENTAL_ARTIFACT_CAP_BYTES = 900_000_000
"""Reserve 0.9 GB per stage's worker artifacts within the chain's 2 GB incremental cap."""


def specification_sha256(raw: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(raw), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def clean_1b_specification(request: Path) -> dict[str, Any]:
    """Project just the approved stage and its pinned dev-only inputs into the worker schema."""
    body = request.read_bytes()
    if hashlib.sha256(body).hexdigest() != CONTROL_REQUEST_SHA256:
        raise ValueError("the clean control request differs from the owner-approved digest")
    approval = json.loads(body)
    first = approval["stages"]["first_sft"]
    budget = approval["budget_proposed"]
    approved = posttrain_approved.run1b_specification()
    dev_only = posttrain_approved.run1c_specification()
    raw = {
        **approved,
        "run": posttrain_ops.CLEAN_1B,
        "control_request_sha256": CONTROL_REQUEST_SHA256,
        "sft_loader": first["loader"],
        "sft_validation": {
            "sft-code-dev": approval["validation"]["code"]["loss_tokens"],
            "sft-language-dev": approval["validation"]["language"]["loss_tokens"],
        },
        "runtime": approval["runtime"],
        "inputs": {name: pin for name, pin in dev_only["inputs"].items() if name != "sft-weights"},
        "stages": dev_only["stages"],
        "r2": {
            **approved["r2"],
            "incremental_artifact_cap_bytes": INCREMENTAL_ARTIFACT_CAP_BYTES,
        },
    }
    raw["limits"].update(
        ceiling_usd=first["worker_stop_usd"],
        gate_estimate_usd=first["planning_usd"],
        cost_limit_usd=first["worker_stop_usd"],
        quoted_gpu_hourly=budget["hourly_gpu_max_usd"],
        quoted_total_hourly=budget["hourly_total_max_usd"],
    )
    raw["sft"].update(
        {key: value for key, value in first["settings"].items() if key in approved["sft"]},
        planned_updates=first["loader"]["updates"],
        kept_weights="lowest-dev-loss",
        parent_dev_loss=False,
    )
    parent = approval["parent"]
    raw["inputs"]["b-mixed-final"] = {
        "kind": "checkpoint",
        "key": parent["key"],
        "sha256": parent["sha256"],
        "size_bytes": parent["size"],
    }
    train = first["training"]
    raw["inputs"]["sft-train"].update(sha256=train["sha256"], size_bytes=train["bytes"])
    raw["stages"][0]["checkpoint"] = "b-mixed-final"
    raw["stages"][1]["parent"] = "b-mixed-final"
    return raw


def check_clean_1b(raw: Mapping[str, Any]) -> None:
    """Accept only the pinned dev-only projection of the approved clean control."""
    if specification_sha256(raw) != CLEAN_1B_SPEC_SHA256:
        raise ValueError("the clean 1b specification differs from the approved dev-only projection")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        from tools.posttrain_run import Specification

        raw = clean_1b_specification(args.request)
        Specification.from_dict(raw)
        with args.output.open("xb") as output:
            output.write(posttrain_approved.specification_bytes(raw))
    except (OSError, ValueError) as error:
        print(f"clean 1b bind: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
