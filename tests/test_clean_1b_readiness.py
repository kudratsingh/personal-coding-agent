"""Build the clean 1b readiness receipt from authored Pod evidence."""

import json

import pytest
import test_posttrain_readiness as readiness_fixture
from test_posttrain_clean_control import synthetic_projection  # noqa: F401
from test_posttrain_readiness import NOW, POD, fetch_rows
from test_run1c_posttrain import receipt_evidence

from scratchcoder.common.records import atomic_json
from scratchcoder.data.shards import file_sha256
from tools import posttrain_binding, posttrain_ops, posttrain_readiness


def test_clean_1b_readiness_binds_the_dev_only_launch(
    tmp_path,
    synthetic_projection,  # noqa: F811
    monkeypatch,
):
    _, raw = synthetic_projection
    monkeypatch.setattr(
        readiness_fixture,
        "fetch_rows",
        lambda binding, names: fetch_rows(
            binding, ["b-mixed-final"] if names == ["sft-weights"] else names
        ),
    )
    args = receipt_evidence(tmp_path, raw)
    binding = json.loads(args["binding"].read_bytes())
    binding.update(
        run=posttrain_ops.CLEAN_1B,
        binder={"git_commit": args["launch_commit"], "dirty": False},
        specification={
            "path": str(args["specification"]),
            "sha256": file_sha256(args["specification"]),
        },
    )
    args["binding"].write_bytes(posttrain_binding._serialized(binding))
    args["binding_sha256"] = posttrain_binding.binding_sha256(binding)
    atomic_json(args["data_fetch"], fetch_rows(binding, sorted(binding["inputs"])))
    atomic_json(args["mac_copy"], fetch_rows(binding, ["b-mixed-final"]))
    atomic_json(
        args["data_verification"],
        {
            "binding_sha256": args["binding_sha256"],
            "inputs": {name: item["sha256"] for name, item in binding["inputs"].items()},
        },
    )
    probe = json.loads(args["round_trip"].read_bytes())
    prefix = posttrain_ops.run_prefix(posttrain_ops.CLEAN_1B, POD)
    probe.update(
        run=posttrain_ops.CLEAN_1B, prefix=prefix, key=f"{prefix}preflight/round-trip-x.bin"
    )
    atomic_json(args["round_trip"], probe)

    receipt = posttrain_readiness.build_receipt(**args, now=NOW)
    assert receipt["r2_run_prefix"] == prefix
    assert receipt["runtime_preflight"]["status"] == "passed"
    assert receipt["limits"]["worker_cost_stop_usd"] == 0.60
    assert receipt["limits"]["watchdog_cost_stop_usd"] == 0.59
    assert receipt["limits"]["wall_seconds"] == 3600
    assert receipt["limits"]["self_destruct_seconds"] == 3420
    assert receipt["binding_sha256"] == args["binding_sha256"]

    binding["binder"]["git_commit"] = "9" * 40
    args["binding"].write_bytes(posttrain_binding._serialized(binding))
    args["binding_sha256"] = posttrain_binding.binding_sha256(binding)
    with pytest.raises(ValueError, match="different launch revision or specification"):
        posttrain_readiness.build_receipt(**args, now=NOW)
