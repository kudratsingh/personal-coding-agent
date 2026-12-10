"""Offline evidence for clean 1b verification and the future clean 1c parent."""

import hashlib
import json

import pytest

from tools import posttrain_clean_handoff as handoff
from tools import posttrain_ops

RUN = posttrain_ops.CLEAN_1B
POD = "sample-pod"
COMMIT = "a" * 40
BINDING = "b" * 64
PREFIX = posttrain_ops.run_prefix(RUN, POD)


def digest(body):
    return hashlib.sha256(body).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value))
    return path


class MemoryStore:
    def __init__(self, objects):
        self.objects = objects

    def head(self, key):
        if key not in self.objects:
            return None
        body = self.objects[key]
        return {"content-length": str(len(body)), "x-amz-meta-sha256": digest(body)}

    def download(self, key, path, *, sha256, size):
        body = self.objects[key]
        assert (digest(body), len(body)) == (sha256, size)
        path.write_bytes(body)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "check_clean_1b", lambda raw: None)
    names = ("b-mixed-final", "tokenizer", "sft-code-dev", "pool-dev", "humaneval", "mbpp-plus")
    pins = {name: digest(name.encode()) for name in names}
    loader = {"signature_sha256": "d" * 64, "order_sha256": "e" * 64}
    specification = write(
        tmp_path / "specification.json",
        {"inputs": {name: {"sha256": sha} for name, sha in pins.items()}, "sft_loader": loader},
    )
    weights = b"synthetic-checkpoint"
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(weights)
    selected = {
        "quarter": 2,
        "update": 90,
        "dev_loss": 0.9,
        "sha256": digest(weights),
        "bytes": len(weights),
    }
    objects = {
        ("sft-weights", "checkpoint.pt"): weights,
        ("format-gate", "gate.json"): b"synthetic-gate",
    }
    artifacts = [
        {
            "label": label,
            "name": name,
            "key": f"{PREFIX}{label}/{name}",
            "bytes": len(body),
            "sha256": digest(body),
        }
        for (label, name), body in objects.items()
    ]
    report = {
        "kind": posttrain_ops.REPORT_KIND,
        "run": RUN,
        "pod_id": POD,
        "status": "completed",
        "code_revision": {"clean": True, "git_commit": COMMIT},
        "specification_sha256": digest(specification.read_bytes()),
        "binding_sha256": BINDING,
        "inputs": pins,
        "stages": [
            {"name": name, "status": "completed", "outputs": []} for name in handoff.EXPECTED_STAGES
        ],
        "artifacts": artifacts,
        "sft": {
            "parent_sha256": pins["b-mixed-final"],
            "loader_signature": loader["signature_sha256"],
            "order_sha256": loader["order_sha256"],
            "warmup_updates": 6,
            "planned_updates": 179,
            "ticket": {
                "updates": 179,
                "rows": 5722,
                "targets": 940740,
                "complete": True,
                "dropped": {},
                "order_sha256": loader["order_sha256"],
            },
            "quarters": [
                {"quarter": index, "update": update, "dev_loss": loss}
                for index, (update, loss) in enumerate(
                    zip(handoff.QUARTER_UPDATES, [1.2, 0.9, 0.9, 1.1], strict=True), 1
                )
            ],
            "selected": selected,
        },
        "format_gate": {"passed": True, "checkpoint_sha256": selected["sha256"]},
    }
    body = json.dumps(report).encode()
    saved = {f"{PREFIX}{label}/{name}": data for (label, name), data in objects.items()}
    saved[f"{PREFIX}report.json"] = body
    verification = posttrain_ops.verify_final(
        MemoryStore(saved),
        {
            "report_key": f"{PREFIX}report.json",
            "report_sha256": digest(body),
            "artifact_count": len(artifacts),
        },
        run=RUN,
        pod_id=POD,
        destination=tmp_path,
    )
    mac_gate = {
        "format": "scratchcoder-sft-format-gate",
        "device": "cpu",
        "passed": True,
        "inputs": {
            "checkpoint_sha256": selected["sha256"],
            "checkpoint_bytes": selected["bytes"],
            "tokenizer_sha256": pins["tokenizer"],
            "rows_sha256": pins["sft-code-dev"],
            "tasks_sha256": pins["pool-dev"],
            "benchmarks_sha256": {name: pins[name] for name in ("humaneval", "mbpp-plus")},
        },
    }
    close = {
        "kind": "posttrain-supervisor-closing",
        "run": RUN,
        "pod_id": POD,
        "shutdown_ready": True,
        "shutdown_receipt": {
            "pod_id": POD,
            "state": "absent",
            "reason": "pod_get_404",
            "checked_at_unix": 1000,
        },
    }
    bill = {
        "schema_version": 1,
        "bucket_size": "hour",
        "pod_id": POD,
        "records": [{"podId": POD, "totalAmount": 0.2}],
        "totals": {"totalAmount": 0.2},
        "fetched_at_unix": 1002,
    }
    return {
        "specification": specification,
        "launch_commit": COMMIT,
        "launch_binding_sha256": BINDING,
        "report_path": tmp_path / "report.json",
        "verification_path": write(tmp_path / "verification.json", verification),
        "checkpoint": checkpoint,
        "mac_gate_path": write(tmp_path / "mac-gate.json", mac_gate),
        "closing_path": write(tmp_path / "closing.json", close),
        "billing_paths": [
            write(tmp_path / "billing-first.json", bill),
            write(tmp_path / "billing-second.json", {**bill, "fetched_at_unix": 2802}),
        ],
    }


def test_handoff_binds_an_earliest_tied_quarter(evidence):
    result = handoff.verify_handoff(**evidence)
    assert result["selected_update"] == 90
    assert result["parent"] == {
        "key": f"{PREFIX}sft-weights/checkpoint.pt",
        "sha256": digest(b"synthetic-checkpoint"),
        "bytes": 20,
    }
    assert result["clean_1b_compute_usd"] == 0.2
    assert result["paid_launch_authorized"] is False


@pytest.mark.parametrize("wrong_loss", [True, False])
def test_handoff_rejects_changed_report(evidence, wrong_loss):
    report = json.loads(evidence["report_path"].read_bytes())
    if wrong_loss:
        report["sft"]["selected"].update(quarter=3, update=134)
    else:
        report["sft"]["ticket"]["complete"] = False
    path = write(evidence["report_path"], report)
    verified = json.loads(evidence["verification_path"].read_bytes())
    verified["report"].update(bytes=path.stat().st_size, sha256=digest(path.read_bytes()))
    write(evidence["verification_path"], verified)
    with pytest.raises(ValueError, match="lowest dev loss|registered SFT schedule"):
        handoff.verify_handoff(**evidence)


@pytest.mark.parametrize(
    ("file", "field", "value", "failure"),
    [
        ("verification_path", "artifacts", [], "exact completed report"),
        ("mac_gate_path", "passed", False, "passing Pod and Mac"),
        ("closing_path", "shutdown_ready", False, "first-Pod deletion"),
    ],
)
def test_handoff_requires_all_verification_receipts(evidence, file, field, value, failure):
    path = evidence[file]
    write(path, {**json.loads(path.read_bytes()), field: value})
    with pytest.raises(ValueError, match=failure):
        handoff.verify_handoff(**evidence)


def test_handoff_rejects_unsettled_or_over_budget_billing(evidence):
    initial, final = evidence["billing_paths"]
    prior = json.loads(initial.read_bytes())
    write(final, {**prior, "fetched_at_unix": 2801})
    with pytest.raises(ValueError, match="at least 30 min"):
        handoff.verify_handoff(**evidence)
    revised = {
        **prior,
        "records": [{"podId": POD, "totalAmount": 0.61}],
        "totals": {"totalAmount": 0.61},
    }
    write(initial, revised)
    write(final, {**revised, "fetched_at_unix": 2802})
    with pytest.raises(ValueError, match="exceeded its approved compute allowance"):
        handoff.verify_handoff(**evidence)


def test_handoff_checks_local_checkpoint_bytes(evidence):
    evidence["checkpoint"].write_bytes(b"synthetic-checkpoinT")
    with pytest.raises(ValueError, match="local weights differ"):
        handoff.verify_handoff(**evidence)
