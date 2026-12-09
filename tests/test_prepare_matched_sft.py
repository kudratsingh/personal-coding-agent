import hashlib
import json
from pathlib import Path

import pytest

from tools.prepare_matched_sft import prepare


def _bound(path: Path, data: bytes) -> dict[str, str]:
    path.write_bytes(data)
    return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def _row(identifier: str) -> bytes:
    return (
        json.dumps({"id": identifier, "source": "authored", "ids": [1, 2, 3], "spans": [[2, 3]]})
        + "\n"
    ).encode()


def _inputs(root: Path, *, polluted: bool = False) -> Path:
    evidence = _bound(root / "evidence.json", b"{}\n")
    review = {
        "schema": "matched-sft-exclusion-review-v1",
        "excluded": {"contradiction": ["bad"], "unresolved": ["pending"]},
        "required_quarantines": ["bad"],
        "evidence": {"reviewed": evidence},
    }
    good_rows = b"".join(_row(f"good-{index}") for index in range(3))
    first = _bound(root / "first.jsonl", _row("bad") + good_rows + _row("pending"))
    agent = _bound(root / "agent.jsonl", good_rows + (_row("bad") if polluted else b""))
    request = {
        "schema": "matched-sft-input-request-v1",
        "review": _bound(root / "review.json", json.dumps(review).encode()),
        "stages": {
            label: {
                "source": pin,
                "passes": 2,
                "warmup_updates": 1,
                "update_rows": 2,
                "sequence_length": 2,
            }
            for label, pin in (("first_sft", first), ("agent_sft", agent))
        },
    }
    spec = root / "request.json"
    spec.write_text(json.dumps(request))
    return spec


def test_filters_both_quarantine_classes_and_keeps_stage_bytes(tmp_path: Path) -> None:
    spec = _inputs(tmp_path)
    output = tmp_path / "out"
    record = prepare(tmp_path, spec, output)
    first = record["stages"]["first_sft"]
    assert first["removed_ids"] == ["bad", "pending"]
    assert (first["rows"], first["updates"], first["total_loss_tokens"]) == (3, 3, 6)
    assert (output / "agent_sft.jsonl").read_bytes() == (tmp_path / "agent.jsonl").read_bytes()
    assert (output / "first_sft.jsonl").read_bytes() == (output / "agent_sft.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        prepare(tmp_path, spec, output)


def test_refuses_unreviewed_input_changes_and_agent_overlap(tmp_path: Path) -> None:
    spec = _inputs(tmp_path, polluted=True)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="agent-stage source contains excluded rows"):
        prepare(tmp_path, spec, output)
    assert not output.exists()
    (tmp_path / "evidence.json").write_text("changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        prepare(tmp_path, spec, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("filename", "alias"),
    [
        ("test.jsonl", None),
        ("holdout.jsonl", None),
        ("rl_only.jsonl", None),
        ("eval-base-test-greedy.jsonl", None),
        ("test.jsonl", "symlink"),
        ("test.jsonl", "hardlink"),
    ],
)
def test_refuses_protected_inputs_before_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, alias: str | None
) -> None:
    spec = _inputs(tmp_path)
    protected = tmp_path / filename
    pin = _bound(protected, b"{}\n")
    if alias is not None:
        alias_path = tmp_path / "evidence-alias.json"
        if alias == "symlink":
            alias_path.symlink_to(protected)
        else:
            alias_path.hardlink_to(protected)
        pin["path"] = alias_path.name
    review_path = tmp_path / "review.json"
    review = json.loads(review_path.read_bytes())
    review["evidence"]["reviewed"] = pin
    request = json.loads(spec.read_bytes())
    request["review"] = _bound(review_path, json.dumps(review).encode())
    spec.write_text(json.dumps(request))

    read_bytes = Path.read_bytes

    def checked_read(path: Path) -> bytes:
        assert not path.samefile(protected), "protected split content was opened"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="sealed or held-out path refused"):
        prepare(tmp_path, spec, output)
    assert not output.exists()
