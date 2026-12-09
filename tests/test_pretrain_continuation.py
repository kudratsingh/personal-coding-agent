"""Reference checks using authored tokens and tiny CPU tensors only."""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scratchcoder.common.config import ModelConfig, RunConfig, TrainConfig
from scratchcoder.data.loader import MixedLoader
from scratchcoder.data.onepass import document_sha256, multiset_digest, order_digest, pass_order
from scratchcoder.data.shards import file_sha256, write_shard
from scratchcoder.tokenizer.bpe import ByteBPE
from scratchcoder.train.trainer import Trainer
from tools.pretrain_continuation import (
    ADMISSION_KIND,
    SPEC_KIND,
    BoundStage,
    load_stage,
    main,
    run_stage,
)


@dataclass(frozen=True)
class Fixture:
    inputs: Path
    specification: Path

    def load(self, *, root: Path | None = None) -> BoundStage:
        return load_stage(
            self.specification,
            self.inputs if root is None else root,
            expected_sha256=file_sha256(self.specification),
        )


@pytest.fixture
def stage(tmp_path: Path) -> Fixture:
    inputs = tmp_path / "inputs"
    tokenizer = ByteBPE()
    tokenizer_path = inputs / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    tokenizer_sha = file_sha256(tokenizer_path)
    model = ModelConfig(vocab_size=tokenizer.vocab_size, width=8, heads=1, layers=1, context=8)
    parent_options = TrainConfig(seed=11, steps=2, batch_size=1, sequence_length=4)
    parent = Trainer(
        RunConfig(model=model, train=parent_options),
        MixedLoader(
            {"web": [[256, 3, 4, 5, 6, 7, 8, 9]]},
            {"web": 1.0},
            sequence_length=4,
            batch_size=1,
            seed=11,
        ),
        run_id="authored-parent",
        run_root=tmp_path / "fixture-runs",
        data_hash="authored-parent-input",
        tokenizer_hash=tokenizer.sha256,
    )
    parent.train(stop_after=1)
    assert set(parent.optimizer.steps) == {1}
    parent_path = inputs / "parent.pt"
    parent.checkpoint(parent_path)
    parent_sha = file_sha256(parent_path)

    documents = {
        "web": [[21, 22, 23, 24, 25, 26, 27], [31, 32, 33, 34, 35, 36, 37]],
        "python": [[41, 42, 43, 44, 45], [51, 52, 53, 54, 55]],
    }
    quotas: dict[str, int] = {}
    shards = []
    order_input = []
    for domain, rows in documents.items():
        path = inputs / f"{domain}.bin"
        sidecar = write_shard(
            path,
            rows,
            vocab_size=tokenizer.vocab_size,
            tokenizer_hash=tokenizer.sha256,
        )
        quotas[domain] = sum(len(row) + 1 for row in rows)
        sha = file_sha256(path)
        order_input.append((sha, len(rows)))
        shards.append(
            {
                "domain": domain,
                "path": path.name,
                "sha256": sha,
                "manifest_sha256": file_sha256(sidecar),
                "tokens": quotas[domain],
            }
        )
    multiset = multiset_digest(
        document_sha256(np.array([256, *row], dtype=np.uint16))
        for rows in documents.values()
        for row in rows
    )
    admission_path = inputs / "admission.json"
    admission_path.write_text(
        json.dumps(
            {
                "kind": ADMISSION_KIND,
                "parent_checkpoint_sha256": parent_sha,
                "tokenizer_sha256": tokenizer_sha,
                "tokenizer_identity": tokenizer.sha256,
                "tokens": quotas,
                "document_order_sha256": order_digest(pass_order(order_input, 17)),
                "document_multiset_sha256": multiset,
                "screen_sha256": "f" * 64,
                "shards": shards,
            }
        )
    )
    train = TrainConfig(
        seed=29,
        steps=4,
        batch_size=1,
        sequence_length=4,
        accumulation_steps=2,
        warmup_steps=2,
        learning_rate=0.002,
        min_lr_ratio=0.2,
        loss_normalization="update_targets",
    )
    specification = tmp_path / "continuation-spec.json"
    specification.write_text(
        json.dumps(
            {
                "kind": SPEC_KIND,
                "device": "cpu",
                "parent": {"path": parent_path.name, "sha256": parent_sha},
                "tokenizer": {"path": tokenizer_path.name, "sha256": tokenizer_sha},
                "admission": {"path": admission_path.name, "sha256": file_sha256(admission_path)},
                "model": asdict(model),
                "train": asdict(train),
                "tokens": quotas,
                "order_seed": 17,
            }
        )
    )
    return Fixture(inputs, specification)


def _metrics(root: Path, name: str) -> list[dict[str, Any]]:
    return [
        row["fields"]["metrics"]
        for line in (root / name / "events-rank0.jsonl").read_text().splitlines()
        if (row := json.loads(line))["event"] == "metrics"
    ]


def test_weights_only_then_bit_exact_resume_with_partial_update(
    stage: Fixture, tmp_path: Path
) -> None:
    output = tmp_path / "segments"
    reference = run_stage(
        stage.load(), output, run_id="reference", device="cpu", checkpoint_every=1
    )
    first = run_stage(
        stage.load(), output, run_id="part", device="cpu", checkpoint_every=1, stop_after=2
    )
    assert first["status"] == "paused" and first["ticket"]["targets"] == 16
    part_checkpoint = output / "part" / first["checkpoint"]["file"]
    supplied = torch.load(part_checkpoint, weights_only=True)
    # The parent had one update at a different LR. A weights-only stage starts AdamW at zero.
    assert set(supplied["optimizer"]["steps"]) == {2}
    assert first["parent_run_id"] == "authored-parent"

    restaged = tmp_path / "restaged"
    shutil.copytree(stage.inputs, restaged)
    resumed = run_stage(
        stage.load(root=restaged),
        output,
        run_id="restaged-resume",
        device="cpu",
        checkpoint_every=1,
        resume=(part_checkpoint, first["checkpoint"]["sha256"]),
    )
    assert resumed["status"] == reference["status"] == "completed"
    assert resumed["starting_update"] == 2
    assert resumed["ticket"] == reference["ticket"]
    assert resumed["ticket"]["targets"] == 28
    assert resumed["ticket"]["per_stream"] == {
        "python": {"documents": 2, "tokens": 12},
        "web": {"documents": 2, "tokens": 16},
    }
    expected = torch.load(output / "reference" / reference["checkpoint"]["file"], weights_only=True)
    actual = torch.load(
        output / "restaged-resume" / resumed["checkpoint"]["file"], weights_only=True
    )
    torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer"], expected["optimizer"], rtol=0, atol=0)
    actual_rank, expected_rank = actual["rank_states"][0], expected["rank_states"][0]
    assert actual_rank["loader"] == expected_rank["loader"]
    assert actual_rank["rng_cuda"] == expected_rank["rng_cuda"] == []
    torch.testing.assert_close(actual_rank["rng_cpu"], expected_rank["rng_cpu"], rtol=0, atol=0)
    reference_metrics = _metrics(output, "reference")
    segment_metrics = _metrics(output, "part") + _metrics(output, "restaged-resume")
    for metric in ("loss", "learning_rate", "gradient_norm", "tokens"):
        assert [m[metric] for m in segment_metrics] == [m[metric] for m in reference_metrics]
    assert [m["tokens"] for m in segment_metrics] == [8, 8, 8, 4]
    assert [m["learning_rate"] for m in segment_metrics] == pytest.approx(
        [0.001, 0.002, 0.002, 0.0004]
    )
    assert len(list((output / "reference").glob("step-*.pt"))) == 2


def test_plan_verifies_without_deserializing_a_checkpoint(
    stage: Fixture, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reject_deserialization(*args: Any, **kwargs: Any) -> None:
        pytest.fail("plan loaded a checkpoint")

    monkeypatch.setattr(torch, "load", reject_deserialization)
    main(
        [
            "plan",
            "--specification",
            str(stage.specification),
            "--specification-sha256",
            file_sha256(stage.specification),
            "--input-root",
            str(stage.inputs),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["slots_per_update"] == 8 and result["planned_updates"] == 4
    assert result["last_update_targets"] == 4


def test_plan_rejects_changed_checkpoint_and_shard_metadata(stage: Fixture) -> None:
    parent = stage.inputs / "parent.pt"
    original = parent.read_bytes()
    parent.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="parent checkpoint.*SHA-256"):
        stage.load()
    parent.write_bytes(original)
    sidecar = stage.inputs / "web.bin.json"
    sidecar.write_bytes(sidecar.read_bytes() + b" ")
    with pytest.raises(ValueError, match="shard sidecar.*SHA-256"):
        stage.load()


def test_resume_rejects_different_stage_binding(stage: Fixture, tmp_path: Path) -> None:
    output = tmp_path / "segments"
    first = run_stage(
        stage.load(), output, run_id="part", device="cpu", checkpoint_every=2, stop_after=1
    )
    receipt = first["checkpoint"]
    # A different stage binding remains a different continuation even with identical settings.
    stage.specification.write_bytes(stage.specification.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checkpoint input identity differs"):
        run_stage(
            stage.load(),
            output,
            run_id="other",
            device="cpu",
            checkpoint_every=2,
            resume=(output / "part" / receipt["file"], receipt["sha256"]),
        )
    assert json.loads((output / "other" / "record.json").read_text())["status"] == "failed"
    assert not (output / "other" / "latest.json").exists()
