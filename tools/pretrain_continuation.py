"""Plan or run one hash-bound, local, one-pass pretraining continuation stage."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from scratchcoder.common.config import ModelConfig, RunConfig, TrainConfig
from scratchcoder.common.records import RUN_ID, atomic_json
from scratchcoder.data.onepass import OnePassLoader, pass_order
from scratchcoder.data.shards import TokenShard, file_sha256
from scratchcoder.tokenizer.bpe import ByteBPE
from scratchcoder.train.trainer import Trainer, training_device

SPEC_KIND = "pretraining-continuation-v1"
ADMISSION_KIND = "continuation-data-admission-v1"
DOMAINS = {"web", "python"}


def _object(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must contain exactly {', '.join(sorted(fields))}")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _count(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _decode_verified(path: Path, expected_sha256: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError(f"{path.name}: duplicate JSON keys")
        return result

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _sha(expected_sha256, path.name):
        raise ValueError(f"{path.name}: bytes differ from the bound SHA-256")
    return json.loads(data, object_pairs_hook=unique)


def _input(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("input paths must be relative to the input root")
    if any(part in {"", ".", ".."} for part in relative.split("/")):
        raise ValueError("input paths must be canonical relative paths")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"input is missing or outside the input root: {relative}")
    return path


@dataclass(frozen=True)
class BoundStage:
    """An opened and verified specification, with a loader at its original cursor."""

    config: RunConfig
    loader: OnePassLoader
    parent_path: Path
    parent_sha256: str
    device: str
    tokenizer_identity: str
    specification_sha256: str
    admission_sha256: str
    targets_by_domain: dict[str, int]
    multiset_sha256: str

    @property
    def capacity(self) -> int:
        return self.loader.rows_per_update * self.config.train.sequence_length

    def summary(self) -> dict[str, Any]:
        return {
            "specification_sha256": self.specification_sha256,
            "parent_sha256": self.parent_sha256,
            "device": self.device,
            "tokenizer_identity": self.tokenizer_identity,
            "admission_sha256": self.admission_sha256,
            "document_order_sha256": self.loader.order_sha256,
            "document_multiset_sha256": self.multiset_sha256,
            "targets_by_domain": self.targets_by_domain,
            "targets": self.loader.total_targets,
            "slots_per_update": self.capacity,
            "planned_updates": self.loader.planned_updates,
            "last_update_targets": (self.loader.total_targets - 1) % self.capacity + 1,
        }


def load_stage(specification: Path, root: Path, *, expected_sha256: str) -> BoundStage:
    """Verify an admitted data report, tokenizer, checkpoint bytes and training recipe."""
    root = root.resolve()
    raw = _object(
        _decode_verified(specification, expected_sha256),
        {
            "kind",
            "parent",
            "tokenizer",
            "admission",
            "model",
            "train",
            "tokens",
            "order_seed",
            "device",
        },
        "continuation specification",
    )
    if raw["kind"] != SPEC_KIND:
        raise ValueError("unknown continuation specification")
    device = raw["device"]
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", device):
        raise ValueError("bind cpu or a specific CUDA device ordinal")
    pinned: dict[str, tuple[Path, str]] = {}
    for name in ("parent", "tokenizer", "admission"):
        entry = _object(raw[name], {"path", "sha256"}, name)
        pinned[name] = _input(root, entry["path"]), _sha(entry["sha256"], name)
    parent_path, parent_sha = pinned["parent"]
    if file_sha256(parent_path) != parent_sha:
        raise ValueError("parent checkpoint differs from its expected SHA-256")
    tokenizer_path, tokenizer_sha = pinned["tokenizer"]
    if file_sha256(tokenizer_path) != tokenizer_sha:
        raise ValueError("tokenizer differs from its expected SHA-256")
    tokenizer = ByteBPE.load(tokenizer_path)

    admission_path, admission_sha = pinned["admission"]
    admission = _object(
        _decode_verified(admission_path, admission_sha),
        {
            "kind",
            "parent_checkpoint_sha256",
            "tokenizer_sha256",
            "tokenizer_identity",
            "tokens",
            "document_order_sha256",
            "document_multiset_sha256",
            "screen_sha256",
            "shards",
        },
        "admission report",
    )
    if (
        admission["kind"] != ADMISSION_KIND
        or admission["parent_checkpoint_sha256"] != parent_sha
        or admission["tokenizer_sha256"] != tokenizer_sha
        or admission["tokenizer_identity"] != tokenizer.sha256
    ):
        raise ValueError("admission belongs to another parent or tokenizer")
    _sha(admission["screen_sha256"], "admission screen")
    multiset = _sha(admission["document_multiset_sha256"], "document multiset")
    order_sha = _sha(admission["document_order_sha256"], "document order")
    quotas = {
        name: _count(count, name)
        for name, count in _object(raw["tokens"], DOMAINS, "tokens").items()
    }
    admitted_quotas = _object(admission["tokens"], DOMAINS, "admitted tokens")
    if any(_count(admitted_quotas[name], name) != value for name, value in quotas.items()):
        raise ValueError("admitted tokens differ from continuation quotas")

    explicit = {
        "steps",
        "warmup_steps",
        "learning_rate",
        "min_lr_ratio",
        "schedule",
        "loss_normalization",
    }
    if not isinstance(raw["train"], dict) or explicit - raw["train"].keys():
        raise ValueError("continuation must bind its update budget, loss and schedule explicitly")
    model = ModelConfig(**raw["model"])
    train = TrainConfig(**raw["train"])
    if (
        model.vocab_size != tokenizer.vocab_size
        or train.schedule != "cosine"
        or not 0 < train.warmup_steps <= train.steps - 2
        or train.min_lr_ratio >= 1
        or train.loss_normalization != "update_targets"
        or train.special_rows_init != "none"
        or train.special_rows_lr_scale != 1
        or train.validation_interval
    ):
        raise ValueError(
            "expected weights-only pretraining with warmup, decay and real-target loss"
        )
    total = sum(quotas.values())
    config = RunConfig(
        model=model,
        train=train,
        data_mix={name: count / total for name, count in quotas.items()},
        # Keep the logical file name in the saved config so restaging preserves resume identity.
        parent_checkpoint=raw["parent"]["path"],
    )

    shards: list[tuple[str, TokenShard, str]] = []
    counted: Counter[str] = Counter()
    if not isinstance(admission["shards"], list):
        raise ValueError("admission shards must be an ordered list")
    for item in admission["shards"]:
        shard_ref = _object(
            item, {"domain", "path", "sha256", "manifest_sha256", "tokens"}, "shard"
        )
        domain = shard_ref["domain"]
        if not isinstance(domain, str) or domain not in DOMAINS:
            raise ValueError("shard domain must be web or python")
        path = _input(root, shard_ref["path"])
        sidecar = _input(root, shard_ref["path"] + ".json")
        if sidecar != path.with_suffix(path.suffix + ".json"):
            raise ValueError("the shard sidecar must accompany the shard")
        shard = TokenShard(
            path,
            tokenizer_hash=tokenizer.sha256,
            vocab_size=tokenizer.vocab_size,
            bos_id=tokenizer.bos_id,
            manifest_sha256=_sha(shard_ref["manifest_sha256"], "shard sidecar"),
        )
        if not len(shard):
            raise ValueError("empty shard in continuation admission")
        tokens = sum(length for _, length in shard.offsets)
        if tokens != _count(shard_ref["tokens"], "shard tokens"):
            raise ValueError("shard token count differs from the admission")
        shards.append((domain, shard, _sha(shard_ref["sha256"], "shard")))
        counted[domain] += tokens
    if counted != quotas:
        raise ValueError("verified shard tokens differ from the stage quotas")

    order = pass_order([(sha, len(shard)) for _, shard, sha in shards], raw["order_seed"])
    loader = OnePassLoader(
        shards,
        order,
        sequence_length=train.sequence_length,
        batch_size=train.batch_size,
        accumulation_steps=train.accumulation_steps,
    )
    if loader.order_sha256 != order_sha or loader.planned_updates != train.steps:
        raise ValueError("the one-pass order or update count differs from the binding")
    return BoundStage(
        config,
        loader,
        parent_path,
        parent_sha,
        device,
        tokenizer.sha256,
        expected_sha256,
        admission_sha,
        quotas,
        multiset,
    )


def _check_position(stage: BoundStage, step: int) -> None:
    if stage.loader.emitted_rows != step * stage.loader.rows_per_update:
        raise ValueError("checkpoint cursor is not at the recorded update boundary")


def _verify_final(stage: BoundStage, ticket: dict[str, Any]) -> None:
    counts = {domain: item["tokens"] for domain, item in ticket["per_stream"].items()}
    if (
        not stage.loader.exhausted
        or counts != stage.targets_by_domain
        or ticket["multiset_sha256"] != stage.multiset_sha256
    ):
        raise ValueError("final loader ticket differs from the admitted tokens")


def run_stage(
    stage: BoundStage,
    output_root: Path,
    *,
    run_id: str,
    device: str,
    checkpoint_every: int,
    resume: tuple[Path, str] | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Run one segment and leave an exact-resume checkpoint and final/partial ticket."""
    if dist.is_initialized():
        raise ValueError("one-pass continuation is single-process")
    if device != stage.device:
        raise ValueError("training device differs from the bound stage")
    resolved_device = training_device(device)
    if not isinstance(run_id, str) or not re.fullmatch(RUN_ID, run_id):
        raise ValueError("run_id must be a safe path component")
    _count(checkpoint_every, "checkpoint cadence")
    if (
        stop_after is not None
        and not 0 <= _count(stop_after, "stop_after") <= stage.config.train.steps
    ):
        raise ValueError("stop_after exceeds the bound schedule")
    if stage.loader.emitted_rows:
        raise ValueError("reload the binding before running another segment")
    if resume is not None:
        _sha(resume[1], "resume")
    run_root = output_root / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(
        stage.config,
        stage.loader,
        run_id=run_id,
        run_root=output_root,
        data_hash=stage.specification_sha256,
        tokenizer_hash=stage.tokenizer_identity,
        device=str(resolved_device),
        parent_checkpoint_path=stage.parent_path,
        parent_checkpoint_sha256=stage.parent_sha256,
    )
    reports: list[dict[str, Any]] = []

    def save() -> dict[str, Any]:
        # Publish a separate checkpoint before switching the pointer. If a save
        # fails, the prior receipt still names intact checkpoint bytes.
        path = run_root / f"step-{trainer.step}.pt"
        trainer.checkpoint(path)
        receipt = {"file": path.name, "sha256": file_sha256(path), "step": trainer.step}
        atomic_json(run_root / "latest.json", receipt)
        reports.append(receipt)
        if len(reports) > 2:
            (run_root / reports.pop(0)["file"]).unlink()
        return receipt

    def completed_step(current: Trainer, metrics: dict[str, float]) -> None:
        _check_position(stage, current.step)
        consumed_before = (current.step - 1) * stage.capacity
        expected_tokens = min(stage.loader.total_targets - consumed_before, stage.capacity)
        if metrics["tokens"] != expected_tokens:
            raise ValueError("training metrics differ from the planned real targets")
        if current.step % checkpoint_every == 0 and current.step < stage.config.train.steps:
            save()

    try:
        if resume is not None:
            trainer.resume(resume[0], expected_sha256=resume[1])
        _check_position(stage, trainer.step)
        started_at_step = trainer.step
        trainer.train(stop_after=stop_after, on_step=completed_step)
        ticket = stage.loader.ticket()
        complete = trainer.step == stage.config.train.steps
        if complete:
            _verify_final(stage, ticket)
        receipt = reports[-1] if reports and reports[-1]["step"] == trainer.step else save()
        result = stage.summary() | {
            "status": "completed" if complete else "paused",
            "parent_run_id": trainer.record.parent_run_id,
            "starting_update": started_at_step,
            "checkpoint": receipt,
            "ticket": ticket,
        }
        atomic_json(run_root / "continuation.json", result)
        return result
    except Exception:
        # A final accounting error must override the trainer's completed record.
        trainer.record.finish(success=False)
        trainer.record.save(output_root)
        raise


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for operation in ("plan", "run"):
        command = commands.add_parser(operation)
        command.add_argument("--specification", type=Path, required=True)
        command.add_argument("--specification-sha256", required=True)
        command.add_argument("--input-root", type=Path, required=True)
    run = commands.choices["run"]
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--device", required=True)
    run.add_argument("--checkpoint-every", type=int, required=True)
    run.add_argument("--resume", type=Path)
    run.add_argument("--resume-sha256")
    run.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    stage = load_stage(
        args.specification, args.input_root, expected_sha256=args.specification_sha256
    )
    if args.operation == "plan":
        result = stage.summary()
    else:
        if (args.resume is None) != (args.resume_sha256 is None):
            parser.error("--resume and --resume-sha256 must be supplied together")
        resolved_device = training_device(args.device)
        if resolved_device.type == "cpu":
            torch.set_num_threads(1)
        result = run_stage(
            stage,
            args.output_root,
            run_id=args.run_id,
            device=str(resolved_device),
            checkpoint_every=args.checkpoint_every,
            resume=None if args.resume is None else (args.resume, args.resume_sha256),
            stop_after=args.stop_after,
        )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
