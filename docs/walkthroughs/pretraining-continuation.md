# Hash-bound pretraining continuation

A continuation stage starts from the model tensors of an earlier checkpoint. It initializes fresh
AdamW moments and starts a new learning-rate schedule at update zero. Once the new stage has saved
a checkpoint, an exact resume restores that stage's model, optimizer, document cursor and RNG.
The earlier checkpoint's learning-rate schedule and documents are independent of the new stage.

The worker reuses the project trainer and the [one-pass loader](one-pass-loader.md). The loader
deterministically packs each admitted document exactly once. It counts every next-token target,
including each document's BOS. At the end it masks positions with no target. The worker requires
real-target loss normalization so those positions contribute neither gradients nor metered tokens.
It checks the metrics against the true update sizes and verifies the consumed per-domain totals
and document multiset against the intake report.

## Bind the stage

Place immutable input files under one input root. Prepare a JSON specification with these fields.

| Field | Meaning |
| --- | --- |
| `kind` | `pretraining-continuation-v1` |
| `parent`, `tokenizer`, `admission` | An object with the file's relative `path` and its full `sha256` |
| `model` | A project `ModelConfig` with the same architecture as the parent |
| `train` | A project `TrainConfig` with explicit `steps`, `warmup_steps`, `learning_rate`, `min_lr_ratio`, `schedule` set to `cosine`, and `loss_normalization` set to `update_targets` |
| `device` | `cpu` or an explicit CUDA device ordinal such as `cuda:0` |
| `tokens` | Positive integer `web` and `python` quotas including document BOS |
| `order_seed` | Nonnegative seed for the deterministic document order |

The `continuation-data-admission-v1` report binds the parent and tokenizer hashes, tokenizer
identity, domain token totals, document order and multiset digests, screen digest, and ordered
shard entries. Each shard entry contains its `domain`, relative `path`, `sha256`,
`manifest_sha256`, and `tokens`. The binding checks bytes and packing. Rights, source
attribution, overlap policy, and the decision admitting a corpus remain intake responsibilities.
Keep the report, stage specification and checkpoints out of version control.

Use `plan` to verify the binding, input hashes, document order and update counts without
deserializing checkpoint tensors or training.

```sh
uv run --locked python -m tools.pretrain_continuation plan \
  --specification "$stage_spec" --specification-sha256 "$stage_sha256" \
  --input-root "$staged_inputs"
```

## Start or resume after approval

The `run` command consumes local files. It does not fetch data or provision hardware. Use it
only after the specific run is approved. Each invocation has a fresh output run ID. The existing
historical run specifications are unaffected by this worker.

```sh
uv run --locked python -m tools.pretrain_continuation run \
  --specification "$stage_spec" --specification-sha256 "$stage_sha256" \
  --input-root "$staged_inputs" --output-root "$run_outputs" \
  --run-id "$segment_id" --device "$bound_device" --checkpoint-every "$save_interval"
```

Pass `--resume "$checkpoint_path" --resume-sha256 "$checkpoint_sha256"` to resume from a previous
segment's verified `latest.json` receipt. Supply the identical specification and input bytes, with
the same device and numerical runtime. An input root can move while its logical relative paths
stay fixed. Pass `--stop-after` with an update number to stop at a complete update boundary using
the bound schedule. The new output directory keeps up to two checkpoints. The worker saves and
hashes new checkpoint bytes before advancing `latest.json`, leaving the preceding receipt valid
if the save fails. Preserve verified receipts and checkpoints before releasing any machine.

`continuation.json` records the parent and specification identities, the latest checkpoint,
the planned and actual token counts and whether the segment completed the stage. Run validation
separately against the existing frozen validation inputs. This worker does not launch evaluation.

The synthetic CPU reference tests compare uninterrupted execution with a checkpoint resumed on
restaged inputs. They compare model tensors, AdamW moments, RNG, cursor and schedule position
exactly, and verify that a partial final update uses its actual target count.
