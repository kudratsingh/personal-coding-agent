"""Generate ungraded chat-v1 repair candidates from local contrast specifications."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from scratchcoder.agent.synth.contrast import Contrast, Variant, build_candidates
from scratchcoder.common.records import atomic_json
from scratchcoder.data.sft import SFTRow, row_json
from scratchcoder.tokenizer.bpe import ByteBPE
from scratchcoder.tokenizer.bulk import FastEncoder
from tools.verifier_scan import guard


def write_candidates(path: Path, rows: Iterable[SFTRow]) -> None:
    """Publish inert candidates that the training row loader refuses."""
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            record = {"schema": "agent-repair-candidate-v1", "row": row_json(row)}
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    guard([args.spec, args.tokenizer, args.out])
    if not any(part in {"runs", "private"} for part in args.out.resolve().parts):
        parser.error("write candidates to an ignored runs or private directory")
    data = args.spec.read_bytes()
    spec = json.loads(data)
    if spec["schema"] != "agent-repair-contrast-spec-v1":
        raise ValueError("unsupported contrast specification")
    decoder = ByteBPE.load(args.tokenizer)
    pairs = []
    for row in spec["contrasts"]:
        first, second = row["variants"]
        pairs.append(
            Contrast(
                id=row["id"],
                family=row["family"],
                workflow=row["workflow"],
                task=row["task"],
                files=row["files"],
                target=row["target"],
                previous_reply=row["previous_reply"],
                snippet_keys=tuple(row["snippet_keys"]),
                variants=(Variant(**first), Variant(**second)),
            )
        )
    rows, metadata = build_candidates(pairs, FastEncoder(decoder), decoder, **spec["diversity"])
    args.out.mkdir(mode=0o700)
    metadata["spec_sha256"] = hashlib.sha256(data).hexdigest()
    metadata["tokenizer_sha256"] = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    write_candidates(args.out / "candidates.jsonl", rows)
    atomic_json(args.out / "manifest.json", metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
