"""Check frozen source listings and emit a local continuation data admission record.

The tool makes no network requests. All corpus, rights and contamination checks
are against already authorized local inputs. It does not launch a worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from scratchcoder.data.continuation import POLICY, Fingerprint, FingerprintIndex, hex_digest
from scratchcoder.data.onepass import MODULUS, document_sha256, order_digest, pass_order
from scratchcoder.data.shards import TokenShard, file_sha256
from tools.header_licenses import PERMISSIVE, REPOSITORY_ALLOWLIST

_DOMAINS = ("web", "python")
_PROTECTED = ("validation", "development", "benchmark")
_SEALED_NAMES = {"holdout.jsonl", "test.jsonl", "pool-test", "heldout", "heldout-results", "sealed"}
_RIGHTS = ("checked_on", "terms_sha256", "owner_approval_sha256", "attribution")
PLAN = "continuation-data-plan-v1"
ADMISSION = "continuation-data-admission-v1"
_SCREEN_RECORDS = (
    "source_plan",
    "removal_snapshot",
    "prior",
    "protected",
    "candidates",
    "contamination_receipt",
)


def screen_digest(plan: dict[str, Any]) -> str:
    """Bind the exact inputs to the rights and overlap checks into one public-sized identifier."""
    records = {name: plan[name]["sha256"] for name in _SCREEN_RECORDS}
    body = json.dumps({"policy": POLICY, "records": records}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def _object(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must have exactly the keys {sorted(fields)}")
    return value


def _positive(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _relative(value: object, name: str) -> str:
    text = _nonempty(value, name)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text or text == ".":
        raise ValueError(f"{name} must be a normalized relative path")
    return text


def _deny_sealed(path: Path) -> Path:
    resolved = path.resolve()
    names = {part.casefold() for part in (*path.parts, *resolved.parts)}
    if names & _SEALED_NAMES:
        raise ValueError("sealed split paths are outside continuation data admission")
    return resolved


def _local(root: Path, value: object, name: str) -> Path:
    path = root / _relative(value, name)
    if _deny_sealed(path) != path or not path.is_file():
        raise ValueError(f"{name} must name a regular file inside the input root")
    return path


def _load_bound(path: Path, expected: object) -> Any:
    wanted = hex_digest(expected, f"{path.name} SHA-256")
    data = _deny_sealed(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != wanted:
        raise ValueError(f"{path.name} differs from its bound bytes")
    return json.loads(data)


def _rights_date(value: object) -> None:
    text = _nonempty(value, "rights check date")
    parsed = date.fromisoformat(text)
    if parsed.isoformat() != text or parsed > date.today():
        raise ValueError("rights check date must be a canonical date in the past or today")


def check_sources(value: Any) -> dict[str, Any]:
    """Validate a previously recorded listing and rights approval, without acquisition."""
    plan = _object(value, {"kind", "max_bytes", "sources"}, "source plan")
    if plan["kind"] != "continuation-source-plan-v1" or not isinstance(plan["sources"], list):
        raise ValueError("invalid source listing")
    limits = _positive(plan["max_bytes"], "acquisition byte limit")
    totals: Counter[str] = Counter()
    found: set[tuple[str, str, str]] = set()
    content: set[str] = set()
    for raw in plan["sources"]:
        src = _object(raw, {"domain", "dataset", "revision", "files", "rights"}, "listed source")
        domain = src["domain"]
        if domain not in _DOMAINS:
            raise ValueError("source domain must be web or python")
        dataset = _nonempty(src["dataset"], "dataset")
        revision = hex_digest(src["revision"], "pinned revision", size=40)
        rights = _object(
            src["rights"],
            {*_RIGHTS, "opt_out_sha256"} if domain == "python" else {*_RIGHTS, "license"},
            "source rights",
        )
        _rights_date(rights["checked_on"])
        _nonempty(rights["attribution"], "source attribution")
        hex_digest(rights["terms_sha256"], "reviewed source terms")
        hex_digest(rights["owner_approval_sha256"], "owner's source approval receipt")
        if domain == "python":
            hex_digest(rights["opt_out_sha256"], "verified removal-snapshot evidence")
        elif rights["license"] != "ODC-By-1.0":
            raise ValueError("web license differs from the reviewed continuation policy")
        if not isinstance(src["files"], list) or not src["files"]:
            raise ValueError("source listing must contain files")
        for raw_file in src["files"]:
            f = _object(raw_file, {"path", "sha256", "size_bytes"}, "listed file")
            path = _relative(f["path"], "container path")
            key = (dataset, revision, path)
            sha = hex_digest(f["sha256"], "container SHA-256")
            if key in found or sha in content:
                raise ValueError("source listing repeats a container")
            found.add(key)
            content.add(sha)
            totals[domain] += _positive(f["size_bytes"], "container size")
    if set(totals) != set(_DOMAINS) or sum(totals.values()) > limits:
        raise ValueError("both source domains must fit within the acquisition byte limit")
    return {"listed_bytes": dict(totals), "total_bytes": sum(totals.values()), "files": len(found)}


def _rows(root: Path, binding: Any, name: str) -> Iterator[dict[str, Any]]:
    data = _object(binding, {"path", "sha256", "rows"}, name)
    path = _local(root, data["path"], name)
    expected = hex_digest(data["sha256"], f"{name} SHA-256")
    rows = _positive(data["rows"], f"{name} row count")
    digest = hashlib.sha256()
    seen = 0
    with path.open("rb") as stream:
        for line in stream:
            seen += 1
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{name} must contain JSON objects")
            yield row
    if seen != rows or digest.hexdigest() != expected:
        raise ValueError(f"{name} differs from its bound row count or SHA-256")


def _receipt(root: Path, value: Any, name: str) -> Any:
    binding = _object(value, {"path", "sha256"}, name)
    return _load_bound(_local(root, binding["path"], name), binding["sha256"])


def _source_keys(plan: dict[str, Any]) -> set[tuple[str, str]]:
    return {(src["domain"], file["sha256"]) for src in plan["sources"] for file in src["files"]}


def _removal_snapshot(
    root: Path, value: Any, source_plan: dict[str, Any]
) -> tuple[set[str], set[str]]:
    binding = _object(value, {"path", "sha256"}, "removal snapshot binding")
    expected = {
        source["rights"]["opt_out_sha256"]
        for source in source_plan["sources"]
        if source["domain"] == "python"
    }
    if expected != {binding["sha256"]}:
        raise ValueError("removal snapshot must match every listed Python source")
    record = _object(
        _receipt(root, binding, "removal snapshot"),
        {"kind", "repositories", "owners"},
        "removal snapshot",
    )
    if record["kind"] != "continuation-removals-v1":
        raise ValueError("unrecognized removal snapshot")
    blocked = []
    for key in ("repositories", "owners"):
        values = record[key]
        if not isinstance(values, list):
            raise ValueError("removal snapshot must list repository and owner names")
        blocked.append(
            {_nonempty(name, "blocked repository or owner").casefold() for name in values}
        )
    return blocked[0], blocked[1]


def _document_rights(
    row: dict[str, Any],
    allowed: set[tuple[str, str]],
    repositories: set[str],
    owners: set[str],
) -> None:
    domain = row["domain"]
    source = hex_digest(row["source_sha256"], "document container hash")
    if domain not in _DOMAINS or (domain, source) not in allowed:
        raise ValueError("document source is outside the verified listing")
    if type(row["source_row"]) is not int or row["source_row"] < 0:
        raise ValueError("invalid source row")
    license_ids = row["license_ids"]
    if (
        not isinstance(license_ids, list)
        or not license_ids
        or any(not isinstance(item, str) for item in license_ids)
    ):
        raise ValueError("document license identifiers are required")
    basis = row["license_basis"]
    if domain == "web":
        if basis != "dataset_terms" or license_ids != ["ODC-By-1.0"]:
            raise ValueError("web document differs from its reviewed dataset terms")
        return
    repository = _relative(row["repository"], "Python source repository").casefold()
    owner, slash, name = repository.partition("/")
    if not slash or not owner or not name or "/" in name:
        raise ValueError("Python repository must have owner/name provenance")
    if repository in repositories or owner in owners:
        raise ValueError("Python document matches a blocked repository or owner")
    _relative(row["repo_path"], "Python source path")
    accepted = PERMISSIVE if basis == "header" else REPOSITORY_ALLOWLIST
    if basis not in ("header", "repository_metadata") or not set(license_ids) <= accepted:
        raise ValueError("Python document lacks an allowlisted file-level license decision")


def _validate_scan(root: Path, plan: dict[str, Any]) -> None:
    scan = _object(
        _receipt(root, plan["contamination_receipt"], "contamination receipt"),
        {"kind", "candidate_sha256", "fingerprints_sha256", "scopes", "status", "unresolved"},
        "contamination receipt",
    )
    if (
        scan["kind"] != "continuation-contamination-receipt-v1"
        or scan["status"] != "passed"
        or type(scan["unresolved"]) is not int
        or scan["unresolved"] != 0
        or scan["scopes"] != list(_PROTECTED)
        or scan["candidate_sha256"] != plan["candidates"]["sha256"]
        or scan["fingerprints_sha256"] != plan["protected"]["sha256"]
    ):
        raise ValueError("contamination receipt does not clear the exact candidate list and scopes")


def _scan(
    root: Path,
    plan: dict[str, Any],
    index: FingerprintIndex,
    candidates: Iterator[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    for row in _rows(root, plan["prior"], "prior fingerprints"):
        value = Fingerprint.parse(row)
        if value.tokens_sha256 is None:
            raise ValueError("prior fingerprints must encode the full original document")
        index.add(value, "prior")
    scopes: set[str] = set()
    for raw in _rows(root, plan["protected"], "protected fingerprints"):
        row = _object(raw, {"scope", "fingerprint"}, "protected fingerprint")
        if row["scope"] not in _PROTECTED:
            raise ValueError("protected fingerprint scope is unknown")
        scopes.add(row["scope"])
        index.add(Fingerprint.parse(row["fingerprint"]), row["scope"])
    if scopes != set(_PROTECTED):
        raise ValueError("protected fingerprints have incomplete scope coverage")

    for row in candidates:
        value = Fingerprint.parse(row["fingerprint"])
        if value.tokens_sha256 is None:
            raise ValueError("candidate is missing its full uncut token digest")
        blocked = index.overlaps(value)
        if blocked:
            raise ValueError(f"candidate overlaps a blocked scope: {', '.join(sorted(blocked))}")
        index.add(value, "candidate")
        yield row


def admit(root: Path, plan: Any) -> dict[str, Any]:
    """Bind exactly verified candidate documents to the extension worker's input contract."""
    root = root.resolve()
    spec = _object(
        plan,
        {
            "kind",
            "parent_checkpoint_sha256",
            "tokenizer_sha256",
            "tokenizer_identity",
            "fingerprint_policy",
            "vocab_size",
            "bos_id",
            "order_seed",
            "tokens",
            "source_plan",
            "prior",
            "protected",
            "candidates",
            "contamination_receipt",
            "removal_snapshot",
            "shards",
        },
        "admission plan",
    )
    if spec["kind"] != PLAN or spec["fingerprint_policy"] != POLICY:
        raise ValueError("unexpected continuation data policy")
    parent = hex_digest(spec["parent_checkpoint_sha256"], "parent checkpoint")
    tokenizer_sha = hex_digest(spec["tokenizer_sha256"], "tokenizer file hash")
    tokenizer_identity = hex_digest(spec["tokenizer_identity"], "tokenizer identity")
    vocab_size = _positive(spec["vocab_size"], "vocabulary size")
    bos_id, seed = spec["bos_id"], spec["order_seed"]
    if (
        not 257 <= vocab_size <= 65536
        or type(bos_id) is not int
        or not 0 <= bos_id < vocab_size
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("invalid one-pass vocabulary, BOS or order seed")
    targets = _object(spec["tokens"], set(_DOMAINS), "token quotas")
    for domain, target in targets.items():
        _positive(target, f"{domain} quota")
    source_plan = _receipt(root, spec["source_plan"], "source plan")
    check_sources(source_plan)
    _validate_scan(root, spec)
    allowed = _source_keys(source_plan)
    repositories, owners = _removal_snapshot(root, spec["removal_snapshot"], source_plan)
    shards = spec["shards"]
    if not isinstance(shards, list) or not shards:
        raise ValueError("shard list absent")
    totals: Counter[str] = Counter()
    descriptors: list[tuple[str, int]] = []
    multiset = 0
    checked_shards: list[dict[str, Any]] = []
    with TemporaryDirectory(prefix="continuation-index-", dir=root) as work:
        with FingerprintIndex.open(Path(work) / "index.sqlite") as index:
            candidates = _scan(root, spec, index, _rows(root, spec["candidates"], "candidates"))
            for raw in shards:
                entry = _object(
                    raw, {"domain", "path", "tokens", "sha256", "manifest_sha256"}, "shard"
                )
                domain = entry["domain"]
                if domain not in _DOMAINS:
                    raise ValueError("unknown shard domain")
                path = _local(root, entry["path"], "shard")
                manifest = _local(root, entry["path"] + ".json", "shard sidecar")
                sha = hex_digest(entry["sha256"], "shard SHA-256")
                if file_sha256(path) != sha or file_sha256(manifest) != hex_digest(
                    entry["manifest_sha256"], "sidecar SHA-256"
                ):
                    raise ValueError("shard or sidecar differs from the plan")
                shard = TokenShard(
                    path,
                    tokenizer_hash=tokenizer_identity,
                    vocab_size=spec["vocab_size"],
                    bos_id=spec["bos_id"],
                )
                size = sum(length for _, length in shard.offsets)
                if size != _positive(entry["tokens"], "shard token count"):
                    raise ValueError("shard size differs from declaration")
                totals[domain] += size
                descriptors.append((sha, len(shard)))
                checked_shards.append(entry)
                tokens = np.memmap(path, mode="r", dtype="<u2")
                for offset, length in shard.offsets:
                    row = next(candidates, None)
                    if row is None:
                        raise ValueError("shard has a document absent from the candidate list")
                    row = _object(
                        row,
                        {
                            "fingerprint",
                            "domain",
                            "source_sha256",
                            "source_row",
                            "license_basis",
                            "license_ids",
                            "repository",
                            "repo_path",
                            "tokens",
                            "full_tokens",
                            "shard_tokens_sha256",
                        },
                        "candidate document",
                    )
                    _document_rights(row, allowed, repositories, owners)
                    index.add_source_row(row["source_sha256"], row["source_row"])
                    piece = tokens[offset : offset + length]
                    digest = document_sha256(piece)
                    full = _positive(row["full_tokens"], "uncut document token count")
                    if (
                        domain != row["domain"]
                        or length != _positive(row["tokens"], "document tokens")
                        or length > full
                        or (
                            length < full
                            and totals[domain] - size + offset + length != targets[domain]
                        )
                        or int(piece[0]) != spec["bos_id"]
                        or int(piece.max()) >= spec["vocab_size"]
                        or np.count_nonzero(piece == spec["bos_id"]) != 1
                        or digest != row["shard_tokens_sha256"]
                        or (length == full and digest != row["fingerprint"]["tokens_sha256"])
                    ):
                        raise ValueError("candidate document differs from verified shard bytes")
                    multiset = (multiset + int(digest, 16)) % MODULUS
            if next(candidates, None) is not None:
                raise ValueError("candidate list contains a document absent from the shard list")
    if dict(totals) != targets:
        raise ValueError("shards do not exactly match both token quotas")
    return {
        "kind": ADMISSION,
        "tokenizer_sha256": tokenizer_sha,
        "tokenizer_identity": tokenizer_identity,
        "parent_checkpoint_sha256": parent,
        "tokens": targets,
        "document_order_sha256": order_digest(pass_order(descriptors, spec["order_seed"])),
        "document_multiset_sha256": f"{multiset:064x}",
        "shards": checked_shards,
        "screen_sha256": screen_digest(spec),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("source-plan", "admit"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--input-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    plan = _load_bound(args.plan, args.plan_sha256)
    output = check_sources(plan) if args.command == "source-plan" else admit(args.input_root, plan)
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
