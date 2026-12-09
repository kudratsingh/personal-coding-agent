from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from scratchcoder.data.continuation import POLICY, FingerprintIndex, fingerprint
from scratchcoder.data.onepass import multiset_digest, order_digest, pass_order
from scratchcoder.data.shards import file_sha256, write_shard
from tools.continuation_data import ADMISSION, PLAN, admit, check_sources, main, screen_digest

TOK = "4" * 64
PARENT = "6" * 64
WEB = "7" * 64
PYTHON = "8" * 64


def _token_digest(ids: Iterable[int]) -> str:
    values = [256, *ids]
    return hashlib.sha256(struct.pack(f"<{len(values)}H", *values)).hexdigest()


def _binding(root: Path, name: str, obj: object) -> dict[str, str]:
    path = root / name
    path.write_text(json.dumps(obj))
    return {"path": name, "sha256": file_sha256(path)}


def _row_set(root: Path, name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    path = root / name
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    return {"path": name, "sha256": file_sha256(path), "rows": len(items)}


def _source_plan() -> dict[str, Any]:
    rights = {
        "checked_on": "2025-01-01",
        "terms_sha256": "a" * 64,
        "owner_approval_sha256": "b" * 64,
        "attribution": "Authored synthetic fixture",
    }
    return {
        "kind": "continuation-source-plan-v1",
        "max_bytes": 1000,
        "sources": [
            {
                "domain": d,
                "dataset": f"fixture/{d}",
                "revision": "d" * 40,
                "files": [{"path": f"data/{d}.parquet", "sha256": sha, "size_bytes": 400}],
                "rights": {**rights, **additional},
            }
            for d, sha, additional in (
                ("web", WEB, {"license": "ODC-By-1.0"}),
                ("python", PYTHON, {"opt_out_sha256": "c" * 64}),
            )
        ],
    }


def _update_scan(root: Path, plan: dict[str, Any]) -> None:
    plan["contamination_receipt"] = _binding(
        root,
        "screen.json",
        {
            "kind": "continuation-contamination-receipt-v1",
            "candidate_sha256": plan["candidates"]["sha256"],
            "fingerprints_sha256": plan["protected"]["sha256"],
            "scopes": ["validation", "development", "benchmark"],
            "status": "passed",
            "unresolved": 0,
        },
    )


def _valid(root: Path, *, vocab_size: int = 257) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shards, candidates = [], []
    for domain, ids, text, container, basis, ids_license in (
        ("web", [5, 7], "An orange ribbon", WEB, "dataset_terms", ["ODC-By-1.0"]),
        ("python", [23, 32, 12], "label = 'grape'\n", PYTHON, "header", ["MIT"]),
    ):
        path = root / f"{domain}.bin"
        sidecar = write_shard(path, [ids], vocab_size=vocab_size, tokenizer_hash=TOK, bos_id=256)
        digest = _token_digest(ids)
        shards.append(
            {
                "domain": domain,
                "path": path.name,
                "tokens": len(ids) + 1,
                "sha256": file_sha256(path),
                "manifest_sha256": file_sha256(sidecar),
            }
        )
        candidates.append(
            {
                "domain": domain,
                "source_sha256": container,
                "source_row": 4,
                "license_basis": basis,
                "license_ids": ids_license,
                "repository": "author/repo" if domain == "python" else None,
                "repo_path": "file.py" if domain == "python" else None,
                "tokens": len(ids) + 1,
                "full_tokens": len(ids) + 1,
                "shard_tokens_sha256": digest,
                "fingerprint": asdict(fingerprint(text, domain=domain, tokens_sha256=digest)),
            }
        )
    removals = _binding(
        root,
        "removals.json",
        {"kind": "continuation-removals-v1", "repositories": ["someone/old"], "owners": ["gone"]},
    )
    source_plan = _source_plan()
    source_plan["sources"][1]["rights"]["opt_out_sha256"] = removals["sha256"]
    plan = {
        "kind": PLAN,
        "parent_checkpoint_sha256": PARENT,
        "tokenizer_sha256": "f" * 64,
        "tokenizer_identity": TOK,
        "fingerprint_policy": POLICY,
        "vocab_size": vocab_size,
        "bos_id": 256,
        "order_seed": 17,
        "tokens": {"web": 3, "python": 4},
        "source_plan": _binding(root, "sources.json", source_plan),
        "removal_snapshot": removals,
        "prior": _row_set(
            root,
            "prior.jsonl",
            [asdict(fingerprint("Older archive", domain="web", tokens_sha256=_token_digest([1])))],
        ),
        "protected": _row_set(
            root,
            "protected.jsonl",
            [
                {
                    "scope": scope,
                    "fingerprint": asdict(fingerprint(scope, domain="web", tokens_sha256=None)),
                }
                for scope in ("validation", "development", "benchmark")
            ],
        ),
        "candidates": _row_set(root, "candidates.jsonl", candidates),
        "shards": shards,
    }
    _update_scan(root, plan)
    return plan, candidates


def test_source_plan_binds_byte_cap_and_file_identity(tmp_path: Path, capsys: Any) -> None:
    plan = _source_plan()
    assert check_sources(plan) == {
        "listed_bytes": {"web": 400, "python": 400},
        "total_bytes": 800,
        "files": 2,
    }
    record = _binding(tmp_path, "sources.json", plan)
    assert (
        main(
            [
                "source-plan",
                "--plan",
                str(tmp_path / record["path"]),
                "--plan-sha256",
                record["sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["total_bytes"] == 800
    plan["max_bytes"] = 799
    with pytest.raises(ValueError, match="byte limit"):
        check_sources(plan)
    plan["max_bytes"] = 800
    plan["sources"][0]["files"][0]["path"] = "data/../bad.parquet"
    with pytest.raises(ValueError, match="normalized relative"):
        check_sources(plan)


def test_index_catches_exact_normalized_structural_and_near(tmp_path: Path) -> None:
    old = fingerprint(
        "def measure(x):\n    return x + 5\n", domain="python", tokens_sha256="a" * 64
    )
    formatted = fingerprint(
        "def measure(x):\n    # note\n    return (x+5)\n", domain="python", tokens_sha256="b" * 64
    )
    duplicate = fingerprint("  an orange\nRibbon  ", domain="web", tokens_sha256="c" * 64)
    folded = fingerprint("An Orange Ribbon", domain="web", tokens_sha256="c" * 64)
    with FingerprintIndex.open(tmp_path / "index.sqlite") as index:
        index.add(old, "prior")
        index.add(folded, "development")
        assert "prior:ast" in index.overlaps(formatted)
        assert index.overlaps(duplicate) == {"development:normalized", "development:tokens"}
        # Near match shares only one 16-bit band. Check that the remaining 3 bits are verified.
        indexed = replace(old, simhash64="0000000000000000")
        index.add(indexed, "validation")
        assert index.overlaps(replace(folded, simhash64="0000000100010001")) == {
            "validation:near",
            "development:normalized",
            "development:tokens",
            "development:content",
        }
        assert "validation:near" not in index.overlaps(
            replace(folded, simhash64="0000000100010003")
        )


def test_verified_admission_matches_worker_contract(tmp_path: Path) -> None:
    plan, candidates = _valid(tmp_path)
    result = admit(tmp_path, plan)
    assert result == {
        "kind": ADMISSION,
        "tokenizer_sha256": "f" * 64,
        "tokenizer_identity": TOK,
        "parent_checkpoint_sha256": PARENT,
        "tokens": {"web": 3, "python": 4},
        "document_order_sha256": order_digest(
            pass_order([(s["sha256"], 1) for s in plan["shards"]], 17)
        ),
        "document_multiset_sha256": multiset_digest(
            row["shard_tokens_sha256"] for row in candidates
        ),
        "shards": plan["shards"],
        "screen_sha256": screen_digest(plan),
    }


def test_repeated_container_row_is_rejected_with_distinct_fingerprints(tmp_path: Path) -> None:
    plan, candidates = _valid(tmp_path)
    ids = [17, 21]
    path = tmp_path / "second-web.bin"
    sidecar = write_shard(path, [ids], vocab_size=257, tokenizer_hash=TOK, bos_id=256)
    digest = _token_digest(ids)
    plan["shards"].insert(
        1,
        {
            "domain": "web",
            "path": path.name,
            "tokens": 3,
            "sha256": file_sha256(path),
            "manifest_sha256": file_sha256(sidecar),
        },
    )
    plan["tokens"]["web"] += 3
    candidates.insert(
        1,
        {
            **candidates[0],
            "fingerprint": asdict(
                fingerprint("A violet cloud", domain="web", tokens_sha256=digest)
            ),
            "shard_tokens_sha256": digest,
        },
    )
    plan["candidates"] = _row_set(tmp_path, "candidates.jsonl", candidates)
    _update_scan(tmp_path, plan)
    with pytest.raises(ValueError, match="repeats a source container row"):
        admit(tmp_path, plan)

    # The same authored documents qualify when their source row identities are unique.
    candidates[1]["source_row"] += 1
    plan["candidates"] = _row_set(tmp_path, "candidates.jsonl", candidates)
    _update_scan(tmp_path, plan)
    assert admit(tmp_path, plan)["tokens"] == {"web": 6, "python": 4}


@pytest.mark.parametrize("scope", ["prior", "protected"])
def test_full_document_overlap_blocks_admission(tmp_path: Path, scope: str) -> None:
    plan, candidates = _valid(tmp_path)
    row = candidates[0]["fingerprint"]
    if scope == "protected":
        old_path = tmp_path / "protected.jsonl"
        old_rows = [json.loads(line) for line in old_path.read_text().splitlines()]
        rows = [*old_rows, {"scope": "benchmark", "fingerprint": row}]
    else:
        rows = [row]
    plan[scope] = _row_set(tmp_path, f"{scope}.jsonl", rows)
    _update_scan(tmp_path, plan)
    with pytest.raises(ValueError, match="overlaps a blocked scope"):
        admit(tmp_path, plan)


def test_license_and_receipt_binding_and_shard_identity(tmp_path: Path) -> None:
    plan, candidates = _valid(tmp_path)
    candidates[1]["license_ids"] = ["GPL-3.0-only"]
    plan["candidates"] = _row_set(tmp_path, "candidates.jsonl", candidates)
    with pytest.raises(ValueError, match="does not clear the exact"):
        admit(tmp_path, plan)
    _update_scan(tmp_path, plan)
    with pytest.raises(ValueError, match="allowlisted file-level"):
        admit(tmp_path, plan)
    candidates[1]["license_ids"] = ["MIT"]
    plan["candidates"] = _row_set(tmp_path, "candidates.jsonl", candidates)
    _update_scan(tmp_path, plan)
    (tmp_path / "python.bin.json").write_text("{}\n")
    with pytest.raises(ValueError, match="sidecar differs"):
        admit(tmp_path, plan)


def test_token_quotas_cover_the_complete_shard_list(tmp_path: Path) -> None:
    plan, _ = _valid(tmp_path)
    plan["tokens"]["python"] += 1
    with pytest.raises(ValueError, match="token quotas"):
        admit(tmp_path, plan)


@pytest.mark.parametrize("repository", ["Someone/OLD", "Gone/any-repo"])
def test_python_removal_snapshot_is_enforced(tmp_path: Path, repository: str) -> None:
    plan, candidates = _valid(tmp_path)
    candidates[1]["repository"] = repository
    plan["candidates"] = _row_set(tmp_path, "candidates.jsonl", candidates)
    _update_scan(tmp_path, plan)
    with pytest.raises(ValueError, match="matches a blocked repository"):
        admit(tmp_path, plan)


def test_sealed_input_is_refused_before_reading(tmp_path: Path) -> None:
    plan, _ = _valid(tmp_path)
    plan["protected"]["path"] = "heldout/test.jsonl"
    with pytest.raises(ValueError, match="sealed split paths"):
        admit(tmp_path, plan)
