"""Static, dev-only development suite intake on the existing agent case registry.

Reads authored source and computes prompt bounds. It never loads a checkpoint, invokes a
sandbox, or imports a case module. Keep populated suites and reports in an ignored location.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

from scratchcoder.agent import cases, loop, prompt, workspace
from scratchcoder.agent.fit import plan_case
from scratchcoder.agent.prompt import ContextLimit
from scratchcoder.data.chat import TextEncoder
from scratchcoder.data.clusters import canonical_key
from tools.agent_dev_run import _tokenizer
from tools.verifier_scan import guard

Track = Literal[
    "python-fundamentals",
    "debugging",
    "repository-inspection",
    "multi-function",
    "iterative-repair",
]
TRACK_MINIMUMS: dict[Track, int] = {
    "python-fundamentals": 6,
    "debugging": 5,
    "repository-inspection": 5,
    "multi-function": 4,
    "iterative-repair": 4,
}
MULTI_TRACKS = frozenset({"multi-function", "iterative-repair"})


class Entry(TypedDict):
    case: str
    track: Track
    family: str
    targets: int
    initial_candidates: int
    reference_route: list[list[str]]
    context_plan: dict[str, Any]


class Report(TypedDict):
    schema: Literal["agent-dev-suite-preflight-v1"]
    registry_sha256: str
    tokenizer_sha256: str
    track_counts: dict[Track, int]
    cases: list[Entry]


def _read_tags(case: cases.Case) -> tuple[Track, str]:
    suite = case.provenance.get("independent_suite")
    if not isinstance(suite, dict) or set(suite) != {"track", "family", "authorship"}:
        raise cases.CaseError(f"{case.id}: missing or malformed independent-suite provenance")
    track = suite["track"]
    family = suite["family"]
    if not isinstance(track, str) or track not in TRACK_MINIMUMS:
        raise cases.CaseError(f"{case.id}: unknown independent-suite track")
    if not isinstance(family, str) or not family.strip() or family != family.strip():
        raise cases.CaseError(f"{case.id}: family must be non-empty and trimmed")
    if suite["authorship"] != "independently-authored-development-only":
        raise cases.CaseError(f"{case.id}: independent dev-only authorship declaration required")
    return track, family


def _reference_route(case: cases.Case, encoder: TextEncoder) -> list[list[str]]:
    # Follow reference source as data under the normal bounded one-function edit path.
    current = dict(case.files)
    route = []
    for key in case.targets:
        candidates = workspace.locate(current, case.public_tests, None, case.allowed_files)
        built = prompt.build(encoder, loop.blocks_for(case, current, candidates, "", case.files))
        if key not in built.shown:
            raise cases.CaseError(f"{case.id}: reference target is absent from the static route")
        route.append(list(built.shown))
        path, name = key.split("::", 1)
        current = workspace.apply_function(
            current,
            workspace.Edit(path, name, case.reference_function(key)),
            case.allowed_files,
        )
    if current != case.reference_files():
        raise cases.CaseError(f"{case.id}: failed reference-route check")
    return route


def preflight(
    suite: list[cases.Case],
    encoder: TextEncoder,
    *,
    registry_sha256: str,
    tokenizer_sha256: str,
) -> Report:
    """Check independent authoring declarations and covered shapes, then emit hash-bound intake."""
    counts = dict.fromkeys(TRACK_MINIMUMS, 0)
    families: dict[str, str] = {}
    reference_owners: dict[str, str] = {}
    entries: list[Entry] = []
    for case in suite:
        track, family = _read_tags(case)
        if previous := families.get(family.casefold()):
            raise cases.CaseError(f"{case.id}: duplicate family with {previous}")
        families[family.casefold()] = case.id
        if len(set(case.targets)) != len(case.targets):
            raise cases.CaseError(f"{case.id}: duplicate edit target")
        expected_targets = 2 if track in MULTI_TRACKS else 1
        if len(case.targets) != expected_targets:
            raise cases.CaseError(f"{case.id}: track needs exactly {expected_targets} targets")
        if case.budgets.max_edit_turns < expected_targets:
            raise cases.CaseError(f"{case.id}: budget cannot reach one edit per target")
        located = workspace.locate(case.files, case.public_tests, None, case.allowed_files)
        if track == "repository-inspection":
            if len({candidate.function.path for candidate in located}) < 2 or not any(
                candidate.function.key in case.targets and candidate.distance > 0
                for candidate in located
            ):
                raise cases.CaseError(f"{case.id}: inspection track requires cross-module lookup")
        for target in case.targets:
            fingerprint = canonical_key(case.reference_function(target))
            if fingerprint is None:
                raise cases.CaseError(f"{case.id}: unparseable reference fingerprint")
            owner = reference_owners.setdefault(fingerprint, case.id)
            if owner != case.id:
                raise cases.CaseError(f"{case.id}: structural reference overlap with {owner}")
        fit = plan_case(case, encoder)
        if not fit["fits"] or not fit["targets_shown"]:
            raise cases.CaseError(f"{case.id}: context, visibility or generation fit check failed")
        route = _reference_route(case, encoder)
        counts[track] += 1
        entries.append(
            {
                "case": case.id,
                "track": track,
                "family": family,
                "targets": len(case.targets),
                "initial_candidates": len(fit["shown"]),
                "reference_route": route,
                "context_plan": fit,
            }
        )
    for track, minimum in TRACK_MINIMUMS.items():
        if counts[track] < minimum:
            raise cases.CaseError(f"{track}: {counts[track]} cases, minimum {minimum}")
    return {
        "schema": "agent-dev-suite-preflight-v1",
        "registry_sha256": registry_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "track_counts": counts,
        "cases": entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        guard([args.cases, args.tokenizer])
        encoder, _ = _tokenizer(args.tokenizer)
        receipt = preflight(
            cases.load_cases(args.cases),
            encoder,
            registry_sha256=cases.registry_sha256(args.cases),
            tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        )
    except (ValueError, OSError, KeyError, TypeError, ContextLimit, workspace.EditRefused) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
