"""Static generation of paired repair candidates with a shared previous mistake."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scratchcoder.agent import workspace
from scratchcoder.agent.cases import Budgets, Case, check_case_ids
from scratchcoder.agent.prompt import Blocks, Snippet, build
from scratchcoder.agent.synth.rows import render_row
from scratchcoder.data.chat import TextDecoder, TextEncoder
from scratchcoder.data.clusters import canonical_key, solution_key
from scratchcoder.data.sft import SFTRow


@dataclass(frozen=True)
class Variant:
    label: str
    observation: str
    answer: str
    oracle_sha256: str


@dataclass(frozen=True)
class Contrast:
    id: str
    family: str
    workflow: str
    task: str
    files: Mapping[str, str]
    target: str
    previous_reply: str
    snippet_keys: tuple[str, ...]
    variants: tuple[Variant, Variant]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _keys(files: Mapping[str, str], selected: Sequence[str]) -> list[workspace.Function]:
    if len(selected) != len(set(selected)) or not selected:
        raise ValueError("snippet keys must be unique and nonempty")
    functions = []
    for key in selected:
        path, name = key.split("::")
        functions.append(workspace.functions(files[path], path)[name])
    if len({item.name for item in functions}) != len(functions):
        raise ValueError("shown function names must be unambiguous")
    return functions


def build_pair(
    contrast: Contrast, encoder: TextEncoder, decoder: TextDecoder
) -> tuple[tuple[SFTRow, SFTRow], dict[str, Any]]:
    if not contrast.task.strip() or not contrast.family.strip() or not contrast.workflow.strip():
        raise ValueError("task, family and workflow are required")
    path, name = contrast.target.split("::")
    sources = dict(contrast.files)
    for module in sources:
        workspace.check_file_name(module)
        if workspace.is_test_file(module):
            raise ValueError("candidate inputs contain source modules only")
    functions = _keys(sources, contrast.snippet_keys)
    if contrast.target not in contrast.snippet_keys:
        raise ValueError("the contrast must show the target")
    allowed = tuple(sources)
    previous = workspace.parse_reply(contrast.previous_reply, functions, sources, allowed)
    edited = workspace.apply_function(sources, previous, allowed)
    previous_key = solution_key(edited[path])
    previous_changed = solution_key(sources[previous.path]) != solution_key(edited[previous.path])
    outcome = "AST changed" if previous_changed else "no AST change"
    current = _keys(edited, contrast.snippet_keys)
    snippets = tuple(
        Snippet(item.key, workspace.function_source(edited[item.path], item)) for item in current
    )
    changes = [
        f"Previous action: replaced {previous.path}::{previous.name} ({outcome}).",
        *workspace.changed_lines(sources[previous.path], edited[previous.path]),
    ]

    variants = contrast.variants
    if tuple(variant.label for variant in variants) != ("a", "b"):
        raise ValueError("two ordered counterfactuals, a and b, are required")
    if not all(v.observation.startswith("RESULT run_tests: failed") for v in variants):
        raise ValueError("each observation must describe a failing public check")
    if variants[0].observation == variants[1].observation:
        raise ValueError("counterfactual feedback must differ")
    if len({v.oracle_sha256 for v in variants}) != 2 or any(
        len(v.oracle_sha256) != 64 or any(c not in "0123456789abcdef" for c in v.oracle_sha256)
        for v in variants
    ):
        raise ValueError("each variant needs its own SHA-256-bound proposed oracle")

    template = Case(
        id=contrast.id,
        title=contrast.family,
        category="training_candidate",
        workflow_type=contrast.workflow,
        structure="one function replacement",
        task=contrast.task,
        files=sources,
        allowed_files=allowed,
        public_tests=(),
        public_fails_before_fix=True,
        correctness="",
        preservation="",
        reference={},
        targets=(contrast.target,),
        budgets=Budgets(),
        spec_sha256="",
    )
    rendered = []
    metadata = []
    for variant in variants:
        prompt = build(
            encoder,
            Blocks(
                contrast.task,
                workspace.repository_map(edited),
                snippets,
                variant.observation,
                changes,
            ),
        )
        if prompt.shown != contrast.snippet_keys or prompt.truncations:
            raise ValueError("a candidate must preserve every prompt block and snippet")
        name_part = workspace.parse_reply(variant.answer, current, edited, allowed)
        if (name_part.path, name_part.name) != (path, name):
            raise ValueError("the repair must replace the target")
        fixed = workspace.apply_function(edited, name_part, allowed)
        if solution_key(fixed[path]) == previous_key or solution_key(fixed[path]) == solution_key(
            sources[path]
        ):
            raise ValueError("the proposed fix must change the target AST from the prior states")
        other_paths = set(sources) - {path}
        if any(fixed[module] != edited[module] for module in other_paths):
            raise ValueError("the proposed fix changed another module")
        shape = canonical_key(variant.answer)
        if shape is None:
            raise ValueError("unparseable repair target")
        row = SFTRow.of(
            f"{contrast.id}/{variant.label}",
            "agent-repair-contrast",
            render_row(encoder, decoder, prompt, variant.answer, case=template, files=edited),
        )
        if len(row.ids) > 1025 or row.assistant_tokens > prompt.generation_cap() + 1:
            raise ValueError("candidate target exceeds the context or generation cap")
        rendered.append(row)
        metadata.append(
            {
                "id": row.id,
                "row_sha256": row.sha256(),
                "prompt_sha256": prompt.sha256,
                "observation_sha256": _sha(variant.observation),
                "answer_sha256": _sha(variant.answer),
                "shape": shape,
                "expected_oracle_sha256": variant.oracle_sha256,
            }
        )
    if rendered[0].ids == rendered[1].ids or solution_key(variants[0].answer) == solution_key(
        variants[1].answer
    ):
        raise ValueError("two distinct target behaviors must be proposed")
    return (rendered[0], rendered[1]), {
        "id": contrast.id,
        "family": contrast.family,
        "workflow": contrast.workflow,
        "target": contrast.target,
        "previous_ast_changed": previous_changed,
        "previous_reply_sha256": _sha(contrast.previous_reply),
        "starting_workspace_sha256": {key: _sha(value) for key, value in sorted(edited.items())},
        "variants": metadata,
    }


def build_candidates(
    contrasts: Sequence[Contrast],
    encoder: TextEncoder,
    decoder: TextDecoder,
    *,
    min_families: int,
    min_workflows: int,
    max_per_shape: int,
) -> tuple[list[SFTRow], dict[str, Any]]:
    if min(min_families, min_workflows, max_per_shape) < 1:
        raise ValueError("diversity limits must be positive")
    check_case_ids(item.id for item in contrasts)
    families = Counter(item.family for item in contrasts)
    workflows = Counter(item.workflow for item in contrasts)
    if len(families) < min_families or len(workflows) < min_workflows:
        raise ValueError("insufficient family or workflow diversity")
    rows: list[SFTRow] = []
    metadata: list[dict[str, Any]] = []
    shapes: Counter[str] = Counter()
    for contrast in contrasts:
        pair, record = build_pair(contrast, encoder, decoder)
        rows.extend(pair)
        metadata.append(record)
        shapes.update(variant["shape"] for variant in record["variants"])
    if max(shapes.values()) > max_per_shape:
        raise ValueError("structural reply concentration exceeds the limit")
    return rows, {
        "schema": "agent-repair-contrast-candidates-v1",
        "status": "ungraded_candidates",
        "rows": len(rows),
        "families": dict(families),
        "workflows": dict(workflows),
        "distinct_shapes": len(shapes),
        "largest_shape": max(shapes.values()),
        "pairs": metadata,
        "required_checks": [
            "verify source provenance and disjointness from development families",
            "previous state elicits the recorded public failure in each variant",
            "own repair passes public, independent correctness and preservation",
            "opposite repair fails correctness under the other variant",
            "representatives pass a second independent oracle review",
        ],
    }
