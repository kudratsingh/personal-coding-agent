import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from scratchcoder.agent.synth.contrast import Contrast, Variant, build_candidates, build_pair
from scratchcoder.data.chat import extract_program
from scratchcoder.data.sft import read_rows
from tools.prepare_agent_repair_contrasts import write_candidates


class Codec:
    def encode(self, text: str) -> list[int]:
        data = text.encode()
        chunks = [data[i : i + 2] for i in range(0, len(data), 2)]
        return [
            1000 + int.from_bytes(chunk, "big") + (256 if len(chunk) == 2 else 0)
            for chunk in chunks
        ]

    def decode(self, ids: Sequence[int]) -> str:
        values = [token - 1000 for token in ids]
        return b"".join(
            value.to_bytes(1) if value < 256 else (value - 256).to_bytes(2) for value in values
        ).decode()


def _contrast() -> Contrast:
    return Contrast(
        id="case-A",
        family="threshold",
        workflow="verify_contract",
        task="Repair the regression reported by the failing check.",
        files={"thresholds.py": "def keep(value):\n    return value > 3\n"},
        target="thresholds.py::keep",
        previous_reply="def keep(value):\n    return value > 4",
        snippet_keys=("thresholds.py::keep",),
        variants=(
            Variant(
                "a",
                "RESULT run_tests: failed (1 of 1 tests)\nExpected keep(3) is True.",
                "def keep(value):\n    return value >= 3",
                "a" * 64,
            ),
            Variant(
                "b",
                "RESULT run_tests: failed (1 of 1 tests)\nExpected keep(5) is False.",
                "def keep(value):\n    return value > 5",
                "b" * 64,
            ),
        ),
    )


def test_counterfactual_rows_share_context_and_only_supervise_repairs() -> None:
    codec = Codec()
    contrast = _contrast()
    pair, report = build_pair(contrast, codec, codec)
    contexts = []
    for row, variant in zip(pair, contrast.variants, strict=True):
        targets = [token for token, mask in zip(row.ids, row.mask, strict=True) if mask]
        assert extract_program(targets, codec) == variant.answer
        prompt = codec.decode(
            [
                token
                for token, mask in zip(row.ids, row.mask, strict=True)
                if not mask and token >= 1000
            ]
        )
        assert "Previous action:" in prompt and variant.observation in prompt
        contexts.append(prompt.replace(variant.observation, ""))
    assert contexts[0] == contexts[1]
    assert report["previous_ast_changed"] is True
    assert len({item["answer_sha256"] for item in report["variants"]}) == 2


def test_rejects_identical_feedback_and_concentrated_targets() -> None:
    codec = Codec()
    contrast = _contrast()
    a, b = contrast.variants
    with pytest.raises(ValueError, match="feedback must differ"):
        build_pair(
            replace(contrast, variants=(a, replace(b, observation=a.observation))), codec, codec
        )
    duplicate = replace(contrast, id="case-B", family="second-family")
    limits = {"min_families": 2, "min_workflows": 1, "max_per_shape": 1}
    with pytest.raises(ValueError, match="structural reply concentration"):
        build_candidates([contrast, duplicate], codec, codec, **limits)
    with pytest.raises(ValueError, match="insufficient family"):
        build_candidates([contrast], codec, codec, **limits)


def test_candidates_are_marked_ungraded_with_counterfactual_checks() -> None:
    codec = Codec()
    rows, report = build_candidates(
        [_contrast()],
        codec,
        codec,
        min_families=1,
        min_workflows=1,
        max_per_shape=2,
    )
    assert len(rows) == report["rows"] == 2
    assert report["status"] == "ungraded_candidates"
    assert any("opposite repair" in check for check in report["required_checks"])
    assert "thresholds.py" in json.dumps(report)


def test_candidate_files_refuse_normal_training_load(tmp_path: Path) -> None:
    codec = Codec()
    pair, _ = build_pair(_contrast(), codec, codec)
    candidate = tmp_path / "candidates.jsonl"
    write_candidates(candidate, pair)
    parsed = [json.loads(line) for line in candidate.read_text().splitlines()]
    assert [record["row"]["id"] for record in parsed] == [row.id for row in pair]
    with pytest.raises(ValueError, match="invalid SFT row"):
        list(read_rows(candidate))
