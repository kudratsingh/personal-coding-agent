"""Static checks on authored toy case sources. No workspace or sandbox executes."""

from __future__ import annotations

from pathlib import Path

import pytest
from agent_fixtures import write_case, write_registry

from scratchcoder.agent import cases
from tools import agent_dev_suite


class FixedEncoder:
    """A compact byte-count stand-in for this fixture's context accounting."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode())[::4]


def tags(family: str, track: str = "debugging") -> dict[str, str]:
    return {
        "track": track,
        "family": family,
        "authorship": "independently-authored-development-only",
    }


def check(root: Path) -> agent_dev_suite.Report:
    write_registry(root)
    return agent_dev_suite.preflight(
        cases.load_cases(root),
        FixedEncoder(),
        registry_sha256=cases.registry_sha256(root),
        tokenizer_sha256="a" * 64,
    )


def test_preflight_binds_the_registry_and_reference_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(agent_dev_suite, "TRACK_MINIMUMS", {"debugging": 1})
    write_case(tmp_path, provenance={"independent_suite": tags("toy")})

    found = check(tmp_path)

    assert found["registry_sha256"] == cases.registry_sha256(tmp_path)
    assert found["tokenizer_sha256"] == "a" * 64
    assert found["track_counts"] == {"debugging": 1}
    assert found["cases"][0]["context_plan"]["targets_shown"]
    assert found["cases"][0]["reference_route"] == [
        ["arith.py::double", "arith.py::scaled", "steps.py::clamp"]
    ]


def test_incomplete_coverage_is_refused(tmp_path: Path) -> None:
    write_case(tmp_path, provenance={"independent_suite": tags("toy")})
    with pytest.raises(cases.CaseError, match="minimum"):
        check(tmp_path)


def test_metadata_and_cross_module_claims_are_validated(tmp_path: Path) -> None:
    write_case(tmp_path, provenance={"independent_suite": tags("toy", "repository-inspection")})
    with pytest.raises(cases.CaseError, match="cross-module lookup"):
        check(tmp_path)


def test_multifunction_track_requires_two_distinct_targets(tmp_path: Path) -> None:
    write_case(tmp_path, provenance={"independent_suite": tags("toy", "multi-function")})
    with pytest.raises(cases.CaseError, match="exactly 2 targets"):
        check(tmp_path)


@pytest.mark.parametrize(
    ("second_family", "error"),
    [("tOy", "duplicate family"), ("other", "structural reference overlap")],
)
def test_duplicate_family_or_reference_is_refused(
    tmp_path: Path, second_family: str, error: str
) -> None:
    write_case(tmp_path, "A01", provenance={"independent_suite": tags("toy")})
    write_case(tmp_path, "A02", provenance={"independent_suite": tags(second_family)})
    with pytest.raises(cases.CaseError, match=error):
        check(tmp_path)
