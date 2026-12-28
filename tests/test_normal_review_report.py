from pathlib import Path

from scripts.normal_review_report import validate_normal_review_report


def _report(*, status: str = "complete", coverage: str = "2/2") -> str:
    return f"""---
status: {status}
normal_deterministic_ready: true
normal_authoring_reserve_satisfied: true
coverage: {coverage}
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| session_id | target_cell | deterministic | main_goal | phase_meaning | story_premise | completion_reachable | preference_probe | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|
| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass | — | accepted |
| acc_002 | work_tone_formality | pass | pass | pass | pass | pass | pass | — | accepted |

## Auto-fixed / Accepted
| finding_id | session_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | session_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
"""


def test_complete_normal_review_report_has_exact_coverage_contract(tmp_path: Path) -> None:
    path = tmp_path / "user_a__all_normal_sessions__val_20260902_001.md"
    path.write_text(_report(), encoding="utf-8")

    result = validate_normal_review_report(
        path,
        expected_session_ids={"acc_001", "acc_002"},
        require_complete=True,
    )

    assert result.passed


def test_report_rejects_incomplete_coverage_and_completion_claim(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text(_report(coverage="1/2"), encoding="utf-8")

    result = validate_normal_review_report(
        path,
        expected_session_ids={"acc_001", "acc_002"},
        require_complete=True,
    )

    assert "metadata.coverage must be '2/2'" in result.errors


def test_complete_report_rejects_a_not_releasable_row(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text(
        _report().replace(
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass | \u2014 | accepted |",
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | failed | F1 | not_releasable |",
        ),
        encoding="utf-8",
    )

    result = validate_normal_review_report(
        path,
        expected_session_ids={"acc_001", "acc_002"},
        require_complete=True,
    )

    assert not result.passed
    assert "coverage acc_001 review_status 'not_releasable' is not releasable" in result.errors
    assert "coverage acc_001 preference_probe 'failed' did not pass" in result.errors
    assert any("acc_001 lists findings F1" in error for error in result.errors)


def test_complete_report_accepts_annotated_passing_rows(tmp_path: Path) -> None:
    path = tmp_path / "report.md"
    path.write_text(
        _report()
        .replace(
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass | \u2014 | accepted |",
            "| acc_001 | work_verbosity | pass (6 warn) | pass | pass (note NE-1) | pass "
            "| pass (thin) | pass (late) | NE-1 | released |",
        )
        .replace(
            "| finding_id | session_ids | issue | disposition | actual_change | verification |\n"
            "|---|---|---|---|---|---|\n",
            "| finding_id | session_ids | issue | disposition | actual_change | verification |\n"
            "|---|---|---|---|---|---|\n"
            "| NE-1 | acc_001 | wording | auto-fixed | reworded beat 3 "
            "| validator pass; probe re-judged |\n",
        ),
        encoding="utf-8",
    )

    result = validate_normal_review_report(
        path,
        expected_session_ids={"acc_001", "acc_002"},
        require_complete=True,
    )

    assert result.errors == []


def test_a_verdict_cell_recording_a_transition_is_rejected(tmp_path: Path) -> None:
    """a verdict cell states one final state.

    `_verdict` used to read `fail -> pass` as `pass`, so a row that only ended
    up passing after a fix satisfied the complete-report gate. The transition
    belongs in the Auto-fixed / Accepted or Needs Decision table.
    """
    path = tmp_path / "report.md"
    kwargs = {"expected_session_ids": {"acc_001", "acc_002"}, "require_complete": True}
    row = "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass | — | accepted |"
    for cell in ("fail -> pass", "fail → pass"):
        path.write_text(
            _report().replace(
                row,
                "| acc_001 | work_verbosity | pass | pass | pass | "
                f"{cell} | pass | pass | — | accepted |",
            ),
            encoding="utf-8",
        )
        result = validate_normal_review_report(path, **kwargs)
        assert not result.passed
        assert any(
            "coverage acc_001 story_premise" in error and "verdict_cell_not_final" in error
            for error in result.errors
        ), result.errors
        # The cell is no longer read as its last state either.
        assert any("did not pass" in error for error in result.errors), result.errors

    # A finding_ids cell lists ids rather than a state, so an arrow there is fine.
    path.write_text(
        _report().replace(
            row,
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass "
            "| NE-1 -> NE-2 | accepted |",
        ),
        encoding="utf-8",
    )
    assert not [
        error
        for error in validate_normal_review_report(path, **kwargs).errors
        if "verdict_cell_not_final" in error
    ]


def test_the_decision_pause_count_carries_no_cap(tmp_path: Path) -> None:
    """a review pauses as often as it has findings that need one."""
    path = tmp_path / "user_a__all_normal_sessions__val_20260908_001.md"
    path.write_text(
        _report().replace("decision_pause_count: 0", "decision_pause_count: 3"),
        encoding="utf-8",
    )
    result = validate_normal_review_report(
        path, expected_session_ids={"acc_001", "acc_002"}, require_complete=True
    )
    assert not [e for e in result.errors if "decision_pause_count" in e]

    path.write_text(
        _report().replace("decision_pause_count: 0", "decision_pause_count: -1"),
        encoding="utf-8",
    )
    result = validate_normal_review_report(
        path, expected_session_ids={"acc_001", "acc_002"}, require_complete=True
    )
    assert "metadata.decision_pause_count must be a non-negative integer" in result.errors



# ---------------------------------------------------------------------------
# SH-3 — the two sides of a finding id have to be able to intersect at all
# ---------------------------------------------------------------------------


def _with_finding(coverage_cell: str, resolving_cell: str) -> str:
    """One coverage row carrying `coverage_cell`, one Auto-fixed row keyed by
    `resolving_cell`. The completion gate then asks whether the two sides meet."""
    return (
        _report()
        .replace(
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass "
            "| — | accepted |",
            "| acc_001 | work_verbosity | pass | pass | pass | pass | pass | pass "
            f"| {coverage_cell} | accepted |",
        )
        .replace(
            "| finding_id | session_ids | issue | disposition | actual_change "
            "| verification |\n|---|---|---|---|---|---|\n",
            "| finding_id | session_ids | issue | disposition | actual_change "
            "| verification |\n|---|---|---|---|---|---|\n"
            f"| {resolving_cell} | acc_001 | wording | auto-fixed | reworded beat 3 "
            "| validator pass |\n",
        )
    )


def _validate(tmp_path: Path, text: str):
    path = tmp_path / "report.md"
    path.write_text(text, encoding="utf-8")
    return validate_normal_review_report(
        path,
        expected_session_ids={"acc_001", "acc_002"},
        require_complete=True,
    )


def test_an_underscored_finding_id_intersects_both_sides(tmp_path: Path) -> None:
    """The live false positive: `re.sub(r"[*_`]", "", cell)` on the coverage side
    ate the *inner* underscores, so `SWEEP2-acc_086-1` was compared as
    `SWEEP2-acc086-1` against a resolving side that kept its own underscores --
    a string that exists nowhere. Shape taken from
    `Authoring/sessions/normal/validation/user_b__all_normal_sessions__val_20260917_004.md`.
    """
    result = _validate(
        tmp_path, _with_finding("SWEEP2-acc_086-1", "SWEEP2-acc_086-1")
    )

    assert result.errors == []


def test_a_backticked_resolving_id_intersects_a_bare_coverage_id(tmp_path: Path) -> None:
    """34 resolving rows in the committed corpus write the id in backticks while
    no coverage cell does, so saving the underscores alone would not have been
    enough -- both sides have to be cleaned the same way."""
    result = _validate(tmp_path, _with_finding("SWEEP2-acc_086-1", "`SWEEP2-acc_086-1`"))

    assert result.errors == []


def test_an_annotated_coverage_cell_intersects_the_bare_id(tmp_path: Path) -> None:
    """The coverage side splits on `,` and `;` only, so an annotated cell became
    one token: `NE-402 closed` never matched `NE-402`."""
    result = _validate(tmp_path, _with_finding("NE-402 closed", "NE-402"))

    assert result.errors == []


def test_the_unaccounted_finding_error_prints_the_cell_as_written(tmp_path: Path) -> None:
    """The message used to print the cleaned value, so the reader was sent after
    `SWEEP2-acc086-1` -- a string in neither the report nor the corpus. That is
    what made this bug expensive to find."""
    result = _validate(
        tmp_path, _with_finding("SWEEP2-acc_086-1", "UNRELATED-1")
    )

    unaccounted = [error for error in result.errors if "lists findings" in error]
    assert len(unaccounted) == 1
    assert "SWEEP2-acc_086-1" in unaccounted[0]
    assert "SWEEP2-acc086-1" not in unaccounted[0]


def test_a_case_mismatched_finding_id_is_still_an_error(tmp_path: Path) -> None:
    """No casefold: a finding id is an identifier, and two spellings of one id
    are a defect in the report, not something the validator absorbs."""
    result = _validate(tmp_path, _with_finding("SWEEP2-acc_086-1", "sweep2-acc_086-1"))

    assert any("lists findings SWEEP2-acc_086-1" in error for error in result.errors)
