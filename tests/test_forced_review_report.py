import hashlib
from pathlib import Path

from scripts.forced_review_report import (
    outline_entry_sha256,
    validate_forced_review_report,
    validate_transcript_review_report,
)


EVENTS = {"evolv_01", "evolv_02", "evolv_03"}

#: Which acc each fixture draft names in its own `event_meta.source_acc_num`.
#: A row's Outline entry is resolved through this field and not through the
#: ladder position in the event id, because the evolving set is per-persona.
SOURCE_ACC_NUM = {"evolv_01": 15, "evolv_02": 30, "evolv_03": 45}

OUTLINE_YAML = """\
sessions:
- identity:
    acc_num: 3
    session_type: stable
    target_cell: work_verbosity
  task:
    goal: the stable entry no forced row binds
- identity:
    acc_num: 15
    session_type: evolving_event
    target_cell: work_autonomy_level
  task:
    goal: evolv_01's entry
- identity:
    acc_num: 30
    session_type: evolving_event
    target_cell: work_solution_breadth
  task:
    goal: evolv_02's entry
- identity:
    acc_num: 45
    session_type: evolving_event
    target_cell: work_tone_formality
  task:
    goal: evolv_03's entry
"""


def _outline(tmp_path: Path) -> Path:
    outline = tmp_path / "outline.yaml"
    outline.write_text(OUTLINE_YAML, encoding="utf-8")
    return outline


def _drafts(tmp_path: Path) -> Path:
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    for event in EVENTS:
        (drafts / f"{event}.yaml").write_text(
            f"event_meta:\n  event_id: {event}\n"
            f"  source_acc_num: {SOURCE_ACC_NUM[event]}\n",
            encoding="utf-8",
        )
    return drafts


def _transcripts(tmp_path: Path) -> Path:
    transcripts = tmp_path / "transcripts"
    for event in EVENTS:
        (transcripts / event).mkdir(parents=True)
        (transcripts / event / "transcript.yaml").write_text(
            f"exchanges: {event}\n", encoding="utf-8"
        )
    return transcripts


def _separator(columns: str) -> str:
    return "|" + "---|" * len(columns.split("|"))


def _report(
    outline: Path,
    drafts: Path,
    *,
    status: str = "complete",
    header: str | None = None,
    entry_digests: dict[str, str] | None = None,
) -> str:
    digests = {event: hashlib.sha256((drafts / f"{event}.yaml").read_bytes()).hexdigest() for event in EVENTS}
    entries = entry_digests or {event: outline_entry_sha256(outline, drafts / f"{event}.yaml") for event in EVENTS}
    columns = header or "event_id | target_cell | draft_sha256 | outline_entry_sha256 | script_validation | pre_setting_fidelity | causality | consequence | user_boundary | task_invariance | completion_reachable | goal_fidelity | persona_fit | opening_fidelity | repetition | finding_ids | review_status"
    rows = "\n".join(
        f"| {event} | work_verbosity | {digests[event]} | {entries[event]} | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | pass | — | accepted |"
        for event in sorted(EVENTS)
    )
    return f"""---
status: {status}
coverage: {len(EVENTS)}/{len(EVENTS)}
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| {columns} |
{_separator(columns)}
{rows}

## Auto-fixed / Accepted
| finding_id | event_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | event_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
"""


def test_complete_forced_report_binds_each_outline_entry_and_every_draft(tmp_path: Path) -> None:
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    report = tmp_path / "report.md"
    report.write_text(_report(outline, drafts), encoding="utf-8")

    assert validate_forced_review_report(report, expected_event_ids=EVENTS, forced_draft_dir=drafts, require_complete=True).passed


def test_forced_report_rejects_fixed_column_drift_and_a_missing_draft(tmp_path: Path) -> None:
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    report = tmp_path / "report.md"
    report.write_text(_report(outline, drafts, header="event_id | target_cell"), encoding="utf-8")
    result = validate_forced_review_report(report, expected_event_ids=EVENTS, forced_draft_dir=drafts)
    assert "Coverage Manifest columns do not match the skill contract" in result.errors

    report.write_text(_report(outline, drafts), encoding="utf-8")
    # The digest columns are a record: an edited draft does not fail the report.
    (drafts / "evolv_01.yaml").write_text("changed: true\n", encoding="utf-8")
    assert validate_forced_review_report(report, expected_event_ids=EVENTS, forced_draft_dir=drafts, require_complete=True).passed
    (drafts / "evolv_01.yaml").unlink()
    result = validate_forced_review_report(report, expected_event_ids=EVENTS, forced_draft_dir=drafts, require_complete=True)
    assert any(error.startswith("coverage evolv_01 draft is unavailable") for error in result.errors)


def _transcript_report(outline: Path, drafts: Path, transcripts: Path) -> str:
    rows = "\n".join(
        f"| {event} | {hashlib.sha256((transcripts / event / 'transcript.yaml').read_bytes()).hexdigest()} "
        f"| {hashlib.sha256((drafts / f'{event}.yaml').read_bytes()).hexdigest()} "
        f"| {outline_entry_sha256(outline, drafts / f'{event}.yaml')} "
        f"| pass | pass | pass | pass | pass | pass | pass | — | accepted |"
        for event in sorted(EVENTS)
    )
    return f"""---
status: complete
coverage: {len(EVENTS)}/{len(EVENTS)}
decision_pause_count: 0
unresolved_findings: 0
---

## Coverage Manifest
| event_id | transcript_sha256 | draft_sha256 | outline_entry_sha256 | script_validation | executor_run | draft_realized | world_fact_fidelity | persona_voice | no_leak | memory_projection | finding_ids | review_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{rows}

## Auto-fixed / Accepted
| finding_id | event_ids | issue | disposition | actual_change | verification |
|---|---|---|---|---|---|

## Needs Decision
| finding_id | event_ids | evidence | impact | options | recommended_option | user_decision | verification |
|---|---|---|---|---|---|---|---|
"""


def test_transcript_report_binds_every_transcript_draft_and_outline_entry(tmp_path: Path) -> None:
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    transcripts = _transcripts(tmp_path)
    report = tmp_path / "report.md"
    report.write_text(_transcript_report(outline, drafts, transcripts), encoding="utf-8")
    kwargs = dict(expected_event_ids=EVENTS, forced_draft_dir=drafts, transcript_dir=transcripts, require_complete=True)

    assert validate_transcript_review_report(report, **kwargs).passed

    # The digest columns are a record: an edited transcript does not fail the report.
    (transcripts / "evolv_02" / "transcript.yaml").write_text("edited: true\n", encoding="utf-8")
    assert validate_transcript_review_report(report, **kwargs).passed


def test_a_verdict_cell_recording_a_transition_is_rejected(tmp_path: Path) -> None:
    """a verdict cell states one final state.

    `fail -> pass` records a history, so a row that never settled could satisfy
    the complete-report gate. The transition belongs in the report's tables.
    """
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    report = tmp_path / "report.md"
    kwargs = dict(
        expected_event_ids=EVENTS,
        forced_draft_dir=drafts,
        require_complete=True,
    )
    for cell in ("fail -> pass", "fail → pass"):
        report.write_text(
            _report(outline, drafts).replace("| pass | pass | pass |", f"| {cell} | pass | pass |", 1),
            encoding="utf-8",
        )
        result = validate_forced_review_report(report, **kwargs)
        assert not result.passed
        assert any(
            "script_validation" in error and "verdict_cell_not_final" in error
            for error in result.errors
        ), result.errors
    # A finding_ids cell is a list of ids, not a verdict, so an arrow there is fine.
    report.write_text(
        _report(outline, drafts).replace("| — | accepted |", "| NE-1 -> NE-2 | accepted |"),
        encoding="utf-8",
    )
    assert not [
        error
        for error in validate_forced_review_report(report, **kwargs).errors
        if "verdict_cell_not_final" in error
    ]


def test_a_complete_report_cannot_carry_a_failed_verdict(tmp_path: Path) -> None:
    """`0bcbbc62`: "the transcript review report has to be a complete sign-off".

    Both validators only asked whether a judgment cell was filled and free of
    an arrow, so a report whose every verdict read `fail` and whose every
    `review_status` read `rejected` still passed `require_complete=True`, and
    `harness/run_plan_builder.py` read the frozen signatures off it.
    """
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    transcripts = _transcripts(tmp_path)
    report = tmp_path / "report.md"

    def failed(text: str) -> str:
        # " pass " rather than "| pass |": the cells share their separators, so
        # the wider pattern only replaces every other one.
        return text.replace(" pass ", " fail ").replace(" accepted ", " rejected ")

    report.write_text(failed(_report(outline, drafts)), encoding="utf-8")
    result = validate_forced_review_report(
        report,
        expected_event_ids=EVENTS,
        forced_draft_dir=drafts,
        require_complete=True,
    )
    assert not result.passed, "a draft report of pure failures signed itself off"
    assert any("script_validation" in error and "'fail'" in error for error in result.errors), result.errors
    assert any("review_status" in error and "'rejected'" in error for error in result.errors), result.errors

    report.write_text(
        failed(_transcript_report(outline, drafts, transcripts)), encoding="utf-8"
    )
    result = validate_transcript_review_report(
        report,
        expected_event_ids=EVENTS,
        forced_draft_dir=drafts,
        transcript_dir=transcripts,
        require_complete=True,
    )
    assert not result.passed, "a transcript report of pure failures signed itself off"
    assert any("executor_run" in error and "'fail'" in error for error in result.errors), result.errors
    assert any("review_status" in error and "'rejected'" in error for error in result.errors), result.errors


def test_one_undecided_verdict_is_enough_to_block_a_complete_report(tmp_path: Path) -> None:
    """Not a "non-empty" check: a cell that states something other than the
    sign-off state blocks the gate however the metadata reads.

    `not_applicable` used to be `paired_event_parity`'s alone. That column is
    gone, and with it the exemption: there is now no
    judgment column a sign-off may leave unjudged.
    """
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    report = tmp_path / "report.md"
    kwargs = dict(
        expected_event_ids=EVENTS,
        forced_draft_dir=drafts,
        require_complete=True,
    )
    for cell in ("fail", "undecided", "not_applicable"):
        report.write_text(
            _report(outline, drafts).replace("| pass | pass | pass |", f"| {cell} | pass | pass |", 1),
            encoding="utf-8",
        )
        result = validate_forced_review_report(report, **kwargs)
        assert not result.passed, cell
        assert any("script_validation" in error for error in result.errors), cell

    # No column is exempt any more: the last judgment column, where the retired
    # parity column used to sit, refuses `not_applicable` like every other.
    report.write_text(
        _report(outline, drafts).replace(
            "| pass | pass | — | accepted |", "| pass | not_applicable | — | accepted |", 1
        ),
        encoding="utf-8",
    )
    result = validate_forced_review_report(report, **kwargs)
    assert not result.passed, "a sign-off still accepts `not_applicable` somewhere"
    assert any("repetition" in error for error in result.errors), result.errors

    report.write_text(_report(outline, drafts), encoding="utf-8")
    assert validate_forced_review_report(report, **kwargs).passed

    # And nothing above fires while the report is still in progress.
    report.write_text(
        _report(outline, drafts, status="in_progress").replace(
            "| pass | pass | pass |", "| fail | pass | pass |", 1
        ),
        encoding="utf-8",
    )
    assert not [
        error
        for error in validate_forced_review_report(
            report,
            expected_event_ids=EVENTS,
            forced_draft_dir=drafts,
        ).errors
        if "script_validation" in error
    ]


def test_the_sign_off_vocabulary_is_stated_in_both_skills() -> None:
    """The pairing for the rule above: the reviewer writing the report is told
    the vocabulary the validator enforces, in the same words."""
    from scripts.forced_review_report import ACCEPTED_REVIEW_STATUS, PASSING_VERDICT

    sentence = (
        f"every judgment cell reads `{PASSING_VERDICT}` and every `review_status` "
        f"reads `{ACCEPTED_REVIEW_STATUS}`"
    )
    for name in (
        ".agents/skills/mempa-forced-event-validator/SKILL.md",
        ".agents/skills/mempa-forced-event-transcript-validator/SKILL.md",
    ):
        text = " ".join(Path(name).read_text(encoding="utf-8").split())
        assert sentence in text, name


def test_the_draft_sign_off_has_no_not_applicable_exemption() -> None:
    """the forced cross-persona comparison is out.

    Removing `paired_event_parity` removes the only judgment column either half
    of the contract let a sign-off answer with `not_applicable`, so the code's
    exemption and the skill's sentence granting it have to go together -- a
    column-less exemption left behind would quietly widen to whichever column
    someone named next.
    """
    import scripts.forced_review_report as module

    assert "paired_event_parity" not in module.COVERAGE_COLUMNS
    assert not hasattr(module, "NOT_APPLICABLE_COLUMN")
    for column in module.COVERAGE_COLUMNS[4:]:
        if column == "finding_ids":
            continue
        expected = {"accepted"} if column == "review_status" else {"pass"}
        assert module._sign_off_states(column) == expected, column

    skill = " ".join(
        Path(".agents/skills/mempa-forced-event-validator/SKILL.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "paired_event_parity" not in skill
    assert "paired parity" not in skill
    assert "not_applicable" not in skill


def test_the_draft_skill_never_sends_the_reviewer_to_another_personas_corpus() -> None:
    """The one instruction in the skill that read another persona's drafts was
    the parity column's (`SKILL.md:16`). It is the column's entry condition and
    goes with it; no cross-persona pairing register replaces it.
    """
    skill = " ".join(
        Path(".agents/skills/mempa-forced-event-validator/SKILL.md")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "paired User A Forced drafts" not in skill
    assert "For a persona other than `user_a`" not in skill


def test_the_draft_manifest_carries_the_user_goal_column() -> None:
    """the user's goal and the completion condition are
    checked separately, so `goal_fidelity` is its own column and sits beside
    the condition column it was split from."""
    from scripts.forced_review_report import COVERAGE_COLUMNS

    assert "goal_fidelity" in COVERAGE_COLUMNS
    assert COVERAGE_COLUMNS.index("goal_fidelity") == COVERAGE_COLUMNS.index("completion_reachable") + 1


def test_the_transcript_manifest_columns_are_the_skill_contract() -> None:
    """The columns are the skill's, read off the skill, not kept in step by hand.

    The `executor_run` and `memory_projection` columns reached
    `SKILL.md:56` as a doc-only change and not the code, so a report written
    to the skill's own contract was rejected with "columns do not match the
    skill contract".
    """
    from scripts.forced_review_report import TRANSCRIPT_COVERAGE_COLUMNS, _table

    skill = Path(
        ".agents/skills/mempa-forced-event-transcript-validator/SKILL.md"
    ).read_text(encoding="utf-8")
    table = _table(skill, "Coverage Manifest")
    assert table is not None
    header, _ = table
    assert header == TRANSCRIPT_COVERAGE_COLUMNS


def test_the_draft_manifest_columns_are_the_skill_contract() -> None:
    """Same pairing for the draft-report skill: the entry binding reached both
    halves or neither."""
    from scripts.forced_review_report import COVERAGE_COLUMNS, _table

    skill = Path(".agents/skills/mempa-forced-event-validator/SKILL.md").read_text(
        encoding="utf-8"
    )
    table = _table(skill, "Coverage Manifest")
    assert table is not None
    header, _ = table
    assert header == COVERAGE_COLUMNS


def test_the_two_new_transcript_columns_hold_a_verdict_like_their_neighbours(
    tmp_path: Path,
) -> None:
    """Filled, and one final state: the rule the judgment columns already carry."""
    outline = _outline(tmp_path)
    drafts = _drafts(tmp_path)
    transcripts = _transcripts(tmp_path)
    report = tmp_path / "report.md"
    kwargs = dict(
        expected_event_ids=EVENTS,
        forced_draft_dir=drafts,
        transcript_dir=transcripts,
        require_complete=True,
    )
    complete = _transcript_report(outline, drafts, transcripts)
    report.write_text(complete, encoding="utf-8")
    assert validate_transcript_review_report(report, **kwargs).passed

    # executor_run is the sixth column; memory_projection the eleventh.
    for column, cells, replacement in (
        ("executor_run", "| pass | pass | pass |", "| pass |  | pass |"),
        ("memory_projection", "| pass | pass | — |", "| pass |  | — |"),
    ):
        report.write_text(complete.replace(cells, replacement, 1), encoding="utf-8")
        assert any(
            "has an unfilled judgment" in error
            for error in validate_transcript_review_report(report, **kwargs).errors
        ), column
    for column, cells, replacement in (
        ("executor_run", "| pass | pass | pass |", "| pass | fail -> pass | pass |"),
        ("memory_projection", "| pass | pass | — |", "| pass | fail → pass | — |"),
    ):
        report.write_text(complete.replace(cells, replacement, 1), encoding="utf-8")
        assert any(
            column in error and "verdict_cell_not_final" in error
            for error in validate_transcript_review_report(report, **kwargs).errors
        ), column
