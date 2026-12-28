"""Validate the durable reports produced by the forced semantic-review skills:
one for the five Forced Event Drafts, one for their five transcripts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


#: The Outline-entry digest column, in both report formats. It sits with the
#: file digests, before the first judgment; the digest columns are a record of
#: what was reviewed and are not compared with the files.
OUTLINE_ENTRY_COLUMN = "outline_entry_sha256"

COVERAGE_COLUMNS = (
    "event_id",
    "target_cell",
    "draft_sha256",
    OUTLINE_ENTRY_COLUMN,
    "script_validation",
    "pre_setting_fidelity",
    "causality",
    "consequence",
    "user_boundary",
    "task_invariance",
    "completion_reachable",
    # the user's goal and the completion
    # condition are checked separately. They are written by different Outline
    # passes and can diverge -- a draft can promise two things, deliver one,
    # and satisfy a condition that only ever described the one.
    "goal_fidelity",
    "persona_fit",
    "opening_fidelity",
    "repetition",
    "finding_ids",
    "review_status",
)
TRANSCRIPT_COVERAGE_COLUMNS = (
    "event_id",
    "transcript_sha256",
    "draft_sha256",
    OUTLINE_ENTRY_COLUMN,
    "script_validation",
    # The skill's own header row, `SKILL.md:56`: `executor_run` records the
    # real `ForcedEventExecutor` run the skill requires before it may review a
    # transcript at all, and `memory_projection` is the fifth semantic
    # question. Both are verdict columns like their neighbours -- filled, one
    # final state, no arrow.
    "executor_run",
    "draft_realized",
    "world_fact_fidelity",
    "persona_voice",
    "no_leak",
    "memory_projection",
    "finding_ids",
    "review_status",
)
AUTO_FIXED_COLUMNS = (
    "finding_id", "event_ids", "issue", "disposition", "actual_change", "verification",
)
NEEDS_DECISION_COLUMNS = (
    "finding_id", "event_ids", "evidence", "impact", "options", "recommended_option",
    "user_decision", "verification",
)


@dataclass(frozen=True)
class ForcedReviewReportValidation:
    errors: list[str]
    metadata: dict[str, Any] | None

    @property
    def passed(self) -> bool:
        return not self.errors


def _yaml_metadata(text: str) -> dict[str, Any] | None:
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if match is None:
        return None
    data = yaml.safe_load(match.group(1))
    return data if isinstance(data, dict) else None


def _table(text: str, heading: str) -> tuple[tuple[str, ...], list[tuple[str, ...]]] | None:
    match = re.search(rf"^## {re.escape(heading)}\s*$\n((?:\|.*\n)+)", text, re.MULTILINE)
    if match is None:
        return None
    lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    def row(line: str) -> tuple[str, ...]:
        return tuple(part.strip() for part in line.strip("|").split("|"))

    return row(lines[0]), [row(line) for line in lines[2:]]


def forced_draft_source_acc_num(draft_path: Path) -> int:
    """The Outline acc a forced draft was generated from, read off the draft.

    The evolving set is per-persona: the ladder is the same six slots for every
    persona, of which each retires one (User A retires acc 90, User B acc 60),
    so a ladder position does not name an acc every persona holds. The draft
    names its own acc in `event_meta.source_acc_num`, the field
    `harness/gate.py` and `harness/forced_event_schema.py` already resolve an
    event's Outline entry through, and that is the only answer that is right
    for every persona.
    """
    draft = yaml.safe_load(draft_path.read_text(encoding="utf-8"))
    event_meta = draft.get("event_meta") if isinstance(draft, dict) else None
    acc_num = event_meta.get("source_acc_num") if isinstance(event_meta, dict) else None
    if type(acc_num) is not int or acc_num <= 0:
        raise ValueError(
            "the forced draft does not name its Outline acc in "
            f"event_meta.source_acc_num: path={draft_path} value={acc_num!r}"
        )
    return acc_num


def outline_entry_sha256(outline_path: Path, draft_path: Path) -> str:
    """The digest of one forced event's own Outline entry, for the record.

    Which acc that is comes from the row's own draft
    (`forced_draft_source_acc_num`), and the entry has to be the persona's
    evolving event. The serialization is canonical -- sorted keys over the
    parsed entry -- so a reformat or a comment does not move it. The report
    validators above do not compare it with anything.
    """
    acc_num = forced_draft_source_acc_num(draft_path)
    outline = yaml.safe_load(outline_path.read_text(encoding="utf-8")) or {}
    matches = [
        entry
        for entry in (outline.get("sessions") or [])
        if isinstance(entry, dict)
        and (entry.get("identity") or {}).get("acc_num") == acc_num
    ]
    if len(matches) != 1:
        raise ValueError(
            f"the Outline must hold exactly one acc_{acc_num:03d} for "
            f"draft={draft_path}: found {len(matches)} in {outline_path}"
        )
    session_type = (matches[0].get("identity") or {}).get("session_type")
    if session_type != "evolving_event":
        raise ValueError(
            f"acc_{acc_num:03d} is not an evolving event, so it is not "
            f"draft={draft_path}'s entry: session_type={session_type!r} in "
            f"{outline_path}"
        )
    return hashlib.sha256(
        json.dumps(matches[0], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


# Any arrow in a verdict cell. A cell reading
# `fail -> pass` is a recorded transition, not a state; the report's gate asks
# what the row IS, and the history belongs in the Auto-fixed / Needs Decision
# tables. `scripts/normal_review_report.py` carries the same rule.
ARROW_RE = re.compile(r"→|->")

#: What a judgment cell says in a report that is a sign-off. Both skills mark a
#: report `complete` only when the corpus passed. A filled, arrow-free cell
#: reading `fail` is not that, so `require_complete` reads the state and not
#: only the shape.
PASSING_VERDICT = "pass"
ACCEPTED_REVIEW_STATUS = "accepted"


# this version compares memory systems over one
# shared set of four personas, not personas against each other, so the forced
# cross-persona comparison is out. `paired_event_parity` was the one judgment
# column either skill let a sign-off answer `not_applicable` -- there is now no
# such column, and no exemption looking for one.
def _sign_off_states(column: str) -> set[str]:
    if column == "review_status":
        return {ACCEPTED_REVIEW_STATUS}
    return {PASSING_VERDICT}


def _verdict_indices(coverage_columns: tuple[str, ...], first_judgment: int) -> list[int]:
    """The judgment columns that hold a verdict: everything after the digests
    except `finding_ids`, which lists ids rather than a state."""
    return [
        index
        for index in range(first_judgment, len(coverage_columns))
        if coverage_columns[index] != "finding_ids"
    ]


def validate_forced_review_report(
    path: Path,
    *,
    expected_event_ids: set[str],
    forced_draft_dir: Path,
    require_complete: bool = False,
) -> ForcedReviewReportValidation:
    """Validate one full-persona Forced semantic-review report."""
    return _validate_report(
        path,
        coverage_columns=COVERAGE_COLUMNS,
        expected_event_ids=expected_event_ids,
        artifacts={2: (forced_draft_dir, "{event_id}.yaml", "draft")},
        require_complete=require_complete,
    )


def validate_transcript_review_report(
    path: Path,
    *,
    expected_event_ids: set[str],
    forced_draft_dir: Path,
    transcript_dir: Path,
    require_complete: bool = False,
) -> ForcedReviewReportValidation:
    """Validate one full-persona transcript review report. Each row names a
    transcript and the event draft it was generated from, and both must exist."""
    return _validate_report(
        path,
        coverage_columns=TRANSCRIPT_COVERAGE_COLUMNS,
        expected_event_ids=expected_event_ids,
        artifacts={
            1: (transcript_dir, "{event_id}/transcript.yaml", "transcript"),
            2: (forced_draft_dir, "{event_id}.yaml", "draft"),
        },
        require_complete=require_complete,
    )


def _validate_report(
    path: Path,
    *,
    coverage_columns: tuple[str, ...],
    expected_event_ids: set[str],
    artifacts: dict[int, tuple[Path, str, str]],
    require_complete: bool,
) -> ForcedReviewReportValidation:
    """Shared body. ``artifacts`` maps a coverage column index to the directory,
    file pattern, and label of the artifact whose sha256 that column records;
    every column after the last digest column must hold a judgment."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return ForcedReviewReportValidation([str(exc)], None)
    metadata = _yaml_metadata(text)
    if metadata is None:
        return ForcedReviewReportValidation(["report requires YAML metadata at the top"], None)

    errors: list[str] = []
    if metadata.get("status") not in {"in_progress", "needs_decision", "complete", "blocked"}:
        errors.append("metadata.status is invalid")
    if not isinstance(metadata.get("coverage"), str):
        errors.append("metadata.coverage must be a string")
    # no cap on owner consultations. A
    # review pauses for the author as many times as it has findings that need one;
    # the count is a record, not a budget.
    if not isinstance(metadata.get("decision_pause_count"), int) or metadata.get("decision_pause_count", -1) < 0:
        errors.append("metadata.decision_pause_count must be a non-negative integer")
    if not isinstance(metadata.get("unresolved_findings"), int) or metadata.get("unresolved_findings", -1) < 0:
        errors.append("metadata.unresolved_findings must be a nonnegative integer")

    tables = (
        ("Coverage Manifest", coverage_columns),
        ("Auto-fixed / Accepted", AUTO_FIXED_COLUMNS),
        ("Needs Decision", NEEDS_DECISION_COLUMNS),
    )
    parsed: dict[str, tuple[tuple[str, ...], list[tuple[str, ...]]]] = {}
    for heading, columns in tables:
        table = _table(text, heading)
        if table is None:
            errors.append(f"missing {heading} table")
            continue
        header, rows = table
        if header != columns:
            errors.append(f"{heading} columns do not match the skill contract")
        parsed[heading] = (header, rows)

    coverage = parsed.get("Coverage Manifest")
    if coverage is not None:
        _, rows = coverage
        ids = [row[0] for row in rows if len(row) == len(coverage_columns)]
        if len(rows) != len(expected_event_ids):
            errors.append(f"coverage has {len(rows)} rows, expected {len(expected_event_ids)}")
        if len(ids) != len(set(ids)):
            errors.append("coverage event ids must be unique")
        if set(ids) != expected_event_ids:
            errors.append("coverage event ids do not match the expected forced corpus")
        entry_index = coverage_columns.index(OUTLINE_ENTRY_COLUMN)
        first_judgment = max(max(artifacts), entry_index) + 1
        for row in rows:
            if len(row) != len(coverage_columns):
                errors.append("coverage row has the wrong number of columns")
                continue
            if any(not row[index].strip() for index in range(first_judgment, len(coverage_columns))):
                errors.append(f"coverage {row[0] or '<missing>'} has an unfilled judgment")
                continue
            for index in _verdict_indices(coverage_columns, first_judgment):
                if ARROW_RE.search(row[index]):
                    errors.append(
                        f"coverage {row[0] or '<missing>'} {coverage_columns[index]} "
                        f"{row[index]!r} is verdict_cell_not_final; a verdict cell states "
                        "one final state, and the transition belongs in the "
                        "Auto-fixed / Accepted or Needs Decision table"
                    )
                    continue
                states = _sign_off_states(coverage_columns[index])
                if require_complete and row[index].strip() not in states:
                    errors.append(
                        f"coverage {row[0] or '<missing>'} {coverage_columns[index]} "
                        f"{row[index].strip()!r} is verdict_not_signed_off; a complete "
                        "report is a sign-off, so this cell reads "
                        + " or ".join(repr(state) for state in sorted(states))
                    )
            for directory, pattern, label in artifacts.values():
                artifact = directory / pattern.format(event_id=row[0])
                if not artifact.is_file():
                    errors.append(f"coverage {row[0]} {label} is unavailable: {artifact}")
        expected_coverage = f"{len(expected_event_ids)}/{len(expected_event_ids)}"
        if metadata.get("coverage") != expected_coverage:
            errors.append(f"metadata.coverage must be {expected_coverage!r}")

    if require_complete:
        if metadata.get("status") != "complete":
            errors.append("report is not complete")
        if metadata.get("unresolved_findings") != 0:
            errors.append("complete report requires unresolved_findings=0")
    return ForcedReviewReportValidation(errors, metadata)
