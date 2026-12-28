"""Validate the durable report produced by the normal semantic-review skill."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


COVERAGE_COLUMNS = (
    "session_id",
    "target_cell",
    "deterministic",
    "main_goal",
    "phase_meaning",
    "story_premise",
    "completion_reachable",
    "preference_probe",
    "finding_ids",
    "review_status",
)
AUTO_FIXED_COLUMNS = (
    "finding_id",
    "session_ids",
    "issue",
    "disposition",
    "actual_change",
    "verification",
)
NEEDS_DECISION_COLUMNS = (
    "finding_id",
    "session_ids",
    "evidence",
    "impact",
    "options",
    "recommended_option",
    "user_decision",
    "verification",
)
# Coverage columns holding a release judgment; a complete report needs `pass` in each.
VERDICT_COLUMN_INDICES = tuple(range(2, 8))
# Any arrow in a verdict cell. `_verdict` used to read
# `fail -> pass` as `pass`, so a recorded transition satisfied the complete-report
# gate; a verdict cell states one final state and the history goes in the tables.
ARROW_RE = re.compile(r"→|->")
# Row-level release verdicts that count as released, as written by the review skill
# and by the reports under Authoring/sessions/normal/validation/.
RELEASABLE_REVIEW_STATUSES = frozenset({"accepted", "pass", "released", "releasable"})


@dataclass(frozen=True)
class NormalReviewReportValidation:
    errors: list[str]
    metadata: dict[str, Any] | None

    @property
    def passed(self) -> bool:
        return not self.errors


def _yaml_metadata(text: str) -> dict[str, Any] | None:
    frontmatter = re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    fenced = re.match(r"\A```yaml\s*\n(.*?)\n```\s*\n", text, re.DOTALL)
    match = frontmatter or fenced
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

    header = row(lines[0])
    return header, [row(line) for line in lines[2:]]


def _verdict(cell: str) -> str:
    """First word of a table verdict, with emphasis stripped.

    A transition (``fail -> pass``) is not reduced to its last state any more:
    an arrow in a verdict cell is `verdict_cell_not_final` below.
    """
    text = re.sub(r"[*_`]", "", cell).strip().casefold()
    return re.split(r"[\s(]", text, maxsplit=1)[0]


def _finding_id(written: str) -> str:
    """One finding id, reduced to the identifier itself.

    Both sides of the finding-id check below go through this, because they are
    compared against each other and were normalised differently: the coverage
    side stripped ``*``, ``_`` and backticks everywhere -- *inner* underscores
    included, so `SWEEP2-acc_086-1` was compared as `SWEEP2-acc086-1`, a string
    that exists in no report -- while the resolving side only stripped
    whitespace. The two sets could therefore never intersect for any id with an
    underscore in it, and a complete report was rejected for a finding it had in
    fact resolved.

    Emphasis and code markup come off: 34 rows of the committed corpus write the
    resolving id in backticks and no coverage cell does, so keeping the
    underscores alone would still not have made those 34 meet their coverage
    side. A leading or trailing ``_`` comes off; an inner one stays, being part
    of the id. Only the first whitespace-delimited token is kept, so an
    annotated cell (`NE-402 closed`, `NE-104 (accepted)`) reduces to the id it
    annotates.

    Deliberately *not* casefolded, and deliberately not `_verdict`/`_norm`,
    whose casefold serves verdict words (`Pass`/`pass`): a finding id is an
    identifier, and two spellings of one id are a defect in the report rather
    than something the validator quietly absorbs.
    """
    text = re.sub(r"[*`]", "", written).strip()
    return re.split(r"\s", text, maxsplit=1)[0].strip("_")


def _finding_ids(cell: str) -> list[tuple[str, str]]:
    """``(as written, id)`` for every finding one coverage cell lists.

    The written form is carried along so the completion error can quote the cell
    as the report has it: printing the cleaned value pointed the reader at a
    string that appeared neither in the report nor anywhere in the corpus, which
    is what made this defect expensive to find.
    """
    ids: list[tuple[str, str]] = []
    for piece in re.split(r"[,;]", cell):
        written = piece.strip()
        if _filled(written):
            ids.append((written, _finding_id(written)))
    return ids


def _filled(cell: str) -> bool:
    return bool(re.sub(r"[*_`\s—–-]", "", cell))


def _resolved_finding_ids(
    parsed: dict[str, tuple[tuple[str, ...], list[tuple[str, ...]]]]
) -> set[str]:
    """Finding ids the report itself accounts for: auto-fixed, or decided and verified."""
    resolved: set[str] = set()
    auto_fixed = parsed.get("Auto-fixed / Accepted")
    if auto_fixed is not None:
        resolved.update(_finding_id(row[0]) for row in auto_fixed[1] if row and row[0].strip())
    needs_decision = parsed.get("Needs Decision")
    if needs_decision is not None:
        resolved.update(
            _finding_id(row[0])
            for row in needs_decision[1]
            if len(row) == len(NEEDS_DECISION_COLUMNS) and _filled(row[6]) and _filled(row[7])
        )
    return resolved


def validate_normal_review_report(
    path: Path,
    *,
    expected_session_ids: set[str],
    require_complete: bool = False,
) -> NormalReviewReportValidation:
    """Check report shape and, optionally, the promotion-complete invariants."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return NormalReviewReportValidation([str(exc)], None)
    metadata = _yaml_metadata(text)
    if metadata is None:
        return NormalReviewReportValidation(["report requires YAML metadata at the top"], None)
    errors: list[str] = []
    status = metadata.get("status")
    if status not in {"in_progress", "needs_decision", "complete", "blocked"}:
        errors.append("metadata.status is invalid")
    for field in ("normal_deterministic_ready", "normal_authoring_reserve_satisfied"):
        if not isinstance(metadata.get(field), bool):
            errors.append(f"metadata.{field} must be boolean")
    # no cap on owner consultations. A
    # review pauses for the author as many times as it has findings that need one;
    # the count is a record, not a budget.
    if not isinstance(metadata.get("decision_pause_count"), int) or metadata.get("decision_pause_count", -1) < 0:
        errors.append("metadata.decision_pause_count must be a non-negative integer")
    if not isinstance(metadata.get("unresolved_findings"), int) or metadata.get("unresolved_findings", -1) < 0:
        errors.append("metadata.unresolved_findings must be a nonnegative integer")

    tables = (
        ("Coverage Manifest", COVERAGE_COLUMNS),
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
        ids = [row[0] for row in rows if len(row) == len(COVERAGE_COLUMNS)]
        if len(rows) != len(expected_session_ids):
            errors.append(f"coverage has {len(rows)} rows, expected {len(expected_session_ids)}")
        if len(ids) != len(set(ids)):
            errors.append("coverage session ids must be unique")
        if set(ids) != expected_session_ids:
            errors.append("coverage session ids do not match the expected normal corpus")
        for row in rows:
            if len(row) != len(COVERAGE_COLUMNS):
                errors.append("coverage row has the wrong number of columns")
                continue
            if any(not row[index].strip() for index in (2, 3, 4, 5, 6, 7, 9)):
                errors.append(f"coverage {row[0] or '<missing>'} has an unfilled judgment")
            for index in (*VERDICT_COLUMN_INDICES, 9):
                if ARROW_RE.search(row[index]):
                    errors.append(
                        f"coverage {row[0] or '<missing>'} {COVERAGE_COLUMNS[index]} "
                        f"{row[index]!r} is verdict_cell_not_final; a verdict cell states "
                        "one final state, and the transition belongs in the "
                        "Auto-fixed / Accepted or Needs Decision table"
                    )
        expected_coverage = f"{len(expected_session_ids)}/{len(expected_session_ids)}"
        if metadata.get("coverage") != expected_coverage:
            errors.append(f"metadata.coverage must be {expected_coverage!r}")

    if require_complete:
        if status != "complete":
            errors.append("report is not complete")
        for field in ("normal_deterministic_ready", "normal_authoring_reserve_satisfied"):
            if metadata.get(field) is not True:
                errors.append(f"complete report requires metadata.{field}=true")
        if metadata.get("unresolved_findings") != 0:
            errors.append("complete report requires unresolved_findings=0")
        if coverage is not None:
            resolved = _resolved_finding_ids(parsed)
            for row in coverage[1]:
                if len(row) != len(COVERAGE_COLUMNS):
                    continue
                session = row[0] or "<missing>"
                if _verdict(row[9]) not in RELEASABLE_REVIEW_STATUSES:
                    errors.append(
                        f"coverage {session} review_status {row[9]!r} is not releasable"
                    )
                for index in VERDICT_COLUMN_INDICES:
                    if _verdict(row[index]) != "pass":
                        errors.append(
                            f"coverage {session} {COVERAGE_COLUMNS[index]} {row[index]!r} did not pass"
                        )
                unaccounted = [
                    written for written, item in _finding_ids(row[8])
                    if item not in resolved
                ]
                if unaccounted and metadata.get("unresolved_findings") == 0:
                    errors.append(
                        f"coverage {session} lists findings {', '.join(unaccounted)} that no "
                        "report table resolves, but unresolved_findings=0"
                    )
    return NormalReviewReportValidation(errors, metadata)
