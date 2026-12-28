"""Validate the durable report produced by the probe-draft validator skill."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


COVERAGE_COLUMNS = (
    "probe_id",
    "cell",
    "draft_sha256",
    "machine",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "finding_ids",
    "review_status",
)
AUTO_FIXED_COLUMNS = (
    "finding_id",
    "probe_ids",
    "issue",
    "disposition",
    "actual_change",
    "verification",
)
NEEDS_DECISION_COLUMNS = (
    "finding_id",
    "probe_ids",
    "evidence",
    "impact",
    "options",
    "recommended_option",
    "user_decision",
    "verification",
)
# Coverage columns holding a release judgment; a complete report needs `pass` in each.
# `machine` (3) and C1..C12 (4..15); `draft_sha256` (2) is a digest, not a verdict.
VERDICT_COLUMN_INDICES = tuple(range(3, 16))
FINDING_IDS_INDEX = COVERAGE_COLUMNS.index("finding_ids")
REVIEW_STATUS_INDEX = COVERAGE_COLUMNS.index("review_status")
# Any arrow in a verdict cell. `_verdict` used to read
# `fail -> pass` as `pass`, so a recorded transition satisfied the complete-report
# gate; a verdict cell states one final state and the history goes in the tables.
ARROW_RE = re.compile(r"→|->")
# Row-level release verdicts that count as released, as written by the review skill
# and by the reports under Authoring/probe/validation/.
# `parked` = no draft yet, the author item that parks it named in `finding_ids`.
RELEASABLE_REVIEW_STATUSES = frozenset({"accepted", "parked"})


@dataclass(frozen=True)
class ProbeReviewReportValidation:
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


def _finding_ids(cell: str) -> list[str]:
    parts = re.split(r"[,;]", re.sub(r"[*_`]", "", cell))
    return [part for part in (piece.strip() for piece in parts) if _filled(part)]


def _filled(cell: str) -> bool:
    return bool(re.sub(r"[*_`\s—–-]", "", cell))


def _resolved_finding_ids(
    parsed: dict[str, tuple[tuple[str, ...], list[tuple[str, ...]]]]
) -> set[str]:
    """Finding ids the report itself accounts for: auto-fixed, or decided and verified."""
    resolved: set[str] = set()
    auto_fixed = parsed.get("Auto-fixed / Accepted")
    if auto_fixed is not None:
        resolved.update(row[0].strip() for row in auto_fixed[1] if row and row[0].strip())
    needs_decision = parsed.get("Needs Decision")
    if needs_decision is not None:
        resolved.update(
            row[0].strip()
            for row in needs_decision[1]
            if len(row) == len(NEEDS_DECISION_COLUMNS) and _filled(row[6]) and _filled(row[7])
        )
    return resolved


def validate_probe_review_report(
    path: Path,
    *,
    expected_probe_ids: set[str],
    require_complete: bool = False,
) -> ProbeReviewReportValidation:
    """Check report shape and, optionally, the promotion-complete invariants."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return ProbeReviewReportValidation([str(exc)], None)
    metadata = _yaml_metadata(text)
    if metadata is None:
        return ProbeReviewReportValidation(["report requires YAML metadata at the top"], None)
    errors: list[str] = []
    status = metadata.get("status")
    if status not in {"in_progress", "needs_decision", "complete", "blocked"}:
        errors.append("metadata.status is invalid")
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
        if len(rows) != len(expected_probe_ids):
            errors.append(f"coverage has {len(rows)} rows, expected {len(expected_probe_ids)}")
        if len(ids) != len(set(ids)):
            errors.append("coverage probe ids must be unique")
        if set(ids) != expected_probe_ids:
            errors.append("coverage probe ids do not match the expected probe deck")
        for row in rows:
            if len(row) != len(COVERAGE_COLUMNS):
                errors.append("coverage row has the wrong number of columns")
                continue
            if any(not row[index].strip() for index in (2, *VERDICT_COLUMN_INDICES, REVIEW_STATUS_INDEX)):
                errors.append(f"coverage {row[0] or '<missing>'} has an unfilled judgment")
            for index in (*VERDICT_COLUMN_INDICES, REVIEW_STATUS_INDEX):
                if ARROW_RE.search(row[index]):
                    errors.append(
                        f"coverage {row[0] or '<missing>'} {COVERAGE_COLUMNS[index]} "
                        f"{row[index]!r} is verdict_cell_not_final; a verdict cell states "
                        "one final state, and the transition belongs in the "
                        "Auto-fixed / Accepted or Needs Decision table"
                    )
        expected_coverage = f"{len(expected_probe_ids)}/{len(expected_probe_ids)}"
        if metadata.get("coverage") != expected_coverage:
            errors.append(f"metadata.coverage must be {expected_coverage!r}")

    if require_complete:
        if status != "complete":
            errors.append("report is not complete")
        if metadata.get("unresolved_findings") != 0:
            errors.append("complete report requires unresolved_findings=0")
        if coverage is not None:
            resolved = _resolved_finding_ids(parsed)
            for row in coverage[1]:
                if len(row) != len(COVERAGE_COLUMNS):
                    continue
                session = row[0] or "<missing>"
                if _verdict(row[REVIEW_STATUS_INDEX]) not in RELEASABLE_REVIEW_STATUSES:
                    errors.append(
                        f"coverage {session} review_status {row[REVIEW_STATUS_INDEX]!r} is not releasable"
                    )
                for index in VERDICT_COLUMN_INDICES:
                    if _verdict(row[REVIEW_STATUS_INDEX]) == "parked":
                        break
                    if _verdict(row[index]) != "pass":
                        errors.append(
                            f"coverage {session} {COVERAGE_COLUMNS[index]} {row[index]!r} did not pass"
                        )
                unaccounted = [item for item in _finding_ids(row[FINDING_IDS_INDEX]) if item not in resolved]
                if unaccounted and metadata.get("unresolved_findings") == 0:
                    errors.append(
                        f"coverage {session} lists findings {', '.join(unaccounted)} that no "
                        "report table resolves, but unresolved_findings=0"
                    )
    return ProbeReviewReportValidation(errors, metadata)
