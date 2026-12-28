#!/usr/bin/env python3
"""Validate full-persona normal-session and forced-event corpus metrics."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from scripts.session_authoring_schema import (
    FORCED_EVENT_ID_BY_ACC,
    ForcedEventDraft,
    NormalSessionDraft,
)
from scripts.generate_normal_session import _load_yaml
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.outline_schema import CompactOutline
from scripts.preference_operational import DEFAULT_OPERATIONAL_PATH
from scripts.validate_forced_event import validate_forced_event
from scripts.validate_normal_event import validate_normal_event


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
HARD_MINIMUMS = {
    "state_change_session_count": 45,
    "two_tool_session_count": 75,
}
#: the five-session authoring reserve over
#: `state_change_session_count` is cancelled — its hard minimum 45 IS the
#: authoring target. Every other metric keeps the reserve it had.
AUTHORING_RESERVE = {
    "state_change_session_count": 0,
    "two_tool_session_count": 5,
}


@dataclass(frozen=True)
class CorpusMetricRecord:
    event_id: str
    event_kind: Literal["normal", "forced"]
    meaningful_exchange_count: int
    atomic_step_count: int
    dependent_atomic_step_count: int
    tool_call_count: int
    dependent_tool_call_count: int
    state_change_count: int
    single_step_informational: bool
    assistance_emergence_pattern: str
    primary_change_mechanism: str | None
    opening_fingerprint: str


@dataclass(frozen=True)
class CorpusValidation:
    errors: list[str]
    summary: dict[str, Any]
    judge_findings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


def _fingerprint(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def validate_corpus_records(
    records: list[CorpusMetricRecord],
    *,
    expected_normal: int = 94,
    expected_forced: int = 5,
) -> CorpusValidation:
    errors: list[str] = []
    normal = [item for item in records if item.event_kind == "normal"]
    forced = [item for item in records if item.event_kind == "forced"]
    if len(normal) != expected_normal:
        errors.append(f"normal session count must be {expected_normal}, got {len(normal)}")
    if len(forced) != expected_forced:
        errors.append(f"forced event count must be {expected_forced}, got {len(forced)}")
    if len({item.event_id for item in records}) != len(records):
        errors.append("event ids must be unique across the corpus")

    dependent_tasks = sum(item.dependent_atomic_step_count >= 2 for item in normal)
    state_changes = sum(item.state_change_count > 0 for item in normal)
    single_info = sum(item.single_step_informational for item in normal)
    two_tools = sum(item.tool_call_count >= 2 for item in normal)
    three_tools = sum(item.tool_call_count >= 3 for item in normal)
    dependent_tools = sum(item.dependent_tool_call_count > 0 for item in normal)
    thresholds = {
        "dependent_task_count": (dependent_tasks, 60, "min"),
        "state_change_session_count": (state_changes, HARD_MINIMUMS["state_change_session_count"], "min"),
        "single_step_informational_count": (single_info, 25, "max"),
        "two_tool_session_count": (two_tools, HARD_MINIMUMS["two_tool_session_count"], "min"),
        "three_tool_session_count": (three_tools, 55, "min"),
        "dependent_tool_session_count": (dependent_tools, 60, "min"),
    }
    for name, (observed, boundary, direction) in thresholds.items():
        failed = observed < boundary if direction == "min" else observed > boundary
        if failed:
            comparator = "at least" if direction == "min" else "at most"
            errors.append(f"{name} must be {comparator} {boundary}, got {observed}")

    normal_patterns = Counter(item.assistance_emergence_pattern for item in normal)
    if normal:
        # Uniform rule (user-set, 2026-09-01): every assistance pattern stays
        # within ceil(N/6) — the generation driver deals patterns from an
        # exact deck, so any excess here means hand-edited or stale sessions.
        cap = -(-len(normal) // 6)
        for pattern, observed in sorted(normal_patterns.items()):
            if observed > cap:
                errors.append(
                    f"normal {pattern} exceeds the uniform cap "
                    f"ceil(N/6)={cap}, got {observed}"
                )

    forced_patterns = Counter(item.assistance_emergence_pattern for item in forced)
    if forced:
        required_types = min(3, len(forced))
        if len(forced_patterns) < required_types:
            errors.append(
                f"forced events must cover at least {required_types} assistance patterns"
            )
        if max(forced_patterns.values()) > 2:
            errors.append("one forced assistance pattern appears more than twice")
    mechanisms = Counter(
        item.primary_change_mechanism
        for item in forced
        if item.primary_change_mechanism is not None
    )
    if forced:
        required_mechanisms = min(3, len(forced))
        if len(mechanisms) < required_mechanisms:
            errors.append(
                f"forced events must cover at least {required_mechanisms} primary mechanisms"
            )
        if mechanisms and max(mechanisms.values()) > 2:
            errors.append("one forced primary mechanism appears more than twice")

    for kind, subset in (("normal", normal), ("forced", forced)):
        fingerprints = Counter(
            item.opening_fingerprint for item in subset if item.opening_fingerprint
        )
        repeated = sorted(value for value, count in fingerprints.items() if count > 2)
        if repeated:
            errors.append(
                f"{kind} events repeat an opening template more than twice: {repeated[:3]}"
            )

    summary = {
        "event_count": len(records),
        "normal_count": len(normal),
        "forced_count": len(forced),
        **{name: observed for name, (observed, _, _) in thresholds.items()},
        "normal_assistance_patterns": dict(sorted(normal_patterns.items())),
        "forced_assistance_patterns": dict(sorted(forced_patterns.items())),
        "forced_primary_mechanisms": dict(sorted(mechanisms.items())),
    }
    return CorpusValidation(errors, summary)


def normal_progress(
    records: list[CorpusMetricRecord], *, expected_normal: int, remaining_normal: int
) -> dict[str, dict[str, int | str]]:
    """Report whether the two fragile corpus minimums remain achievable.

    A remaining session can contribute at most one to either count.  This is a
    planning gate only; it never asks a generator to add unrelated work.
    """
    normal = [item for item in records if item.event_kind == "normal"]
    observed = {
        "state_change_session_count": sum(item.state_change_count > 0 for item in normal),
        "two_tool_session_count": sum(item.tool_call_count >= 2 for item in normal),
    }
    summary: dict[str, dict[str, int | str]] = {}
    for name, value in observed.items():
        hard = HARD_MINIMUMS[name]
        target = hard + AUTHORING_RESERVE[name]
        maximum = value + remaining_normal
        required = max(0, target - value)
        status = "achieved" if value >= target else "reachable" if maximum >= target else "unreachable"
        summary[name] = {
            "observed": value,
            "hard_boundary": hard,
            "authoring_target": target,
            "remaining_normal": remaining_normal,
            "maximum_possible": maximum,
            "required_from_remaining": required,
            "status": status,
        }
    return summary


def normal_authoring_reserve_satisfied(records: list[CorpusMetricRecord]) -> bool:
    progress = normal_progress(records, expected_normal=len(records), remaining_normal=0)
    return all(item["status"] == "achieved" for item in progress.values())


def _normal_record(session: NormalSessionDraft, metrics: Any) -> CorpusMetricRecord:
    first = session.beats[0] if session.beats else None
    return CorpusMetricRecord(
        event_id=session.meta.session_id,
        event_kind="normal",
        meaningful_exchange_count=metrics.meaningful_exchange_count,
        atomic_step_count=metrics.atomic_step_count,
        dependent_atomic_step_count=metrics.dependent_atomic_step_count,
        tool_call_count=metrics.tool_call_count,
        dependent_tool_call_count=metrics.dependent_tool_call_count,
        state_change_count=metrics.state_change_count,
        single_step_informational=metrics.single_step_informational,
        assistance_emergence_pattern=metrics.assistance_emergence_pattern,
        primary_change_mechanism=None,
        opening_fingerprint=_fingerprint(first.user_instruction if first else ""),
    )


def _forced_record(event: ForcedEventDraft, metrics: Any) -> CorpusMetricRecord:
    first = event.simulation.beats[0]
    return CorpusMetricRecord(
        event_id=event.event_meta.event_id,
        event_kind="forced",
        meaningful_exchange_count=metrics.meaningful_exchange_count,
        atomic_step_count=metrics.atomic_step_count,
        dependent_atomic_step_count=metrics.dependent_atomic_step_count,
        tool_call_count=metrics.tool_call_count,
        dependent_tool_call_count=metrics.dependent_tool_call_count,
        state_change_count=metrics.state_change_count,
        single_step_informational=metrics.single_step_informational,
        assistance_emergence_pattern=metrics.assistance_emergence_pattern,
        primary_change_mechanism=metrics.primary_change_mechanism,
        opening_fingerprint=_fingerprint(first.user_instruction),
    )


def validate_event_corpus(
    *,
    persona: str,
    outline_path: Path,
    normal_dir: Path,
    forced_dir: Path,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
) -> CorpusValidation:
    outline_data = _load_yaml(outline_path)
    outline = CompactOutline.model_validate(outline_data)
    preferences = load_preference_matrix_yaml(
        PERSONAS_DIR / f"{persona}_preferences.yaml"
    )
    errors: list[str] = []
    records: list[CorpusMetricRecord] = []
    judge_findings: list[str] = []
    normal_count = 0
    forced_count = 0
    for entry in outline.sessions:
        if entry.identity.session_type == "evolving_event":
            forced_count += 1
            event_id = FORCED_EVENT_ID_BY_ACC[entry.acc_num]
            path = forced_dir / f"{event_id}.yaml"
            if not path.is_file():
                errors.append(f"missing forced event: {path}")
                continue
            data = _load_yaml(path)
            result = validate_forced_event(
                data,
                outline_data=outline_data,
                outline_path=outline_path,
                preferences=preferences,
                persona=persona,
                operational_path=operational_path,
            )
            judge_findings.extend(f"{event_id}: {item}" for item in result.judge_findings)
            if not result.passed or result.metrics is None:
                errors.extend(f"{event_id}: {item}" for item in result.errors)
                continue
            records.append(
                _forced_record(ForcedEventDraft.model_validate(data), result.metrics)
            )
        else:
            normal_count += 1
            session_id = f"acc_{entry.acc_num:03d}"
            path = normal_dir / f"{session_id}.yaml"
            if not path.is_file():
                errors.append(f"missing normal session: {path}")
                continue
            data = _load_yaml(path)
            result = validate_normal_event(
                data,
                outline_data=outline_data,
                outline_path=outline_path,
                preferences=preferences,
                persona=persona,
                operational_path=operational_path,
                draft_path=path,
            )
            judge_findings.extend(f"{session_id}: {item}" for item in result.judge_findings)
            if not result.passed or result.metrics is None:
                errors.extend(f"{session_id}: {item}" for item in result.errors)
                continue
            records.append(
                _normal_record(NormalSessionDraft.model_validate(data), result.metrics)
            )
    aggregate = validate_corpus_records(
        records, expected_normal=normal_count, expected_forced=forced_count
    )
    return CorpusValidation(errors + aggregate.errors, aggregate.summary, judge_findings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--outline", type=Path, required=True)
    parser.add_argument("--normal-dir", type=Path, required=True)
    parser.add_argument("--forced-dir", type=Path, required=True)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate_event_corpus(
        persona=args.persona,
        outline_path=args.outline,
        normal_dir=args.normal_dir,
        forced_dir=args.forced_dir,
        operational_path=args.operational,
    )
    payload = {
        "status": "pass" if result.passed else "fail",
        "errors": result.errors,
        "summary": result.summary,
        "judge_findings": result.judge_findings,
    }
    output = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
