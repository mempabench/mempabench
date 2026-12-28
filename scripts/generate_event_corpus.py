#!/usr/bin/env python3
"""Generate a persona's missing authored sessions and forced events."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from scripts.authoring_paths import (
    FORCED_TRANSCRIPTS,
    SESSION_GENERATION_FAILURES,
    SESSION_GENERATION_LOGS,
)
from scripts.check_cross_acc_state import find_removed_anchors, load_persona
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.session_authoring_schema import FORCED_EVENT_ID_BY_ACC
from scripts.generate_forced_event import (
    OUTPUT_ROOT as FORCED_OUTPUT_ROOT,
    forced_event_ids_from_outline,
)
from scripts.validate_normal_event import known_rule_ids
from scripts.generate_normal_session import (
    ASSISTANCE_PATTERNS,
    DEFAULT_MODEL,
    OUTPUT_ROOT as NORMAL_OUTPUT_ROOT,
    PERSONAS_DIR,
    _default_outline_path,
    _load_yaml,
)
from scripts.outline_schema import CompactOutline
from scripts.preference_operational import DEFAULT_OPERATIONAL_PATH
from scripts.validate_outline import (
    load_outline_validation_context,
    validate_outline,
)
from scripts.validate_forced_event import validate_forced_event
from scripts.validate_normal_event import validate_normal_event
from scripts.validate_event_corpus import (
    CorpusMetricRecord,
    _forced_record,
    _normal_record,
    normal_authoring_reserve_satisfied,
    normal_progress,
    validate_event_corpus,
)
from scripts.session_authoring_schema import ForcedEventDraft, NormalSessionDraft
from scripts.normal_review_report import validate_normal_review_report
from scripts.forced_review_report import (
    validate_forced_review_report,
    validate_transcript_review_report,
)
from scripts.validate_forced_event_transcript import validate_transcript_with_replay
from harness.forced_event_schema import ForcedEventTranscriptLoadError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_ROOT = SESSION_GENERATION_LOGS
FORCED_TRANSCRIPT_ROOT = FORCED_TRANSCRIPTS


@dataclass(frozen=True)
class GenerationTarget:
    event_kind: Literal["normal", "forced"]
    acc_num: int
    artifact_id: str
    output_path: Path


@dataclass(frozen=True)
class GenerationResult:
    target: GenerationTarget
    passed: bool
    attempts: tuple[dict[str, Any], ...]
    metrics: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExistingArtifact:
    target: GenerationTarget
    status: Literal["valid_existing", "missing", "stale", "invalid"]
    errors: tuple[str, ...] = ()
    metrics: dict[str, Any] | None = None

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(sorted({match.group(1) for error in self.errors for match in _RULE_ID_RE.finditer(error)}))


def _require_accepted_outline(
    *, outline_data: dict[str, Any], outline_path: Path, persona: str
) -> CompactOutline:
    """Reject Outline inputs that are incomplete or fail the deterministic rows."""
    context = load_outline_validation_context(persona)
    errors = validate_outline(
        outline_data, context=context, require_full_coverage=True
    )
    if errors:
        raise SystemExit(
            "Outline is not deterministic-ready for corpus generation:\n"
            + "\n".join(f"- {error}" for error in errors)
        )
    return CompactOutline.model_validate(outline_data)


def _reject_outline_toolbox_gaps(outline: CompactOutline) -> None:
    """Block every corpus target while an accepted Outline records a gap."""
    gaps = [
        (entry.acc_num, entry.task.toolbox_gap)
        for entry in outline.sessions
        if entry.task.toolbox_gap
    ]
    if not gaps:
        return
    detail = "; ".join(
        f"acc_{acc_num:03d}: {gap}" for acc_num, gap in sorted(gaps)
    )
    raise ValueError(
        "Outline has unresolved toolbox_gap entries; resolve them through the "
        "Tool Fixture Builder Design → user approval → Implementation workflow "
        "before generating any session or forced event: "
        f"{detail}"
    )


def build_generation_targets(
    outline: CompactOutline,
    *,
    persona: str,
) -> list[GenerationTarget]:
    _reject_outline_toolbox_gaps(outline)
    targets: list[GenerationTarget] = []
    for entry in outline.sessions:
        if entry.identity.session_type == "evolving_event":
            event_id = FORCED_EVENT_ID_BY_ACC.get(entry.acc_num)
            if event_id is None:
                raise ValueError(
                    f"no forced event id for acc_{entry.acc_num:03d}"
                )
            targets.append(
                GenerationTarget(
                    event_kind="forced",
                    acc_num=entry.acc_num,
                    artifact_id=event_id,
                    output_path=FORCED_OUTPUT_ROOT / persona / f"{event_id}.yaml",
                )
            )
        else:
            artifact_id = f"acc_{entry.acc_num:03d}"
            targets.append(
                GenerationTarget(
                    event_kind="normal",
                    acc_num=entry.acc_num,
                    artifact_id=artifact_id,
                    output_path=NORMAL_OUTPUT_ROOT / persona / f"{artifact_id}.yaml",
                )
            )
    if len({item.artifact_id for item in targets}) != len(targets):
        raise ValueError("generation target ids must be unique")
    return targets


def build_assistance_pattern_targets(
    outline: CompactOutline,
) -> dict[str, str]:
    """Read each session's `opening` from the outline.

    The outline is the single source of truth: generate_outline.py assigns the
    fixed normal patterns before generation, and the OpenRouter Outline
    generator writes forced openings from the evolving-story facts. This
    function only reads.
    """
    targets: dict[str, str] = {}
    for entry in outline.sessions:
        if entry.identity.session_type == "evolving_event":
            event_id = FORCED_EVENT_ID_BY_ACC.get(entry.acc_num)
            if event_id is None:
                raise ValueError(f"no forced event id for acc_{entry.acc_num:03d}")
            targets[event_id] = entry.task.opening
            continue
        if entry.task.opening is None:
            raise SystemExit(
                f"acc_{entry.acc_num:03d}: outline has no opening stamped; "
                "regenerate the Outline with scripts/generate_outline.py"
            )
        targets[f"acc_{entry.acc_num:03d}"] = entry.task.opening
    return targets


def _validate_existing(
    target: GenerationTarget,
    *,
    outline_data: dict[str, Any],
    outline_path: Path,
    preferences: dict[str, Any],
    persona: str,
    operational_path: Path,
) -> list[str]:
    data = _load_yaml(target.output_path)
    if target.event_kind == "forced":
        result = validate_forced_event(
            data,
            outline_data=outline_data,
            outline_path=outline_path,
            preferences=preferences,
            persona=persona,
            operational_path=operational_path,
        )
    else:
        result = validate_normal_event(
            data,
            outline_data=outline_data,
            outline_path=outline_path,
            preferences=preferences,
            persona=persona,
            operational_path=operational_path,
            draft_path=target.output_path,
        )
    return result.errors


_STALE_RULE_IDS = frozenset({"opening_mismatch", "background_mismatch", "user_goal_mismatch"})
_RULE_ID_RE = re.compile(r"outline_binding\[([^]]+)\]")


def _existing_artifact(
    target: GenerationTarget, *, outline_data: dict[str, Any], outline_path: Path,
    preferences: dict[str, Any], persona: str, operational_path: Path,
) -> ExistingArtifact:
    if not target.output_path.is_file():
        return ExistingArtifact(target, "missing")
    try:
        data = _load_yaml(target.output_path)
        if target.event_kind == "forced":
            result = validate_forced_event(data, outline_data=outline_data, outline_path=outline_path,
                preferences=preferences, persona=persona, operational_path=operational_path)
        else:
            result = validate_normal_event(data, outline_data=outline_data, outline_path=outline_path,
                preferences=preferences, persona=persona, operational_path=operational_path,
                draft_path=target.output_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return ExistingArtifact(target, "invalid", (str(exc),))
    errors = tuple(result.errors)
    if not errors:
        return ExistingArtifact(target, "valid_existing", metrics=asdict(result.metrics) if result.metrics else None)
    rule_ids = {match.group(1) for error in errors for match in _RULE_ID_RE.finditer(error)}
    if rule_ids and rule_ids <= _STALE_RULE_IDS and all(_RULE_ID_RE.search(error) for error in errors):
        return ExistingArtifact(target, "stale", errors)
    return ExistingArtifact(target, "invalid", errors)


def inventory_artifacts(
    targets: list[GenerationTarget], *, outline_data: dict[str, Any], outline_path: Path,
    preferences: dict[str, Any], persona: str, operational_path: Path,
) -> list[ExistingArtifact]:
    """Audit every expected target once; never fail fast on old artifacts."""
    return [_existing_artifact(target, outline_data=outline_data, outline_path=outline_path,
        preferences=preferences, persona=persona, operational_path=operational_path) for target in targets]


def duplicate_candidate_clusters(
    artifacts: list[ExistingArtifact], *, outline_data: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return explainable same-shape normal-session candidates for human review.

    This deliberately does no semantic rejection.  A cluster needs matching story
    domain, assistance pattern, phase/action/tool shape, and a de-identified beat
    fingerprint, so a shared target attribute or a single common word is not enough.
    """
    outline_by_acc = {
        item.get("identity", {}).get("acc_num"): item
        for item in outline_data.get("sessions", [])
        if isinstance(item, dict)
    }
    groups: dict[tuple[Any, ...], list[tuple[str, str | None]]] = {}
    for artifact in artifacts:
        if artifact.status != "valid_existing" or artifact.target.event_kind != "normal":
            continue
        data = _load_yaml(artifact.target.output_path)
        entry = outline_by_acc.get(artifact.target.acc_num, {})
        story = entry.get("story", {}) if isinstance(entry, dict) else {}
        steps = data.get("task_execution", {}).get("atomic_steps", [])
        beats = data.get("beats", [])
        if not isinstance(steps, list) or not isinstance(beats, list):
            continue
        def fingerprint(value: str) -> str:
            value = re.sub(r"(?:[A-Z][a-z]+|\b\d+\b|[\w./-]+\.[a-z]{2,5})", "<entity>", value)
            return re.sub(r"[^a-z]+", " ", value.casefold()).strip()
        phase_actions = tuple(
            (step.get("source_outline_phase_id"), step.get("action_kind"))
            for step in steps if isinstance(step, dict)
        )
        tools = tuple(step.get("tool") for step in steps if isinstance(step, dict) and step.get("tool"))
        def beat_fingerprint(beat: dict[str, Any]) -> str:
            reaction_text = " ".join(
                " ".join(str(value) for value in reaction.values())
                for reaction in (beat.get("reactions") or {}).values()
                if isinstance(reaction, dict)
            )
            return fingerprint(f"{beat.get('user_instruction', '')} {reaction_text}")

        beat_shape = tuple(beat_fingerprint(beat) for beat in beats if isinstance(beat, dict))
        pattern = data.get("assistance_emergence", {}).get("pattern")
        key = (story.get("domain"), pattern, phase_actions, tools, beat_shape)
        groups.setdefault(key, []).append((artifact.target.artifact_id, story.get("story_id")))
    return [
        {
            "cluster_id": f"normal_shape_{index:03d}",
            "artifact_ids": [artifact_id for artifact_id, _story_id in items],
            "story_ids": [story_id for _artifact_id, story_id in items],
            "signals": ["story_id_domain", "assistance_pattern", "phase_action_order", "tool_signature", "beat_reaction_fingerprint"],
        }
        for index, items in enumerate(groups.values(), start=1) if len(items) > 1
    ]


@dataclass(frozen=True)
class PromotionReadiness:
    """The gate's answer: whether promotion is ready, and what blocks it."""

    ready: bool
    errors: list[str]


def evaluate_promotion_ready(
    *,
    persona: str,
    targets: list[GenerationTarget],
    corpus_generation_ready: bool,
    normal_report: Path | None,
    forced_report: Path | None,
    transcript_report: Path | None,
    outline_path: Path,
    operational_path: Path,
) -> PromotionReadiness:
    """Evaluate the final, non-generation promotion prerequisites.

    The three review reports are read for their shape and their verdicts: a
    complete report whose every row passed. Which draft bytes a report was
    written from is not checked.
    """
    if not corpus_generation_ready:
        return PromotionReadiness(False, ["corpus_generation_ready is false"])
    if normal_report is None:
        return PromotionReadiness(
            False, ["a normal review report is required for promotion readiness"]
        )
    if forced_report is None:
        return PromotionReadiness(
            False, ["a forced review report is required for promotion readiness"]
        )
    if transcript_report is None:
        return PromotionReadiness(
            False, ["a transcript review report is required for promotion readiness"]
        )
    expected_normal = {
        target.artifact_id for target in targets if target.event_kind == "normal"
    }
    report = validate_normal_review_report(
        normal_report,
        expected_session_ids=expected_normal,
        require_complete=True,
    )
    errors = [f"normal review report: {error}" for error in report.errors]
    outline = CompactOutline.model_validate(_load_yaml(outline_path))
    forced_report_validation = validate_forced_review_report(
        forced_report,
        expected_event_ids=forced_event_ids_from_outline(outline),
        forced_draft_dir=FORCED_OUTPUT_ROOT / persona,
        require_complete=True,
    )
    errors.extend(f"forced review report: {error}" for error in forced_report_validation.errors)
    transcript_report_validation = validate_transcript_review_report(
        transcript_report,
        expected_event_ids=forced_event_ids_from_outline(outline),
        forced_draft_dir=FORCED_OUTPUT_ROOT / persona,
        transcript_dir=FORCED_TRANSCRIPT_ROOT / persona,
        require_complete=True,
    )
    errors.extend(f"transcript review report: {error}" for error in transcript_report_validation.errors)
    for target in targets:
        if target.event_kind != "forced":
            continue
        transcript = FORCED_TRANSCRIPT_ROOT / persona / target.artifact_id / "transcript.yaml"
        if not transcript.is_file():
            errors.append(f"missing forced transcript: {transcript}")
            continue
        try:
            validate_transcript_with_replay(transcript, project_root=PROJECT_ROOT)
        except ForcedEventTranscriptLoadError as exc:
            errors.append(f"{target.artifact_id} transcript: {exc}")
    corpus = validate_event_corpus(
        persona=persona,
        outline_path=outline_path,
        normal_dir=NORMAL_OUTPUT_ROOT / persona,
        forced_dir=FORCED_OUTPUT_ROOT / persona,
        operational_path=operational_path,
    )
    errors.extend(f"final corpus: {error}" for error in corpus.errors)
    return PromotionReadiness(not errors, errors)


def _usage_from_stderr(stderr: str) -> dict[str, Any] | None:
    prefix = "OpenRouter usage: "
    for line in stderr.splitlines():
        if line.startswith(prefix):
            payload = json.loads(line.removeprefix(prefix))
            return payload if isinstance(payload, dict) else None
    return None


def _append_log(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _generation_command(
    target: GenerationTarget,
    *,
    persona: str,
    outline_path: Path,
    operational_path: Path,
    model: str,
    temperature: float | None,
    seed: int | None,
    assistance_pattern: str | None = None,
    repair_context_path: Path | None = None,
    output_path: Path | None = None,
) -> list[str]:
    module = (
        "scripts.generate_forced_event"
        if target.event_kind == "forced"
        else "scripts.generate_normal_session"
    )
    command = [
        sys.executable,
        "-m",
        module,
        "--persona",
        persona,
        "--acc-num",
        str(target.acc_num),
        "--outline",
        str(outline_path),
        "--operational",
        str(operational_path),
        "--model",
        model,
    ]
    if temperature is not None:
        command.extend(["--temperature", str(temperature)])
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if target.event_kind == "normal" and assistance_pattern is not None:
        command.extend(["--assistance-pattern", assistance_pattern])
    if repair_context_path is not None:
        command.extend(["--repair-context", str(repair_context_path)])
    if output_path is not None:
        command.extend(["--output", str(output_path), "--receipt"])
    return command


def _write_repair_context(
    target: GenerationTarget, errors: list[str], draft_text: str
) -> Path:
    """Persist a failed draft + its validator errors for the next attempt."""
    handle, raw_path = tempfile.mkstemp(
        prefix=f"repair_{target.artifact_id}_", suffix=".json"
    )
    with os.fdopen(handle, "w", encoding="utf-8") as fh:
        json.dump(
            {"errors": errors, "previous_draft": draft_text},
            fh,
            ensure_ascii=False,
        )
    return Path(raw_path)


# A saved failure's first error line is the raised exception, so it reads
# `ValueError: <field path>: <rule_id> ...`; the exception's own `": "` would
# otherwise be taken for the field path's. Only names ending the way exception
# classes do are stripped, so an identifier-shaped field path is left alone.
_EXCEPTION_PREFIX = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit): ")


def error_rule_ids(errors: list[str]) -> frozenset[str]:
    """The validator rule identifiers in one attempt's error lines.

    A validator error is `<field path>: <rule_id> <prose>`, but neither the
    field path nor the prose is guaranteed to be colon-free: acc_087's
    `... map_route_search: argument 'destination': ...` reported the word
    "argument" as a rule id, and lines whose only colon sat inside a dumped
    value reported a field path. So every `": "` boundary is tried in order and
    the first token that is in the validator's own rule vocabulary wins. A line
    holding no known rule id is identified by the whole line — stable across
    attempts, which is what the oscillation stop compares. Purely mechanical:
    no attempt is made to read the prose.
    """
    vocabulary = known_rule_ids()
    ids: set[str] = set()
    for error in errors:
        line = _EXCEPTION_PREFIX.sub("", error, count=1)
        for segment in line.split(": "):
            token = segment.split(maxsplit=1)
            if token and token[0].split("[", 1)[0] in vocabulary:
                ids.add(token[0])
                break
        else:
            ids.add(line)
    return frozenset(ids)


def oscillation_reason(rule_id_sets: list[frozenset[str]]) -> str | None:
    """Stop early when the repair loop is provably not converging.

    Two mechanical shapes, both meaning the checks are jointly unsatisfiable
    as the model reads them, so the remaining attempt is spent for nothing:

    * attempt 2 still carries everything attempt 1 failed on — no progress;
    * attempt 3 comes back to attempt 1's rule ids after a different attempt 2
      (A -> B -> A') — each repair breaks the check the previous one fixed.

    Both are containments, not equalities. A real repair never reproduces a
    rule-id set exactly: it fixes some lines and reintroduces others, so
    acc_087's returning attempt 3 was a strict subset of attempt 1 and the
    equality test stayed silent through all three attempts.
    """
    def render(index: int) -> str:
        return f"attempt {index + 1} {{{', '.join(sorted(rule_id_sets[index]))}}}"

    if (
        len(rule_id_sets) >= 2
        and rule_id_sets[1]
        and rule_id_sets[1] >= rule_id_sets[0]
    ):
        return (
            "rules pull against each other: the repair made no progress — "
            f"{render(1)} still carries every rule id of {render(0)}"
        )
    if (
        len(rule_id_sets) >= 3
        and rule_id_sets[2]
        and rule_id_sets[2] != rule_id_sets[1]
        and (rule_id_sets[2] >= rule_id_sets[0] or rule_id_sets[2] <= rule_id_sets[0])
    ):
        return (
            "rules pull against each other: the repair oscillated A -> B -> A "
            f"between {render(0)} and {render(2)}, by way of {render(1)}"
        )
    return None


def _write_oscillation_failure(
    target: GenerationTarget, persona: str, reason: str
) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    path = (
        SESSION_GENERATION_FAILURES
        / persona
        / f"{target.artifact_id}__oscillation_{timestamp}.txt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"event_kind: {target.event_kind}\nartifact_id: {target.artifact_id}\n"
        f"error: RepairOscillation: {reason}\n",
        encoding="utf-8",
    )
    return path


def _run_streaming(command: list[str], *, label: str) -> subprocess.CompletedProcess[str]:
    """Run a child generator, relaying its stderr line by line as it happens.

    Every OpenRouter call must be visible in real time (tokens, seconds, cost),
    also when several children run in parallel; lines are prefixed with the
    artifact id so interleaved output stays readable. stdout (the receipt) is
    collected whole.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stderr_lines: list[str] = []

    def pump() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            stderr_lines.append(line)
            print(f"[{label}] {line}", end="", file=sys.stderr, flush=True)

    pump_thread = threading.Thread(target=pump, daemon=True)
    pump_thread.start()
    # Do not use communicate(): with stderr=PIPE it reads stderr too and races
    # the pump for the same pipe, dropping and splicing lines.
    assert process.stdout is not None
    stdout = process.stdout.read()
    process.wait()
    pump_thread.join()
    return subprocess.CompletedProcess(command, process.returncode, stdout, "".join(stderr_lines))


def _generate_target(
    target: GenerationTarget,
    *,
    persona: str,
    outline_path: Path,
    operational_path: Path,
    outline_data: dict[str, Any],
    preferences: dict[str, Any],
    model: str,
    temperature: float | None,
    seed: int | None,
    attempts_per_item: int,
    assistance_pattern: str | None,
    candidate_root: Path | None = None,
) -> GenerationResult:
    attempts: list[dict[str, Any]] = []
    # Retry-with-feedback: the next attempt receives the previous draft plus
    # validator errors and repairs it instead of re-rolling blindly.
    repair_context_path: Path | None = None
    # One entry per attempt that reached the validator, for `oscillation_reason`.
    rule_id_sets: list[frozenset[str]] = []
    candidate_root = candidate_root or LOG_ROOT / "candidates"
    candidate_root.mkdir(parents=True, exist_ok=True)
    target.output_path.parent.mkdir(parents=True, exist_ok=True)
    if candidate_root.stat().st_dev != target.output_path.parent.stat().st_dev:
        raise ValueError("candidate root and formal output must share a filesystem")
    for attempt in range(1, attempts_per_item + 1):
        print(
            f"Generating {target.artifact_id} ({target.event_kind}), "
            f"attempt {attempt}/{attempts_per_item}...",
            file=sys.stderr,
            flush=True,
        )
        candidate_path = candidate_root / (
            f"{target.artifact_id}.{attempt}.{uuid.uuid4().hex}.yaml"
        )
        command = _generation_command(
            target,
            persona=persona,
            outline_path=outline_path,
            operational_path=operational_path,
            model=model,
            temperature=temperature,
            seed=seed,
            assistance_pattern=assistance_pattern,
            repair_context_path=repair_context_path,
            output_path=candidate_path,
        )
        completed = _run_streaming(command, label=target.artifact_id)
        usage_record = _usage_from_stderr(completed.stderr)
        record: dict[str, Any] = {
            "attempt": attempt,
            "returncode": completed.returncode,
            "usage": usage_record,
        }
        if completed.returncode == 0:
            try:
                receipt = next(
                    json.loads(line) for line in completed.stdout.splitlines()
                    if line.startswith("{") and "candidate_path" in line
                )
                if not isinstance(receipt, dict):
                    raise ValueError("receipt is not an object")
                expected_path = candidate_path.resolve()
                if Path(receipt.get("candidate_path", "")).resolve() != expected_path:
                    raise ValueError("receipt candidate path does not match attempt")
                if receipt.get("event_kind") != target.event_kind or receipt.get("artifact_id") != target.artifact_id:
                    raise ValueError("receipt identity does not match target")
                candidate_data = _load_yaml(candidate_path)
                if target.event_kind == "normal":
                    parsed = NormalSessionDraft.model_validate(candidate_data)
                    if parsed.meta.session_id != target.artifact_id or parsed.meta.persona_id != persona:
                        raise ValueError("candidate normal identity does not match target")
                else:
                    parsed = ForcedEventDraft.model_validate(candidate_data)
                    if parsed.event_meta.event_id != target.artifact_id or parsed.event_meta.persona_id != persona or parsed.event_meta.source_acc_num != target.acc_num:
                        raise ValueError("candidate forced identity does not match target")
                target.output_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(candidate_path, target.output_path)
                attempts.append(record)
                return GenerationResult(
                    target=target,
                    passed=True,
                    attempts=tuple(attempts),
                    metrics=receipt.get("metrics") if isinstance(receipt.get("metrics"), dict) else None,
                )
            except (OSError, ValueError, ValidationError, StopIteration, json.JSONDecodeError) as exc:
                record["protocol_failure"] = str(exc)
                candidate_path.unlink(missing_ok=True)
        else:
            # Keep the actual error lines readable: one giant dumped value in
            # a single line must not push the real errors out of the excerpt.
            tail_lines = [
                line[:300]
                for line in completed.stderr.splitlines()
                if line.strip()
            ][-15:]
            record["error_excerpt"] = "\n".join(tail_lines)[-4000:]
            # The generator's own validation failures save the raw draft plus
            # the error text; harvest them so the next attempt repairs instead
            # of re-rolling blind (best effort — never break the loop).
            try:
                match = re.search(r"Saved failure: (.+)", completed.stderr)
                if match:
                    failure_text = Path(match.group(1).strip()).read_text(
                        encoding="utf-8"
                    )
                    marker = "raw_response:"
                    if marker in failure_text:
                        head, draft = failure_text.split(marker, 1)
                        error_lines = [
                            line
                            for line in head.split("error:", 1)[-1].splitlines()
                            if line.strip()
                        ][:40]
                        if error_lines and draft.strip():
                            rule_id_sets.append(error_rule_ids(error_lines))
                            repair_context_path = _write_repair_context(
                                target, error_lines, draft.strip()
                            )
            except OSError:
                pass
        attempts.append(record)
        # A provider death never reaches the validator, so it appends no rule
        # ids and cannot make the loop look stuck; the 3-attempt cap is
        # unchanged, this only declines to spend an attempt that is provably
        # wasted.
        reason = oscillation_reason(rule_id_sets)
        if reason is not None:
            failure_path = _write_oscillation_failure(target, persona, reason)
            print(
                f"repair_oscillation {target.artifact_id}: {reason} "
                f"(saved {failure_path})",
                file=sys.stderr,
                flush=True,
            )
            attempts[-1]["repair_oscillation"] = reason
            break
    return GenerationResult(
        target=target,
        passed=False,
        attempts=tuple(attempts),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--outline", type=Path)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--attempts-per-item", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inventory", action="store_true", help="Scan all expected artifacts; always exits zero after a successful scan.")
    parser.add_argument("--require-semantic-ready", action="store_true", help="Exit nonzero unless every normal draft is deterministic-ready.")
    parser.add_argument("--require-promotion-ready", action="store_true", help="Exit nonzero unless the final corpus and review prerequisites are complete.")
    parser.add_argument("--normal-report", type=Path, help="Completed normal semantic-review report required by --require-promotion-ready.")
    parser.add_argument("--forced-report", type=Path, help="Completed forced semantic-review report required by --require-promotion-ready.")
    parser.add_argument("--transcript-report", type=Path, help="Completed forced transcript review report required by --require-promotion-ready.")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    requested_readiness_modes = sum(
        bool(value)
        for value in (
            args.inventory or args.dry_run,
            args.require_semantic_ready,
            args.require_promotion_ready,
        )
    )
    if requested_readiness_modes > 1:
        parser.error("choose only one of --inventory, --require-semantic-ready, or --require-promotion-ready")
    if args.max_new is not None and args.max_new < 1:
        parser.error("--max-new must be at least 1")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.attempts_per_item < 1:
        parser.error("--attempts-per-item must be at least 1")

    outline_path = args.outline or _default_outline_path(args.persona)
    outline_data = _load_yaml(outline_path)
    outline = _require_accepted_outline(
        outline_data=outline_data,
        outline_path=outline_path,
        persona=args.persona,
    )
    if outline.meta.persona != args.persona:
        raise SystemExit("Outline persona does not match --persona")
    preferences = load_preference_matrix_yaml(
        PERSONAS_DIR / f"{args.persona}_preferences.yaml"
    )
    targets = build_generation_targets(outline, persona=args.persona)
    assistance_patterns = build_assistance_pattern_targets(outline)
    audited = inventory_artifacts(targets, outline_data=outline_data, outline_path=outline_path,
        preferences=preferences, persona=args.persona, operational_path=args.operational)
    by_kind = {kind: [item for item in audited if item.target.event_kind == kind] for kind in ("normal", "forced")}

    def records(items: list[ExistingArtifact]) -> list[CorpusMetricRecord]:
        output: list[CorpusMetricRecord] = []
        for item in items:
            if item.status != "valid_existing" or item.metrics is None:
                continue
            data = _load_yaml(item.target.output_path)
            if item.target.event_kind == "normal":
                output.append(_normal_record(NormalSessionDraft.model_validate(data), type("M", (), item.metrics)()))
            else:
                output.append(_forced_record(ForcedEventDraft.model_validate(data), type("M", (), item.metrics)()))
        return output

    valid_records = records(audited)
    normal_expected = len(by_kind["normal"])
    normal_missing = sum(item.status != "valid_existing" for item in by_kind["normal"])
    progress = normal_progress(valid_records, expected_normal=normal_expected, remaining_normal=normal_missing)
    normal_ready = all(item.status == "valid_existing" for item in by_kind["normal"])
    # The world accumulates: a draft whose anchor an earlier draft's write takes
    # out cannot match at run time, however valid it is on its own.
    removed_anchors = find_removed_anchors(load_persona(args.persona))
    normal_ready = normal_ready and not removed_anchors
    generation_ready = all(item.status == "valid_existing" for item in audited) and normal_authoring_reserve_satisfied(valid_records)
    inventory = {
        "persona": args.persona,
        **{
            kind: {
                "expected": len(items),
                "valid_existing": sum(item.status == "valid_existing" for item in items),
                "missing": [item.target.artifact_id for item in items if item.status == "missing"],
                "stale": [{"artifact_id": item.target.artifact_id, "rule_ids": list(item.rule_ids), "errors": list(item.errors)} for item in items if item.status == "stale"],
                "invalid": [{"artifact_id": item.target.artifact_id, "errors": list(item.errors)} for item in items if item.status == "invalid"],
            } for kind, items in by_kind.items()
        },
        "normal_progress": progress,
        "corpus_progress": progress,
        "normal_deterministic_ready": normal_ready,
        "cross_acc_removed_anchors": removed_anchors,
        "corpus_generation_ready": generation_ready,
        "promotion_ready": "not_evaluated",
        "blocking_drift": [{"artifact_id": item.target.artifact_id, "kind": "authoritative_binding", "rule_ids": list(item.rule_ids), "detail": list(item.errors)} for item in audited if item.status == "stale"],
        "warnings": [],
        "duplicate_candidates": duplicate_candidate_clusters(audited, outline_data=outline_data),
    }
    if args.inventory or args.dry_run:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        return
    if args.require_semantic_ready:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        if not normal_ready:
            raise SystemExit("normal deterministic readiness is blocked")
        return
    if args.require_promotion_ready:
        readiness = evaluate_promotion_ready(
            persona=args.persona,
            targets=targets,
            corpus_generation_ready=generation_ready,
            normal_report=args.normal_report,
            forced_report=args.forced_report,
            transcript_report=args.transcript_report,
            outline_path=outline_path,
            operational_path=args.operational,
        )
        inventory["promotion_ready"] = readiness.ready
        inventory["promotion_errors"] = readiness.errors
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        if not readiness.ready:
            raise SystemExit("promotion readiness is blocked")
        return

    queue = [item.target for item in audited if item.status in {"missing", "stale"}]
    invalid = [item.target.artifact_id for item in audited if item.status == "invalid"]
    if invalid:
        raise SystemExit("existing invalid artifacts require repair before generation: " + ", ".join(invalid))
    if any(item["status"] == "unreachable" for item in progress.values()):
        raise SystemExit("normal authoring reserve is unreachable from the remaining normal sessions")

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    log_path = args.log or LOG_ROOT / f"{args.persona}__batch_{timestamp}.jsonl"
    selected = queue[: args.max_new] if args.max_new is not None else queue
    deferred_normal = sum(target.event_kind == "normal" for target in queue[len(selected) :])
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    generated = 0
    failures: list[str] = []
    progress_records = list(valid_records)
    unstarted = list(selected)
    while unstarted:
        batch = unstarted[: args.jobs]
        unstarted = unstarted[args.jobs :]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = [
                pool.submit(
                    _generate_target,
                    target,
                    persona=args.persona,
                    outline_path=outline_path,
                    operational_path=args.operational,
                    outline_data=outline_data,
                    preferences=preferences,
                    model=args.model,
                    temperature=args.temperature,
                    seed=args.seed,
                    attempts_per_item=args.attempts_per_item,
                    assistance_pattern=(
                        assistance_patterns[target.artifact_id]
                        if target.event_kind == "normal"
                        else None
                    ),
                    candidate_root=LOG_ROOT / "candidates" / timestamp,
                )
                for target in batch
            ]
            for future in as_completed(futures):
                result = future.result()
                if result.passed and result.metrics is not None:
                    data = _load_yaml(result.target.output_path)
                    metrics = type("Metrics", (), result.metrics)()
                    if result.target.event_kind == "normal":
                        progress_records.append(
                            _normal_record(NormalSessionDraft.model_validate(data), metrics)
                        )
                    else:
                        progress_records.append(
                            _forced_record(ForcedEventDraft.model_validate(data), metrics)
                        )
                for attempt in result.attempts:
                    usage_record = attempt.get("usage")
                    usage = usage_record.get("usage") if usage_record else None
                    if isinstance(usage, dict):
                        for key in ("prompt_tokens", "completion_tokens"):
                            value = usage.get(key)
                            if isinstance(value, int):
                                totals[key] += value
                        cost = usage.get("cost")
                        if isinstance(cost, (int, float)):
                            totals["cost"] += float(cost)
                    _append_log(
                        log_path,
                        {
                            "target": asdict(result.target)
                            | {"output_path": str(result.target.output_path)},
                            **attempt,
                        },
                    )
                if result.passed:
                    generated += 1
                else:
                    failures.append(result.target.artifact_id)

        remaining_normal = deferred_normal + sum(
            target.event_kind == "normal" for target in unstarted
        )
        batch_progress = normal_progress(
            progress_records,
            expected_normal=normal_expected,
            remaining_normal=remaining_normal,
        )
        progress_payload = {
            "status": "batch_progress",
            "generated": generated,
            "remaining": len(unstarted),
            "normal_progress": batch_progress,
        }
        _append_log(log_path, progress_payload)
        print(json.dumps(progress_payload, ensure_ascii=False), file=sys.stderr)
        if any(value["status"] == "unreachable" for value in batch_progress.values()):
            failures.extend(target.artifact_id for target in unstarted)
            break

    # Re-audit only after the generation lifecycle has finished; this is the
    # explicit pre-existing/final boundary, not a second child validation.
    final_audit = inventory_artifacts(targets, outline_data=outline_data, outline_path=outline_path,
        preferences=preferences, persona=args.persona, operational_path=args.operational)
    final_records = records(final_audit)
    final_generation_ready = all(item.status == "valid_existing" for item in final_audit) and normal_authoring_reserve_satisfied(final_records)
    if final_generation_ready:
        corpus = validate_event_corpus(persona=args.persona, outline_path=outline_path,
            normal_dir=NORMAL_OUTPUT_ROOT / args.persona, forced_dir=FORCED_OUTPUT_ROOT / args.persona,
            operational_path=args.operational)
        if not corpus.passed:
            failures.extend(corpus.errors)
            final_generation_ready = False
    summary = {
        "status": "batch_complete" if not failures and final_generation_ready else "batch_incomplete",
        "generated": generated,
        "generated_missing": sum(item.target.artifact_id in {target.artifact_id for target in selected} and item.status == "missing" for item in audited),
        "regenerated_stale": sum(item.target.artifact_id in {target.artifact_id for target in selected} and item.status == "stale" for item in audited),
        "validated_existing": sum(item.status == "valid_existing" for item in audited),
        "remaining": len(queue) - generated,
        "failures": sorted(failures),
        "corpus_generation_ready": final_generation_ready,
        "totals": totals,
        "log": str(log_path),
    }
    _append_log(log_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures or not final_generation_ready:
        raise SystemExit(f"generation is incomplete; log: {log_path}")


if __name__ == "__main__":
    main()
