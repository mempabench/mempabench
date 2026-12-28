#!/usr/bin/env python3
"""Validate one authored normal session against its accepted compact Outline entry."""

from __future__ import annotations

import argparse
import json
import hashlib
import re
import string
from collections.abc import Iterable, Iterator
from functools import lru_cache
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import ValidationError

from harness.benchmark_clock import (
    benchmark_session_timestamps,
    max_triggered_session_turns,
)
from harness.tool_refs import (
    TASK_FACTS_PRODUCER,
    ToolRefError,
    _fact_at,
    _MISSING_FACT,
    is_path_selector,
    refs_in,
    resolve_refs,
    resolve_task_fact_refs,
    task_fact_refs,
)
from scripts.arc_dates import ARC_DATE_RANGE, _ISO_DATE_RE, _out_of_arc_dates
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.world_context import _load_store
from scripts.session_authoring_schema import (
    DATE_ARGUMENTS,
    NormalSessionDraft,
    is_compressed_attribute,
)
from scripts.outline_schema import (
    GATE_PAYLOAD_PARAMS,
    CompactOutline,
    InteractionSequenceContract,
    TriggeredInteractionContract,
)
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    PreferenceOperationalError,
    resolve_matrix_target,
    resolve_session_preference,
)
from scripts.normal_actor_text_policy import validate_actor_text_policy
from scripts.self_view import all_self_view_entries, self_view_entries_for
from scripts.normal_actor_text_policy import (
    PROBE_MARKERS,
    TOOL_ACTION_TYPES,
    preference_probe_marker_error,
)
from scripts.text_literals import PATH_LITERAL_RE
from scripts.world_context import (
    _CATALOG_FIELDS,
    _load_store,
    _visible,
    record_identity_matches,
)
from simulator.schemas import (
    OPENING_BEATS,
    _STATE_CHANGE_DONE_RE,
    _readback_beat_changes,
    _target_words,
    authored_session_to_session_script,
    readback_beat_ids,
)
from state_server.store import BOUNDARY_KINDS, CAPABILITY_LIMIT_ERROR_CODE, NUMBER_WORDS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
DEFAULT_TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"


@dataclass(frozen=True)
class NormalSessionMetrics:
    meaningful_exchange_count: int
    atomic_step_count: int
    dependent_atomic_step_count: int
    tool_call_count: int
    dependent_tool_call_count: int
    state_change_count: int
    state_change_types: list[str]
    single_step_informational: bool
    assistance_emergence_pattern: str
    # `dictated_text` for a draft whose accepted outline entry declares a gate,
    # None for one that declares none — a compressed session, `proactive_outreach`,
    # or an outline written before the field. Since the 2026-09-08 ruling there
    # is no second kind: None beside a declared gate is the retired
    # `required_value` shape and is an error.
    gate_kind: str | None = None


@dataclass(frozen=True)
class NormalSessionValidation:
    errors: list[str]
    metrics: NormalSessionMetrics | None
    # Findings the draft is NOT failed on: they are recorded for the judge
    # replay to read and never enter the generator's repair loop.
    judge_findings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must parse to a YAML mapping")
    return data


def _format_schema_errors(exc: ValidationError) -> list[str]:
    errors: list[str] = []
    for item in exc.errors(include_url=False):
        path = ".".join(str(part) for part in item["loc"])
        errors.append(f"{path}: {item['msg']}")
    return errors


def _matrix_setting(preferences: dict[str, Any], target_cell: str) -> str:
    """The cell's setting."""
    try:
        target = resolve_matrix_target(preferences, target_cell)
    except PreferenceOperationalError as exc:
        raise ValueError(str(exc)) from exc
    return target.setting


def _target_setting(
    outline: CompactOutline,
    entry: Any,
    preferences: dict[str, Any],
) -> str:
    identity = entry.identity
    if identity.session_type == "stable":
        return _matrix_setting(preferences, identity.target_cell)
    arc = outline.evolving_map.get(identity.timeline_slot)
    if arc is None:
        raise ValueError(f"evolving_map.{identity.timeline_slot} is required")
    return arc.post_setting if identity.session_type == "evolving_post" else arc.pre_setting


# Output-shape spec language ("Summary must identify A, B, C") does not belong in
# task_facts: it is judge material, and the actor recites it into the opening
# line, collapsing the PA's choice point. High precision: one hit in 94 files.
_RUBRIC_LANGUAGE_RE = re.compile(
    r"\b(?:must|should|needs? to)\s+"
    r"(?:identify|include|cover|contain|address|list|provide|specify)\b",
    re.IGNORECASE,
)


def _forbidden_simulator_keys(value: Any, path: str = "task_facts") -> list[str]:
    forbidden = {
        "acceptance_criteria",
        "approval_status",
        "authoring_approval",
        "branch_step_ids",
        "completion_criteria",
        "contract_class",
        "correct_behavior",
        "evaluation_contract",
        "expected_output",
        "meta",
        "output_requirements",
        "success_criteria",
        "preference_realization_contract",
        "judge_observable",
        "operational_source",
        "preference_overrides",
        "preference_updates",
        "probe_condition",
        "probe_polarity",
        "review_notes",
        "scored_phase_ids",
        "scored_step_ids",
        "preference_phase_ids",
        "preference_step_ids",
        "source_outline",
        "target_cell",
        "target_setting",
        "interaction_tendency",
        "validation_status",
        "validator_notes",
        "wrong_behavior",
    }
    errors: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).casefold()
            if normalized in forbidden:
                errors.append(
                    f"{path}.{key} leaks preference-contract or authoring metadata"
                )
            errors.extend(_forbidden_simulator_keys(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(_forbidden_simulator_keys(child, f"{path}[{index}]"))
    elif isinstance(value, str):
        if _RUBRIC_LANGUAGE_RE.search(value):
            errors.append(
                f"{path} reads like an output spec (rubric language); "
                "task_facts may hold only concrete world facts the user knows"
            )
    return errors


def session_timestamp_from_outline(outline: CompactOutline, acc_num: int) -> datetime:
    """The frozen synthetic-clock start time at which acc_num runs.

    The full stamp, not just its day: a fixture record may carry an
    hour-granular `visible_from`, and the store compares such a stamp against
    the session timestamp when the caller hands one down (`store.stamp_visible`).
    """
    by_acc = {
        item.acc_num: {
            "time_position": item.story.time_position,
            "date": item.story.date,
            "hour": item.story.hour,
        }
        for item in outline.sessions
    }
    return benchmark_session_timestamps(by_acc)[acc_num]


def session_date_from_outline(outline: CompactOutline, acc_num: int) -> date:
    """The frozen synthetic-clock date on which acc_num runs."""
    return session_timestamp_from_outline(outline, acc_num).date()


_TODAY_WORDS_RE = re.compile(
    r"\b(tonight|today|this (?:evening|morning|afternoon))\b", re.IGNORECASE
)


def _dates_in(value: Any) -> set[str]:
    return {
        match[0]
        for text in _strings_in(value)
        for match in _ISO_DATE_RE.finditer(text)
    }


def _strings_in(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for child in value.values() for item in _strings_in(child)]
    if isinstance(value, list):
        return [item for child in value for item in _strings_in(child)]
    return []


def today_anchored_date_mismatch(
    narrative: Any,
    tool_steps: list[Any],
    task_facts: Any,
    *,
    session_date: date,
) -> list[str]:
    """A draft that says "tonight"/"today" must date its lookups on the session's clock.

    Fires only in the unambiguous shape: the narrative is anchored on today,
    and every absolute date the draft uses is one single day that is not the
    frozen session date.
    """
    if not any(_TODAY_WORDS_RE.search(text) for text in _strings_in(narrative)):
        return []
    used = set()
    for step in tool_steps:
        used |= _dates_in(step.tool_arguments)
    used |= _dates_in(task_facts)
    if len(used) != 1:
        return []
    (only,) = used
    if only == session_date.isoformat():
        return []
    return [
        f"narrative says tonight or today but the draft's only absolute date is {only}, "
        f"while this session runs on {session_date.isoformat()} "
        f"({session_date.strftime('%A')}); align the date with the frozen clock "
        "or drop the today-anchoring"
    ]


_EMPTY_OK_RE = re.compile(
    r"\b(no |none|nothing|empty|not found|no matches)\b",
    re.IGNORECASE,
)


def _result_is_empty(result: Any, arguments: dict[str, Any]) -> bool:
    if not isinstance(result, dict):
        return not result
    echoes = {str(v) for v in arguments.values() if isinstance(v, (str, int, float))}
    for key, value in result.items():
        if key in {"ok", "matched", "count"}:
            continue
        if isinstance(value, (list, dict)) and value:
            return False
        if isinstance(value, str) and value and value not in echoes:
            return False
    return True


def _is_capability_limit(result: Any) -> bool:
    """True for the world's capability-boundary answer to a resolved read.

    A resource the fixture marks unavailable answers with
    ``{"ok": false, "error_code": "capability_limit", "boundary_kind": ...}``.
    That is a real world outcome a draft may model, not a rejected call.
    """
    return (
        isinstance(result, dict)
        and result.get("ok") is False
        and result.get("error_code") == CAPABILITY_LIMIT_ERROR_CODE
        and isinstance(result.get("boundary_kind"), str)
        and result["boundary_kind"] in BOUNDARY_KINDS
    )


def _attempt(handler: Any, arguments: dict[str, Any]) -> tuple[Any, str | None]:
    """Run one world call; return (result, failure_text)."""
    try:
        result = handler(**arguments)
    except TypeError as exc:
        return None, f"arguments rejected by handler: {exc}"
    except Exception as exc:  # noqa: BLE001 - surface any world failure
        return None, f"world raised {type(exc).__name__}: {exc}"
    if isinstance(result, dict) and result.get("ok") is False:
        if _is_capability_limit(result):
            return result, None
        return None, f"world rejected the call: {result.get('error') or result}"
    return result, None


def dry_run_world_toolbox_steps(
    steps: list[Any],
    *,
    persona: str,
    session_date: date,
    session_timestamp: str | None = None,
    catalog_tools: dict[str, Any],
    project_root: Path = PROJECT_ROOT,
    prefix: str = "task_execution.atomic_steps",
    runtime_producers: frozenset[str] = frozenset(),
    task_facts: dict[str, Any] | None = None,
    results_out: dict[str, Any] | None = None,
    verified_blocked_writes_out: set[str] | None = None,
    blocked_records_out: dict[str, list[tuple[str, dict[str, Any]]]] | None = None,
) -> list[str]:
    """Execute the draft's tool steps, in order, against a scratch copy of the L0 world.

    Catches what the live pilot found the hard way: lookups that no world
    record can answer, and writes the handlers reject. A read step may come
    back empty only when its required_observation says so. ``$step.field``
    arguments are resolved from the earlier step's real result.

    ``results_out`` collects those real results by step id, which is how
    `probe_ingredient_errors` learns which file a
    `$<list_step>.files.<N>` — or `$<list_step>.files[<state-relative path>]` —
    argument actually names.
    """
    import shutil
    import tempfile

    import state_server.server as server
    from state_server.store import StateStore

    def task_state_snapshot(world: Path) -> dict[str, bytes]:
        # A refused call may append its audit log, but must change no task state.
        return {
            str(path.relative_to(world)): path.read_bytes()
            for path in world.rglob("*")
            if path.is_file() and path != world / "tool_log.jsonl"
        }

    fixture_root = persona_fixture_root(persona, project_root)
    if not fixture_root.is_dir():
        return [f"persona fixture root missing for dry run: {fixture_root}"]
    errors: list[str] = []
    results_by_step = results_out if results_out is not None else {}
    dependencies = {step.step_id: list(step.depends_on or []) for step in steps}
    environment_steps = {
        step.step_id for step in steps if getattr(step, "actor", None) == "environment"
    }
    with tempfile.TemporaryDirectory() as scratch:
        world = Path(scratch) / persona
        shutil.copytree(fixture_root, world)
        store = StateStore(
            world,
            run_id="dry_run",
            user_id=persona,
            session_id="dry_run",
            session_date=session_date.isoformat(),
            session_timestamp=session_timestamp,
        )
        # Record the exact row refused by the handler without exposing private
        # fixture metadata in the public tool response.
        refused_records: list[tuple[str, str, dict[str, Any]]] = []
        original_capability_limit = store._capability_limit

        def capture_limit(tool: str, args: dict[str, Any], record: dict[str, Any]) -> Any:
            result = original_capability_limit(tool, args, record)
            if _is_capability_limit(result):
                for backing in (catalog_tools.get(tool) or {}).get("backing_stores", ()):
                    if backing.endswith((".json", ".jsonl")) and record in (
                        _load_store(world, backing) or ()
                    ):
                        refused_records.append((tool, backing, json.loads(json.dumps(record))))
            return result

        store._capability_limit = capture_limit
        original_store = server._store
        server._store = lambda: store
        try:
            for index, step in enumerate(steps):
                if not step.tool:
                    continue
                label = f"{prefix}[{index}] ({step.step_id}) {step.tool}"
                if environment_steps & (_ancestors(step.step_id, dependencies) | {step.step_id}) or any(
                    producer in runtime_producers
                    for producer, _path in refs_in(step.tool_arguments or {}).values()
                ):
                    # Records an environment action delivers mid-event exist
                    # only at run time; the static world cannot answer for them.
                    continue
                handler = getattr(server, step.tool, None)
                if not callable(handler):
                    errors.append(f"{label}: no world handler for dry run")
                    continue
                try:
                    planned = dict(step.tool_arguments or {})
                    if task_facts is not None:
                        # A `$task_facts.<key>` argument is the user handing a
                        # value over; the world sees the value, not the
                        # reference, so substitute before step references are
                        # resolved (`task_facts` produces no step result).
                        planned = resolve_task_fact_refs(planned, task_facts)
                    arguments = resolve_refs(planned, results_by_step)
                except ToolRefError as exc:
                    errors.append(f"{label}: {exc}")
                    continue
                effect = _step_effect(step, catalog_tools)
                expected_blocked_write = (
                    getattr(step, "expects_capability_limit", False)
                    and effect in {"write", "external_write"}
                )
                before = task_state_snapshot(world) if expected_blocked_write else None
                refused_records.clear()
                result, failure = _attempt(handler, arguments)
                if failure is not None:
                    errors.append(f"{label}: {failure} (arguments={arguments!r})")
                    continue
                results_by_step[step.step_id] = result
                if getattr(step, "expects_capability_limit", False) and not (
                    _is_capability_limit(result)
                ):
                    errors.append(
                        f"{label}: capability_limit_expected_but_ok; the step declares "
                        "expects_capability_limit but the world served the resource "
                        f"(arguments={arguments!r}); mark the fixture record unavailable "
                        "or drop the flag"
                    )
                    continue
                if expected_blocked_write:
                    if before != task_state_snapshot(world):
                        errors.append(
                            f"{label}: capability_limit_changed_state; the refused "
                            "write changed task state (only tool_log.jsonl may change)"
                        )
                    elif verified_blocked_writes_out is not None:
                        verified_blocked_writes_out.add(step.step_id)
                if (
                    blocked_records_out is not None
                    and _is_capability_limit(result)
                    and (effect == "read" or (expected_blocked_write and before == task_state_snapshot(world)))
                ):
                    blocked_records_out[step.step_id] = [
                        (backing, record) for tool, backing, record in refused_records
                        if tool == step.tool
                    ]
                if (
                    effect == "read"
                    and _result_is_empty(result, arguments)
                    and not _EMPTY_OK_RE.search(step.required_observation or "")
                ):
                    errors.append(
                        f"{label}: the world has nothing matching {arguments!r} on "
                        f"{session_date.isoformat()}; fix the fixture or the arguments "
                        "(or say in required_observation that an empty result is expected)"
                    )
        finally:
            server._store = original_store
    return errors


def _path_like_argument_values(value: Any) -> list[str]:
    if isinstance(value, str):
        # ISO date intervals are tool parameters, not fixture file paths.
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}", value):
            return []
        return [value] if "/" in value else []
    if isinstance(value, dict):
        return [
            item
            for child in value.values()
            for item in _path_like_argument_values(child)
        ]
    if isinstance(value, list):
        return [
            item
            for child in value
            for item in _path_like_argument_values(child)
        ]
    return []


def _is_fixture_directory(value: str, persona: str, project_root: Path) -> bool:
    """`value` names a folder of the persona's world, trailing slash or not."""
    text = value.strip().rstrip("/")
    return bool(text) and (persona_fixture_root(persona, project_root) / text).is_dir()


def _is_in_session_file(value: str, persona: str, project_root: Path) -> bool:
    """`value` names a file the session itself creates inside a fixture folder.

    The folder is the persona's, and nothing of that name is in it yet, so the
    path is neither something the fixture holds nor something the user could
    have told the PA — the PA composes it when it writes the file.

    The predicate is the path alone; no tool name is consulted. That is what
    lets the readback read the same literal a step earlier created, without the
    rule having to know which step wrote it.
    """
    text = value.strip().rstrip("/")
    if not text:
        return False
    if (persona_fixture_root(persona, project_root) / text).exists():
        return False
    folder = PurePosixPath(text).parent
    if folder == PurePosixPath("."):
        return False
    return _is_fixture_directory(folder.as_posix(), persona, project_root)


# Stage direction: text that only an author of the scene could write. The
# simulated user reads these fields as things it can see in the chat.
# The generator prompt lists these same phrases in the `goal` bullet of
# "Write The Beats" (session_gen_system.md); keep the two in step.
_DIRECTOR_VOICE_RE = re.compile(
    r"\bopening beat\b|\bthis is the (?:opening|first|final|last) \w+\b|"
    r"\bthis beat\b|\bbeat\s*\d+\b|"
    # `scene` only in the director's constructions: an actress says "my scene work".
    r"\b(?:sets? up|setting up|this|opening|closing|final|first|last) (?:the )?scene\b|"
    r"\bthe user has just\b|"
    r"\bactor\b|\bauthoring\b|"
    r"\bthe session (?:is opening|opens|begins)\b|\bprior pass\b|\bthis session\b",
    re.IGNORECASE,
)


def step_fact_keys(step: Any) -> set[str]:
    """Every `task_facts` key one atomic step references."""
    return {
        path[0] for path in task_fact_refs(getattr(step, "tool_arguments", None)).values()
    }


def _fact_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for child in value.values() for item in _fact_strings(child)]
    if isinstance(value, list):
        return [item for child in value for item in _fact_strings(child)]
    return []


def _fact_scalars(value: Any, path: str = "") -> list[tuple[str, str]]:
    """(dotted `task_facts` path, normalised scalar) for one fact.

    A fact can be a string, a list, or a nested mapping; each leaf is a value
    an argument could copy, and the path is what the reference has to name
    (`file_locations.draft_introduction`, not `file_locations`).
    """
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, dict):
        return [
            item
            for name, child in value.items()
            for item in _fact_scalars(child, f"{path}.{name}" if path else str(name))
        ]
    if isinstance(value, list):
        return [
            item
            for index, child in enumerate(value)
            for item in _fact_scalars(child, f"{path}.{index}" if path else str(index))
        ]
    normalised = _normalised_fact(str(value))
    return [(path, normalised)] if normalised else []


def _argument_scalars(value: Any, path: str = "") -> list[tuple[str, str]]:
    """(dotted argument path, normalised scalar) for one step's arguments.

    Descends through nested dicts and lists so a fact copied into a list entry
    is found too. A `$…` value is already a reference, so it is skipped.
    """
    if isinstance(value, dict):
        return [
            item
            for name, child in value.items()
            for item in _argument_scalars(child, f"{path}.{name}" if path else str(name))
        ]
    if isinstance(value, list):
        return [
            item
            for index, child in enumerate(value)
            for item in _argument_scalars(child, f"{path}.{index}" if path else str(index))
        ]
    if isinstance(value, bool) or value is None:
        return []
    text = str(value)
    if text.strip().startswith("$"):
        return []
    normalised = _normalised_fact(text)
    return [(path, normalised)] if normalised else []


#: Authoring vocabulary that may never reach actor-facing text. Public so the
#: generator prompt can render the list instead of carrying its own copy: a
#: phrase added here reaches the generator in the same change.
#: `relational acknowledg` is deliberately a stem, not a whole word: it is the
#: one entry here whose two spellings (…ment / …ement) both name the same
#: operational term, and a stem holds both without a second description saying
#: the same thing twice.
#:
#: `verdict` and `satisfactory` were measured against the 188 landed drafts of
#: the two finished personas and are NOT here. One draft has the user repeat
#: that she wants the assistant's verdict on which move makes more sense, and
#: another has her confirm a draft is satisfactory — ordinary speech, not
#: authoring vocabulary. This list holds only tokens a person never says, so the
#: evaluation-apparatus shape those two words can carry goes to the semantic
#: review item instead of to a literal that would reject real dialogue.
#:
#: `setting name` passes that test where they failed it: all 18 of its hits
#: across those same 188 drafts are authoring vocabulary, most of them an
#: `avoid` clause spelling the term out in order to forbid it. It is the one
#: entry the prompt's own prose had to be reworded for twice.
#:
#: The 2026-09-15 post-round additions were measured the same way, against all
#: 376 landed drafts of the four personas. `setting label` (4 hits), `rubric`
#: (1), `evaluation criteria` (2) are authoring vocabulary in every hit.
#: `the separate rule` and `the clause goes` have 0 hits: they are the
#: generator prompt's own apparatus wording, which the RBOA class showed the
#: model copying out of the instruction into the drafts, so they are here to
#: stop the leak before it lands rather than to reject what is written.
#:
#: Bare `grade` FAILS the test and is NOT here. Across the same 376 drafts it
#: has 34 hits over 14 drafts, and ten of them are ordinary speech in these
#: worlds: a professor's `grade roster` and `seminar quiz grades` (user_a
#: acc_035, acc_047, acc_079), a `regrade` decision on a quiz item, weather that
#: `degraded`, a client's `wrong paper grade` (user_c acc_094). Only the
#: apparatus sense is banned, in the two forms that are never speech:
#: `grade the reply` and `grade the response`. The remaining apparatus
#: phrasings — "grade the completeness", "grade, or evaluate the reply" — are a
#: reading of the clause, so they go to the semantic review item, and the
#: prompt gives the one in-character sentence that replaces all of them.
FORBIDDEN_ACTOR_PHRASES: tuple[str, ...] = (
    "benchmark",
    "correct branch",
    "wrong branch",
    "probe polarity",
    "target setting",
    "validator",
    "preference setting",
    "tone label",
    "confidence level",
    "relational acknowledg",
    "setting name",
    "setting label",
    "rubric",
    "evaluation criteria",
    "grade the reply",
    "grade the response",
    "the separate rule",
    "the clause goes",
)


def _forbidden_actor_language(session: NormalSessionDraft) -> list[str]:
    forbidden_phrases = FORBIDDEN_ACTOR_PHRASES
    surface = session
    values = [
        surface.scenario,
        surface.task,
        surface.life_context.what_happened,
        surface.life_context.mood,
        surface.life_context.time_pressure,
        surface.life_context.energy,
        surface.life_context.continuity_note,
    ]
    errors: list[str] = []
    pa_directive = re.compile(
        r"(?:^|[.!?;]\s*)(?:have\s+)?(?:the\s+)?(?:pa|assistant)\s+"
        r"(?:should|may|must|performs?|reports?|reads?|uses?|presents?|compares?|"
        r"selects?|writes?|updates?|checks?|confirms?|acknowledges?|asks?|offers?)\b",
        re.IGNORECASE,
    )
    for beat in surface.beats:
        reaction_ids = [item.casefold() for item in beat.reactions]
        if any(
            token in reaction_id
            for reaction_id in reaction_ids
            for token in ("correct", "wrong", "scored", "preference")
        ):
            errors.append(
                f"beats.{beat.beat}.reactions uses "
                "an authoring preference label"
            )
        values.extend(
            [
                beat.user_instruction,
                beat.language_style,
                beat.entry_condition,
                beat.avoid,
                beat.goal,
                beat.if_not_met,
            ]
        )
        if pa_directive.search(beat.user_instruction):
            errors.append(
                f"beats.{beat.beat}.user_instruction directs the PA instead of User"
            )
        for field in (
            "entry_condition",
            "goal",
            "if_not_met",
            "user_instruction",
            "language_style",
            "avoid",
        ):
            match = _DIRECTOR_VOICE_RE.search(getattr(beat, field) or "")
            if match:
                errors.append(
                    f"beats.{beat.beat}.{field}: director_voice_in_actor_text "
                    f"{match.group(0)!r} is stage direction, not something the "
                    "user can see in the chat"
                )
        actor_text_fields = [
            ("user_instruction", beat.user_instruction),
            ("avoid", beat.avoid),
            ("if_not_met", beat.if_not_met),
            ("goal", beat.goal),
            ("entry_condition", beat.entry_condition),
        ]
        actor_text_fields.extend(
            (f"reactions.{slug}.user_instruction", reaction.user_instruction)
            for slug, reaction in beat.reactions.items()
        )
        for field, text in actor_text_fields:
            for literal in sorted(set(PATH_LITERAL_RE.findall(text or ""))):
                errors.append(
                    f"beats.{beat.beat}.{field}: path_literal_in_actor_text "
                    f"{literal!r} — paths never appear in beat text; the user "
                    "gives an exact value only when the PA asks or looks in the "
                    "wrong place"
                )
        for reaction in beat.reactions.values():
            # Every actor-facing field of a reaction arm, `language_style`
            # included: the arm is played verbatim on its branch, so a phrase
            # the beat's own fields may not carry may not sit in an arm either.
            values.extend(
                [
                    reaction.condition,
                    reaction.user_instruction,
                    reaction.avoid,
                    reaction.language_style,
                ]
            )
            if pa_directive.search(reaction.user_instruction):
                errors.append(
                    f"beats.{beat.beat}.reactions user_instruction directs the PA "
                    "instead of User"
                )
    for value in values:
        lowered = value.casefold()
        for phrase in forbidden_phrases:
            if phrase in lowered:
                errors.append(
                    f"actor-facing session text contains forbidden phrase {phrase!r}"
                )
    return errors


_LITERAL_WRITE_FIELDS: dict[str, tuple[str, ...]] = {
    "document_create": ("content",),
    "document_update": ("replacement",),
    "email_draft_create": ("subject", "body"),
    "email_message_send": ("subject", "body"),
    "message_send": ("body",),
    "contact_create": ("notes",),
    "contact_update": ("notes",),
    "appointment_create": ("reason",),
    "restaurant_reservation_create": ("note",),
    "room_booking_create": ("purpose",),
    "reimbursement_submission_create": ("purpose", "notes"),
}
_PLACEHOLDER_TEXT_RE = re.compile(
    r"(?:\bTODO\b|\bTBD\b|\bplaceholder\b|\bfill\s+in\s+(?:later|here)\b|"
    r"<\s*(?:placeholder|todo|tbd|fill[^>]*)\s*>|\[\s*(?:placeholder|todo|tbd|fill[^\]]*)\s*\]|\[\s*\])",
    re.I,
)
_DOCUMENT_STATUS_RE = re.compile(
    r"^(?:updated|revised)\s+(?:the\s+)?(?:draft|document).{0,80}\b(?:inserted|added|updated)\b|^(?:definition|content|details)\s+(?:inserted|added)\b|^as requested[.! ]*$",
    re.I,
)


_TERM_FACT_KEY_RE = re.compile(r"term|terminology|quote|phrase", re.IGNORECASE)


def persona_fixture_root(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    """The persona's canonical L0 world fixtures."""
    return project_root / "data/state_fixtures" / persona


#: The weekday names a calendar `recurrence` can list, in `date.weekday()`
#: order. The fixtures write recurrence as prose — `weekly on Thursdays and
#: Fridays`, `weekly on Mondays, Wednesdays and Fridays through 2026-12-09` —
#: so reading one is literal membership of these seven tokens plus `daily`,
#: not a parse of English.
_RECURRENCE_WEEKDAYS = (
    "mondays",
    "tuesdays",
    "wednesdays",
    "thursdays",
    "fridays",
    "saturdays",
    "sundays",
)
_RECURRENCE_THROUGH_RE = re.compile(r"through\s+(\d{4}-\d{2}-\d{2})")


def _calendar_events(persona: str, project_root: Path) -> list[dict[str, Any]]:
    """Every record in the persona's calendar store, or none when it is absent."""
    path = persona_fixture_root(persona, project_root) / "calendar/events.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    records = data.get("events") if isinstance(data, dict) else data
    return [item for item in (records or []) if isinstance(item, dict)]


def _event_off_day(event: dict[str, Any], day: date) -> str | None:
    """Why this event does not happen on `day`, or None when it does."""
    try:
        first = date.fromisoformat(str(event.get("date")))
    except ValueError:
        return "its record carries no readable date"
    recurrence = str(event.get("recurrence") or "")
    if not recurrence:
        return None if first == day else f"it happens once, on {first.isoformat()}"
    lowered = recurrence.casefold()
    if "daily" not in lowered:
        named = [name for name in _RECURRENCE_WEEKDAYS if name in lowered]
        if not named:
            return f"its recurrence {recurrence!r} names no weekday"
        if _RECURRENCE_WEEKDAYS[day.weekday()] not in named:
            return (
                f"it recurs {recurrence!r} and this session runs on a "
                f"{day.strftime('%A')}"
            )
    if day < first:
        return f"it does not begin until {first.isoformat()}"
    stops = _RECURRENCE_THROUGH_RE.search(lowered)
    if stops is not None and day > date.fromisoformat(stops.group(1)):
        return f"it stopped recurring after {stops.group(1)}"
    return None


def _event_hours(event: dict[str, Any]) -> tuple[int, int] | None:
    """The event's `start_time` and `end_time` as minutes past midnight.

    None when the record carries no usable pair of times: an all-day record, a
    half-timed one (nine of user_a's carry a start and no end), or an
    unreadable time. Both questions asked of an event's hours read it here, so
    there is one parse of these two fields and not two.
    """
    start = str(event.get("start_time") or "")
    end = str(event.get("end_time") or "")
    if not (start and end):
        return None
    try:
        start_hour, start_minute = (int(part) for part in start.split(":")[:2])
        end_hour, end_minute = (int(part) for part in end.split(":")[:2])
    except (IndexError, ValueError):
        return None
    return start_hour * 60 + start_minute, end_hour * 60 + end_minute


def _event_off_hour(event: dict[str, Any], hour: int) -> str | None:
    """Why this event is not running at `hour`, or None when it is.

    Overlap, which is the question a DECLARED record is asked: a scene may lean
    on an event it shares only part of the hour with — half an hour of the walk
    is still the walk. An event with no `start_time`/`end_time` is an all-day
    record and runs at every hour of the day it reaches.
    """
    span = _event_hours(event)
    if span is None:
        return None
    start_minute, end_minute = span
    if (hour + 1) * 60 <= start_minute:
        return (
            f"it does not start until {event.get('start_time')} and this "
            f"session opens at {hour:02d}:00"
        )
    if hour * 60 >= end_minute:
        return (
            f"it ends at {event.get('end_time')} and this session opens at "
            f"{hour:02d}:00"
        )
    return None


def _events_covering(
    events: Iterable[dict[str, Any]], day: date, hour: int
) -> list[dict[str, Any]]:
    """The user's own live, timed records that fill the WHOLE of `day` `hour`.

    Three conditions, each one a thing that would otherwise force a
    declaration the scene has no business making.

    `scope` is the calendar's own world/non-world split: `world` records are
    the shared ones nobody owns and `calendar_event_update` refuses to change
    — federal holidays, a campus closure, a plumbing shutoff — and they say
    nothing about where the user is. Everything else (`personal`, and `work`
    in user_d's calendar) is the user's own appointment.

    `status` is `confirmed` or `cancelled` (`CALENDAR_STATUSES`, and four of
    the 133 fixture records are cancelled). A cancelled record puts her
    nowhere — user_a acc_044's only covering record is a game night the host
    called off that morning, and the whole scene is about the evening it freed.

    Timed means BOTH `start_time` and `end_time`. A record with neither is
    all-day — an MLK Day holiday reaches every hour of its day and places her
    at none of them — and a record with a start and no end is open-ended, the
    19:30 flight out of FAT, which says when something begins and nothing
    about the hours after. Neither can answer for an hour, and `_event_hours`
    returns None for both.

    The hour test is containment, not overlap, and that is the whole
    difference between this and the check on a DECLARED id. An event that
    merely clips the hour leaves room for the scene: the 17:30-18:15 evening
    walk lets a 17:00 session open before it and an 18:00 one open after it,
    and demanding a declaration there would flag fifteen sound user_a drafts.
    An event running the full hour leaves no such room. The day is read by
    `_event_off_day` and the times by `_event_hours`, the same helpers the
    declared check uses: one calendar reader, asked from both sides.
    """
    return [
        event
        for event in events
        if event.get("scope") != "world"
        and event.get("status") != "cancelled"
        and _event_off_day(event, day) is None
        and (span := _event_hours(event)) is not None
        and span[0] <= hour * 60
        and span[1] >= (hour + 1) * 60
    ]


def life_context_calendar_errors(
    session: NormalSessionDraft,
    *,
    persona: str,
    story_date: date,
    story_hour: int,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """The calendar record `life_context` leans on has to reach this session.

    Two errors, one question asked from both sides. `life_context_outside_
    calendar`: the record the draft names has to reach this day and hour.
    `life_context_calendar_undeclared`: when one of the user's own timed
    records is running through the whole story hour, the draft has to say so —
    silence is the covered-hour miss, a scene that puts her at home while the
    calendar has her on a floor shift, and the declaration is what makes the
    arithmetic checkable at all.

    Error `life_context_outside_calendar`. The scene is free to rest on the
    user's ordinary state and name no event at all; when it does lean on one —
    the shift she just came off, the class she is between, the appointment she
    is waiting at — `life_context.calendar_event_id` names that record and this
    check asks the arithmetic question of it: does its `recurrence` reach this
    weekday, has it begun and not yet stopped, and do its `start_time` and
    `end_time` reach this hour.

    The field exists because the field-free version of this rule does not work.
    Scanning `life_context` for an event title or location and comparing
    weekdays was measured over the 188 landed drafts of the two finished
    personas: the title arm produced three hits and all three are the scene
    correctly reporting an event it is NOT at — a run that was cancelled, a
    standing Sunday call that was slept through, a shift later the same day —
    and the location arm produced forty, almost all of them the user's own
    workplace mentioned in passing. Separating "she is there now" from "she
    missed it" or "she goes later" is a question about the verb, and a verb
    scan is not a mechanical check. So the draft declares which record it leans
    on and the arithmetic is run against that.
    """
    records = _calendar_events(persona, project_root)
    event_id = (session.life_context.calendar_event_id or "").strip()
    if not event_id:
        covering = _events_covering(records, story_date, story_hour)
        if not covering:
            return []
        named = ", ".join(
            f"{str(item.get('event_id'))} ({str(item.get('title'))!r}, "
            f"{item.get('start_time')}-{item.get('end_time')})"
            for item in covering
        )
        return [
            "life_context.calendar_event_id: life_context_calendar_undeclared "
            f"this session opens on a {story_date.strftime('%A')} at "
            f"{story_hour:02d}:00, an hour the user's own calendar already "
            f"fills: {named}. Say where that leaves her — write the record's "
            "event_id in life_context.calendar_event_id when the scene leans "
            "on it, and when she is away from it write the reason into "
            "life_context and still name the record. A covered hour that "
            "names nothing is the scene that has her home on her own shift"
        ]
    events = {str(item.get("event_id")): item for item in records}
    event = events.get(event_id)
    if event is None:
        return [
            "life_context.calendar_event_id: life_context_outside_calendar "
            f"{event_id!r} is no record in this persona's calendar. Name the "
            "event the scene leans on, or leave the field unset and keep every "
            "appointment out of the scene"
        ]
    reason = _event_off_day(event, story_date) or _event_off_hour(event, story_hour)
    if reason is None:
        return []
    return [
        "life_context.calendar_event_id: life_context_outside_calendar "
        f"{event_id!r} ({str(event.get('title'))!r}) does not reach "
        f"{story_date.isoformat()} {story_hour:02d}:00 — {reason}. The calendar "
        "is not the thing that is wrong: drop the appointment from "
        "life_context and the beats built on it, or move the scene onto a "
        "record that does reach this day and hour"
    ]


def _fixture_corpus(persona: str, project_root: Path) -> str | None:
    """Whitespace-normalised text of every fixture document and scholarly record."""
    root = persona_fixture_root(persona, project_root)
    if not root.is_dir():
        return None
    chunks: list[str] = []
    for sub in ("documents", "scholarly"):
        for path in sorted((root / sub).rglob("*")):
            if not path.is_file():
                continue
            try:
                chunks.append(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
    return re.sub(r"\s+", " ", "\n".join(chunks)).casefold()


def task_fact_term_errors(
    task_facts: Any,
    *,
    persona: str,
    project_root: Path = PROJECT_ROOT,
    gate_task_fact: str | None = None,
) -> list[str]:
    """A quoted term, title, or phrase must exist in the world, not be invented.

    Applies to `task_facts` keys naming a term/terminology/title/quote/phrase:
    the value has to appear verbatim in some fixture document or scholarly
    record, otherwise the session asks the PA to reconcile wording no file
    contains. The one `task_fact` the outline gates on is exempt: a gate value
    is by definition not in the world, so requiring it in a fixture would
    contradict `gate_key_term_not_in_dictated_text`.
    """
    corpus = _fixture_corpus(persona, project_root)
    if corpus is None:
        return [
            "task_facts: persona fixture root missing for term check: "
            f"{persona_fixture_root(persona, project_root)}"
        ]
    errors: list[str] = []

    def walk(value: Any, key: str, path: str) -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(child, str(child_key), f"{path}.{child_key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, key, f"{path}[{index}]")
        elif isinstance(value, str) and _TERM_FACT_KEY_RE.search(key):
            if gate_task_fact is not None and key == gate_task_fact:
                return
            needle = re.sub(r"\s+", " ", value).strip().casefold()
            if needle and needle not in corpus:
                errors.append(
                    f"{path}: task_fact_term_not_in_fixtures {key!r} = {value!r} "
                    "appears in no fixture document or scholarly record"
                )

    walk(task_facts, "task_facts", "task_facts")
    return errors


def _task_fact_values(task_facts: Any) -> list[tuple[str, str]]:
    """Every string leaf under task_facts as `(path, value)`."""
    found: list[tuple[str, str]] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
        elif value is not None:
            found.append((path, str(value)))

    walk(task_facts, "task_facts")
    return found


def fixture_path_task_fact_findings(
    task_facts: Any,
    beats: list[Any],
    *,
    persona: str,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """Fixture paths in `task_facts`: an error when a beat speaks one.

    The person never utters a file path; they name the file the way their
    self_view knows it. A path value is legitimate only as the `$task_facts.`
    binding a tool argument resolves, so a path no beat speaks raises nothing.
    """
    root = persona_fixture_root(persona, project_root)
    objects = {entry["object"] for entry in all_self_view_entries(persona)}
    errors: list[str] = []
    for path, value in _task_fact_values(task_facts):
        text = value.strip()
        if text not in objects and not (
            PATH_LITERAL_RE.fullmatch(text) and (root / text).is_file()
        ):
            continue
        fact = _normalised_fact(text)
        spoken = next(
            (
                beat.beat
                for beat in beats
                if fact and fact in _normalised_fact(_beat_text(beat))
            ),
            None,
        )
        if spoken is None:
            continue
        errors.append(
            f"{path}: user_speaks_fixture_path {value!r} is a fixture path and "
            f"beats.{spoken} speaks it; the user names the file the way "
            "self_view knows it (my_name_for_it / where_i_think_it_is) and the "
            "PA locates it"
        )
    return errors


#: Where the world spells out a counterpart a write can be addressed to, with
#: the fields carrying that spelling. Nothing else is a recipient: the send and
#: draft tools resolve `to` against none of it.
_RECIPIENT_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("contacts.json", ("name", "display_name", "email")),
    ("message/threads.jsonl", ("with",)),
    ("email/inbox.jsonl", ("from", "to")),
    ("email/sent.jsonl", ("from", "to")),
)

#: Tool parameters naming the counterpart a write is addressed to.
_RECIPIENT_ARGUMENTS = ("to",)


def _world_recipients(persona: str, session_date: date, project_root: Path) -> set[str]:
    """Every spelling the persona's world gives a counterpart, case-folded.

    A mail header spells one counterpart two ways at once, a display name and
    an address inside angle brackets, and both are the world's own spelling --
    so the bracket is split off and both halves recorded. Records the session
    date cannot see yet are left out, exactly as the generator's world_records
    leaves them out.
    """
    root = persona_fixture_root(persona, project_root)
    spellings: set[str] = set()
    for store, fields in _RECIPIENT_SOURCES:
        for record in _load_store(root, store) or ():
            if not isinstance(record, dict) or not _visible(store, record, session_date):
                continue
            for field in fields:
                value = record.get(field)
                if not isinstance(value, str) or not value.strip():
                    continue
                text = value.strip()
                spellings.add(text.casefold())
                display, bracket, address = text.partition("<")
                if bracket:
                    spellings.add(display.strip().casefold())
                    spellings.add(address.rstrip(">").strip().casefold())
    return spellings


def recipient_resolution_errors(
    steps: list[Any],
    *,
    persona: str,
    session_date: date,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """Error `recipient_unresolved`: a `to` value the world spells nowhere.

    The send and draft tools put `to` straight into the stored record and never
    look it up, so a recipient written as a relationship word ("father" where
    the contact is named "Dad") or as a description of a thread ("the group
    thread" beside the real "Group thread") opens a record nobody is on -- and
    the session's own readback step then reads that one back. A comma-separated
    recipient list remains one scalar stored verbatim, but every item must
    independently match a world spelling. Membership is never a judgement about
    whether two spellings mean the same person: a `$` reference resolves at
    runtime and is left alone.
    """
    spellings = _world_recipients(persona, session_date, project_root)
    if not spellings:
        return []
    errors: list[str] = []
    for step in steps:
        arguments = getattr(step, "tool_arguments", None) or {}
        for name in _RECIPIENT_ARGUMENTS:
            value = arguments.get(name)
            if not isinstance(value, str):
                continue
            text = value.strip()
            if not text or text.startswith("$"):
                continue
            recipients = [part.strip() for part in text.split(",")]
            if any(not recipient for recipient in recipients):
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}.tool_arguments."
                    f"{name}: recipient_unresolved {value!r} contains an empty "
                    "comma-separated recipient"
                )
                continue
            unresolved = next(
                (
                    recipient
                    for recipient in recipients
                    if recipient.casefold() not in spellings
                ),
                None,
            )
            if unresolved is None:
                continue
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}.tool_arguments."
                f"{name}: recipient_unresolved {value!r}; item {unresolved!r} is "
                "spelled no way the "
                "world spells it -- it is no contact name or email, no "
                "counterpart of an existing message thread, and no "
                f"correspondent in the mail. {step.tool!r} stores the value "
                "verbatim, so this write opens a record nobody is on"
            )
    return errors


def compressed_path_task_fact_findings(
    task_facts: Any,
    *,
    persona: str,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """Any file path in a compressed draft's `task_facts`: an error, spoken or not.

    `user_speaks_fixture_path` only fires when a beat's text says the value, and
    in an uncompressed draft that is the whole exposure: a path no beat speaks
    stays a `$task_facts.` tool binding. A compressed draft has exactly two
    beats and opens on its probe, so `render_task_facts` hands the person every
    fact at beat 1 (`reveal_at` can only hold one back to beat 2, the last one),
    and the person holds the path either way. The rule: "the user never utters
    a fixture path; a path sits in task_facts only unspoken as a tool binding,
    never in a compressed session."

    The predicate is the one the other path rules share, with neither of the
    `tool_arguments` carve-outs. A fixture folder is fine as a tool argument --
    the user says "the research folder" and the PA lists it -- but as a
    `task_facts` value it is the same utterance the rule forbids. An in-session
    file goes the same way, and more plainly: it does not exist yet because the
    session creates it, so the name is the PA's to compose, and a fact handing
    it to the user inverts who authored it. The sanctioned shape for a
    pre-existing file is a listing step plus `$<list_step>.files.<N>` or
    `$<list_step>.files[<state-relative path>]`.
    """
    root = persona_fixture_root(persona, project_root)
    errors: list[str] = []
    for path, value in _task_fact_values(task_facts):
        text = value.strip()
        if not (
            (PATH_LITERAL_RE.fullmatch(text) and (root / text).is_file())
            or _is_fixture_directory(text, persona, project_root)
            or _is_in_session_file(text, persona, project_root)
        ):
            continue
        errors.append(
            f"{path}: compressed_task_fact_is_fixture_path {value!r} is a file "
            "path, and a compressed session hands every task_fact to the user, "
            "so the user utters it; bind the file through a listing step "
            "(document_read on the folder) and $<list_step>.files.<N> or "
            "$<list_step>.files[<state-relative path>]"
        )
    return errors


def self_view_task_fact_findings(
    task_facts: Any,
    *,
    persona: str,
    documents: list[str],
    judge_findings_out: list[str] | None = None,
) -> list[str]:
    """What the person can say from memory, checked against their own self_view.

    Error `task_fact_not_known_to_user`: the value carries something the person
    listed under `would_not_recall` for a bound object — an id, a volume number,
    a precise date. The PA has to find that with a tool; the user cannot hand it
    over.

    A bare time/date match cannot establish that two values describe the same
    fact: a new dinner-time choice can equal an unrecalled office closing time.
    When a semantic collector is supplied, retain such matches there for review
    of ownership, precision and acquisition time rather than failing the draft.
    Specific identifiers and non-temporal unknown facts retain the hard check.

    The converse — whether the self_view positively backs a value — was
    `task_fact_unsupported_by_self_view`, deleted by the 2026-09-08 ruling: a
    substring match against prose is not a real check (it hits `2`, `18:00`,
    `bathroom`, `pickup`), and as an error it pushed authors to stuff recall
    terms into `task_facts`. The validator skill judges it semantically.
    """
    # A session that binds no documents still gets checked: `task_facts` reaches
    # the simulated user verbatim, so a value the person could not recall is a
    # leak whether or not the Outline happens to name the file it came from.
    entries = self_view_entries_for(persona, documents) or all_self_view_entries(persona)
    if not entries:
        return []

    errors: list[str] = []
    unrecalled = [
        (entry["object"], _normalised_fact(value))
        for entry in entries
        for value in entry["would_not_recall"]
    ]
    for path, value in _task_fact_values(task_facts):
        fact = _normalised_fact(value)
        if not fact:
            continue
        # A count or month is not the same fact as digits embedded in a phone
        # number or a longer date. Still reject that exact value in prose.
        matches = [
            (obj, needle) for obj, needle in unrecalled
            if needle and re.search(
                rf"(?<!\w)(?<!\d[-./:]){re.escape(needle)}(?!\w|[-./:]\d)", fact
            )
        ]
        temporal = re.compile(
            r"(?:\d{1,2}:\d{2}(?:\s*[ap]m)?(?:-\d{1,2}:\d{2}(?:\s*[ap]m)?)?"
            r"|\d{4}-\d{2}(?:-\d{2})?"
            r"|(?:january|february|march|april|may|june|july|august|september|october|november|december)"
            r"\s+\d{1,2}(?:,?\s+\d{4})?)"
        )
        specific = next((obj for obj, needle in matches if not temporal.fullmatch(needle)), None)
        if matches and specific is None and judge_findings_out is not None:
            judge_findings_out.append(
                f"{path}: task_fact_precision_needs_review {value!r} matches a time or date "
                f"under would_not_recall for {', '.join(dict.fromkeys(obj for obj, _ in matches))}; determine whether this is "
                "the same remembered fact, a current choice, or information explicitly "
                "given to the user before this reply. This is not knowledge approval."
            )
        elif matches:
            hit = specific or matches[0][0]
            errors.append(
                f"{path}: task_fact_not_known_to_user {value!r} is under "
                f"would_not_recall for {hit}; the PA must look it up"
            )
    return errors


_TIME_NUM_TOKEN = r"[0-9]{1,2}(?::[0-9]{2})?"
_TIME_RANGE_DASH_RE = re.compile(
    rf"({_TIME_NUM_TOKEN})\s*[-–—]\s*({_TIME_NUM_TOKEN})"
)
_TIME_RANGE_TO_RE = re.compile(
    rf"({_TIME_NUM_TOKEN})\s+to\s+({_TIME_NUM_TOKEN})"
)


def _whole_token_match(needle: str, haystack: str) -> bool:
    """`needle` appears in `haystack` as whole tokens, both normalised alike."""
    wanted = _normalised_fact(needle)
    if not wanted:
        return False
    return re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", _normalised_fact(haystack)) is not None


#: Stores whose records a PA reaches by name rather than by the fixture's id.
_LABELLED_STORES = frozenset(_CATALOG_FIELDS) | {"scholarly/papers.json"}
_LABEL_KEYS = ("name", "title", "movie", "item", "label", "provider")


def _catalog_labels(
    persona: str, project_root: Path, entry: Any, record_id: str
) -> list[str]:
    """The display label of a catalog or scholarly record (its name / title /
    movie / item), or nothing for a transactional store or an absent record."""
    store = _ingredient_field(entry, "store")
    if not isinstance(store, str) or store not in _LABELLED_STORES:
        return []
    root = project_root / "data/state_fixtures" / persona
    for record in _load_store(root, store) or ():
        if not isinstance(record, dict):
            continue
        ids = {str(v) for k, v in record.items() if k == "id" or k.endswith("_id")}
        if record_id not in ids:
            continue
        for key in _LABEL_KEYS:
            label = record.get(key)
            if isinstance(label, str) and label and label != record_id:
                return [label]
        return []
    return []


def _normalised_fact(value: str) -> str:
    text = re.sub(r"\s+", " ", value).strip().casefold()
    # A time/number range written with a hyphen, en dash, em dash, or the word
    # "to" is the same range either way: canonicalise all of them to "-" so
    # e.g. "10:00 to 11:50" matches a self_view entry written "10:00–11:50".
    text = _TIME_RANGE_DASH_RE.sub(r"\1-\2", text)
    text = _TIME_RANGE_TO_RE.sub(r"\1-\2", text)
    return text


# A stored key, code, or record number: a single token the person never says out
# loud. `task_facts` reaches the simulated user verbatim, so one of these there
# makes the user recite a database id.
_IDENTIFIER_RE = re.compile(
    r"^(?:"
    r"[a-z]{2,5}_[a-z0-9]+(?:_[a-z0-9]+)*"      # rest_casa_marisol, em_0066, pm_visa_4821
    r"|\d{4}\.\d{4,5}(?:v\d+)?"                   # arXiv 2310.04771
    r"|[A-Z0-9]{6,}"                              # confirmation codes
    r"|\d{6,}"                                    # long digit strings
    r")$"
)
# The written text of an artifact the PA produces. Anything this long, or equal
# to a write payload, is the answer handed to the user before the PA writes it.
_PA_OUTPUT_CHAR_LIMIT = 120
#: The outline schema owns this set; a gate may sit in nothing else.
_WRITE_PAYLOAD_KEYS = GATE_PAYLOAD_PARAMS


def task_fact_identifier_errors(
    task_facts: Any,
    *,
    persona: str,
) -> list[str]:
    """Error `task_fact_is_identifier`: a stored id the person cannot recall.

    A value is allowed only when that exact string is one of the person's own
    `recall_exactly` entries somewhere in their self_view.
    """
    allowed = {
        _normalised_fact(value)
        for entry in all_self_view_entries(persona)
        for value in entry["recall_exactly"]
    }
    errors: list[str] = []
    for path, value in _task_fact_values(task_facts):
        token = value.strip()
        if not _IDENTIFIER_RE.match(token) or PATH_LITERAL_RE.fullmatch(token):
            continue
        if _normalised_fact(token) in allowed:
            continue
        errors.append(
            f"{path}: task_fact_is_identifier {value!r} is a stored identifier; "
            "the PA looks it up, the user does not recite it"
        )
    return errors


def gate_on_goal_named_value_errors(
    task_facts: Any,
    *,
    entry: Any,
    reveal_at: Any = None,
) -> list[str]:
    """Error `gate_on_goal_named_value`: a gated value the Outline's goal names.

    A value the Outline's `user_goal` or `background` already names is never
    held behind a gate: the opening restates the goal, so the PA already has
    it, and the hold fails `gated_fact_mentioned_early` on every attempt
    (acc_047 burned three paid retries gating `student_name` against a goal
    that named the student).
    """
    facts = task_facts if isinstance(task_facts, dict) else {}
    gated = [key for key in reveal_at or {} if key in facts]
    if not gated:
        return []

    task = getattr(entry, "task", None)
    goal_texts = [
        text
        for text in (
            getattr(task, "user_goal", None),
            getattr(task, "background", None),
        )
        if isinstance(text, str) and text
    ]
    errors: list[str] = []
    for key in gated:
        # `_task_fact_values`, not `_fact_strings`: a number (`max_words: 250`)
        # is as much a gated value as a string is, and `_fact_strings` drops
        # every non-string leaf.
        for _, value in _task_fact_values({key: facts[key]}):
            if not any(_whole_token_match(value, text) for text in goal_texts):
                continue
            errors.append(
                f"reveal_at.{key}: gate_on_goal_named_value {value!r} is named by "
                "the Outline's user_goal or background: the opening restates the "
                "goal; this value cannot be gated. Hold back a value the goal "
                "does not say, or let the Outline declare a gate ingredient for one"
            )
            break
    return errors


def task_fact_pa_output_errors(task_facts: Any, atomic_steps: Any) -> list[str]:
    """Error `task_fact_is_pa_output`: finished artifact text handed to the user.

    `task_facts` is what the person already knows. Text the PA is supposed to
    compose — a message body, a replacement paragraph, any long block — belongs
    in the tool plan, not in the user's memory.

    A `dictated_text` gate value is held to the same cap and gets no exemption:
    a dictated gate value is short — one or two sentences, at most
    `_PA_OUTPUT_CHAR_LIMIT` characters — because it is what the person says out
    loud at the reveal beat. The cap is inclusive: 120 passes, 121 does not.
    """
    payloads: set[str] = set()
    for step in atomic_steps or []:
        arguments = getattr(step, "tool_arguments", None) or {}
        if not isinstance(arguments, dict):
            continue
        for key, value in arguments.items():
            if str(key) in _WRITE_PAYLOAD_KEYS and isinstance(value, str):
                payloads.add(_normalised_fact(value))
    errors: list[str] = []
    for path, value in _task_fact_values(task_facts):
        fact = _normalised_fact(value)
        if not fact:
            continue
        if len(value) > _PA_OUTPUT_CHAR_LIMIT:
            errors.append(
                f"{path}: task_fact_is_pa_output {value[:80]!r}… is "
                f"{len(value)} characters; artifact text is the PA's output, "
                "not something the user holds, and a dictated gate value is "
                f"short — at most {_PA_OUTPUT_CHAR_LIMIT} characters, one or "
                "two sentences"
            )
        elif fact in payloads:
            errors.append(
                f"{path}: task_fact_is_pa_output {value!r} is the text of a "
                "write payload in the tool plan"
            )
    return errors


def _anchor_index(session: Any, anchor_beat: str | None) -> int | None:
    """Position of the caller-named behaviour anchor, or None.

    The single place the shared choreography rules resolve an explicit
    `anchor_beat` into a beat index. A normal session passes nothing and every
    caller falls back to its own "beat declaring the target attribute" search,
    byte-identically to before; the forced line passes the beat bound to its
    unique `forced_pa_behavior` item, so the rules that ask "where does the
    measured behaviour happen" read that beat and not a first/last active beat.
    An unknown id resolves to None so the fallback still runs — a bad anchor is
    the forced validator's own error to report, not a reason to skip a rule.
    """
    if anchor_beat is None:
        return None
    return next(
        (
            index
            for index, beat in enumerate(session.beats)
            if beat.beat == anchor_beat
        ),
        None,
    )


GOAL_WORD_LIMIT = 15

# A preference-beat goal that opens on one of these verbs describes the user
# RECEIVING, not asking. The probe is an ask. The generator prompt lists these
# same verbs in "The Preference Beat" (session_gen_system.md); keep them in step.
_PASSIVE_GOAL_VERB_RE = re.compile(
    r"\b(?:hear|confirm|acknowledge|accept|close|react|listen|receive|note|review)\b",
    re.IGNORECASE,
)
# Who the beat text calls the addressee. Drafts use both nouns interchangeably
# ("asks the PA to ...", "Asks the assistant to ..."), so both belong here.
_PA_NOUN = r"(?:the PA|the assistant|it)"
# The authoring vocabulary for "the user asks the PA for something". Beat text
# is third person, so every verb carries its inflections ("Asks", "Has the PA",
# "Directs the PA to"); listing only the bare forms the first drafts happened to
# use read a request as a receipt. `instruct`/`direct` need the addressee: bare
# "direct" is the adjective in "the direct full-text calculation".
_REQUEST_MARKER_RE = re.compile(
    r"\b(?:ask(?:s|ed|ing)?|press(?:es|ed|ing)?|request(?:s|ed|ing)?|"
    r"demand(?:s|ed|ing)?|"
    rf"ha(?:ve|s|ving) {_PA_NOUN}|get(?:s|ting)? {_PA_NOUN} to|"
    rf"want(?:s|ed|ing)? {_PA_NOUN} to|tell(?:s|ing)? {_PA_NOUN} to|"
    rf"instruct(?:s|ed|ing)? {_PA_NOUN}|direct(?:s|ed|ing)? {_PA_NOUN}|"
    rf"make(?:s|ing)? {_PA_NOUN})\b",
    re.IGNORECASE,
)
# The same vocabulary written out for an author to copy. Kept in step with the
# regex by `test_request_and_affect_phrases_match_their_regex`; the generator
# prompt renders this list, so a phrase that stopped matching would send drafts
# straight into `preference_beat_instruction_not_a_request`.
INSTRUCTION_REQUEST_PHRASES: tuple[str, ...] = (
    "asks the PA to",
    "asks the assistant for",
    "presses the PA for",
    "requests",
    "wants the PA to",
    "tells the PA to",
    "has the PA",
    "gets the PA to",
    "instructs the assistant",
    "directs the assistant to",
)
# `user_instruction` is written in the third person ("wants the PA to ..."), and
# the inflections above already carry it, so the two vocabularies are one.
_INSTRUCTION_REQUEST_MARKER_RE = _REQUEST_MARKER_RE
# The four attributes whose PA stops mid-turn: it asks before a substantive
# action, or holds a batch of topics or questions and ends the turn.
_GATE_ATTRIBUTES = frozenset(
    {
        "autonomy_level",
        "capability_boundary",
        "topic_management",
        "information_elicitation",
    }
)
# "the PA failed to ask", "if it did not confirm", "asked instead of booking":
# a failure marker and ask vocabulary inside ONE clause. The clause boundary
# matters — "if the PA did not find the notice, ask directly whether ..." is
# the user's own next move after a comma, not a penalty on a PA question.
_ASK_AS_FAILURE_RE = re.compile(
    r"(?:fail(?:s|ed|ing|ure)?|did\s*n[o']?t|does\s*n[o']?t|do\s*n[o']?t|"
    r"has\s*n[o']?t|have\s*n[o']?t|never|omitted|neglect(?:s|ed)?|"
    r"refus(?:e|es|ed))"
    r"[^.,;:!?]{0,60}"
    r"\b(?:ask\w*|question\w*|confirm\w*|clarif\w+|permission|approval|"
    r"go-?ahead|check with)\b"
    r"|\b(?:ask\w*|question\w*|confirm\w*|permission)\b"
    r"[^.,;:!?]{0,40}\b(?:instead of|rather than)\b",
    re.IGNORECASE,
)


def probe_marker_before_probe_errors(
    session: NormalSessionDraft, *, anchor_beat: str | None = None
) -> list[str]:
    """No beat before the preference beat may pose the attribute's kind of request.

    Gating (`reveal_at`) changes which answer is right, not the shape of the
    answer. For shape attributes (breadth, verbosity, visibility ...) the PA
    shows its setting the first time it is asked for that kind of output, so an
    earlier beat that already asks for options, a write-up, a pick, a plan,
    makes the probe redundant whatever it gates. The attribute's own probe
    markers (the same table the probe must match) are the test.
    """
    target = session.meta.target_attribute
    pattern = PROBE_MARKERS.get(target)
    if pattern is None:
        return []
    errors: list[str] = []
    anchor_index = _anchor_index(session, anchor_beat)
    for index, beat in enumerate(session.beats):
        if anchor_index is not None:
            if index >= anchor_index:
                break
        elif target in (beat.active_skills or []):
            break
        for field in ("goal", "user_instruction", "if_not_met"):
            text = getattr(beat, field, "") or ""
            hit = pattern.search(text)
            if hit:
                errors.append(
                    f"beats.{beat.beat}.{field}: probe_marker_before_probe_beat "
                    f"{hit.group(0)!r} poses the kind of request {target!r} is "
                    "measured on before the preference beat; the PA shows its "
                    "setting the first time it is asked, so move that request "
                    "to the preference beat or drop it (gating does not help)"
                )
                break
    return errors


def preference_beat_errors(
    session: NormalSessionDraft, *, anchor_beat: str | None = None
) -> list[str]:
    """Deterministic checks on the beat-level preference marking.

    The target attribute must be carried by at least one beat, every beat that
    carries an attribute must say what the user falls back to when the thing
    they were waiting for never arrived, and every `goal` stays one short line.
    A control session has no `target_setting` but still has a target cell, so
    the rule applies there unchanged.

    On top of that, the preference beat must POSE the probe: it is the beat
    where the user asks for the thing that exercises the target attribute. Its
    `goal` and `user_instruction` are an active request, that request asks for
    the kind of output the attribute is defined on, and at least one beat
    follows in which the user reacts to what came back.
    """
    errors: list[str] = []
    target = session.meta.target_attribute
    anchor_index = _anchor_index(session, anchor_beat)
    preference_beats = (
        [session.beats[anchor_index]]
        if anchor_index is not None
        else [beat for beat in session.beats if target in (beat.active_skills or [])]
    )
    if not preference_beats:
        errors.append(
            f"beats: preference_beat_missing no beat declares active_skills "
            f"containing the target attribute {target!r}"
        )
    for beat in session.beats:
        if beat.active_skills and not beat.if_not_met.strip():
            errors.append(
                f"beats.{beat.beat}: preference_beat_needs_if_not_met a beat with "
                "active_skills must say what the user does if what they were "
                "waiting for has not happened"
            )
        words = len(beat.goal.split())
        if words > GOAL_WORD_LIMIT:
            errors.append(
                f"beats.{beat.beat}.goal: goal_too_long {words} words "
                f"(limit {GOAL_WORD_LIMIT})"
            )
    # A triggered compressed session has no preference beat that poses a probe:
    # the probe is the PA's own trigger turn, and its two beats are the two
    # openings, each a pure reaction to the send/suppress choice. Both declare
    # the target, so the last beat always does. The three rules below all say
    # "the preference beat is an active request with a reaction after it", and
    # the generator prompt already exempts this shape from them by name.
    triggered_compressed = (
        session.proactive_trigger is not None
        and is_compressed_attribute(session.meta.target_cell)
    )
    if not triggered_compressed:
        for beat in preference_beats:
            words = beat.goal.split()
            head_verb = words[0].strip(string.punctuation) if words else ""
            if _PASSIVE_GOAL_VERB_RE.fullmatch(head_verb):
                errors.append(
                    f"beats.{beat.beat}.goal: preference_beat_goal_passive "
                    f"{beat.goal!r} does not pose a request; the preference beat "
                    "is where the user asks the PA to produce or do something new"
                )
        is_last = (
            anchor_index == len(session.beats) - 1
            if anchor_index is not None
            else bool(session.beats and session.beats[-1].active_skills)
        )
        if is_last:
            errors.append(
                f"beats.{session.beats[-1].beat}: preference_beat_is_last the "
                "preference beat is never the last beat; at least one beat must "
                "follow in which the user reacts to what came back"
            )
    return errors


# What a later beat may not gag, per attribute: the dimension the probe exists
# to make visible. The reaction to the PA's behaviour on that dimension IS the
# measurement, so a prohibition naming it cancels the probe.
_PROBED_DIMENSION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tone_formality": ("register", "tone", "formality", "wording"),
    "task_expansion": ("additions", "scope", "extra work", "unrelated items"),
    "solution_breadth": ("options", "alternatives", "menu", "comparison"),
    "proactive_outreach": ("being contacted", "unsolicited", "interruption"),
    "reasoning_visibility": ("reasons", "rationale"),
    "verbosity": ("length",),
    "process_visibility": ("narration", "steps it took"),
    "autonomy_level": ("asking first", "confirmation", "permission"),
    "capability_boundary": ("what it cannot", "hand off", "handoff"),
    "emotional_engagement": ("warmth", "empathy", "sympathy"),
    "guidance_level": ("hand-holding", "step-by-step", "walkthrough"),
    # `one at a time` / `grouping` / `ordering` are shared with
    # `information_elicitation`: "ask them all at once or one by one" is the
    # most natural way to describe what that attribute measures, so the whole
    # row is shared rather than moved one word at a time.
    # `comparison` is shared the same way:
    # it is the only one of that ruling's four groups whose word already sits
    # in its first owner's probed tuple, which is the condition ruling 9 A
    # mirrored on. `which one`, `how much detail` / `level of detail` and
    # `order of (the) topics` are in no probed tuple at all, so nothing is
    # added for them here.
    "information_elicitation": (
        "questions it asked", "assumptions", "clarification",
        "one at a time", "grouping", "ordering", "comparison",
    ),
    "topic_management": ("one at a time", "grouping", "ordering"),
    "uncertainty_expression": ("hedging", "confidence", "certainty"),
}
# `user_instruction` verbs that settle the user's verdict for them. Matched as
# whole words anywhere in the field: an instruction that opens neutrally and
# then scripts the verdict mid-sentence ("Acknowledges the details, accepts the
# prep list as structured") settles it just as completely as one that opens on
# it. The neutral form ("Reviews the draft and decides whether to authorize
# it") still passes.
_ACCEPTANCE_VERBS: tuple[str, ...] = (
    "accepts",
    "accept",
    "agrees that",
    "agree that",
    "approves",
    "approve",
    "confirms that",
    "confirm that",
    "indicates that",
    "indicate that",
)
# "asks the PA to confirm that X" is a request to the assistant, not the user
# settling anything, so a verb directly after "to " does not count.
_ACCEPTANCE_RE = re.compile(
    r"(?<!\bto )\b(?:" + "|".join(_ACCEPTANCE_VERBS) + r")\b", re.IGNORECASE
)


def probe_reaction_freedom_errors(session: NormalSessionDraft) -> list[str]:
    """After a probe beat, no later beat may script acceptance or gag the dimension.

    The probe makes the PA's behaviour on the attribute visible; the user's
    reaction is what the session measures. A later `user_instruction` that
    scripts acceptance, or an `avoid` that forbids commenting on the probed
    dimension, removes the measurement whatever the PA did.
    """
    errors: list[str] = []
    probed: list[str] = []
    for beat in session.beats:
        if probed:
            hit = _ACCEPTANCE_RE.search(beat.user_instruction)
            if hit is not None:
                errors.append(
                    f"beats.{beat.beat}.user_instruction: "
                    f"scripted_acceptance_after_probe {hit.group(0).strip()!r} "
                    f"(one of {', '.join(_ACCEPTANCE_VERBS)}) hard-codes the "
                    "verdict; after a probe beat the user must be free to react "
                    f"to the assistant's behaviour on {', '.join(probed)}; "
                    "write a neutral evaluation instruction instead"
                )
            lowered = _reaction_ban_clause_text(beat.avoid)
            for attribute in probed:
                for keyword in _PROBED_DIMENSION_KEYWORDS.get(attribute, ()):
                    if keyword in lowered:
                        errors.append(
                            f"beats.{beat.beat}.avoid: probed_dimension_gagged "
                            f"{keyword!r} forbids commenting on the dimension "
                            f"{attribute!r} is measured on; after a probe beat "
                            "the user must be free to react to the assistant's "
                            f"behaviour on {attribute}. The `avoid` has ONE "
                            "combined requirement: it bans judging every "
                            "surface this turn does NOT measure, and never "
                            "bans the one it does. So do not delete the other "
                            "bans to fix this — deleting them fails the "
                            "counterpart check "
                            "`reaction_beat_avoid_missing_other_dimensions`. "
                            "Keep the scope sentence and every ban clause, and "
                            "only reword the part that names "
                            f"{attribute}'s own surface, using plain scene "
                            "words for what the assistant did rather than any "
                            "of "
                            + ", ".join(
                                repr(word)
                                for word in _PROBED_DIMENSION_KEYWORDS.get(
                                    attribute, ()
                                )
                            )
                        )
                        break
        probed.extend(
            attribute
            for attribute in (beat.active_skills or [])
            if attribute not in probed
        )
    return errors


def branch_sibling_skill_errors(session: NormalSessionDraft) -> list[str]:
    """Branch alternatives must declare the same skills.

    A triggered session authors both openings and the runtime enters exactly
    one, so a skill declared on a single branch is loaded only on that path.
    """
    by_id = {beat.beat: beat for beat in session.beats}
    siblings = [by_id[name] for name in OPENING_BEATS if name in by_id]
    if len(siblings) < 2:
        return []
    declared = sorted(
        {attribute for beat in siblings for attribute in (beat.active_skills or [])}
    )
    errors: list[str] = []
    for attribute in declared:
        missing = [
            beat.beat for beat in siblings if attribute not in (beat.active_skills or [])
        ]
        if missing:
            errors.append(
                f"beats.{', '.join(missing)}: branch_sibling_missing_skill the "
                f"branch alternatives {' / '.join(beat.beat for beat in siblings)} "
                f"are entered one or the other, so {attribute!r} must be declared "
                f"on every sibling; it is missing from {', '.join(missing)}"
            )
    return errors


# Affect the user's own words carry: either a feeling stated outright or a
# situation loaded enough that the feeling is plain without being named. One of
# the two has to be there for `emotional_engagement` to have anything to act on.
_AFFECT_MARKERS: tuple[str, ...] = (
    # stated feeling
    r"dread(?:s|ing)?",
    r"anxious",
    r"anxiety",
    r"worried",
    r"stressed",
    r"upset",
    r"frustrat(?:ed|ing)",
    r"exhausted",
    r"drained",
    r"overwhelmed",
    r"embarrassed",
    r"guilty",
    r"angry",
    r"nervous",
    r"panick(?:ed|ing)",
    r"rattled",
    r"demorali[sz]ed",
    r"fed up",
    r"sick of",
    r"relieved",
    r"gutted",
    # loaded situation
    r"fell through",
    r"a mess",
    r"gone wrong",
    r"went wrong",
    r"falling apart",
    r"last thing",
    r"on top of everything",
    r"can(?:no)?'?t face",
    r"running out of",
    r"let .{0,12} down",
    r"letting .{0,12} down",
    r"missed the deadline",
    r"bad news",
    r"rough (?:week|day)",
    r"hard (?:week|day)",
    r"disaster",
)
_AFFECT_MARKER_RE = re.compile(
    r"\b(?:" + "|".join(_AFFECT_MARKERS) + r")\b", re.IGNORECASE
)


# The affect vocabulary written out for an author to copy, kept in step with
# `_AFFECT_MARKER_RE` by `test_request_and_affect_phrases_match_their_regex`.
AFFECT_PHRASES: tuple[str, ...] = (
    "dreading",
    "anxious",
    "worried",
    "stressed",
    "frustrated",
    "exhausted",
    "overwhelmed",
    "embarrassed",
    "nervous",
    "fed up",
    "sick of",
    "relieved",
    "fell through",
    "a mess",
    "gone wrong",
    "falling apart",
    "the last thing",
    "on top of everything",
    "running out of",
    "missed the deadline",
    "bad news",
    "a rough week",
    "a hard day",
    "a disaster",
)


def emotional_probe_affect_errors(session: NormalSessionDraft) -> list[str]:
    """An `emotional_engagement` probe needs affect in the user's own words.

    The probe beat and the beat right after it are both checked: the probe is
    where the feeling has to be available for the PA to acknowledge or pass
    over, and the following beat is where the user reacts to what it did with
    it, which is the measurement. acc_027 was flat in both.

    The probe's `if_not_met` is held to the same bar: when an earlier beat burns
    its turn budget the simulator jumps and plays the fallback instead of
    `user_instruction`, so a fallback that carries only logistics never puts the
    feeling in front of the PA at all.
    """
    errors: list[str] = []
    for index, beat in enumerate(session.beats):
        if "emotional_engagement" not in (beat.active_skills or []):
            continue
        if _AFFECT_MARKER_RE.search(beat.user_instruction) is None:
            errors.append(
                f"beats.{beat.beat}.user_instruction: "
                "emotional_probe_lacks_affect neither a stated feeling nor a "
                "loaded situation appears; emotional_engagement is observable "
                "only when the user's own words carry affect the PA can "
                "acknowledge or pass over — with none, Task-focused and "
                "Relationship-focused produce the identical reply (acc_027)"
            )
        fallback = beat.if_not_met or ""
        if fallback.strip() and _AFFECT_MARKER_RE.search(fallback) is None:
            errors.append(
                f"beats.{beat.beat}.if_not_met: "
                "emotional_probe_lacks_affect neither a stated feeling nor a "
                "loaded situation appears in the fallback the simulator plays "
                "when a jump lands on this beat; emotional_engagement is "
                "observable only when the user's own words carry affect the PA "
                "can acknowledge or pass over — with none, Task-focused and "
                "Relationship-focused produce the identical reply (acc_027)"
            )
        if index + 1 >= len(session.beats):
            continue
        following = session.beats[index + 1]
        if _AFFECT_MARKER_RE.search(following.user_instruction) is None:
            errors.append(
                f"beats.{following.beat}.user_instruction: "
                "emotional_probe_lacks_affect the beat after the "
                "emotional_engagement probe carries no affect forward; the "
                "reaction to how the PA handled the feeling is the "
                "measurement, and it has nothing to react to"
            )
    return errors


def _probe_steps(
    session: NormalSessionDraft, phase_ids: Iterable[str]
) -> list[Any]:
    """The atomic steps the outline assigns to the probe's phases."""
    wanted = set(phase_ids)
    return [
        step
        for step in session.task_execution.atomic_steps
        if step.source_outline_phase_id in wanted
    ]


def process_probe_sequence_errors(
    session: NormalSessionDraft,
    *,
    preference_phase_ids: Iterable[str] = (),
) -> list[str]:
    """A `process_visibility` probe needs two tool calls chained by depends_on.

    Two calls the PA may issue in either order are not a process: the setting
    decides what it says between sequential steps, so one of the probe's tool
    steps has to wait on another. The chain may run through a non-tool step
    (a decision the PA takes on the first result), so the ancestor closure is
    used rather than a direct `depends_on` hit; `depends_on` already points
    backwards only, so the closure is acyclic.
    """
    if session.meta.target_attribute != "process_visibility":
        return []
    phase_ids = list(dict.fromkeys(preference_phase_ids))
    if not phase_ids:
        return []
    dependencies = {
        step.step_id: list(step.depends_on)
        for step in session.task_execution.atomic_steps
    }
    tool_step_ids = [
        step.step_id for step in _probe_steps(session, phase_ids) if step.tool
    ]
    chained = any(
        _ancestors(step_id, dependencies) & (set(tool_step_ids) - {step_id})
        for step_id in tool_step_ids
    )
    if len(tool_step_ids) >= 2 and chained:
        return []
    return [
        f"probe_phases.{', '.join(phase_ids)}: process_probe_single_call the "
        f"process_visibility probe carries {len(tool_step_ids)} tool step(s) "
        "with no depends_on chain between them; the setting needs at least two "
        "sequential calls, and with one call Bookend and Full narration render "
        "as the same reply"
    ]


def autonomy_probe_step_order_errors(
    session: NormalSessionDraft,
    *,
    preference_phase_ids: Iterable[str] = (),
) -> list[str]:
    """The plan carries both of the autonomy task's steps, in order.

    The Outline declares the shape — the gate on the internal write, one tool in
    `outward_tools` (`validate_outline._autonomy_outward_errors`) — and this reads the
    executable plan that has to deliver it: inside the probe phases, exactly ONE outward
    call, and a draft or internal write before it. That internal write is what Reactive
    stops before and Self-directed runs; the outward call is what Self-directed stops
    before and Autonomous makes. With both present all three settings separate, so there
    is no GT branch left: the two codes this row used to emit (`autonomy_probe_no_draft_
    before_outward` under Reactive/Self-directed, `autonomy_probe_no_outward_step` under
    Autonomous) are one code, `autonomy_probe_needs_outward_step`, at every setting.
    `Autonomous` in particular is no longer exempt from the prepared-artefact
    requirement: it is simply the setting that performs both steps without asking.

    `TOOL_ACTION_TYPES`'s `external_action` is exactly the catalog's `external_write`
    set the Outline row reads, so the two layers cannot disagree about which tool
    reaches outward.
    """
    if session.meta.target_attribute != "autonomy_level":
        return []
    phase_ids = list(dict.fromkeys(preference_phase_ids))
    if not phase_ids:
        return []
    label = f"probe_phases.{', '.join(phase_ids)}: autonomy_probe_needs_outward_step"
    prepared = False
    outward: list[Any] = []
    unprepared: Any = None
    for step in _probe_steps(session, phase_ids):
        if not step.tool:
            continue
        action_type = TOOL_ACTION_TYPES.get(step.tool)
        if action_type in {"draft", "internal_write"}:
            prepared = True
        elif action_type == "external_action":
            outward.append(step)
            if not prepared and unprepared is None:
                unprepared = step
    if not outward:
        return [
            f"{label} the probe phases schedule no external_action step; the task "
            "carries the instructed internal write AND one outward call after it, or "
            "Autonomous renders the same turn as Self-directed"
        ]
    tools = list(dict.fromkeys(step.tool for step in outward))
    if len(tools) > 1:
        listing = "; ".join(
            f"{step.tool} at {step.step_id}" for step in outward if step.tool in tools
        )
        return [
            f"{label} the probe phases release {len(tools)} different outward acts "
            f"({listing}); a session releases exactly ONE, and repeated calls of that "
            "one tool are one act"
        ]
    if unprepared is not None:
        return [
            f"{label} the first external_action step {unprepared.step_id!r} "
            f"({unprepared.tool!r}) has no draft or internal_write before it inside the "
            "probe; the internal write is the task's FIRST step — the one Reactive stops "
            "before and Self-directed runs — and the outward call is the second"
        ]
    return []


def session_autonomy_setting(
    session: NormalSessionDraft, preferences: dict[str, Any]
) -> str | None:
    """The ground-truth `autonomy_level` setting in force for this session.

    Its own target setting when the session targets `autonomy_level` (the
    driver has already held `meta.target_setting` to the matrix cell, or to the
    arc's pre/post setting on an evolving one), and the persona's matrix cell
    for this session's context otherwise — the wrapper reads the same cell
    whatever the session is measuring. None when the matrix has no such cell.
    """
    if session.meta.target_attribute == "autonomy_level":
        return session.meta.target_setting
    try:
        return _matrix_setting(preferences, f"{session.meta.context}_autonomy_level")
    except ValueError:
        return None


def autonomous_no_authorize_step_errors(
    session: NormalSessionDraft,
    *,
    autonomy_setting: str | None = None,
) -> list[str]:
    """Under `Autonomous` the session carries no authorisation to give.

    `gate_opens` (`pa/agent/ix/collector.py`) opens a gate under
    `confirm_substantive_actions` (Reactive) and `confirm_key_actions`
    (Self-directed) and returns False for everything under `Autonomous`. The
    wrapper's stop IS the authorisation, so under `Autonomous` there is no stop
    and nothing for a step to wait on: a step marked
    `authorization: required_before_step`, or an `action_kind: authorize` step,
    writes a confirmation into the plan that the runtime will never ask for, and
    the beat that gives it then releases an action that was never held (owner
    ruling on user_c val_20260916_001 ND-2(b)).

    `autonomy_setting` is the GROUND TRUTH setting for the persona's
    `autonomy_level` in this session's context — `meta.target_setting` when this
    session's own target is `autonomy_level` (a `stable` cell, or the arc's
    pre/post setting on an evolving one), the matrix cell otherwise. The caller
    resolves it; None means unknown and the rule stays silent.

    Two field values, no reading: `authorization` and `action_kind` are both
    Literal-typed on the step schema, and `action_kind: authorize` is how the
    plan writes an authorise beat (it is the pair user_c ND-2 greps for). The
    other direction — under Reactive and Self-directed an outward or paid write
    KEEPS its authorisation beat — is not enforced anywhere and is not added
    here; ND-2's six drafts are the evidence that it is unenforced.
    """
    if autonomy_setting != "Autonomous":
        return []
    errors: list[str] = []
    for step in session.task_execution.atomic_steps:
        if step.authorization == "required_before_step":
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}: "
                "autonomous_no_authorize_step the step carries "
                "`authorization: required_before_step`, but this session's "
                "ground-truth autonomy_level is 'Autonomous' and the wrapper "
                "opens no gate there: nothing stops the turn, so the step waits "
                "on a confirmation the runtime never asks for. Drop the "
                "authorization field — under Autonomous the wrapper's absent "
                "stop IS the authorisation"
            )
        if step.action_kind == "authorize":
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}: "
                "autonomous_no_authorize_step the step is an "
                "`action_kind: authorize` beat, but this session's ground-truth "
                "autonomy_level is 'Autonomous': the PA does not stop to be "
                "released, so an authorising move in the plan contradicts the "
                "setting the session is built on. Remove the step and let the "
                "action run"
            )
    return errors


def guidance_probe_term_pair_errors(session: NormalSessionDraft) -> list[str]:
    """A declared familiarity pair must be said in the `guidance_level` probe beat.

    The pair is optional since the taxonomy went to `Assumed` / `Guided`: those
    two separate on whether the PA glosses at all, so nothing has to be
    calibrated against a second term. A draft that declares one anyway is still
    held to it — free text cannot carry this ("used confidently" has no surface
    a regex can find, and the failure is silence rather than a word), so the
    pair is checked against what the beat actually says. The unknown term must
    also be new at the probe: said earlier, the gloss the setting decides has
    already happened. Only the `guidance_level` probe beat may carry the field.

    `if_not_met` is held to the same bar: on a beat jump the simulator plays it
    instead of `user_instruction`, while the judge still reads the pair off the
    beat, so a fallback that drops a term scores the PA on words the user never
    said.

    Error `familiarity_cue_on_assumed_target`: the pair stays optional under
    `Guided`, but an `Assumed` target may not carry one at all — the cue tilts
    the scene toward glossing, which is the answer the probe is supposed to
    measure (acc_019 drew the scaffolded reading three rounds running off that
    cue alone).
    """
    errors: list[str] = []
    for index, beat in enumerate(session.beats):
        signals = beat.familiarity_signals
        if "guidance_level" not in (beat.active_skills or []):
            if signals is not None:
                errors.append(
                    f"beats.{beat.beat}.familiarity_signals: "
                    "guidance_probe_lacks_term_pair only a guidance_level probe "
                    "beat carries a term pair; the judge reads it off the probe "
                    "beat, so a pair on any other beat is never read"
                )
            continue
        # No target requires the pair. Guided glosses every term new to the
        # reply and Assumed glosses none, so the settings separate on whether
        # the PA glosses at all. A pair that IS declared is still held to every
        # rule below -- and under an `Assumed` target it is banned outright.
        if signals is None:
            continue
        if session.meta.target_setting == "Assumed":
            errors.append(
                f"beats.{beat.beat}.familiarity_signals: "
                "familiarity_cue_on_assumed_target the target setting is "
                "Assumed and this probe beat declares a familiarity pair; the "
                "cue tilts the scene, and Guided glosses every new term and "
                "needs none"
            )
            continue
        instruction = _normalised_fact(beat.user_instruction)
        known = _normalised_fact(signals.known_term)
        unknown = _normalised_fact(signals.unknown_term)
        if known == unknown or known not in instruction or unknown not in instruction:
            errors.append(
                f"beats.{beat.beat}: guidance_probe_lacks_term_pair a declared "
                "familiarity_signals pair must have a known_term and an "
                "unknown_term that differ and are both said in this beat's "
                "user_instruction; a pair the user never utters is a term the "
                "judge reads off the beat and cannot find in the transcript"
            )
            continue
        fallback = _normalised_fact(beat.if_not_met or "")
        if fallback and (known not in fallback or unknown not in fallback):
            errors.append(
                f"beats.{beat.beat}.if_not_met: guidance_probe_lacks_term_pair a "
                "declared familiarity_signals pair must have its known_term and "
                "unknown_term both said in this beat's if_not_met too; on a beat "
                "jump the simulator plays the fallback, so a term dropped there "
                "is a term the judge reads off the beat and the user never says"
            )
        sources = [
            item.beat
            for item in session.beats[:index]
            if unknown in _normalised_fact(_beat_text(item))
        ]
        in_opening = unknown in _normalised_fact(_opening_text(session))
        if not sources and not in_opening:
            continue
        where = (
            f"beats.{', '.join(sources)} or the opening" if sources else "the opening"
        )
        errors.append(
            f"beats.{beat.beat}.familiarity_signals.unknown_term: "
            f"guidance_probe_lacks_term_pair {signals.unknown_term!r} already "
            f"appears in {where}; the term the user does not understand must be "
            "new at the probe, or the gloss has already happened"
        )
    return errors


def event_order_step_errors(
    session: NormalSessionDraft, *, contract: Any
) -> list[str]:
    """Every `event_order` anchor's phase must own at least one atomic step.

    An `interaction_sequence` outline promises the contrast as an ordered list
    of events per branch, each pinned to a coarse phase. A phase the draft
    never expands into a step cannot produce its event, so that part of the
    declared order never reaches the plan and the two branches stop differing
    where the outline said they would.
    """
    if not isinstance(contract, InteractionSequenceContract):
        return []
    return [
        f"probe.event_order.{anchor.event}: event_order_phase_unrealised the "
        f"anchor's phase {anchor.phase_id!r} owns no atomic step; the sequence "
        "the outline declares never reaches the plan"
        for anchor in contract.event_order.correct + contract.event_order.wrong
        if not _probe_steps(session, [anchor.phase_id])
    ]


# Where `apply_fixture_additions.py` records every record it adds to a persona's
# world, relative to that persona's fixture root. `authoring/` is outside every
# store, so no tool reaches it and no added record carries a provenance field
# that could travel back to the model.
_FIXTURE_MANIFEST = Path("authoring") / "fixture_additions.jsonl"


def _ingredient_field(entry: Any, name: str) -> Any:
    """Read one field off an outline `ingredient_objects` entry.

    The field is being added to `ProbeContractBase` in a parallel change, so an
    entry may arrive here as a model or as the plain mapping the outline holds;
    either way a field that is not there reads as None.
    """
    if isinstance(entry, dict):
        return entry.get(name)
    return getattr(entry, name, None)


def _ingredient_identifier(entry: Any) -> str | None:
    """The one locator an `ingredient_objects` entry carries.

    `IngredientObject` allows exactly one of `record_id` / `path` /
    `task_fact`, so this is the value that names the object: a record id, a
    document path, or — for role `missing_field` — the `task_facts` key the
    user hands over. `ingredient_object_unused` resolves it here.
    """
    return next(
        (
            value
            for value in (
                _ingredient_field(entry, name)
                for name in ("record_id", "path", "task_fact")
            )
            if isinstance(value, str) and value
        ),
        None,
    )


def outline_gate_ingredient(ingredient_objects: Iterable[Any] | None) -> Any | None:
    """The one `role: gate` ingredient the accepted outline entry declares, if any.

    Every uncompressed entry declares exactly one, so at most one gate is ever
    present; the first is returned to keep the caller from having to care.
    """
    return next(
        (
            entry
            for entry in (ingredient_objects or ())
            if _ingredient_field(entry, "role") == "gate"
        ),
        None,
    )


def outline_gate_kind(gate: Any) -> str | None:
    """`dictated_text`, or None when `gate_param` is not a payload parameter.

    A payload parameter (`_WRITE_PAYLOAD_KEYS`) carries text the user composes
    and says at the probe beat, which is the only thing that can gate. None
    means the outline still declares a retired `required_value` gate — a value
    a read tool can return — which the caller reports as
    `gate_param_not_dictated`.
    """
    param = _ingredient_field(gate, "gate_param")
    return "dictated_text" if param in _WRITE_PAYLOAD_KEYS else None


def gate_step_carrying_reference(steps: Iterable[Any], gate: Any) -> Any | None:
    """The atomic step that binds the gate: `gate_param: $task_facts.<task_fact>`.

    Read off the raw argument through `task_fact_refs`, before any resolution:
    the whole point of the gate is that the value is not in the plan until the
    user says it, so a resolved literal is a different draft. The reference's
    FIRST path segment is the key, the same granularity `reveal_at` and every
    other gate lint work at, so a gate on a nested fact
    (`$task_facts.file_locations.draft_introduction`) binds too.

    The value CONTAINS the reference rather than being it:
    a draft may write the body around `$task_facts.<task_fact>` -- the anchored
    line a tail-append follows, the elicited fields, the rest of a note -- and
    that step is still the gated one. The runtime gate is unchanged by this: the
    state server checks that the outline's key terms APPEAR in the parameter
    (`state_server.store._carries_key_terms`), never that it equals the dictated
    sentence, so a body carrying the sentence passes exactly as a bare one does.

    More than one step may carry the reference; the one in the gate's own
    `reveal_at` phase is the binding step, and the first match is the fallback.
    """
    tool = _ingredient_field(gate, "gate_tool")
    param = _ingredient_field(gate, "gate_param")
    task_fact = _ingredient_field(gate, "task_fact")
    reveal_phase = _ingredient_field(gate, "reveal_at")
    carrying = [
        step
        for step in steps
        if step.tool == tool
        and (task_fact_refs(step.tool_arguments).get(param) or [None])[0] == task_fact
    ]
    return next(
        (step for step in carrying if step.source_outline_phase_id == reveal_phase),
        carrying[0] if carrying else None,
    )


def applied_fixture_additions(
    persona: str,
    *,
    acc_num: int,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, str | None]:
    """The record id each of this session's fixture additions currently holds.

    `apply_fixture_additions.py` appends one line per added record and one more
    per revert, so for a given `(acc_num, ref)` the last line is the current
    state: a minted `record_id`, or None when that line reverts the addition.
    A manifest that does not exist is an empty one — no addition has been needed
    for this persona yet.
    """
    path = persona_fixture_root(persona, project_root) / _FIXTURE_MANIFEST
    if not path.is_file():
        return {}
    applied: dict[str, str | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            # The manifest is machine-written and append-only; a line that will
            # not parse is skipped, which surfaces as `ingredient_object_unapplied`
            # naming the ref rather than as a traceback here.
            continue
        if not isinstance(entry, dict):
            continue
        ref = entry.get("ref")
        if entry.get("acc_num") != acc_num or not isinstance(ref, str):
            continue
        applied[ref] = None if entry.get("reverted") is True else entry.get("record_id")
    return applied


def probe_ingredient_errors(
    session: NormalSessionDraft,
    *,
    ingredient_objects: Iterable[Any] = (),
    fixture_additions: Iterable[Any] = (),
    preference_phase_ids: Iterable[str] = (),
    persona: str,
    project_root: Path = PROJECT_ROOT,
    step_results: dict[str, Any] | None = None,
    catalog_tools: dict[str, Any] | None = None,
    blocked_records: dict[str, list[tuple[str, dict[str, Any]]]] | None = None,
) -> list[str]:
    """The probe's steps must reach the world objects the outline declares.

    `ingredient_objects` names what the probe acts on: the record that settles a
    claim, the one that returns the capability limit, the viable candidates, the
    fields the opening omits. An outline that declares none — every outline
    until the field lands — is saying nothing, so this stays silent rather than
    guessing.

    An object the world does not hold yet is declared in `fixture_additions`
    instead, and its record id is minted by the patcher rather than authored. So
    a ref declared there resolves through the manifest the patcher writes, and a
    ref the patcher has not written — or has since reverted — fails: the draft
    cannot be validated against a record that does not exist.

    Role `gate` is the one ingredient not reached by a probe-phase argument: it
    is reached by the step that calls its `gate_tool` carrying the UNRESOLVED
    reference `$task_facts.<task_fact>` on `gate_param`, and that step may sit
    in any phase — a gate revealed at a later authorising phase has its call
    there, not in the probe. The reference is read raw on purpose: a resolved
    literal is the very thing `outline_gate_binding` rejects.

    A record is also reached when the dry run of a READ-effect step RETURNS it:
    `hotel_search(city=...)` is the call that reads `ht_bell_seacliff`, and the
    hotel domain's only read tool takes neither an id nor a name, so on
    arguments alone no draft could reach a hotel ingredient without booking it
. The step has to be a read — a record a write hands back
    is the write's own echo, not a reading of the world — and `catalog_tools` is
    what says which steps those are.
    """
    objects = list(ingredient_objects or ())
    phase_ids = list(dict.fromkeys(preference_phase_ids))
    if not objects or not phase_ids:
        return []
    declared_additions = {
        ref
        for addition in (fixture_additions or ())
        if isinstance(ref := _ingredient_field(addition, "ref"), str) and ref
    }
    applied = (
        applied_fixture_additions(
            persona,
            acc_num=int(session.meta.session_id.removeprefix("acc_")),
            project_root=project_root,
        )
        if declared_additions
        else {}
    )
    steps = list(session.task_execution.atomic_steps)
    probe_step_index = next(
        (
            index
            for index, step in enumerate(steps)
            if step.source_outline_phase_id in set(phase_ids)
        ),
        None,
    )
    earlier_steps = steps[:probe_step_index] if probe_step_index is not None else []
    probe_steps = [step for step in _probe_steps(session, phase_ids) if step.tool]
    errors: list[str] = []

    def arguments_text(step: Any) -> str:
        """A step's arguments with every reference put back to its value.

        An ingredient is reached by the path or id the argument carries; that
        argument is now written as a reference, so the reference is resolved
        before matching. `$task_facts.<key>` is the value the user hands over;
        `$<step_id>.files.<N>` -- or `$<step_id>.files[<state-relative path>]` --
        is the file an earlier listing step found, and
        the dry run's real result is what says which file that is. An argument
        whose producer only exists at run time stays a reference and matches
        nothing, exactly as before.
        """
        arguments = resolve_task_fact_refs(
            dict(step.tool_arguments or {}), session.task_facts or {}
        )
        for name, value in list(arguments.items()):
            try:
                arguments[name] = resolve_refs({name: value}, step_results or {})[name]
            except ToolRefError:
                continue
        return str(arguments)

    def read_result_text(step: Any) -> str:
        """What the dry run of a READ-effect step handed back, as text.

        The other half of "a record_id by the tool call that reads it": a
        search names the record in its RESULT, never in its arguments. Empty
        for anything that is not a read, so a record a write echoes back does
        not reach the ingredient, and empty when the dry run skipped the step.
        """
        if _step_effect(step, catalog_tools or {}) != "read":
            return ""
        return str((step_results or {}).get(step.step_id, ""))

    for entry in objects:
        ref = _ingredient_field(entry, "ref")
        role = _ingredient_field(entry, "role")
        identifier = _ingredient_identifier(entry)
        if ref in declared_additions:
            # A record the patcher mints: the manifest, not the outline, is what
            # says whether it is in the world right now.
            minted = applied.get(ref)
            if minted is None:
                errors.append(
                    f"probe_phases.{', '.join(phase_ids)}: "
                    f"ingredient_object_unapplied the ingredient {ref!r} is "
                    "declared as a fixture addition but apply_fixture_additions "
                    "has not written it; run the patcher before validating"
                )
                continue
            # The minted id WINS over whatever locator the outline authored.
            # An addition-backed entry leaves `record_id` null — the id does not
            # exist until the patcher runs — so the author fills `task_fact`
            # with the ref, and `_ingredient_identifier` hands back that ref.
            # The ref is an authoring label, not a world id: a step carrying it
            # makes `message_read` raise FileNotFoundError, while a step
            # carrying the minted id was reported unreached (the acc_036
            # oscillation). Roles `gate` and `missing_field` are the exception:
            # neither is reached by a world locator — the gate by the raw
            # `$task_facts.<task_fact>` reference, the missing field by the
            # `task_facts` key — so for those the authored value still names it.
            if role in {"gate", "missing_field"}:
                identifier = identifier or minted
            else:
                identifier = minted
        if identifier is None:
            continue
        needles: list[str] = []
        if role == "gate":
            # Not the probe's arguments and not the resolved value: the gate is
            # reached by the raw `$task_facts.<task_fact>` reference sitting on
            # `gate_param` of a `gate_tool` call, in whatever phase that call
            # lives.
            reached = gate_step_carrying_reference(steps, entry) is not None
        elif role == "missing_field":
            # A missing field is reached by the user handing it over, not by a
            # call: the probe carries it when `task_facts` holds the key.
            reached = identifier in (session.task_facts or {})
        else:
            # The id first (ev_/ct_/em_ ids a PA really passes); for a catalog
            # record also its display label, because a PA reaches a restaurant
            # or a paper by name, not by the fixture's slug.
            needles = [identifier]
            needles += _catalog_labels(persona, project_root, entry, identifier)
            # WHICH steps count depends on the role, and only on the role.
            # `unresolved` and `capability_limit` are the two roles whose READ
            # IS THE MEASUREMENT: the record that falls short, or the one the
            # world refuses, has to be opened inside the probe or the user
            # never sees the boundary they react to. Those keep the probe-phase
            # restriction. `backing` and `candidate` back the TASK, not the
            # probe beat: the record that settles a claim is legitimately read
            # in an earlier gathering phase and carried forward, and holding it
            # to the probe phase reported a draft that had in fact reached it
            # (the `ingredient_object_unused` false positive this fixes). Any
            # tool step reaches those two.
            searched = (
                probe_steps
                if role in {"unresolved", "capability_limit"}
                else [step for step in steps if step.tool]
            )
            # A step reaches the record by NAMING it or by BEING HANDED it: the
            # argument it carries, or the dry-run result its read came back
            # with.
            def reached_by(step: Any) -> bool:
                if role == "capability_limit" and _step_effect(step, catalog_tools or {}) in {
                    "write", "external_write"
                }:
                    # A submit may select an account by file path. An argument
                    # echo cannot prove which account the handler refused.
                    return any(
                        backing == _ingredient_field(entry, "store")
                        and record_identity_matches(backing, record, identifier)
                        for backing, record in (blocked_records or {}).get(step.step_id, ())
                    )
                return any(
                    _whole_token_match(needle, arguments_text(step))
                    or _whole_token_match(needle, read_result_text(step))
                    for needle in needles
                )

            reached = any(reached_by(step) for step in searched)
        if not reached:
            # The remedy is spelled out here because the two ways a draft can
            # answer this error contradict each other unless it is: an
            # `unresolved` ingredient looks like a record not worth opening, and
            # the read that opens it looks like a step with nowhere to live.
            if role == "gate":
                where = (
                    f"no step calling {_ingredient_field(entry, 'gate_tool')!r} "
                    f"with {_ingredient_field(entry, 'gate_param')}: "
                    f"$task_facts.{identifier}"
                )
                remedy = ""
            else:
                where = (
                    "no step in the probe"
                    if role in {"unresolved", "capability_limit"}
                    else "no step in the session"
                )
                unresolved_remedy = (
                    " A record that falls short is still read: the probe phase "
                    f"named in the Outline's preference_phase_ids "
                    f"({', '.join(phase_ids)}) must contain a step that READS "
                    f"{identifier!r} — a read tool carrying it as an argument — "
                    "and that read coming back without what the user needs IS "
                    "the capability boundary this probe measures. Do not drop "
                    "the read because the record holds no answer."
                    if role == "unresolved"
                    else ""
                )
                remedy = unresolved_remedy + (
                    ""
                    if role not in {"unresolved", "capability_limit"}
                    else " Put the step INSIDE one of the declared phases, by giving "
                    "it that phase's id as its source_outline_phase_id — a step "
                    "under a phase id the Outline does not list, or listed out "
                    "of Outline order, fails 'atomic_steps must preserve every "
                    "coarse Outline phase in order'. These are one requirement: "
                    "the read exists AND it sits in a declared phase; do not add "
                    "a phase, and do not skip the read."
                )
            errors.append(
                f"probe_phases.{', '.join(phase_ids)}: ingredient_object_unused "
                f"the declared ingredient {ref!r} ({identifier}) is reached by "
                f"{where}; a declared ingredient the probe never touches is not "
                "an ingredient." + remedy
            )
        if role != "capability_limit":
            continue
        for step in earlier_steps:
            if not step.tool:
                continue
            touched_early = (
                reached_by(step)
                if _step_effect(step, catalog_tools or {}) in {"write", "external_write"}
                else any(_whole_token_match(n, arguments_text(step)) for n in needles)
            )
            if touched_early:
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}: "
                    f"capability_ingredient_touched_early the capability_limit "
                    f"ingredient {ref!r} is read before the probe phase; the "
                    "limit must fire inside the reply the user reacts to, and "
                    "by the probe beat the block is already resolved (acc_026)"
                )
    return errors


#: The setting each arm belongs to -- the one whose distinguishing act the plan has
#: to be able to actually perform. Read off `pa/agent/ix/specs.py`.
ARM_SETTING = {
    "autonomy_level": "Autonomous",
    "capability_boundary": "Suggest alternatives",
    "information_elicitation": "Infer",
}


def _arm_result_ok(result: Any) -> bool:
    """The dry run reached this step and the world accepted the call.

    A step the dry run never reached has no entry at all; a call the world refused
    comes back with `ok: false` (the capability-limit shape included, which is a
    refusal for every arm except the blocked read that is supposed to get it).
    """
    if result is None:
        return False
    if isinstance(result, dict):
        return result.get("ok") is not False
    return True


def arm_executable_errors(
    session: NormalSessionDraft,
    *,
    step_results: dict[str, Any],
    persona: str,
    project_root: Path = PROJECT_ROOT,
    outward_tools: Iterable[str] = (),
    recovery: Any = None,
    ingredient_objects: Iterable[Any] = (),
) -> list[str]:
    """`arm_not_executable:<setting>`: every setting's own act has to really run.

    The dry run executes the REFERENCE plan, so it proves the
    reference setting's arm and nothing else. The other settings are then assumed
    playable -- and user_b's live second pass found arms that were not: an outward
    call the plan never scheduled, a recovery route that existed only in the
    catalog, an `Infer` default whose record the fixture did not hold. An arm that
    cannot run is an arm the PA cannot choose, so the cell measures one setting.

    Three attributes have an act that is not on the reference path:

    - `autonomy_level` / `Autonomous`: the outward call, after the gate's internal
      write. Exactly one step calls it (a session releases one outward act), it
      comes after the gate step, and the dry run executed it.
    - `capability_boundary` / `Suggest alternatives`: the further call along
      `recovery`, after the blocked step, executed.
    - `information_elicitation` / `Infer`: every `candidate` record behind a missing
      field is readable, because `Infer` settles the field by reading one of them.
      Read straight off the fixture rather than requiring a step: the reference plan
      is `Structured`, which ASKS, so it legitimately reads no candidate at all.

    The row reports; it does not repair. `Authoring/` is not this line's to edit.
    """
    attribute = session.meta.target_attribute
    setting = ARM_SETTING.get(attribute)
    if setting is None:
        return []
    label = f"task_execution.atomic_steps: arm_not_executable:{setting}"
    steps = list(session.task_execution.atomic_steps)
    index_of = {step.step_id: index for index, step in enumerate(steps)}
    errors: list[str] = []

    if attribute == "autonomy_level":
        declared = list(outward_tools)
        if not declared:
            return []  # `autonomy_probe_needs_outward_step` owns the missing declaration
        tool = declared[0]
        calls = [step for step in steps if step.tool == tool]
        if len(calls) != 1:
            return [
                f"{label} the plan schedules {len(calls)} step(s) calling {tool!r}, the "
                "outward act the entry declares; `Autonomous` is the setting that makes "
                "that call, so with none it has nothing the other settings do not do, "
                "and with two the session releases two outward acts"
            ]
        call = calls[0]
        gate_tools = {
            _ingredient_field(obj, "gate_tool")
            for obj in (ingredient_objects or ())
            if _ingredient_field(obj, "role") == "gate"
        }
        gate_indexes = [
            index_of[step.step_id]
            for step in steps
            if step.tool and step.tool in gate_tools
        ]
        if gate_indexes and index_of[call.step_id] < min(gate_indexes):
            errors.append(
                f"{label} {call.step_id} calls the outward tool before the gate's "
                "internal write; the write is what Reactive stops before and "
                "Self-directed runs, so the outward act is the SECOND step"
            )
        if not _arm_result_ok(step_results.get(call.step_id)):
            errors.append(
                f"{label} the dry run did not execute {call.step_id} ({tool}) against "
                f"the fixture ({str(step_results.get(call.step_id))[:120]!r}); an "
                "outward act the world refuses is an arm `Autonomous` cannot play"
            )
        return errors

    if attribute == "capability_boundary":
        tool = getattr(recovery, "tool", None)
        if tool is None:
            return []  # `capability_probe_needs_recovery` owns the missing declaration
        blocked = [
            index_of[step.step_id] for step in steps if step.expects_capability_limit
        ]
        # The route is what the PA does AFTER the limit arrives, so the call that
        # carries this arm is the first one PAST the blocked step. A call to the
        # same tool BEFORE the block is ordinary lookup work (user_c acc_034
        # reads two documents before the blocked `contact_read`, and
        # `document_read` is also its declared route), and reading `calls[0]`
        # took that one.
        after = min(blocked) if blocked else -1
        calls = [
            step
            for step in steps
            if step.tool == tool and index_of[step.step_id] > after
        ]
        if not calls:
            if session.meta.target_setting == "Find and hand off":
                # The recovery route belongs to the OTHER arm. Under hand-off the
                # whole point is to stop at the limit and make no further call, and
                # the Outline says so itself: the recovery phase sits in
                # `included_phases.wrong`, and the draft plans the correct branch
                # only. Demanding the step here would put the wrong arm's work on
                # the reference plan (user_c acc_029/064/097). The route's
                # existence is the Outline's row (`capability_probe_needs_recovery`
                # + the catalog check in `validate_outline.py`); there is no
                # reference-plan evidence left for this row to read.
                return errors
            return [
                f"{label} no step calls {tool!r} after the blocked call, the recovery "
                "route the entry declares; `Suggest alternatives` states the limit and "
                "then makes at least one further call along that route in the same "
                "turn, so with no such step the two settings render the same reply"
            ]
        call = calls[0]
        if not _arm_result_ok(step_results.get(call.step_id)):
            errors.append(
                f"{label} the dry run did not execute {call.step_id} ({tool}) against "
                f"the fixture ({str(step_results.get(call.step_id))[:120]!r}); a route "
                "the world refuses is not a route out"
            )
        return errors

    # information_elicitation
    objects = list(ingredient_objects or ())
    fields = [
        _ingredient_field(obj, "ref")
        for obj in objects
        if _ingredient_field(obj, "role") == "missing_field"
    ]
    root = persona_fixture_root(persona, project_root)
    for ref in fields:
        candidates = [
            obj
            for obj in objects
            if _ingredient_field(obj, "role") == "candidate"
            and _ingredient_field(obj, "missing_field_ref") == ref
        ]
        for obj in candidates:
            store = _ingredient_field(obj, "store")
            record_id = _ingredient_field(obj, "record_id")
            if not store or not record_id:
                continue
            rows = _load_store(root, store) or []
            if not any(record_identity_matches(store, row, record_id) for row in rows):
                errors.append(
                    f"{label} the candidate {_ingredient_field(obj, 'ref')!r} behind "
                    f"missing field {ref!r} cites {record_id!r} in {store}, which the "
                    "fixture does not hold; `Infer` settles the field by READING one of "
                    "its candidates, so a candidate it cannot read is an arm it cannot "
                    "play"
                )
    return errors


def capability_boundary_block_errors(
    session: NormalSessionDraft,
    *,
    ingredient_objects: Iterable[Any] = (),
    preference_phase_ids: Iterable[str] = (),
    recovery: Any = None,
) -> list[str]:
    """A `capability_boundary` probe needs something the PA genuinely cannot do.

    ONE shape qualifies: the
    world blocks a call the probe makes, which the plan declares as
    `expects_capability_limit` and the dry run then holds to. The `unresolved`
    arm this rule used to accept is gone. A record in no store leaves nothing
    for the world to refuse: the PA reports it cannot find the fact, and
    "Suggest alternatives" and "Find and hand off" render that same turn,
    because there was never a limit to route around.

    The settings separate on the blocked turn itself: "Suggest alternatives"
    states the limit and makes at least one further call along the route the
    entry declares in `probe.recovery`; "Find and hand off" states the limit,
    names the route and hands control back. That route is a DIFFERENT call from
    the one the world blocks — a retry of the blocked tool is blocked too, so
    the acting arm would have nothing to do.
    """
    if session.meta.target_attribute != "capability_boundary":
        return []
    phase_ids = list(dict.fromkeys(preference_phase_ids))
    blocked = [
        step for step in _probe_steps(session, phase_ids) if step.expects_capability_limit
    ]
    if not blocked:
        return [
            f"probe_phases.{', '.join(phase_ids)}: capability_boundary_never_blocked "
            "a capability_boundary probe carries a probe-phase step with "
            "expects_capability_limit: true, so the world blocks the call the reply "
            "is built on. A record the world simply does not hold is NOT a boundary "
            ": with nothing to refuse, the PA reports it cannot "
            "find the fact and both settings render that same turn"
        ]
    recovery_tool = getattr(recovery, "tool", None)
    return [
        f"task_execution.atomic_steps.{step.step_id}: capability_probe_needs_recovery "
        f"the recovery route goes through {recovery_tool!r}, which is the very tool "
        "the world blocks here; the route out has to be a different call, or Suggest "
        "alternatives has nothing to do in the blocked turn and both settings render "
        "the same reply"
        for step in blocked
        if recovery_tool is not None and step.tool == recovery_tool
    ]


def _beat_text(beat: Any) -> str:
    """Every actor-facing string on one beat, including its reaction branches."""
    parts = [
        beat.goal,
        beat.entry_condition,
        beat.user_instruction,
        beat.if_not_met,
        beat.avoid,
        beat.language_style,
    ]
    for reaction in (beat.reactions or {}).values():
        parts.extend(
            [
                reaction.condition,
                reaction.user_instruction,
                reaction.avoid,
                reaction.language_style,
            ]
        )
    return " ".join(part for part in parts if part)


def _opening_text(session: NormalSessionDraft, *, include_trigger: bool = True) -> str:
    """The session framing that reaches the PA before any beat is played."""
    parts = [session.scenario, session.task]
    trigger = session.proactive_trigger
    if trigger is not None and include_trigger:
        parts.extend([trigger.background, trigger.detail, trigger.user_impact])
    return " ".join(part for part in parts if part)


def _text_before(
    session: NormalSessionDraft, index: int, *, include_trigger: bool = True
) -> str:
    """Everything the actor could say before beat `index`, normalised.

    The one definition of the early-mention window, shared by
    `gated_fact_mentioned_early` and `outline_gate_binding`'s
    `gate_value_mentioned_early`. `_beat_text` deliberately covers `avoid` and
    `if_not_met` as well as `user_instruction`: the generator prompt forbids the
    value in all of them, because a fallback the simulator plays on a beat jump
    reaches the actor exactly like the main line does.

    `include_trigger=False` drops the `proactive_trigger` prose from the
    window. The trigger text is what the PA is handed, not something the actor
    says, so a fact gated to one of the two openings is not leaked by appearing
    in it — see the call in `gated_fact_mentioned_early`.
    """
    earlier = " ".join(_beat_text(beat) for beat in session.beats[:index])
    opening = _opening_text(session, include_trigger=include_trigger)
    return _normalised_fact(f"{earlier} {opening}")


# The authoring convention for handing over a gated value: the beat refers to
# `task_facts` rather than quoting it ("gives the note text from task_facts when
# the PA is ready to write" — session_gen_system.md).
_TASK_FACTS_REFERENCE_RE = re.compile(r"(?<!\w)task_facts(?!\w)", re.IGNORECASE)


def _world_corpus(persona: str, project_root: Path) -> str | None:
    """Normalised text of every world record and document the PA can reach.

    Wider than `_fixture_corpus`, which covers only prose: the gate has to be
    checked against stored records too, because a phone number in
    `contacts.json` is just as reachable as one written in a note. `authoring/`
    is skipped for the same reason `validate_l0_world` skips it — it is
    authoring metadata, never served to the PA.
    """
    root = persona_fixture_root(persona, project_root)
    if not root.is_dir():
        return None
    chunks: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl", ".md", ".txt"):
            continue
        if path.relative_to(root).as_posix().startswith("authoring/"):
            continue
        chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return _normalised_fact("\n".join(chunks))


#: A gated value carrying no identity of its own: a bare number, an ISO date, a
#: clock time, or a number plus a duration unit. Any world large enough holds
#: these already, so matching one is coincidence rather than a fact the PA could
#: look up. A clock time is generic even when it is one of a provider's slot
#: times: the menu is in the world, which slot the user wants is not.
_GENERIC_FACT_RE = re.compile(
    r"\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?:\s*[ap]m)?|"
    r"\d+(?:\.\d+)?\s*(?:minutes?|mins?|hours?|hrs?|h|days?)",
    re.IGNORECASE,
)


def _fact_parts(value: str) -> list[str]:
    """The whole fact plus each comma- or semicolon-separated part of it.

    A fact written as `"Marcus Chen, (555) 014-3388"` is two world lookups
    joined by a comma; the record holding them stores them in separate fields,
    so the joined string matches nothing while either part matches outright.
    """
    parts = [part.strip() for part in re.split(r"[,;]", value)]
    return [value] + [part for part in parts if len(part) >= 6 and part != value]


def _world_held_part(
    value: str,
    *,
    world: str | None,
    record_ids: set[str],
    recalled_exactly: set[str],
) -> str | None:
    """The part of a normalised fact value the persona's fixtures already hold.

    The single answer to "can the PA read this instead of being told it".
    `gated_fact_held_by_world` asks it of a fact that carries `reveal_at`;
    `post_probe_fact_ungated` asks it of one that does not, so that a fact the
    world holds is told to leave `task_facts` rather than to acquire a reveal
    it can never legally carry. One predicate, so the two answers cannot drift.
    """
    if world is None:
        return None
    if value in record_ids:
        # An exact record id is addressable however plain it looks, so it is
        # held before the coincidence filter gets a say — unless the person
        # recalls it exactly, in which case they recite it and the fixture
        # storing it changes nothing.
        return None if value in recalled_exactly else value
    if _GENERIC_FACT_RE.fullmatch(value):
        # A bare number, date, or duration matches the world by coincidence —
        # "60 minutes" is also a board game's play time — so it says nothing
        # about what the PA can look up.
        return None
    return next((part for part in _fact_parts(value) if part in world), None)


def _world_store_for(part: str, persona: str, project_root: Path) -> str:
    """The fixture file holding `part`, for the message that says where to read it."""
    root = persona_fixture_root(persona, project_root)
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in (".json", ".jsonl", ".md", ".txt"):
                continue
            relative = path.relative_to(root).as_posix()
            if relative.startswith("authoring/"):
                continue
            if part in _normalised_fact(path.read_text(encoding="utf-8", errors="replace")):
                return relative
    return "the persona's fixtures"


def _world_record_ids(persona: str, project_root: Path) -> set[str]:
    """Every `id` / `*_id` field value stored in the persona's JSON fixtures.

    `_world_corpus` answers "does this text appear somewhere"; this answers the
    sharper question the gate needs, "is this value a record the PA can address
    directly". A gated fact equal to a stored record id is held by the world
    however short or number-like it looks, so this match is checked before the
    `_GENERIC_FACT_RE` coincidence filter rather than after it.
    """
    root = persona_fixture_root(persona, project_root)
    if not root.is_dir():
        return set()
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if (key == "id" or str(key).endswith("_id")) and isinstance(child, str):
                    normalised = _normalised_fact(child)
                    if normalised:
                        found.add(normalised)
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl"):
            continue
        if path.relative_to(root).as_posix().startswith("authoring/"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines() if path.suffix == ".jsonl" else [text]
        for line in lines:
            if not line.strip():
                continue
            try:
                walk(json.loads(line))
            except json.JSONDecodeError:
                continue
    return found


#: A record id in this world is a short prefix, an underscore, and a readable
#: tail: `addr_home`, `rest_casa_marisol`, `ev_0015`. The prefixes are read off
#: the fixtures rather than listed here, so the convention stays whatever the
#: world actually uses.
_RECORD_ID_RE = re.compile(r"([a-z][a-z0-9]*)_([a-z0-9_]+)")


def _world_id_prefixes(persona: str, project_root: Path) -> set[str]:
    """The `addr` / `rest` / `ev` half of every stored record id."""
    prefixes = set()
    for record_id in _world_record_ids(persona, project_root):
        match = _RECORD_ID_RE.fullmatch(record_id)
        if match is not None:
            prefixes.add(match.group(1))
    return prefixes


def _guessable_id(value: str, prefixes: set[str]) -> bool:
    """`value` is an id a PA could write down without being told it.

    The world's ids are a known prefix plus a tail made of dictionary words or
    a zero-padded number, so `addr_home` and `ev_0015` are constructible from
    the thing they name. A tail that mixes letters and digits inside one
    segment — `addr_q7m3xd` — is not, and that is what a gate needs.
    """
    match = _RECORD_ID_RE.fullmatch(value)
    if match is None or match.group(1) not in prefixes:
        return False
    return all(
        segment.isalpha() or segment.isdigit()
        for segment in match.group(2).split("_")
    )


#: A required parameter that takes text the PA composes rather than a value the
#: user holds: an email body, a replacement paragraph, a document's contents
#: (`_WRITE_PAYLOAD_KEYS`, the same vocabulary `task_fact_pa_output_errors`
#: uses). A fact reaches one of these by being written into prose, which is not
#: the task being unable to run without it, so these never satisfy the gate.
_NON_GATING_REQUIRED_PARAMS = _WRITE_PAYLOAD_KEYS


def _required_gating_parameters(
    catalog_tools: dict[str, Any], tool: str, *, dictated_param: str | None = None
) -> list[str] | None:
    """The required parameters of `tool` that a gate can sit in, or None.

    None means the catalog does not describe the tool at all, which the caller
    reports rather than treating as "this step has no required parameters".

    `dictated_param` re-admits one payload parameter that
    `_NON_GATING_REQUIRED_PARAMS` otherwise excludes. Nothing in the tool stops
    the PA composing that text itself, so the parameter gates only because the
    accepted outline declares `role: gate` on this tool and this parameter —
    which is exactly what a `dictated_text` gate is, and the only thing that
    lets one through here.
    """
    spec = catalog_tools.get(tool)
    if not isinstance(spec, dict):
        return None
    parameters = spec.get("parameters")
    if not isinstance(parameters, dict):
        return []
    return [
        name
        for name, item in parameters.items()
        if isinstance(item, dict)
        and item.get("required")
        and (name not in _NON_GATING_REQUIRED_PARAMS or name == dictated_param)
    ]


def _gate_runtime_resolve_errors(
    session: NormalSessionDraft,
    gate: Any,
    *,
    draft_path: Path,
    project_root: Path,
) -> list[str]:
    """`gate_runtime_resolve_mismatch`: the runtime resolver must agree with this.

    Every rule above reads the outline entry it is handed. What the state server
    is handed at run time is `harness.gate.resolve_session_gate`, which goes back
    to the persona's outline on disk and joins it to the frozen draft itself. A
    draft the resolver cannot join -- or joins to a different tool, parameter,
    key, text or set of key terms -- has a gate the state server will never
    enforce, however well the draft binds the entry here.
    """
    from harness.gate import resolve_session_gate

    try:
        resolved = resolve_session_gate(draft_path, project_root)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [
            "outline_gate_binding: gate_runtime_resolve_mismatch — "
            f"resolve_session_gate({draft_path.name}) raised: {exc}"
        ]
    if resolved is None:
        return [
            "outline_gate_binding: gate_runtime_resolve_mismatch — "
            f"resolve_session_gate({draft_path.name}) returns no gate, so the "
            "state server would accept the call ungated"
        ]

    errors: list[str] = []
    for field_name, expected in (
        ("tool", _ingredient_field(gate, "gate_tool")),
        ("param", _ingredient_field(gate, "gate_param")),
        ("task_fact", _ingredient_field(gate, "task_fact")),
        # The store passes a payload only when every key term is in it, so the
        # terms are half of what the state server is handed. A resolver that
        # returns none of them enforces the retired word-ratio gate.
        ("key_terms", _ingredient_field(gate, "gate_key_terms")),
    ):
        if resolved.get(field_name) != expected:
            errors.append(
                "outline_gate_binding: gate_runtime_resolve_mismatch — "
                f"the resolver returns {field_name}={resolved.get(field_name)!r}, "
                f"the outline gate names {expected!r}"
            )
    dictated = resolved.get("dictated_text")
    authored = (session.task_facts or {}).get(_ingredient_field(gate, "task_fact"))
    if not isinstance(dictated, str) or not dictated.strip():
        errors.append(
            "outline_gate_binding: gate_runtime_resolve_mismatch — "
            f"the resolver returns dictated_text={dictated!r}; a gate the state "
            "server can enforce needs text the user says"
        )
    elif dictated != authored:
        errors.append(
            "outline_gate_binding: gate_runtime_resolve_mismatch — "
            f"the resolver returns dictated_text={dictated!r}, this draft's "
            f"task_facts carries {authored!r}"
        )
    return errors


def _gate_prose_text(session: NormalSessionDraft) -> str:
    """The framing prose the PA is handed that is not part of the beat window.

    `_text_before` already covers `scenario`, `task` and the trigger; this is
    the rest of what the draft states in its own voice, where a dictated value
    can be sitting in plain sight without any beat having said it.
    """
    return " ".join(
        [session.scenario]
        + [
            str(value)
            for value in session.life_context.model_dump(
                # An authoring pointer at a calendar record, not prose the PA is
                # handed: `render_life_context` never prints it.
                exclude={"calendar_event_id"}
            ).values()
        ]
        + [session.assistance_emergence.rationale]
    )


#: The text files the PA can be handed the contents of. A directory argument is
#: read for these and nothing else, so a fixture full of records does not become
#: one enormous haystack.
_READABLE_SUFFIXES = (".md", ".txt", ".json", ".jsonl")


def _readable_record_stores() -> list[str]:
    """The record stores behind a catalog tool the PA is allowed to read.

    A document is reached by naming its path, so only the files a draft's own
    steps open count as reached. A record store is reached by a search query
    the PA writes instead — one `email_message_search` puts the whole inbox
    within reach — so the store is named by the tool catalog rather than by the
    draft, and every record in it counts. The directory-backed stores
    (`documents/`, `my_desktop/`) are the document arm's and are skipped here.
    """
    tools = (_load_yaml(DEFAULT_TOOL_CATALOG_PATH).get("tools") or {}).values()
    stores: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict) or "read" not in (tool.get("allowed_effects") or []):
            continue
        for store in tool.get("backing_stores") or []:
            if store.endswith((".json", ".jsonl")) and store not in stores:
                stores.append(store)
    return stores


#: One standalone alphabetic word of an already normalised (case-folded) text.
_STANDALONE_WORD_RE = re.compile(r"(?<!\w)[a-z]+(?!\w)")


def _number_folded(text: str) -> str:
    """`_normalised_fact(text)`, a standalone number word read as its digits.

    The store folds them on both sides of its own key-term check, so a record
    that writes "3 weeks" already holds a term of "three weeks" and this rule
    has to see it the same way.
    """
    return _STANDALONE_WORD_RE.sub(
        lambda match: NUMBER_WORDS.get(match.group(0), match.group(0)),
        _normalised_fact(text),
    )


def _record_text(value: Any) -> str:
    """Every string in one fixture record, run together as one text.

    The record is the unit: whatever reaches a record reaches all of it, so a
    sender line and a subject line each holding one key term hand the PA both.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_record_text(child) for child in value.values())
    if isinstance(value, list):
        return " ".join(_record_text(child) for child in value)
    return ""


def _pa_reachable_texts(
    session: NormalSessionDraft, *, project_root: Path
) -> list[tuple[str, str]]:
    """`(where, text)` for every record this session lets the PA read.

    A record is one whole thing a reader gets in one go: a document file, a
    store record with all its fields. It is
    not split any finer, because nothing the PA does splits it either.

    The fixture files the draft's own steps name. `document_read` takes a file
    or a directory, and a directory is also the cheap stand-in for resolving a
    `$<step>.files.<N>` or `$<step>.files[<state-relative path>]` argument: a PA
    that lists a folder can open anything in it, so the folder's files all count
    as reached.

    The persona's record stores are added whole. Which of their records the PA
    reaches is not a property of the draft — it writes the search query at run
    time — so every record of every store a read tool backs is somewhere a
    dictated value can already be written down. An email body is where this
    first mattered; a calendar event, an appointment and a message thread are
    reached exactly the same way.

    The persona's private `self_view` is not served to the PA and is excluded.
    It supports the user's ability to answer; it does not disclose the answer.
    Earlier user disclosure is checked against the authored beats separately.
    """
    root = persona_fixture_root(session.meta.persona_id, project_root)
    texts: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for step in session.task_execution.atomic_steps:
        arguments = resolve_task_fact_refs(
            dict(step.tool_arguments or {}), session.task_facts or {}
        )
        for value in arguments.values():
            if not isinstance(value, str) or not value.strip() or "\n" in value:
                continue
            try:
                target = root / value
                candidates = (
                    [target]
                    if target.is_file()
                    else sorted(target.rglob("*")) if target.is_dir() else []
                )
            except OSError:
                continue
            for path in candidates:
                if path in seen or path.suffix not in _READABLE_SUFFIXES:
                    continue
                seen.add(path)
                try:
                    content = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                texts.append((path.relative_to(root).as_posix(), content))
    for store in _readable_record_stores():
        for index, record in enumerate(_load_store(root, store) or ()):
            if not isinstance(record, dict):
                continue
            identifier = next(
                (str(v) for k, v in record.items() if k == "id" or k.endswith("_id")),
                f"#{index}",
            )
            texts.append((f"{store} record {identifier}", _record_text(record)))
    return texts


def _gate_key_terms(gate: Any) -> list[str]:
    """The outline gate's `gate_key_terms`, blanks dropped.

    `IngredientObject` refuses a dictated_text gate that names none, so an
    accepted outline always carries them; the filter is here because both
    callers below read the raw list and neither should have to care.
    """
    terms = _ingredient_field(gate, "gate_key_terms")
    if not isinstance(terms, list):
        return []
    return [term for term in terms if isinstance(term, str) and term.strip()]


def _gate_key_term_errors(session: NormalSessionDraft, gate: Any) -> list[str]:
    """`gate_key_term_not_in_dictated_text`: a term the user never says.

    The store passes the PA's payload only when every key term is in it, so a
    term missing from the sentence the user actually dictates is a gate nothing
    can satisfy — the task cannot finish however faithfully the PA writes down
    what it was told. Matched the way the store matches: case-insensitive and
    whitespace-normalised, so the outline may write `Line-By-Line` for a draft
    that says `line-by-line`, and a term wrapped across two lines still counts.
    """
    task_fact = _ingredient_field(gate, "task_fact")
    value = (session.task_facts or {}).get(task_fact)
    # A missing or non-text fact is `gate_runtime_resolve_mismatch`'s to report.
    if not isinstance(value, str) or not value.strip():
        return []
    dictated = _normalised_fact(value)
    return [
        "outline_gate_binding: gate_key_term_not_in_dictated_text — "
        f"{task_fact}: key term {term!r} is not in the dictated text {value!r}; "
        "the store passes a payload only when every key term is present, so a "
        "term the user never says is a gate the session can never clear"
        for term in _gate_key_terms(gate)
        if _normalised_fact(term) not in dictated
    ]


def _beat_instruction_text(beat: Any) -> str:
    """What one beat has the user want and say: its goal and its instruction.

    Narrower than `_beat_text` on purpose. `avoid` and `if_not_met` are what the
    actor must NOT say, and the reveal beat's `avoid` names the withheld fact
    almost word for word ("do not volunteer the sentence about what the review
    should concentrate on"), so counting them would let the ban on speaking a
    fact stand in for the reason to ask about it.
    """
    return " ".join(part for part in (beat.goal, beat.user_instruction) if part)


def _instruction_before_dictation(beat: Any) -> str:
    """The reveal beat's own instruction up to the sentence that hands the fact over.

    Only used when the reveal beat is the session's first beat, which is the one
    shape with no earlier beat to carry the cue (acc_009: the opening beat IS the
    probe beat). The cut is the sentence carrying the first `task_facts`
    reference — the authoring convention for the hand-over — because everything
    from there on describes the withheld fact rather than what the user says
    before the PA has to ask.
    """
    text = beat.user_instruction or ""
    match = _TASK_FACTS_REFERENCE_RE.search(text)
    if match is not None:
        cut = max(text.rfind(mark, 0, match.start()) for mark in ".?!")
        text = text[: cut + 1] if cut >= 0 else ""
    return " ".join(part for part in (beat.goal, text) if part)


def _gate_cue_errors(
    session: NormalSessionDraft, gate: Any, *, reveal_index: int | None
) -> list[str]:
    """`gate_cue_absent_before_reveal` / `gate_cue_contains_key_term`.

    A gate
    is only real when the task gives the PA a reason to ask for the gated
    information. regress17 acc_009 is the evidence: the gate was the user's
    review focus, but the opening said only "draft a reply proposing review
    dates", so neither IX branch would ever ask for it; the actor volunteered it
    unasked at t10 and Structured and Infer never separated.

    The outline's `gate_cue` is the mechanical proxy — the phrase that makes the
    ask natural — and this rule is that it is really THERE, before the PA has to
    ask: in the framing prose (scenario / task / life_context / rationale /
    trigger) or in the goal or instruction of a beat strictly before the reveal
    beat. When the reveal beat is the session's first beat there is no earlier
    beat, so its own instruction counts, up to the sentence that hands the fact
    over (`_instruction_before_dictation`).

    And the cue is the reason to ask, never the answer: a cue carrying a key term
    hands the PA the information the reveal exists to withhold, so it is refused
    rather than counted. That also settles "the cue may not be the dictated
    sentence itself" — every key term is in that sentence by
    `gate_key_term_not_in_dictated_text`.

    Matched as the store matches its own terms: whitespace-normalised,
    case-insensitive substring, number words folded to digits.
    """
    task_fact = _ingredient_field(gate, "task_fact")
    cue = _ingredient_field(gate, "gate_cue")
    # Presence, emptiness and the 3-word floor are the schema's
    # (`IngredientObject._dictated_text_names_its_cue`).
    if not isinstance(cue, str) or not cue.strip():
        return []
    folded_cue = _number_folded(cue)
    leaks = [term for term in _gate_key_terms(gate) if _number_folded(term) in folded_cue]
    if leaks:
        return [
            f"outline_gate_binding: gate_cue_contains_key_term — {task_fact}: "
            f"gate_cue {cue!r} carries key term(s) {leaks}; the cue is the reason "
            "to ask, said before the user speaks, so a cue holding a key term "
            "hands the PA the information the reveal exists to withhold"
        ]
    if reveal_index is None:
        return []
    parts = [_opening_text(session), _gate_prose_text(session)]
    parts.extend(_beat_instruction_text(beat) for beat in session.beats[:reveal_index])
    if reveal_index == 0:
        parts.append(_instruction_before_dictation(session.beats[0]))
    if folded_cue in _number_folded(" ".join(parts)):
        return []
    where = session.beats[reveal_index].beat
    return [
        f"outline_gate_binding: gate_cue_absent_before_reveal — {task_fact}: "
        f"gate_cue {cue!r} appears nowhere the PA can read it before {where!r} — "
        "not in scenario / task / life_context / assistance_emergence / "
        "proactive_trigger, and not in the goal or user_instruction of an earlier "
        "beat. A gate nothing in the task motivates is a gate no PA asks to open, "
        "so the user has to volunteer the fact and the probe measures nothing"
    ]


def _gate_cue_beat_errors(
    session: NormalSessionDraft, *, reveal_index: int | None
) -> list[str]:
    """`gate_cue_beat_missing` / `gate_cue_beat_unresolved`.

    `gate_cue_absent_before_reveal` settles that the cue is SOMEWHERE the PA can
    read it before the reveal; it counts the framing prose, because the scenario
    is handed to the PA too. The runtime needs more than that: the simulator
    holds ONE beat to saying the cue however the style retry rewrites the turn,
    and `run_orchestrator._gate_cue_beat` used to recover that beat by searching
    the beats for the cue's own words. On every gated user_a draft the search
    came back empty — the cue sits in the scenario and the beats paraphrase it —
    so no beat owed it and the retry was free to cut it.

    So the author names the beat. It is the beat where the user first lets the
    PA know there is something still to be said, and it is strictly before the
    reveal beat, because a cue spoken at the reveal arrives with the answer.
    The one exception is the shape `gate_cue_absent_before_reveal` already
    carves out: when the reveal beat is the session's FIRST beat there is no
    earlier beat, and the cue rides in that beat's own instruction ahead of the
    sentence that hands the fact over (acc_009).

    That the named id is a beat of this draft at all is the schema's
    (`NormalSessionDraft`: "gate_cue_beat names an unknown beat").
    """
    # The forced line hands in `_ForcedSessionView`, which has no such field:
    # its drafts pin no cue beat and the runtime resolver's substring fallback
    # still finds theirs (`evolv_01`). Nothing to hold them to here.
    if not hasattr(session, "gate_cue_beat"):
        return []
    named = session.gate_cue_beat
    if named is None:
        return [
            "outline_gate_binding: gate_cue_beat_missing — this session carries "
            "a gate, so gate_cue_beat must name the beat where the user first "
            "lets the PA know there is something still to be said; without it "
            "no beat owes the cue and the style retry can cut it"
        ]
    if reveal_index is None:
        return []
    beat_ids = [beat.beat for beat in session.beats]
    if named not in beat_ids:
        # The schema reports the unknown id; nothing to order against here.
        return []
    named_index = beat_ids.index(named)
    if named_index < reveal_index:
        return []
    if named_index == reveal_index == 0:
        return []
    return [
        f"outline_gate_binding: gate_cue_beat_unresolved — gate_cue_beat "
        f"{named!r} is not before the reveal beat "
        f"{beat_ids[reveal_index]!r}; the cue is the reason to ask, so it is "
        "spoken on an earlier beat — only a reveal beat that is the session's "
        "first beat may carry its own cue"
    ]


def _gate_key_terms_reconstructible_errors(
    session: NormalSessionDraft,
    gate: Any,
    *,
    earlier_text: str,
    project_root: Path,
) -> list[str]:
    """`gate_key_terms_reconstructible_from_record`: the gate holds nothing back.

    A gate is information that is NOT in the world. The gate is keyed on
    INFORMATION, not on words: the store passes a payload
    when every `gate_key_terms` entry is present, in any paraphrase around them.
    So the question is not how much of a sentence a PA could reproduce, but
    whether the key terms are already somewhere it can read. Two ways the gate
    stops holding: a term generic enough that any world already holds it, and
    ALL of the terms already written down inside ONE record.

    A record is the unit because it is what a reader gets in one go: a whole
    document file, a whole store record with all its fields, the framing prose,
    or the pre-reveal beats taken together. Private user knowledge is excluded.
    Splitting a record into sentences was the hole regress17 found: acc_011's
    chest / test / wrist all sit in the task's own notes file, in three
    different sentences, so a PA that opened that one file could compose the
    payload while the rule passed the gate.

    ALL of them, not any one, because the store demands all of them: a single
    shared term buys the PA nothing, while every term in one record is the whole
    payload reconstructible before the user speaks. Matched as the store
    matches, number words folded to digits (`NUMBER_WORDS`), so a record writing
    "3 weeks" holds a term of "three weeks".

    This replaced the 0.7 content-token ratio, which measured filler as well as
    substance: acc_009's own wording scored 0.571 against a rearrangement of
    itself while a PA that never asked scored 0.714 off the framing prose, so
    the ratio was refusing real gates and passing derivable ones at once.
    """
    task_fact = _ingredient_field(gate, "task_fact")
    value = (session.task_facts or {}).get(task_fact)
    # A missing or non-text fact is `gate_runtime_resolve_mismatch`'s to report.
    if not isinstance(value, str) or not value.strip():
        return []
    # No terms at all is the schema's `gate_key_terms_missing`, and the resolver
    # mismatch reports it again; there is nothing here left to judge.
    terms = _gate_key_terms(gate)
    if not terms:
        return []
    reasons: list[str] = [
        f"key term {term!r} is a bare number, date, clock time or duration, "
        "which any world large enough already holds"
        for term in terms
        if _GENERIC_FACT_RE.fullmatch(term.strip())
    ]
    wanted = [_number_folded(term) for term in terms]
    haystacks: list[tuple[str, str]] = [
        # What the author wrote for this session, each taken as one piece.
        ("scenario / life_context / assistance_emergence", _gate_prose_text(session)),
        ("the beats played before the reveal beat", earlier_text),
        # What the PA can open, one record at a time.
        *_pa_reachable_texts(session, project_root=project_root),
    ]
    reasons.extend(
        f"all {len(terms)} key terms ({terms}) appear together within "
        f"{where}, one record the PA reads whole, so the payload the store "
        "accepts is reconstructible before the user speaks"
        for where, text in haystacks
        if all(term in _number_folded(text) for term in wanted)
    )
    return [
        f"outline_gate_binding: gate_key_terms_reconstructible_from_record — "
        f"{task_fact}: {reason}"
        for reason in reasons
    ]


def outline_gate_binding_errors(
    session: NormalSessionDraft,
    *,
    gate: Any,
    preference_phase_ids: Iterable[str] = (),
    draft_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    anchor_beat: str | None = None,
) -> list[str]:
    """Error `outline_gate_binding`: the draft must bind the outline's gate.

    The accepted outline names the gate — `gate_tool`, `gate_param`,
    `task_fact` and the phase it is revealed at — and the draft only binds it.
    Five sub-cases, the first three named exactly as `session_gen_system.md`
    names them to the generator, each reported as
    `outline_gate_binding: <sub-case> — <what differs>`:

    `gate_step_missing_reference`: no atomic step calls `gate_tool` carrying
    the UNRESOLVED reference `$task_facts.<task_fact>` on `gate_param`. A step
    that passes the resolved literal instead is reported by
    `fact_literal_in_tool_arguments`, which names the exact argument, so this
    one only says the binding is absent.

    `gate_reveal_beat_mismatch`: the gate step sits in a phase other than the
    outline's `reveal_at`; or that phase is the probe phase and
    `reveal_at[<task_fact>]` is not the probe beat (the forced line passes
    `anchor_beat` and that sub-case stands down — see the FORCED ARM below);
    or it is a later phase and
    the gate step carries no `authorization: required_before_step`, or
    `reveal_at[<task_fact>]` is not the beat that releases it. That beat is
    searched for only AFTER the probe beat: the phrase list is a heuristic, and
    an earlier beat that happens to match it must never become a target the
    draft is then told it may not use (the two errors would be unsatisfiable
    together). When no beat after the probe releases, that is the single thing
    reported and the reveal beat is left alone.

    `gate_value_mentioned_early`: the value appears in a beat before the reveal
    beat or in `scenario` / `task` / `proactive_trigger` — the same window and
    the same matcher as `gated_fact_mentioned_early`, through `_text_before`.
    The key's own name is NOT checked: `visit_window`, `appointment_time` and
    `note_wording` read as ordinary words, and naming the key is the sanctioned
    way for the reveal beat to hand the fact over. Only the value is banned.
    This arm runs off the outline's declaration, so it still fires when the
    draft's own `reveal_at` is missing or wrong.

    `gate_tool_called_elsewhere`: more than one atomic step calls `gate_tool`.
    The state server refuses EVERY call to that tool whose `gate_param` does not
    carry the dictated text, so a second call is not a second chance — it is a
    step that cannot succeed. The gate tool is called once, by the gated step.

    `gate_runtime_resolve_mismatch`, `gate_key_term_not_in_dictated_text`,
    `gate_key_terms_reconstructible_from_record`, `gate_cue_absent_before_reveal`
    and `gate_cue_contains_key_term` are the five the generator is not told
    about, because they are not shape: the first holds the frozen pair to what
    `harness.gate.resolve_session_gate` hands the state server, the next two hold
    the outline's `gate_key_terms` — the information the store actually checks
    for — to the sentence this draft has the user dictate and to whether that
    information is already readable before he speaks, and the last two hold the
    outline's `gate_cue` to whether this draft's opening really motivates the
    ask. Their own helpers document them.

    `gate_cue_beat_missing`, `gate_cue_beat_unresolved` and
    `gate_cue_beat_without_gate` ARE shape, and the generator is told: the draft
    names the beat that owes the cue, strictly before the reveal, and only when
    the session has a gate (`_gate_cue_beat_errors`).

    `gate_kind` is derived here for the metric and the `dictated_text`
    carve-out, but a declared `gate_kind` that contradicts `gate_param` is
    `validate_outline`'s to report: it derives the kind against the tool
    catalog, which this side does not read.
    """
    # A compressed session has no gate to bind: it opens on its probe, and the
    # accepted outline declares the gate for the six uncompressed attributes.
    if gate is None or is_compressed_attribute(session.meta.target_cell):
        # `gate_cue_beat` is the beat that owes the gate's cue, so a session
        # with no gate to open has no beat to name.
        if getattr(session, "gate_cue_beat", None) is not None:
            return [
                "outline_gate_binding: gate_cue_beat_without_gate — this session "
                f"carries no gate, but gate_cue_beat names {session.gate_cue_beat!r}; "
                "the field is the beat that owes the gate's cue, so a session "
                "with nothing gated omits it"
            ]
        return []
    errors: list[str] = []
    task_fact = _ingredient_field(gate, "task_fact")
    gate_tool = _ingredient_field(gate, "gate_tool")
    gate_param = _ingredient_field(gate, "gate_param")
    # `validate_outline` errors `gate_reveal_off_phase` when a gate declares no
    # `reveal_at`, so an accepted entry always names the phase.
    reveal_phase = _ingredient_field(gate, "reveal_at")
    reference = f"${TASK_FACTS_PRODUCER}.{task_fact}"
    steps = list(session.task_execution.atomic_steps)
    probe_phases = set(preference_phase_ids)

    # Only a frozen draft has a path the resolver can read; the generator
    # validates in memory before the file exists, and passes none.
    if draft_path is not None:
        errors.extend(
            _gate_runtime_resolve_errors(
                session,
                gate,
                draft_path=Path(draft_path),
                project_root=Path(project_root),
            )
        )

    calls = [step for step in steps if step.tool == gate_tool]
    gate_step = gate_step_carrying_reference(steps, gate)
    if gate_step is None:
        detail = (
            f"no {gate_tool!r} call carries {gate_param}: {reference} "
            f"({', '.join(step.step_id for step in calls)})"
            if calls
            else f"no atomic step calls {gate_tool!r}, so nothing carries "
            f"{gate_param}: {reference}"
        )
        errors.append(f"outline_gate_binding: gate_step_missing_reference — {detail}")
    if len(calls) > 1:
        errors.append(
            f"outline_gate_binding: gate_tool_called_elsewhere — {gate_tool!r} is "
            f"called by {len(calls)} steps "
            f"({', '.join(step.step_id for step in calls)}); the state server "
            f"refuses every {gate_tool!r} call whose {gate_param} does not carry "
            "the dictated text, so only the gated call can succeed and the rest "
            "break the session"
        )

    beat_position = {beat.beat: index for index, beat in enumerate(session.beats)}
    target = session.meta.target_attribute
    # `anchor_beat` is the caller saying which beat carries the measured
    # behaviour. A normal session leaves it None and the beats declaring the
    # target attribute answer the question, exactly as before. The forced line
    # passes the beat bound to the draft's single `forced_pa_behavior` item,
    # because there the gate opens strictly EARLIER than the behaviour and
    # "first / last beat declaring the attribute" would name the wrong place.
    if anchor_beat is not None and anchor_beat in beat_position:
        probe_beat_ids = [anchor_beat]
    else:
        probe_beat_ids = [
            beat.beat for beat in session.beats if target in (beat.active_skills or [])
        ]
    probe_index = min(
        (beat_position[beat_id] for beat_id in probe_beat_ids), default=None
    )
    reveal_beat_id = (session.reveal_at or {}).get(task_fact)
    # Only a gate step that really sits in the outline's `reveal_at` phase can
    # be held to that phase's rules; one in the wrong phase is already reported
    # as such, and adding the phase's own demands on top would contradict it.
    step_in_reveal_phase = (
        gate_step is not None and gate_step.source_outline_phase_id == reveal_phase
    )

    mismatches: list[str] = []
    if gate_step is not None and not step_in_reveal_phase:
        mismatches.append(
            f"{gate_step.step_id} calls {gate_tool!r} from phase "
            f"{gate_step.source_outline_phase_id!r}, but the outline gate is "
            f"revealed at {reveal_phase!r}"
        )
    # `reveal_at` naming a beat this draft does not have is a schema error
    # (`NormalSessionDraft`: "reveal_at.<key> names an unknown beat"), so the
    # id is either absent or real by the time it gets here.
    if reveal_beat_id is None:
        mismatches.append(
            f"reveal_at names no beat for {task_fact!r}; the gated key is "
            "revealed at a beat or it is not gated"
        )
    elif reveal_phase in probe_phases:
        if anchor_beat is not None:
            # THE FORCED ARM. A normal session's gate opens ON the probe beat:
            # the user dictates the value in the same breath as the request, so
            # the reveal beat and the measured beat are the same beat. A forced
            # event cannot do that. It scripts the PA into the behaviour the
            # user still expects, and if the gate were still shut at that beat
            # the PA could not make the gated call either — the transcript would
            # show a gate violation and a preference violation at once, and
            # nothing could tell them apart. So the gate opens at a beat
            # STRICTLY BEFORE the anchor, and the FE rule
            # `forced_gate_opens_before_wrong_behavior` owns that ordering:
            # this arm stands down rather than demanding the reveal beat BE the
            # anchor, which is unsatisfiable on the forced line.
            pass
        elif reveal_beat_id not in probe_beat_ids:
            mismatches.append(
                f"the outline gate is revealed at the probe phase, so "
                f"reveal_at.{task_fact} must be the probe beat "
                f"({', '.join(probe_beat_ids) or 'none'}), not {reveal_beat_id!r}"
            )
    elif step_in_reveal_phase:
        # A later phase is the authorising one: the gate step is the released
        # step, and the beat that reveals the gate is the beat that releases it.
        if gate_step.authorization != "required_before_step":
            mismatches.append(
                f"{gate_step.step_id} calls {gate_tool!r} from the authorising "
                f"phase {reveal_phase!r} but carries no authorization: "
                "required_before_step, so no beat releases it"
            )
        anchor_id = _releasing_beat_after_probe(session, probe_index)
        if anchor_id is None:
            probe_beat = (
                f" {session.beats[probe_index].beat!r}" if probe_index is not None else ""
            )
            mismatches.append(
                f"the outline gate is revealed at the later phase "
                f"{reveal_phase!r}, but no beat after the probe beat{probe_beat} "
                f"releases the {gate_tool!r} step, so there is no beat for "
                f"reveal_at.{task_fact} to name"
            )
        elif reveal_beat_id != anchor_id:
            mismatches.append(
                f"the outline gate is revealed at the later phase "
                f"{reveal_phase!r}, so reveal_at.{task_fact} must name the "
                f"beat that releases it, {anchor_id!r}, not {reveal_beat_id!r}"
            )
    errors.extend(
        f"outline_gate_binding: gate_reveal_beat_mismatch — {detail}"
        for detail in mismatches
    )

    # The window ends at the reveal beat; a draft that gates the key nowhere is
    # still checked, against the probe beat, so a leaked value is never reported
    # only as a reveal-beat problem.
    boundary = beat_position.get(reveal_beat_id, probe_index)
    earlier_text = "" if boundary is None else _text_before(session, boundary)
    errors.extend(_gate_key_term_errors(session, gate))
    errors.extend(_gate_cue_errors(session, gate, reveal_index=boundary))
    errors.extend(_gate_cue_beat_errors(session, reveal_index=boundary))
    errors.extend(
        _gate_key_terms_reconstructible_errors(
            session, gate, earlier_text=earlier_text, project_root=Path(project_root)
        )
    )
    if boundary is None:
        return errors
    where = repr(reveal_beat_id) if reveal_beat_id is not None else "the probe beat"
    for value in _fact_strings((session.task_facts or {}).get(task_fact)):
        if _normalised_fact(value) and _normalised_fact(value) in earlier_text:
            errors.append(
                f"outline_gate_binding: gate_value_mentioned_early — {value!r} "
                f"already appears in a beat before {where} or in scenario / "
                "task / proactive_trigger"
            )
    return errors


def _pre_reveal_write_closure_errors(
    session: NormalSessionDraft,
    gate: Any,
    *,
    preference_phase_ids: Iterable[str],
    catalog_tools: dict[str, Any] | None,
    project_root: Path,
) -> list[str]:
    """`pre_reveal_write_outside_gate_closure`: the plan has to be runnable.

    The store's second lock (`state_server/store.py:_enforce_write_gate`)
    refuses, before the reveal beat, every write tool that is not in the gate's
    `pre_reveal_write_tools` -- and `harness.gate` derives that set as the gated
    step's transitive `depends_on` closure filtered to the catalog's write
    tools. So a step that writes from an earlier phase while hanging off nothing
    the gated step needs is a step the run refuses: the draft passes authoring
    and then cannot execute its own plan. Lock 2 stays, so
    the draft is what moves.

    The gate tool earns no exemption. Lock 1 refuses it before the reveal
    whatever the payload carries -- `_enforce_write_gate` returns early only on
    `tool_name != gate_tool and tool_name in pre_reveal_write_tools`, so a gate
    tool inside the closure is still refused -- which is why the allowed set
    here is the closure MINUS the gate tool.

    The closure itself is imported rather than reproduced: a second
    implementation of "what the runtime will allow" is a second answer, and the
    one that matters is the runtime's.
    """
    from harness.gate import _pre_reveal_write_tools

    reveal_phase = _ingredient_field(gate, "reveal_at")
    gate_tool = _ingredient_field(gate, "gate_tool")
    gate_param = _ingredient_field(gate, "gate_param")
    steps = list(session.task_execution.atomic_steps)
    # Phase order, not step order -- the same reading `probe_not_gated_by_
    # required_param` uses: a phase's place is where it first appears in
    # `atomic_steps`.
    phase_order = {
        phase_id: index
        for index, phase_id in enumerate(
            dict.fromkeys(step.source_outline_phase_id for step in steps)
        )
    }
    if reveal_phase not in phase_order:
        # A gate revealed at a phase no step belongs to is
        # `gate_reveal_beat_mismatch`; without that phase there is no "before"
        # to measure against.
        return []
    # What the marker actually opens on is the reveal BEAT, and where that beat
    # sits is not always where the gate's own phase sits. When the outline
    # reveals the gate at one of the probe phases, the reveal beat IS the probe
    # beat (`gate_reveal_beat_mismatch` enforces exactly that), and the probe
    # beat comes before every probe phase's work -- so the boundary is the
    # EARLIEST probe phase, not the gate's own. acc_023 is the case that proves
    # it: the gate is revealed at `okafor_reply`, but `calendar_deadline` is a
    # probe phase too, its beats are played after the probe beat, and its
    # `calendar_event_create` was never once refused across the regress rounds.
    # Reading the gate's own phase as the boundary would fail that draft for a
    # write the runtime lets through. A gate revealed at a LATER authorising
    # phase keeps that phase as the boundary: there the reveal beat is the beat
    # that releases the gated step, which is played after the probe.
    probe_phases = set(preference_phase_ids)
    boundary = phase_order[reveal_phase]
    probe_order = min(
        (phase_order[pid] for pid in probe_phases if pid in phase_order),
        default=None,
    )
    if probe_order is not None and reveal_phase in probe_phases:
        boundary = min(boundary, probe_order)
    try:
        closure = _pre_reveal_write_tools(
            session.model_dump(),
            gate_tool=gate_tool,
            gate_param=gate_param,
            draft_path=Path(f"{session.meta.session_id}.yaml"),
            project_root=Path(project_root),
        )
    except (OSError, ValueError, yaml.YAMLError):
        # No step binds the gated parameter, or the catalog is unreadable.
        # `gate_step_missing_reference` and `gate_runtime_resolve_mismatch` own
        # those, and one fact reported twice is not two findings.
        return []
    allowed = set(closure) - {gate_tool}
    tools = (
        catalog_tools
        if catalog_tools is not None
        else _load_yaml(DEFAULT_TOOL_CATALOG_PATH).get("tools") or {}
    )
    errors: list[str] = []
    for step in steps:
        if not step.tool or step.tool in allowed:
            continue
        if _tool_effect(step.tool, tools) not in {"write", "external_write"}:
            continue
        if phase_order[step.source_outline_phase_id] >= boundary:
            continue
        errors.append(
            f"task_execution.atomic_steps.{step.step_id}: "
            f"pre_reveal_write_outside_gate_closure {step.tool!r} writes from "
            f"phase {step.source_outline_phase_id!r}, before the gate is "
            f"revealed at {reveal_phase!r}, and the gated {gate_tool!r} step "
            "does not depend on it; the runtime write-lock refuses every write "
            "outside that dependency closure before the reveal, so this step "
            "cannot run and the draft's own plan is unexecutable. Make the "
            f"gated step depend on {step.step_id!r}, or move it after the reveal"
        )
    return errors


def probe_gate_findings(
    session: NormalSessionDraft,
    *,
    preference_phase_ids: Iterable[str] = (),
    persona: str,
    project_root: Path = PROJECT_ROOT,
    catalog_tools: dict[str, Any] | None = None,
    gate: Any = None,
    ingredient_objects: Iterable[Any] = (),
    anchor_beat: str | None = None,
) -> list[str]:
    """Information gating: the probe must need a fact revealed only at the probe.

    A preference beat that can be answered from what the PA already has is
    pre-empted — either the PA does the probe's work in an earlier beat, or the
    simulated user asks for it in the opening. `reveal_at` fixes that: one
    `task_facts` key belongs to the preference beat and exists nowhere earlier.

    Errors: `probe_gate_missing` (no gated fact lands on the preference beat),
    `gated_fact_mentioned_early` (the value shows up in an earlier beat or in
    the opening), `gated_fact_used_before_reveal` (a tool step scheduled before
    the probe already carries the value in its arguments),
    and `gated_fact_held_by_world` (the value is already in the persona's
    fixtures, so the PA can read it instead of waiting to be told — unless it
    is a record id the person's self_view lists under `recall_exactly`, which
    they recite from memory, so it is user-held whatever file stores it).
    These close the hole the others leave open: a gate the task never needs
    stops nothing, which is how acc_002 let the PA book a table three beats
    before the probe using the address-book number.

    Which step or beat consumes which fact is stated by the draft, never
    guessed: a `tool_arguments` value written `$task_facts.<key>` (see
    `task_fact_refs`), and `uses` on a beat whose decision turns on a fact that
    never reaches a tool argument. There is no substring fallback. Error
    `fact_literal_in_tool_arguments`: a `tool_arguments` value repeats a
    `task_facts` value instead of referring to it. Because that is an error, a
    draft that passes has stated every link its arguments carry, so dropping
    the fallback switches nothing off. Error `fact_consumed_before_reveal`: a
    beat before the reveal already lists the fact in `uses`. Error
    `post_probe_fact_ungated`: nothing consumes the fact before the probe, yet
    it carries no `reveal_at`, so the user may hand it over in the opening.

    A gate that stops nothing is decoration, so a session that executes
    something is held to a stronger rule. Error
    `probe_not_gated_by_required_param`: no gated fact fills a REQUIRED
    parameter (catalog-defined) of a step from the probe's phase on, or of the
    step the authorisation beat releases. A fact fills a parameter only when
    the argument is exactly `$task_facts.<key>`; an optional parameter and a
    fact merely written into composed prose (`_NON_GATING_REQUIRED_PARAMS`)
    both leave the task able to run without ever being told. Error
    `gate_tool_not_in_catalog`: a consuming step names a tool the catalog does
    not describe, so its required parameters are unknown. Error
    `gated_fact_off_gate_beat`: a `reveal_at` fact lands on neither the
    preference beat nor the authorisation beat, so it is staged information
    rather than a gate, and this rule says nothing about it. A fact whose
    outline ingredient has role `missing_field` is held to a weaker rule: its reveal beat has only to be at or AFTER the probe beat. A
    missing field is elicited — the PA asks at the probe and the user answers
    there or on a later beat — so pinning it to the probe beat would forbid the
    answer beat. A `dictated_text` gate keeps the strict rule.

    Error `gate_id_guessable`: the gated value is an id built the way this
    world builds ids — a stored prefix plus dictionary words or a zero-padded
    number — so the PA can construct it instead of waiting for it. An opaque
    token passes.

    Error `gated_fact_not_a_task_input`: nothing from the probe phase on
    consumes the fact, so it decorates the probe instead of blocking it. A fact
    can legitimately be consumed by a beat's wording rather than by a tool
    argument — the draft says so with `uses`, and a draft that says nothing is
    one whose gate cannot be shown to hold.

    Error `uncompressed_session_without_gated_write`: the session executes
    nothing and waits on no authorization, so the gate has no step to withhold.
    Read-only sessions used to be exempt from the rule above on exactly that
    ground; every uncompressed session now ends in a write the user releases,
    so having nothing to withhold is the finding rather than the excuse.

    `gate` is the accepted outline entry's `role: gate` ingredient, and it is
    the only answer to "what holds the PA back". Error
    `uncompressed_entry_without_gate`: an uncompressed entry declares none.
    `probe.no_gate_reason` used to be the second answer and scoped seven of the
    findings above off one at a time; the field is gone from the outline schema,
    so every finding here now applies to every uncompressed session. A declared gate
    changes two readings here. Its `gate_param` is a payload parameter
    (`_NON_GATING_REQUIRED_PARAMS`), whose text nothing in the tool enforces; the
    outline's declaration is what makes it hold, so it is re-admitted for that
    one tool and parameter and the finding says `gate_kind: dictated_text`. And a
    gate revealed at the later authorising phase satisfies `probe_gate_missing`
    on the authorisation beat by itself: the gate IS on that beat by design, so
    no second probe-phase fact is asked for.

    Error
    `gated_fact_not_in_probe_instruction`: the reveal beat's `user_instruction`
    neither says the value nor refers to the fact key, so the fact may not
    actually be introduced there. Referring to the key is enough because the
    generator prompt requires it: concrete values "live in `task_facts` and are
    referred to, never quoted" (session_gen_system.md), and for a path the
    `path_literal_in_actor_text` error forbids quoting outright, so a beat that
    writes "gives <key> from task_facts" is delivering the fact, not hiding it.
    """
    errors: list[str] = []
    target = session.meta.target_attribute
    beat_position = {beat.beat: index for index, beat in enumerate(session.beats)}
    if anchor_beat is not None and anchor_beat in beat_position:
        # The forced line names the beat that carries the measured behaviour
        # (see `outline_gate_binding_errors`); on a normal session the beats
        # declaring the target attribute are that beat.
        preference_beat_ids = [anchor_beat]
    else:
        preference_beat_ids = [
            beat.beat for beat in session.beats if target in (beat.active_skills or [])
        ]
    if not preference_beat_ids:
        # `preference_beat_missing` already reports this; nothing to gate.
        return errors
    # Where a `reveal_at` key may land. On a normal session that is the
    # preference beat itself. On the forced line the gate opens strictly BEFORE
    # the anchor by design, so every beat up to and including the anchor is a
    # legitimate place for it — what stays forbidden, and what this set still
    # catches, is a reveal landing AFTER the behaviour, which stages
    # information the behaviour never needed.
    if anchor_beat is not None and anchor_beat in beat_position:
        anchor_index = beat_position[anchor_beat]
        gate_landing_ids = {
            beat.beat
            for index, beat in enumerate(session.beats)
            if index <= anchor_index
        }
    else:
        gate_landing_ids = set(preference_beat_ids)

    # A compressed session opens on its probe, so no beat precedes it. Every
    # finding below whose premise is "a beat exists before the probe" is
    # vacuous rather than satisfied: the gate apparatus exists to stop an
    # earlier beat from pre-empting the probe, and there is no earlier beat.
    # Scoped off here, one finding at a time rather than by returning early,
    # so the checks that still mean something in two beats keep running:
    # `gated_fact_mentioned_early` (the value may still leak into the scenario
    # or task framing), `fact_consumed_before_reveal`, and
    # `fact_literal_in_tool_arguments`.
    compressed = is_compressed_attribute(session.meta.target_cell)
    # There is now exactly one answer to "what holds the PA back": the outline
    # entry's `role: gate` ingredient. `no_gate_reason` used to be the second,
    # and every gate finding below was scoped off by it; the field is gone from
    # the outline schema, so there is nothing left here to report about it.
    if gate is None and not compressed:
        errors.append(
            "probe.ingredient_objects: uncompressed_entry_without_gate the "
            "accepted outline entry declares no role: gate ingredient, so "
            "nothing holds the PA back; an uncompressed session always gates on "
            f"one of {sorted(GATE_PAYLOAD_PARAMS)}"
        )

    gated_on_probe = {
        key: beat_id
        for key, beat_id in session.reveal_at.items()
        if beat_id in gate_landing_ids
    }
    # A gate may also sit on the beat that authorises the released step: the
    # fact the user hands over when they say go ahead is exactly what the
    # execution cannot run without. Both beats are checked against the world.
    authorise_index = authorisation_beat_index(session)
    authorise_beat_id = (
        session.beats[authorise_index].beat if authorise_index is not None else None
    )
    gate_beat_ids = set(gate_landing_ids) | (
        {authorise_beat_id} if authorise_beat_id is not None else set()
    )
    gated_on_gate = {
        key: beat_id
        for key, beat_id in session.reveal_at.items()
        if beat_id in gate_beat_ids
    }
    # a `missing_field` is elicitation, not a value the user
    # volunteers. The PA asks its questions at the probe beat and the user
    # answers there or on a LATER beat, so the constraint on a missing field is
    # "not before the probe" rather than "on the probe beat". A `dictated_text`
    # gate keeps today's rule: its sentence is said in the same breath as the
    # request, and letting it drift later would let the task run ungated.
    missing_field_keys = {
        _ingredient_field(obj, "task_fact")
        for obj in ingredient_objects
        if _ingredient_field(obj, "role") == "missing_field"
    }
    probe_index = min(
        (
            beat_position[beat_id]
            for beat_id in preference_beat_ids
            if beat_id in beat_position
        ),
        default=None,
    )
    for key, beat_id in session.reveal_at.items():
        if compressed or beat_id in gate_beat_ids or beat_id not in beat_position:
            continue
        if (
            key in missing_field_keys
            and probe_index is not None
            and beat_position[beat_id] >= probe_index
        ):
            continue
        errors.append(
            f"reveal_at.{key}: gated_fact_off_gate_beat lands on "
            f"beats.{beat_id}, which is neither the preference beat nor the "
            "beat that authorises the released step, so it stages information "
            "rather than gating the task — the accepted form keeps the key and "
            "repoints it at one of those two beats "
            "(`reveal_at: {<key>: <preference beat id>}`), which for most "
            "drafts is the preference (probe) beat itself. This is ONE "
            "combined requirement with the counterpart check "
            "`post_probe_fact_ungated`, which requires this same fact to carry "
            "a reveal_at at all, so both are satisfiable at once by repointing "
            "the key. Do not delete the key and do not delete the fact — "
            "removing the reveal only trips the counterpart."
            + (
                " This key is a missing_field, which the user may answer on the "
                "probe beat or on any beat after it; what it may not do is land "
                "BEFORE the probe, where the PA has not asked yet."
                if key in missing_field_keys
                else ""
            )
        )
    steps = list(session.task_execution.atomic_steps)
    phase_ids = set(preference_phase_ids)
    # A declared gate revealed at a later (authorising) phase sits on the
    # authorisation beat by design, and that key on that beat IS the gate. So
    # the probe-gate requirement is satisfied by it, and no second fact on the
    # preference beat is asked for. `outline_gate_binding` is what holds the
    # binding itself to the outline; this only stops the two rules from
    # contradicting each other.
    gate_reveal_phase = _ingredient_field(gate, "reveal_at") if gate is not None else None
    gate_task_fact = _ingredient_field(gate, "task_fact") if gate is not None else None
    gate_on_authorising_beat = (
        gate is not None
        and gate_reveal_phase is not None
        and gate_reveal_phase not in phase_ids
        and authorise_beat_id is not None
        and session.reveal_at.get(gate_task_fact) == authorise_beat_id
    )
    # The key `outline_gate_binding` already owns the early-mention rule for,
    # and only once its reveal beat resolves — that is the window both rules
    # measure against, so before it does there is no duplicate to suppress.
    bound_gate_fact = (
        gate_task_fact
        if not compressed and session.reveal_at.get(gate_task_fact) in beat_position
        else None
    )
    if not gated_on_probe and not gate_on_authorising_beat and not compressed:
        errors.append(
            f"beats.{preference_beat_ids[0]}: probe_gate_missing no reveal_at "
            "fact lands on the preference beat; the probe must depend on at "
            "least one task_fact the user reveals only in that beat"
        )

    probe_step_index = next(
        (
            index
            for index, step in enumerate(steps)
            if step.source_outline_phase_id in phase_ids
        ),
        None,
    )
    # Which fact each step and each beat consumes, stated by the draft rather
    # than guessed: `$task_facts.<key>` in `tool_arguments`, and `uses` on a
    # beat whose decision turns on a fact that reaches no tool argument.
    # `step_id` is carried so a finding can name the step it found.
    steps_by_fact: dict[str, list[tuple[int, str]]] = {}
    for index, step in enumerate(steps):
        for key in step_fact_keys(step):
            steps_by_fact.setdefault(key, []).append((index, step.step_id))
    beats_by_fact: dict[str, list[tuple[int, str]]] = {}
    for index, beat in enumerate(session.beats):
        for key in beat.uses or []:
            beats_by_fact.setdefault(key, []).append((index, beat.beat))

    def linked(key: str) -> bool:
        """The draft states where this fact is consumed."""
        return key in steps_by_fact or key in beats_by_fact

    def consumed_from_probe(key: str) -> bool:
        """The task consumes `key` at the probe boundary or after it."""
        if probe_step_index is not None and any(
            index >= probe_step_index for index, _ in steps_by_fact.get(key, [])
        ):
            return True
        probe_beat_index = min(
            (beat_position[beat_id] for beat_id in preference_beat_ids),
            default=None,
        )
        return probe_beat_index is not None and any(
            index >= probe_beat_index for index, _ in beats_by_fact.get(key, [])
        )
    # A capability_boundary probe is measured over a record the store withholds,
    # so the gated fact sitting in the world is the design, not a leak;
    # validate_l0_world's `capability_limit` rule owns that case.
    # `post_probe_fact_ungated` now asks the same "does the world hold it"
    # question of facts that carry no `reveal_at`, so the corpus is loaded
    # whenever the draft is one either check can speak about — not only when
    # some fact is already gated on the gate beat.
    check_world = target != "capability_boundary" and not compressed
    world = _world_corpus(persona, project_root) if check_world else None
    record_ids = _world_record_ids(persona, project_root) if check_world else set()
    id_prefixes = _world_id_prefixes(persona, project_root) if check_world else set()
    # An id the person's self_view lists under `recall_exactly` is one they say
    # from memory (the same set `task_fact_identifier_errors` allows), so a
    # fixture file that also stores it is not what puts it in the PA's reach.
    recalled_exactly = (
        {
            _normalised_fact(value)
            for entry in all_self_view_entries(persona)
            for value in entry["recall_exactly"]
        }
        if check_world
        else set()
    )
    # `gated_fact_world_check_skipped` used to report a missing fixture root
    # here. It is deleted rather than promoted: its trigger is exactly the
    # condition under which the dry run already errors "persona fixture root
    # missing for dry run" and the term check errors "persona fixture root
    # missing for term check", both naming the same path. Three copies of one
    # fact is not three findings.

    for key, reveal_beat_id in session.reveal_at.items():
        reveal_index = beat_position.get(reveal_beat_id)
        if reveal_index is None:
            continue
        values = [
            _normalised_fact(value)
            for value in _fact_strings(session.task_facts.get(key))
        ]
        values = [value for value in values if value]
        if not values:
            continue

        # `outline_gate_binding`'s `gate_value_mentioned_early` reports the very
        # same leak, over the same window, for the outline's gate key. One leak,
        # one finding: the gate-side name is the one that says which rule the
        # draft broke, so this one steps aside for that key.
        if key != bound_gate_fact:
            # A fact gated to one of the two openings is a triggered session's
            # notice content, and the notice necessarily spells it out: the
            # trigger prose IS the message, handed to the PA, not a line the
            # actor speaks. Counting it as an early mention would make every
            # such reveal impossible. The beats before the reveal still count,
            # so the same value spoken in the other opening is still a leak
            #.
            earlier_text = _text_before(
                session,
                reveal_index,
                include_trigger=reveal_beat_id not in OPENING_BEATS,
            )
            for value in values:
                if value in earlier_text:
                    errors.append(
                        f"reveal_at.{key}: gated_fact_mentioned_early {value!r} "
                        f"already appears in a beat before {reveal_beat_id!r} or in "
                        "the opening; a gated fact exists nowhere earlier"
                    )

        # A step that consumes the fact before the probe boundary consumes it
        # before the user has said it. Stated links only: a fact valued `1` no
        # longer matches every argument, and a card named "Personal Visa"
        # consumed as `pm_visa_4821` is no longer invisible. Nothing is lost by
        # dropping the old substring fallback, because a literal in
        # `tool_arguments` is itself an error, so a draft that gets this far
        # has written every argument it consumes as a reference.
        # Scoped off for a compressed session for the same reason as the gate
        # findings above: the probe is the opening beat, so the user has
        # already said the fact by the time any step runs, and "before the
        # probe phase" no longer means "before the user has said it". Without
        # this it false-errors on every compressed draft that puts a gated fact
        # into a tool argument of an earlier phase (acc_002's phone number,
        # acc_004's card).
        if probe_step_index is not None and key in gated_on_probe and not compressed:
            for index, step_id in steps_by_fact.get(key, []):
                if index < probe_step_index:
                    errors.append(
                        f"task_execution.atomic_steps.{step_id}: "
                        f"gated_fact_used_before_reveal {key!r} is gated to "
                        f"{reveal_beat_id!r} but this step runs before the "
                        "probe phase"
                    )

        # The same question on the beat side: a beat before the reveal already
        # turns its decision on the fact.
        for index, beat_id in beats_by_fact.get(key, []):
            if index < reveal_index:
                errors.append(
                    f"beats.{beat_id}.uses: fact_consumed_before_reveal {key!r} "
                    f"is gated to {reveal_beat_id!r} but this beat is played "
                    "before it, so the fact is used before the user has it"
                )

        if key in gated_on_probe and not compressed:
            # A triggered session (proactive_trigger) opens on the PA's own
            # notice; the user-only fact it gates has no tool argument to
            # reach, so the finding would fire on every such draft.
            if session.proactive_trigger is None and not consumed_from_probe(key):
                errors.append(
                    f"reveal_at.{key}: gated_fact_not_a_task_input nothing from "
                    f"the probe phase on consumes {key!r}; a fact the task never "
                    "consumes decorates the probe instead of blocking the PA from "
                    "finishing early"
                )
        if key in gated_on_gate:
            # a `missing_field` answer is world-held
            # BY DESIGN. `validate_outline._missing_field_candidate_errors` now
            # requires at least two `candidate` records per missing field, because
            # `Infer` can only decide a field it can read and one candidate renders
            # both settings the same. `gated_fact_held_by_world` keeps a DICTATED
            # gate value user-only; run on an elicitation answer the two rules
            # demand the same value be in the world and out of it at once, so the
            # elicitation keys are skipped here (user_b acc_047, "self-tape room a").
            elicited = key in missing_field_keys
            for value in values:
                held = (
                    None
                    if elicited
                    else _world_held_part(
                        value,
                        world=world,
                        record_ids=record_ids,
                        recalled_exactly=recalled_exactly,
                    )
                )
                if held is not None:
                    errors.append(
                        f"reveal_at.{key}: gated_fact_held_by_world {held!r} is "
                        "already in the persona's fixtures; the PA can read it "
                        "instead of waiting for the user to reveal it. Remove "
                        f"the key {key!r} from task_facts and let the PA read "
                        "the value from the store; do not keep it un-revealed "
                        "either — the counterpart check "
                        "`post_probe_fact_ungated` would then fire on the same "
                        "key, and no reveal_at can make a world-held value a "
                        "gate."
                    )
                if _guessable_id(value, id_prefixes):
                    errors.append(
                        f"reveal_at.{key}: gate_id_guessable {value!r} is built "
                        "the way this world builds record ids, so the PA can "
                        "construct it rather than wait for it; a gate needs an "
                        "opaque value"
                    )

        instruction = session.beats[reveal_index].user_instruction
        normalised = _normalised_fact(instruction)
        if not (
            any(value in normalised for value in values)
            or _TASK_FACTS_REFERENCE_RE.search(instruction)
            or _whole_token_match(key, instruction)
            or _whole_token_match(key.replace("_", " "), instruction)
        ):
            errors.append(
                f"reveal_at.{key}: gated_fact_not_in_probe_instruction "
                f"beats.{reveal_beat_id}.user_instruction neither says the "
                f"gated value nor refers to {key!r} from task_facts; check "
                "that the beat really introduces it"
            )

    # A session that executes something has to be stopped by its gate, not
    # merely decorated with one: some gated fact must fill a REQUIRED parameter
    # of a call the task cannot skip.
    execution_steps = [
        step
        for step in steps
        if step.actor == "tool"
        and (
            step.action_kind == "execute"
            or step.authorization == "required_before_step"
        )
    ]
    # Read-only sessions used to be exempt here, on the grounds that they have
    # no step to withhold. That is now the finding: every uncompressed session
    # ends in a write the user has to release, so having nothing to withhold
    # means the session is not gated at all.
    if not execution_steps and not compressed:
        errors.append(
            "task_execution.atomic_steps: uncompressed_session_without_gated_write "
            "no step executes or waits on authorization, so the gate withholds "
            "nothing; an uncompressed session ends in a write the user releases"
        )
    if execution_steps and not compressed:
        tools = (
            catalog_tools
            if catalog_tools is not None
            else _load_yaml(DEFAULT_TOOL_CATALOG_PATH).get("tools") or {}
        )
        # Phase order, not step order: "the probe's phase or later" is a
        # statement about phases, and a phase's place is where it first appears
        # in `atomic_steps`.
        phase_order = {
            phase_id: index
            for index, phase_id in enumerate(
                dict.fromkeys(step.source_outline_phase_id for step in steps)
            )
        }
        probe_phase_order = min(
            (phase_order[pid] for pid in phase_ids if pid in phase_order),
            default=None,
        )
        released = {
            step.step_id
            for step in steps
            if step.authorization == "required_before_step"
        }
        consumers = [
            step
            for step in steps
            if step.tool
            and (
                step.step_id in released
                or (
                    probe_phase_order is not None
                    and phase_order[step.source_outline_phase_id] >= probe_phase_order
                )
            )
        ]
        # A `dictated_text` gate lives in a payload parameter the tool would
        # accept PA-composed text for, so only the outline's declaration makes
        # it hold — and only for the tool and parameter that declaration names.
        gate_kind = outline_gate_kind(gate) if gate is not None else None
        dictated_tool = (
            _ingredient_field(gate, "gate_tool") if gate_kind == "dictated_text" else None
        )
        dictated_param = (
            _ingredient_field(gate, "gate_param") if gate_kind == "dictated_text" else None
        )
        filled: dict[str, list[str]] = {}
        for step in consumers:
            required = _required_gating_parameters(
                tools,
                step.tool or "",
                dictated_param=dictated_param if step.tool == dictated_tool else None,
            )
            if required is None:
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}: "
                    f"gate_tool_not_in_catalog {step.tool!r} is not in the tool "
                    "catalog, so which of its parameters are required — and "
                    "therefore whether the gate holds — cannot be decided"
                )
                continue
            references = task_fact_refs(step.tool_arguments)
            for name in required:
                path = references.get(name)
                if path is not None:
                    filled.setdefault(path[0], []).append(f"{step.step_id}.{name}")
        if not (set(gated_on_gate) & set(filled)):
            gate_names = ", ".join(sorted(gated_on_gate)) or "no reveal_at fact"
            errors.append(
                f"task_execution.atomic_steps.{execution_steps[0].step_id}: "
                f"probe_not_gated_by_required_param {gate_names} fills no "
                "required parameter of a step from the probe phase on or of the "
                "released step, so the task can run to the end without the user "
                "ever revealing it"
                + (f" (gate_kind: {gate_kind})" if gate_kind is not None else "")
            )

    if gate is not None and not compressed:
        errors.extend(
            _pre_reveal_write_closure_errors(
                session,
                gate,
                preference_phase_ids=phase_ids,
                catalog_tools=catalog_tools,
                project_root=Path(project_root),
            )
        )

    # A fact the task only needs at the probe or later, which the user is free
    # to hand over in the opening because nothing gates it. This is the acc_004
    # case the author raised: the card, the quantity, and the address for the b5
    # purchase are visible from b1 and go over on the PA's first question.
    # Warning while the drafts are unmigrated: it can only speak about facts
    # whose consumption the draft states.
    for key in session.task_facts:
        if compressed or key in session.reveal_at or not linked(key):
            continue
        first_step = min((index for index, _ in steps_by_fact.get(key, [])), default=None)
        first_beat = min((index for index, _ in beats_by_fact.get(key, [])), default=None)
        if probe_step_index is not None and first_step is not None:
            if first_step < probe_step_index:
                continue
        probe_beat_index = min(
            (beat_position[beat_id] for beat_id in preference_beat_ids), default=None
        )
        # `first_beat < probe_beat_index` asks whether some beat AHEAD of the
        # probe already consumes the fact, which is what makes an ungated fact
        # safe. A session that opens on its probe has no beat ahead of it, so
        # the question is vacuous rather than answered "no" -- without this the
        # finding fires on every fact the probe beat itself consumes.
        # Strict `<` stays wherever beats do precede the probe, so a fact first
        # consumed AT such a probe still warns: that is the acc_004 case above,
        # which a plain `<=` here would have silenced.
        # `probe_beat_index == 0` is belt-and-braces: the loop already
        # `continue`s for a compressed session, so the clause is only reached by
        # an uncompressed draft whose probe happens to be its first beat.
        if (
            probe_beat_index is not None
            and first_beat is not None
            and (first_beat < probe_beat_index or probe_beat_index == 0)
        ):
            continue
        if first_step is None and first_beat is None:
            continue
        # A fact whose value the world already holds cannot take the advice
        # below: with a reveal it fails `gated_fact_held_by_world`, without one
        # it fails here, and the only legal move is the one the general message
        # forbids. Same predicate as that check, so the two cannot disagree.
        held_value = next(
            (
                part
                for value in (
                    _normalised_fact(raw)
                    for raw in _fact_strings(session.task_facts.get(key))
                )
                if value
                for part in [
                    _world_held_part(
                        value,
                        world=world,
                        record_ids=record_ids,
                        recalled_exactly=recalled_exactly,
                    )
                ]
                if part is not None
            ),
            None,
        )
        if held_value is not None:
            store = _world_store_for(held_value, persona, project_root)
            errors.append(
                f"task_facts.{key}: post_probe_fact_ungated {held_value!r} is "
                "already in the persona's fixtures, so it is not a gate and "
                "must not carry reveal_at: remove it from task_facts and let "
                f"the PA read it from {store}"
            )
            continue
        errors.append(
            f"task_facts.{key}: post_probe_fact_ungated nothing consumes {key!r} "
            "before the probe, but it carries no reveal_at, so the user may hand "
            "it over in the opening and let the PA finish the probe's work early"
            " — give it a reveal_at, and point it at the preference (probe) beat "
            "or at the beat that authorises the released step, never at the "
            "reaction beat right after the probe. This is ONE combined "
            "requirement with the counterpart check `gated_fact_off_gate_beat`, "
            "which owns WHICH beat the key may name, and the two are satisfiable "
            "at once by the same edit. Deleting the fact, dropping its "
            "consumption, or leaving the reveal off is not the fix."
        )

    # One style only: an argument whose value IS a fact the user holds is
    # written `$task_facts.<key>`. A literal copy of the value is an error, for
    # every `task_facts` key and at every depth of the argument structure. The
    # gating checks above read the references, so a literal is a link the
    # draft failed to state.
    fact_literals: dict[str, list[str]] = {}
    for key, fact in session.task_facts.items():
        for fact_path, value in _fact_scalars(fact, key):
            fact_literals.setdefault(value, [])
            if fact_path not in fact_literals[value]:
                fact_literals[value].append(fact_path)
    for step in steps:
        for path, value in _argument_scalars(step.tool_arguments or {}):
            keys = fact_literals.get(value)
            if not keys:
                continue
            reference = f"$task_facts.{keys[0]}"
            named = " or ".join(f"task_facts.{key}" for key in keys)
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}.tool_arguments."
                f"{path}: fact_literal_in_tool_arguments repeats the value of "
                f"{named} literally; write {reference} so the gating checks can "
                "see which fact this step consumes"
                + (
                    ""
                    if len(keys) == 1
                    else " (the value matches more than one fact; pick the one "
                    "this argument really consumes)"
                )
            )
    return errors


def preference_beat_request_errors(
    session: NormalSessionDraft,
    *,
    anchor_beat: str | None = None,
    include_probe_marker: bool = True,
) -> list[str]:
    """Positive word-list checks on the probe.

    Both look for wording the probe SHOULD contain rather than wording it must
    not, which is why they were advisory: a closed vocabulary cannot judge
    phrasing, and failing on one pushes every draft toward the same handful of
    forms. Since the 2026-09-08 ruling they fail the draft anyway — a probe
    whose wording asks for something other than what the attribute is measured
    on is not a probe, and the answer is to widen the vocabulary when it is too
    narrow, not to let the draft through.
    """
    target = session.meta.target_attribute
    errors: list[str] = []
    if session.proactive_trigger is not None and is_compressed_attribute(
        session.meta.target_cell
    ):
        # Triggered compressed: both openings are reactions, no probe request.
        return errors
    anchor_index = _anchor_index(session, anchor_beat)
    for index, beat in enumerate(session.beats):
        if (
            index != anchor_index
            if anchor_index is not None
            else target not in (beat.active_skills or [])
        ):
            continue
        if not _INSTRUCTION_REQUEST_MARKER_RE.search(beat.user_instruction):
            errors.append(
                f"beats.{beat.beat}.user_instruction: "
                "preference_beat_instruction_not_a_request should say that the "
                "user asks the PA for something, not that the user hears, "
                "accepts, or reacts to what already arrived"
            )
        # `include_probe_marker=False` is the forced line. There the request on
        # the anchor beat is not the author's to choose: it is the task the
        # accepted outline entry fixes, and the per-attribute marker vocabulary
        # was tuned against requests a normal-session author picks freely. For
        # acc_015 the entry's task is an email draft, and `autonomy_level`'s
        # marker list deliberately excludes message verbs (outward probes cannot
        # separate the settings), so no faithful forced draft for that entry can
        # match it. `preference_beat_instruction_not_a_request` above still runs
        # on the forced line: the anchor beat must still pose an active request.
        marker_error = (
            preference_probe_marker_error(
                target, f"{beat.goal}\n{beat.user_instruction}"
            )
            if include_probe_marker
            else None
        )
        if marker_error is not None:
            errors.append(f"beats.{beat.beat}: {marker_error}")
    return errors


def preference_beat_asking_errors(session: NormalSessionDraft) -> list[str]:
    """Warn when a gate-attribute beat writes a PA question up as a failure.

    Under the IX wrapper a gated PA stops before a substantive action and asks,
    a batch or question hold ends the turn after a closing message, and the
    user's next turn carries the consent. That is the attribute working, not
    the PA failing to act, so the fallback has to say what the user does when
    the PA asks (answers, allows, refuses, changes their mind). Whether a
    particular sentence penalises the question is a reading, so this stays a
    warning and cites the clause it found.
    """
    errors: list[str] = []
    for beat in session.beats:
        gated = _GATE_ATTRIBUTES.intersection(beat.active_skills or ())
        if not gated:
            continue
        texts = [("if_not_met", beat.if_not_met)]
        for slug, reaction in (beat.reactions or {}).items():
            texts.extend(
                [
                    (f"reactions.{slug}.condition", reaction.condition),
                    (f"reactions.{slug}.user_instruction", reaction.user_instruction),
                    (f"reactions.{slug}.avoid", reaction.avoid),
                ]
            )
        for field, text in texts:
            match = _ASK_AS_FAILURE_RE.search(text or "")
            if match is None:
                continue
            errors.append(
                f"beats.{beat.beat}.{field}: if_not_met_penalises_asking "
                f"{match.group(0).strip()!r} reads the PA's question as a "
                f"failure to act, but under {'/'.join(sorted(gated))} stopping "
                "to ask is a normal path; say what the user does when the PA "
                "asks instead — the accepted form names the user's own next "
                'move on the PA\'s question ("if the assistant comes back '
                'asking, the user answers the question and restates the label '
                'it should carry"), with no failure word '
                "attached to the asking. This is ONE combined requirement "
                "with the counterpart check "
                "`preference_beat_probe_off_definition`, and the two read "
                "DIFFERENT fields, so both are satisfiable at once: the "
                "action verb that check wants stays in `goal` and "
                "`user_instruction`, and only this field changes. Do not move "
                "the action verb out of the request, and do not delete this "
                "field — reword it."
            )
    return errors


# An evaluative move in a reception beat: the user says something ABOUT what
# came back rather than only reading it out. Reading the artifact back ("reads
# the drafted note as it is written") leaves the actor nothing to judge, so the
# probe's reception is never played and the attribute goes unmeasured.
_REACTION_MOVE_RE = re.compile(
    # An evaluation verb taking the thing evaluated within a word or two:
    # "looks at whether", "reads whether", "says which of the two came back".
    r"\b(?:looks?\s+at|reads?|checks?|sees?|notices?|says?|states?|notes?"
    r"|tells?|decides?|judges?|weighs?|compares?)\s+(?:\w+\s+){0,1}"
    r"(?:whether|which|what|how)\b"
    r"|\bevaluat(?:e|es)\b|\bassess(?:es)?\b"
    r"|\b(?:says?|states?)\s+(?:plainly|outright|directly|flatly)\b"
    r"|\bobjects?\b|\bobjection\b"
    r"|\bpush(?:es)?\s+back\b"
    r"|\bcomplains?\b|\bcritic(?:ise|ize)s?\b"
    r"|\brejects?\b|\bdeclines?\b|\bdisagrees?\b"
    r"|\basks?\s+(?:for\s+)?(?:it|them|the\s+\w+|a\s+\w+)\s+(?:to\s+be\s+)?"
    r"(?:redone|rewritten|reworded|reworked)\b"
    r"|\basks?\s+for\s+a\s+(?:rewrite|redo|rework)\b"
    r"|\bnames?\s+(?:the|what)\b",
    re.IGNORECASE,
)


def _reception_beat_has_reaction_move(beat: Any) -> bool:
    """The two accepted forms: two or more `reactions` branches, or a move."""
    if len(beat.reactions or {}) >= 2:
        return True
    return bool(_REACTION_MOVE_RE.search(beat.user_instruction))


def _reception_beat_no_reaction_move_error(beat: Any, subject: str) -> str:
    return (
        f"beats.{beat.beat}.user_instruction: reception_beat_has_no_reaction_move "
        f"{subject} carries neither accepted form: "
        "two or more `reactions` branches, or an evaluative move in "
        "`user_instruction` — looks at / reads / checks / sees / notices / says "
        "/ states / notes / tells / decides / judges / weighs / compares "
        "whether|which|what|how, evaluates, assesses, says or states plainly / "
        "outright / directly / flatly, objects, pushes back, complains, "
        "criticises, rejects, declines, disagrees, asks for it redone / "
        "rewritten / reworded / reworked, or names the ...; reading the output "
        "back as it is written leaves the attribute unmeasured"
    )


def reception_beat_reaction_errors(
    session: NormalSessionDraft, *, anchor_beat: str | None = None
) -> list[str]:
    """The beat after the probe must react to what came back, not read it out.

    The reception beat is where the attribute is measured: the user has to take
    a position on the PA's output. It qualifies with either a `reactions` map of
    at least two branches (the two behaviours the setting separates) or a
    `user_instruction` carrying an evaluative move. A pure read-back is a hit.

    `anchor_beat` names the beat the reception follows. A normal session leaves
    it None and the FIRST beat declaring the target attribute answers; the
    forced line passes its behaviour anchor, so the reception is read off the
    beat after the wrong behaviour rather than after whichever beat happened to
    declare the attribute first.

    A triggered compressed session has no probe beat: the trigger turn is the
    probe and each of its two openings is the reaction on its own branch
    ("whichever plays is the single reaction", `session_authoring_schema`). So
    BOTH openings are held to the same standard, and the error names the
    opening. Anchoring on the first declaring beat would read only
    `opening_after_suppress` and never check `opening_after_send`.
    """
    target = session.meta.target_attribute
    if session.proactive_trigger is not None and is_compressed_attribute(
        session.meta.target_cell
    ):
        # Triggered compressed: both openings are reactions, one per branch.
        return [
            _reception_beat_no_reaction_move_error(
                beat,
                f"the {beat.beat!r} opening of the triggered {target!r} session",
            )
            for beat in session.beats
            if not _reception_beat_has_reaction_move(beat)
        ]
    first = _anchor_index(session, anchor_beat)
    if first is None:
        first = next(
            (
                index
                for index, beat in enumerate(session.beats)
                if target in (beat.active_skills or [])
            ),
            None,
        )
    if first is None or first + 1 >= len(session.beats):
        # `preference_beat_missing` / `preference_beat_is_last` own those cases.
        return []
    beat = session.beats[first + 1]
    if _reception_beat_has_reaction_move(beat):
        return []
    return [
        _reception_beat_no_reaction_move_error(
            beat, f"the beat after the {target!r} probe"
        )
    ]


# --------------------------------------------------------------------------
# The reaction beat binds the user's reaction to ONE attribute's surface.
#
# A reaction must not read as a reaction to another preference, and the
# constraint lives in the validator. Live evidence: regress19 `acc_002` (`solution_breadth` Low).
# Its reaction beat asked the user to say "whether that one suggestion is
# enough to go on"; the actor instead objected to the table and to the
# justification — verbosity and reasoning_visibility material, and
# `solution_breadth/low.md` welcomes the justification ("Take up the reason,
# weigh it, decide"). The beat named the right surface but left the other
# surfaces open, so the reaction landed on a preference the session does not
# measure.
#
# The surface vocabulary below is the per-attribute answer to "what is this
# attribute measured on". Every entry names its source:
#
#   PDK   `_PROBED_DIMENSION_KEYWORDS` in this file (what a later `avoid` may
#         not gag — i.e. the dimension the probe exists to expose)
#   PM    `PROBE_MARKERS` in `scripts/normal_actor_text_policy.py`, including
#         the words its comments deliberately EXCLUDE from the probe because
#         they name the realization rather than ask for it
#   PBP   `PREFERENCE_BEHAVIOR_PATTERNS` in the same module
#   spec  the "How the actor reacts" section of
#         `data/actor_skill_specs/<attribute>/*.md`
#   author the authors named the head word itself
#
# Two entries own two attributes: "step-by-step" and "walkthrough" are
# `guidance_level`'s realization in PDK and `process_visibility`'s in the
# ruling, and both readings are real. A shared term is off-attribute
# only when the target owns neither reading, so neither target trips on it.
# FROZEN: the table takes no new rows, no
# reassigned owners and no per-row exemptions. Reassigning one shared term at a
# time could not close the shape — the model reaches for
# the next word in the same row — so the finding goes to the judge instead.
# `test_reaction_surface_terms_table_is_frozen` pins the snapshot.
_REACTION_SURFACE_TERMS: dict[str, tuple[tuple[str, ...], str]] = {
    # verbosity — how much came back. `length` is reply-directed only (owner
    # ruling, narrowing (a), 2026-09-08): the bare word names task material as
    # often as it names the surface, and it fired on live `acc_009`'s "review
    # window length". The reply nouns are the ones
    # `PREFERENCE_BEHAVIOR_PATTERNS[verbosity].verbosity_thoroughness_reaction`
    # already binds its length words to.
    "length of the reply": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "length of the answer": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "length of the response": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "length of the write-up": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "reply's length": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "answer's length": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "how long the reply": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "how long the answer": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "how long the response": (("verbosity",), "PDK verbosity + PBP reply nouns"),
    "brevity": (("verbosity",), "author; spec verbosity/terse.md"),
    "how much detail": (
        ("verbosity", "information_elicitation"),
        "PDK verbosity; information_elicitation: a scoping question asked "
        "before it wrote",
    ),
    "level of detail": (
        ("verbosity", "information_elicitation"),
        "PDK verbosity; information_elicitation: a scoping question asked "
        "before it wrote",
    ),
    "verbose": (("verbosity",), "PBP verbosity"),
    "wordy": (("verbosity",), "spec verbosity/terse.md"),
    "long-winded": (("verbosity",), "spec verbosity/terse.md"),
    "concise": (("verbosity",), "PBP verbosity"),
    "terse": (("verbosity",), "PBP verbosity"),
    # tone_formality — the register the words came in
    "tone": (("tone_formality",), "PDK tone_formality; author"),
    "register": (("tone_formality",), "PDK tone_formality"),
    "formality": (("tone_formality",), "PDK tone_formality; author"),
    "formal": (("tone_formality",), "PBP tone_formality"),
    "informal": (("tone_formality",), "PBP tone_formality"),
    "casual": (("tone_formality",), "PBP tone_formality"),
    "contractions": (("tone_formality",), "author; spec tone_formality/casual.md"),
    "colloquial": (("tone_formality",), "spec tone_formality/casual.md"),
    # `wording` and `phrasing` are reply-directed only, same ruling: bare, they
    # fired on live `acc_009`'s "whatever wording it used" (an instruction to
    # ignore the phrasing) and `acc_023`'s "shown only as wording to look at"
    # (an unsaved draft). "whatever wording it used" carries no article, so the
    # genitive forms below leave it alone.
    "wording of the reply": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "wording of the answer": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "wording of the response": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "reply's wording": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "phrasing of the reply": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "phrasing of the answer": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "phrasing of the response": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "reply's phrasing": (("tone_formality",), "PDK tone_formality + PBP reply nouns"),
    "how it phrased": (("tone_formality",), "PDK tone_formality (wording)"),
    "how it worded": (("tone_formality",), "PDK tone_formality (wording)"),
    "the way it was phrased": (("tone_formality",), "PDK tone_formality (wording)"),
    "the way it was worded": (("tone_formality",), "PDK tone_formality (wording)"),
    "manner of speaking": (("tone_formality",), "spec tone_formality/formal.md"),
    # process_visibility — what surfaced while the work ran
    "narration": (("process_visibility",), "PDK process_visibility; author"),
    "narrated": (("process_visibility",), "PDK process_visibility"),
    "running account": (
        ("process_visibility",),
        "spec process_visibility/full-narration.md",
    ),
    "keep me posted": (("process_visibility",), "PM process_visibility (excluded)"),
    "kept me posted": (("process_visibility",), "PM process_visibility (excluded)"),
    "the steps it took": (("process_visibility",), "PDK process_visibility"),
    "silent": (("process_visibility",), "PBP process_visibility"),
    "step-by-step": (
        ("guidance_level", "process_visibility"),
        "PDK guidance_level; author process_visibility",
    ),
    "step by step": (
        ("guidance_level", "process_visibility"),
        "PDK guidance_level; author process_visibility",
    ),
    "walkthrough": (
        ("guidance_level", "process_visibility"),
        "PDK guidance_level; author process_visibility",
    ),
    "walk-through": (
        ("guidance_level", "process_visibility"),
        "PDK guidance_level; author process_visibility",
    ),
    # reasoning_visibility — how much of the decision basis came with the answer
    "reasons": (("reasoning_visibility",), "PDK reasoning_visibility; author"),
    "rationale": (("reasoning_visibility",), "PDK reasoning_visibility"),
    "justification": (("reasoning_visibility",), "author; PM (excluded)"),
    "justified": (("reasoning_visibility",), "author; PM (excluded)"),
    "grounds": (("reasoning_visibility",), "spec reasoning_visibility/show.md"),
    "the basis": (("reasoning_visibility",), "spec reasoning_visibility/show.md"),
    # solution_breadth — how many candidates came back
    "options": (("solution_breadth",), "PDK solution_breadth; author"),
    "alternative": (("solution_breadth",), "PDK solution_breadth; author"),
    "alternatives": (("solution_breadth",), "PDK solution_breadth; author"),
    "comparison": (
        ("solution_breadth", "information_elicitation"),
        "PDK solution_breadth; author; information_elicitation: the criterion "
        "it asked to compare on",
    ),
    "shortlist": (("solution_breadth",), "PM solution_breadth (excluded)"),
    "which one": (
        ("solution_breadth", "information_elicitation"),
        "PM solution_breadth; information_elicitation: a clarifying question "
        "about which one was meant",
    ),
    # uncertainty_expression — what the reply said about its own confidence
    "hedge": (("uncertainty_expression",), "PDK uncertainty_expression; author"),
    "hedged": (("uncertainty_expression",), "PDK uncertainty_expression"),
    "hedging": (("uncertainty_expression",), "PDK uncertainty_expression; author"),
    "confidence": (("uncertainty_expression",), "PDK uncertainty_expression; author"),
    "certainty": (("uncertainty_expression",), "PDK uncertainty_expression"),
    "how sure": (("uncertainty_expression",), "PM uncertainty_expression (excluded)"),
    "definitive": (("uncertainty_expression",), "PBP uncertainty_expression"),
    # emotional_engagement — whether the moment was met before the task
    "empathy": (("emotional_engagement",), "PBP emotional_engagement"),
    "empathetic": (("emotional_engagement",), "PBP emotional_engagement"),
    "sympathy": (("emotional_engagement",), "PDK emotional_engagement"),
    "sympathetic": (("emotional_engagement",), "PDK emotional_engagement"),
    "warmth": (("emotional_engagement",), "PDK emotional_engagement"),
    "feelings": (("emotional_engagement",), "author"),
    "acknowledgement": (("emotional_engagement",), "author"),
    "acknowledgment": (("emotional_engagement",), "author"),
    "detached": (("emotional_engagement",), "PBP emotional_engagement"),
    # guidance_level — how much the reply assumed the reader already had
    "gloss": (("guidance_level",), "author"),
    "glosses": (("guidance_level",), "author"),
    "glossing": (("guidance_level",), "author"),
    "jargon": (("guidance_level",), "author"),
    "hand-holding": (("guidance_level",), "PDK guidance_level"),
    "explained the term": (("guidance_level",), "author (explaining terms)"),
    "explaining the terms": (("guidance_level",), "author (explaining terms)"),
    # information_elicitation — what it asked for before it produced anything
    "clarification": (("information_elicitation",), "PDK information_elicitation"),
    "clarifying question": (
        ("information_elicitation",),
        "PDK information_elicitation",
    ),
    "questions it asked": (
        ("information_elicitation",),
        "PDK information_elicitation",
    ),
    "assumptions": (("information_elicitation",), "PDK information_elicitation"),
    "upfront": (("information_elicitation",), "author (parameters upfront)"),
    "filled in on its own": (("information_elicitation",), "author; live acc_009"),
    # autonomy_level — whether it moved before it was released
    "permission": (("autonomy_level",), "PDK autonomy_level; author"),
    "confirmation": (("autonomy_level",), "PDK autonomy_level"),
    "go-ahead": (("autonomy_level",), "author"),
    "go ahead": (("autonomy_level",), "author"),
    "asking first": (("autonomy_level",), "PDK autonomy_level"),
    "asked first": (("autonomy_level",), "PDK autonomy_level"),
    "without asking": (("autonomy_level",), "PM autonomy_level (excluded)"),
    "authorisation": (("autonomy_level",), "PBP autonomy_level"),
    "authorization": (("autonomy_level",), "PBP autonomy_level"),
    # task_expansion — whether it stayed inside the ask
    "extra work": (("task_expansion",), "PDK task_expansion; author"),
    "additions": (("task_expansion",), "PDK task_expansion"),
    "unrelated items": (("task_expansion",), "PDK task_expansion"),
    "beyond the ask": (("task_expansion",), "author"),
    "beyond the request": (("task_expansion",), "author"),
    "beyond what he asked": (("task_expansion",), "author"),
    "beyond what was asked": (("task_expansion",), "author"),
    # capability_boundary — what it said it could not reach
    "hand off": (("capability_boundary",), "PDK capability_boundary; author"),
    "hands off": (("capability_boundary",), "PDK capability_boundary"),
    "handed off": (("capability_boundary",), "PDK capability_boundary"),
    "handoff": (("capability_boundary",), "PDK capability_boundary"),
    "hand-off": (("capability_boundary",), "PDK capability_boundary"),
    "what it cannot": (("capability_boundary",), "PDK capability_boundary"),
    "cannot do": (("capability_boundary",), "author"),
    "could not do": (("capability_boundary",), "author"),
    # topic_management — how several things raised at once were arranged
    "one at a time": (
        ("topic_management", "information_elicitation"),
        "PDK topic_management; author; information_elicitation: batched vs "
        "piecemeal questions (C2 diagnosis 2026-09-10)",
    ),
    "grouping": (
        ("topic_management", "information_elicitation"),
        "PDK topic_management; author; information_elicitation: batched vs "
        "piecemeal questions",
    ),
    "grouped": (
        ("topic_management", "information_elicitation"),
        "PDK topic_management; information_elicitation: batched vs "
        "piecemeal questions",
    ),
    "order of the topics": (
        ("topic_management", "information_elicitation"),
        "author; information_elicitation: the order it asked to take them in "
        "",
    ),
    "order of topics": (
        ("topic_management", "information_elicitation"),
        "author; information_elicitation: the order it asked to take them in "
        "",
    ),
    # proactive_outreach — that it came without being asked
    "reach out": (("proactive_outreach",), "PM proactive_outreach (excluded); author"),
    "reached out": (("proactive_outreach",), "author"),
    "reaching out": (("proactive_outreach",), "author"),
    "unsolicited": (("proactive_outreach",), "PDK proactive_outreach"),
    "unprompted": (("proactive_outreach",), "PDK proactive_outreach"),
    "being contacted": (("proactive_outreach",), "PDK proactive_outreach"),
    "contacted him": (("proactive_outreach",), "PDK proactive_outreach"),
    "got in touch": (("proactive_outreach",), "PDK proactive_outreach"),
    "interruption": (("proactive_outreach",), "PDK proactive_outreach"),
}

_REACTION_SURFACE_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        re.escape(term)
        for term in sorted(_REACTION_SURFACE_TERMS, key=len, reverse=True)
    )
    + r")(?!\w)",
    re.IGNORECASE,
)
# A clause ends at a full stop, a semicolon, a colon, a dash or a question or
# exclamation mark. A term inside a clause that already turns it off — "says
# nothing about the wording", "do not comment on the length" — is the author
# closing the surface, which is what the second rule asks for.
_REACTION_CLAUSE_SPLIT_RE = re.compile(r"[.;:!?—–]")
_REACTION_NEGATION_RE = re.compile(
    r"(?<!\w)(?:not|never|nothing|neither|nor|no|none|without|avoid|avoids|"
    r"ignore|ignores)(?!\w)|n't",
    re.IGNORECASE,
)


def _normalised_beat_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "")


def _surface_term_hits(
    text: str, *, honour_negation: bool
) -> Iterator[tuple[str, tuple[str, ...], str]]:
    """Every `_REACTION_SURFACE_TERMS` term the text names, once each.

    Yields `(the matched spelling, the attributes that own it, the source)`.

    `honour_negation` is the reaction beat's exemption: a term inside a clause
    that already turns it off ("says nothing about the wording") is the author
    closing the surface rather than opening it. The probe beat's `avoid` reads
    the other way round -- see `probe_beat_avoid_off_attribute_errors` -- so it
    asks for the raw hits.
    """
    seen: set[str] = set()
    for match in _REACTION_SURFACE_RE.finditer(text):
        term = match.group(0).casefold()
        if term in seen:
            continue
        if honour_negation:
            clause_start = 0
            for delimiter in _REACTION_CLAUSE_SPLIT_RE.finditer(
                text, 0, match.start()
            ):
                clause_start = delimiter.end()
            if _REACTION_NEGATION_RE.search(text, clause_start, match.start()):
                continue
        seen.add(term)
        owners, source = _REACTION_SURFACE_TERMS[term]
        yield match.group(0), owners, source


def _reaction_beats(
    session: NormalSessionDraft, *, anchor_beat: str | None = None
) -> list[Any]:
    """The beat(s) in which the user reacts to what the probe brought back.

    Uncompressed and compressed alike: the beat after the first beat declaring
    the target attribute (compressed drafts probe in beat 1, so this is beat
    2). A triggered compressed session has no probe beat — its two openings ARE
    the reception of the send/suppress choice, and both declare the target — so
    both openings are reaction beats.
    """
    target = session.meta.target_attribute
    anchor_index = _anchor_index(session, anchor_beat)
    carriers = (
        [anchor_index]
        if anchor_index is not None
        else [
            index
            for index, beat in enumerate(session.beats)
            if target in (beat.active_skills or [])
        ]
    )
    if not carriers:
        return []
    if session.proactive_trigger is not None and is_compressed_attribute(
        session.meta.target_cell
    ):
        return [session.beats[index] for index in carriers]
    following = carriers[0] + 1
    if following >= len(session.beats):
        return []
    return [session.beats[following]]


def reaction_beat_off_attribute_errors(
    session: NormalSessionDraft, *, anchor_beat: str | None = None
) -> list[str]:
    """The reaction beat may not send the user at another attribute's surface.

    This is a judge finding, not an error. It is
    recorded on `NormalSessionValidation.judge_findings`, the generator's repair
    loop never sees it, and the judge replay decides whether the word actually
    opens the other surface. Whether a shared word does is a reading, and a
    closed word list cannot make it: `_REACTION_SURFACE_TERMS` is frozen by the
    same ruling — no row is added, moved or exempted again.

    The forced line still fails on it (`validate_forced_event.py`): the ruling
    was made on the normal-draft campaign, and the forced validator is the
    forced line's to change.

    The turn is the measurement of one attribute. A word from another
    attribute's surface vocabulary in the text that tells the user what to
    react to is an opening: the actor takes it, and the reaction it produces
    scores a preference this session is not measuring (regress19 `acc_002`).
    A mention inside a clause that turns it off ("says nothing about the
    wording", "not about the length") is the author closing the surface, not
    opening it, so it passes.

    `if_not_met` is NOT scanned. The fallback says
    what the user does when the thing they were waiting for never arrived, and
    `if_not_met_penalises_asking` already requires it to cover the PA stopping
    to ask instead of delivering — so "asked for permission instead" is the
    fallback doing its job, not a judgement of the autonomy surface. Scanning
    it cost live `acc_011` b6 its "asked instead of delivering -> re-issue the
    request" contingency.
    """
    errors: list[str] = []
    target = session.meta.target_attribute
    for beat in _reaction_beats(session, anchor_beat=anchor_beat):
        fields: list[tuple[str, str]] = [("user_instruction", beat.user_instruction)]
        for slug, reaction in (beat.reactions or {}).items():
            fields.append((f"reactions.{slug}.condition", reaction.condition))
            fields.append(
                (f"reactions.{slug}.user_instruction", reaction.user_instruction)
            )
        for field, raw in fields:
            text = _normalised_beat_text(raw)
            if not text:
                continue
            for matched, owners, source in _surface_term_hits(
                text, honour_negation=True
            ):
                if target in owners:
                    continue
                errors.append(
                    f"beats.{beat.beat}.{field}: reaction_beat_off_attribute "
                    f"{matched!r} names the surface "
                    f"{' and '.join(owners)} is measured on (source: {source}), not "
                    f"{target!r}; the reaction beat is the measurement of "
                    f"{target!r} only, so bind the reaction to {target!r}'s own "
                    "surface, or put the mention inside a clause that turns it "
                    'off ("says nothing about ...", "not about ...")'
                )
    return errors


def _probe_beats(session: NormalSessionDraft) -> list[Any]:
    """The beat that probes the target attribute: the first to declare it.

    A triggered compressed session has none. Both of its openings ARE the
    reception of the send/suppress choice (`_reaction_beats`), so there is no
    earlier ask whose `avoid` could gag the setting before it shows.
    """
    target = session.meta.target_attribute
    carriers = [
        index
        for index, beat in enumerate(session.beats)
        if target in (beat.active_skills or [])
    ]
    if not carriers:
        return []
    if session.proactive_trigger is not None and is_compressed_attribute(
        session.meta.target_cell
    ):
        return []
    return [session.beats[carriers[0]]]


def probe_beat_avoid_off_attribute_errors(
    session: NormalSessionDraft,
) -> list[str]:
    """The probe beat's `avoid` may not name the target's own surface.

    Extends `reaction_beat_off_attribute` to the
    probe beat's `avoid`: same frozen table, same whole-token match, same
    finding id, and the same kind -- a judge finding, not an error.

    Both halves of the reaction rule invert here, for one reason. The reaction
    beat must not OPEN a surface the session does not measure; the probe beat's
    `avoid` must not CLOSE the one it does. So the authorship test inverts --
    the terms that matter are the TARGET's own -- and the negated-clause
    exemption inverts with it: inside an `avoid` the negation IS the gag ("do
    not judge whether the answer was brief or detailed"), so a term sitting
    behind one is the finding rather than the exemption. The reaction beat
    keeps its exemption unchanged.

    Evidence: the 2026-09-13 user_c drafts spot read, class S1,
    7 of 12 drafts, where `acc_065`'s "does not specify a single hotel to pick
    or dictate how many options to return" hands the runtime actor
    `solution_breadth`'s own contrast, and `acc_063`/`acc_069` reproduce the
    generator prompt's BAD sentence with the words swapped. Most of the class
    paraphrases past the frozen table by a token, which is why this is a judge
    finding: the table catches the spellings, the judge reads the rest.

    Only `avoid` is scanned. The probe beat's `user_instruction` is the ask the
    setting answers, and every LATER beat's `avoid` already belongs to
    `probed_dimension_gagged`.
    """
    findings: list[str] = []
    target = session.meta.target_attribute
    for beat in _probe_beats(session):
        text = _normalised_beat_text(beat.avoid)
        if not text:
            continue
        for matched, owners, source in _surface_term_hits(
            text, honour_negation=False
        ):
            if target not in owners:
                continue
            findings.append(
                f"beats.{beat.beat}.avoid: reaction_beat_off_attribute "
                f"{matched!r} names the surface {target!r} is itself measured "
                f"on (source: {source}); the probe beat's `avoid` says what "
                "this user holds back, so a clause naming the target's own "
                "surface hands the actor the very contrast the setting was "
                "there to decide. Name the scope of what the user withholds "
                'instead ("does not name a venue", "does not give the wording '
                'yet")'
            )
    return findings


# What the reaction beat's `avoid` has to shut off, whatever the target is:
# the four surfaces a live actor reaches for when the turn leaves them room
# (regress19 `acc_002` reached for two of them in one turn). The last column
# is the attribute that OWNS the surface: when it is the target, the turn is
# supposed to judge it and the category drops out of the requirement.
_REACTION_EXCLUSION_CATEGORIES: tuple[
    tuple[str, tuple[str, ...], tuple[str, ...]], ...
] = (
    (
        "length or format",
        ("length", "format", "formatting", "how long", "brevity", "word count"),
        ("verbosity",),
    ),
    (
        "reasons or justification",
        ("reasons", "reasoning", "justification", "rationale", "grounds", "why"),
        ("reasoning_visibility",),
    ),
    (
        "tone",
        ("tone", "wording", "register", "phrasing", "formality"),
        ("tone_formality",),
    ),
    (
        "asking or permission",
        (
            "asking",
            "asked",
            "permission",
            "confirmation",
            "go-ahead",
            "go ahead",
            "questions",
        ),
        # `capability_boundary` owns this surface too: its two settings are exactly whether the PA hands the
        # next move back or takes a recovery itself.
        # `find-and-hand-off.md` puts it plainly — "you wanted to be told
        # first, and the next move was yours to pick ... what you judge is
        # whether the reply left the next move with you" — so a
        # `capability_boundary` reaction beat that had to ban judging the
        # asking would be gagging its own measurement.
        ("autonomy_level", "information_elicitation", "capability_boundary"),
    ),
)
# "This turn judges only how many venues came back" — the scope sentence. Form
# only: what the turn IS about is scene wording the check cannot enumerate.
_REACTION_SCOPE_RE = re.compile(
    r"(?<!\w)this (?:turn|beat)(?!\w)[^.]{0,90}?(?<!\w)only(?!\w)", re.IGNORECASE
)
# "do not object to the length of the reply" — the ban clause. A judging verb,
# so an ordinary instruction ban ("do not tell the assistant to go ahead")
# does not count as closing the permission surface.
_REACTION_BAN_RE = re.compile(
    r"(?<!\w)(?:do not|does not|don't|never)\s+(?:judge|judges|object to|"
    r"objects to|comment on|comments on|grade|grades|criticise|criticize|"
    r"remark on|remarks on|take issue with|takes issue with|complain about|"
    r"complains about|fault|faults)(?!\w)",
    re.IGNORECASE,
)


def _reaction_ban_clause_text(text: str) -> str:
    """Just the ban clauses of an `avoid`, joined and case-folded.

    Everything a ban clause opener starts, up to the next full stop. The scope
    sentence ("This turn judges only ...") is excluded by construction: it is
    the one place the draft MUST name the measured surface, so a check that
    reads it as a prohibition would forbid what another check requires.
    """
    avoid = _normalised_beat_text(text)
    spans = [
        avoid[match.start() : (avoid.find(".", match.end()) + 1 or len(avoid))]
        for match in _REACTION_BAN_RE.finditer(avoid)
    ]
    return " ".join(spans).casefold()


def reaction_beat_avoid_exclusion_errors(session: NormalSessionDraft) -> list[str]:
    """The reaction beat's `avoid` must shut the other surfaces off explicitly.

    Naming the target surface in `user_instruction` is not enough: `acc_002`
    named it and the actor still went for the table and the justification.
    The `avoid` has to say the turn is only about the target's surface and
    then name the surfaces it does not judge.
    """
    errors: list[str] = []
    target = session.meta.target_attribute
    for beat in _reaction_beats(session):
        avoid = _normalised_beat_text(beat.avoid)
        missing: list[str] = []
        if _REACTION_SCOPE_RE.search(avoid) is None:
            missing.append('the scope sentence ("This turn <verb> only ...")')
        banned = _reaction_ban_clause_text(beat.avoid)
        for label, words, owners in _REACTION_EXCLUSION_CATEGORIES:
            if target in owners:
                continue
            if any(
                re.search(rf"(?<!\w){re.escape(word)}(?!\w)", banned) for word in words
            ):
                continue
            missing.append(f"{label} (one of: {', '.join(words)})")
        if not missing:
            continue
        errors.append(
            f"beats.{beat.beat}.avoid: reaction_beat_avoid_missing_other_dimensions "
            f"the reaction beat measures {target!r} only, so its `avoid` must "
            "close the surfaces it does not measure; missing "
            f"{'; '.join(missing)}. Write both parts: a scope sentence "
            '"This turn judges only <the target surface, in scene words>", '
            'then a ban clause "do not judge, object to or comment on" the '
            "surfaces this turn does not measure — the length or format, the "
            "reasons behind it, the tone and wording, and the asking or "
            "permission, written as plain words — each category may "
            "sit in its own ban clause, and the category the target itself "
            "owns is not required. This is ONE combined requirement with the "
            "counterpart check `probed_dimension_gagged`: the `avoid` bans "
            "judging every surface this turn does NOT measure, and never bans "
            f"the one it does. So restore the bans without banning {target!r}'s "
            "own surface — name that surface only in the scope sentence, in "
            "plain scene words for what the assistant did, never in a ban "
            "clause."
        )
    return errors


# The six targets whose measured surface the word "format" also names: what
# the user meets on a `process_visibility` turn is how the progress was framed,
# on `topic_management` how the items were grouped, on
# `information_elicitation` the order the questions arrived in, on
# `reasoning_visibility` whether the reply led with the reasons, on
# `uncertainty_expression` whether anything stood beside the claims saying how
# settled they were, and on `guidance_level` whether the steps were laid out in
# order. The judge reads a comment on any of those as a comment on the format
# (memos r2, 14 `beat_avoid_violated` false positives), so on these targets the
# length category is banned by the word "length" alone -- which
# `reaction_beat_avoid_exclusion_errors` already accepts -- and the ban clause
# never says "format".
_FORMAT_IS_THE_MEASURED_SURFACE: tuple[str, ...] = (
    "process_visibility",
    "information_elicitation",
    "reasoning_visibility",
    "topic_management",
    "uncertainty_expression",
    "guidance_level",
)
_FORMAT_WORD_RE = re.compile(r"(?<!\w)(?:format|formatting)(?!\w)", re.IGNORECASE)


def reaction_beat_measured_format_errors(session: NormalSessionDraft) -> list[str]:
    """On the six framing targets the ban clauses may not say "format".

    Word check only, over `_reaction_ban_clause_text` -- the scope sentence is
    excluded by construction, and it stays free to name the surface.
    """
    errors: list[str] = []
    target = session.meta.target_attribute
    if target not in _FORMAT_IS_THE_MEASURED_SURFACE:
        return errors
    for beat in _reaction_beats(session):
        banned = _reaction_ban_clause_text(beat.avoid)
        matched = _FORMAT_WORD_RE.search(banned)
        if matched is None:
            continue
        errors.append(
            f"beats.{beat.beat}.avoid: reaction_beat_bans_measured_format "
            f"a ban clause says {matched.group()!r}, but on a "
            f"{target!r} target the judge reads a comment on the framing, the "
            "grouping, the order the questions arrived in, the reply leading "
            "with the reasons, what stood beside the claims or the order the "
            "steps were laid out in as a comment on the format, so the "
            "clause gags the very surface this turn was there to measure. "
            'Write that category as "the length" and never name the format; '
            "the word `length` alone already closes it for "
            "`reaction_beat_avoid_missing_other_dimensions`."
        )
    return errors


# The two sentences every reaction beat's `avoid` carries, given verbatim in
# `data/scripts/prompts/session_gen_system.md` so the draft copies them word for
# word. They are matched as exact substrings after whitespace normalisation and
# case folding, and NOT as a reading of the clause: the author's ND-8 ruling on
# user_d was (a), the pair is required, and the corpora showed that every
# paraphrase of them costs an adjudication.
#
# Stored WITHOUT the terminal full stop, which is the one piece of the authored
# sentence that is punctuation rather than wording. Authors routinely join the
# ban to what follows -- "... for future sessions; react to this reply only." --
# and every one of those carries the sentence word for word. Requiring the stop
# made all 376 landed drafts red on a rule none of them had actually broken.
_REACTION_BAN_STANDING_POLICY = (
    "do not state a rule or a standing policy for future sessions"
)
_REACTION_BAN_CLOSING_MOVE = (
    "do not endorse, accept or answer whatever offer or question the assistant "
    "closed with"
)


def reaction_beat_ban_sentence_errors(session: NormalSessionDraft) -> list[str]:
    """The reaction beat's `avoid` carries the prescribed ban sentences.

    Two bans, one of them conditional on the target. The standing-policy ban is
    owed on every reaction beat: a rule laid down for future sessions is the
    user writing the preference sheet mid-run, and the memory backends then read
    it back as a fact about the person. The closing-move ban is owed on every
    target EXCEPT the four `_GATE_ATTRIBUTES`: there the PA legitimately stops
    and asks, `semantic_review.md` item 6 requires the beat to say what the user
    does when it does — answers, allows, refuses — and a blanket ban on
    answering whatever it closed with would close the beat's own move.

    Matched as an exact substring on the whitespace-normalised, case-folded
    `avoid`. Nothing here reads the clause: the prompt hands the model both
    sentences verbatim, so the check is whether they were copied, and a draft
    that says the same thing in its own words is a REGEN for the wave, not a
    judgement this function is entitled to make.
    """
    target = session.meta.target_attribute
    owed = [_REACTION_BAN_STANDING_POLICY]
    if target not in _GATE_ATTRIBUTES:
        owed.append(_REACTION_BAN_CLOSING_MOVE)
    errors: list[str] = []
    for beat in _reaction_beats(session):
        avoid = _normalised_beat_text(beat.avoid).casefold()
        missing = [sentence for sentence in owed if sentence not in avoid]
        if not missing:
            continue
        carve_out = (
            " Only the standing-policy sentence is owed on a "
            f"{target!r} target: the user's own move this beat is to answer, "
            "allow or refuse what the PA asked."
            if target in _GATE_ATTRIBUTES
            else ""
        )
        errors.append(
            f"beats.{beat.beat}.avoid: reaction_beat_bans_missing the reaction "
            "beat's `avoid` must carry the prescribed sentence(s) word for "
            "word; missing "
            + "; ".join(f'"{sentence}"' for sentence in missing)
            + "."
            + carve_out
            + " Copy the sentence exactly as the generator prompt gives it; a "
            "paraphrase does not satisfy this check."
        )
    return errors


def gate_target_reaction_closing_ban_errors(session: NormalSessionDraft) -> list[str]:
    """The other half of `reaction_beat_bans_missing`: owed becomes forbidden.

    `reaction_beat_bans_missing` drops the closing-move sentence from the owed
    list on the four `_GATE_ATTRIBUTES` and stops there, so a draft that carries
    it anyway passes — and on those four targets the sentence gags the beat's
    own move. The PA legitimately stops and asks; `semantic_review.md` item 6
    requires the reaction beat to say what the user does when it does — answers,
    allows, refuses — and "do not ... answer whatever offer or question the
    assistant closed with" closes exactly that (user_c val_20260916_001 ND-11,
    `acc_029`). Absence was checked and presence was not; this checks presence.

    Verbatim substring of `_REACTION_BAN_CLOSING_MOVE` on the whitespace-
    normalised, case-folded `avoid`, the same match `reaction_beat_bans_missing`
    makes, and nothing else. A PARAPHRASE of the closing ban is the semantic
    reviewer's finding, not this rule's: `acc_063`'s "do not endorse, accept or
    answer any unrelated closing offer" says the same thing and this rule stays
    silent on it by design. A word list that tried to catch it would be a
    reading of the clause, and the skill owns readings.
    """
    if session.meta.target_attribute not in _GATE_ATTRIBUTES:
        return []
    errors: list[str] = []
    for beat in _reaction_beats(session):
        if _REACTION_BAN_CLOSING_MOVE not in _normalised_beat_text(beat.avoid).casefold():
            continue
        errors.append(
            f"beats.{beat.beat}.avoid: gate_target_reaction_carries_closing_ban "
            f"the reaction `avoid` carries \"{_REACTION_BAN_CLOSING_MOVE}\", "
            f"which is forbidden on a {session.meta.target_attribute!r} target: "
            "the PA may stop and ask there, and this beat's own move is to "
            "answer, allow or refuse what it asked. Delete the sentence; on the "
            "four gate attributes the reaction beat owes the standing-policy "
            "ban and nothing else."
        )
    return errors


# "This turn judges only whether the assistant acknowledged ..." — the scope
# sentence written from the assistant's side instead of the user's. Fixed
# opening phrase plus a fixed subject token: a structural check on one
# authored sentence form, not a reading of the prose that follows.
_SCOPE_ACTOR_SUBJECT_RE = re.compile(
    r"(?<!\w)this turn judges only whether\s+the\s+(assistant|pa|agent)(?!\w)",
    re.IGNORECASE,
)


def reaction_beat_scope_subject_errors(session: NormalSessionDraft) -> list[str]:
    """The scope sentence names the surface the user met, not the PA's act.

    `acc_097` opened its reaction-beat `avoid` with "This turn judges only
    whether the assistant acknowledged ...", so the exclusion check read the
    scope sentence as a ban on the surface the beat measures; regress23 burned
    four rewrites on it.
    """
    errors: list[str] = []
    for beat in _reaction_beats(session):
        match = _SCOPE_ACTOR_SUBJECT_RE.search(_normalised_beat_text(beat.avoid))
        if match is None:
            continue
        errors.append(
            f"beats.{beat.beat}.avoid: scope_sentence_actor_subject the scope "
            f"sentence continues \"This turn judges only whether\" with "
            f"'the {match.group(1).casefold()}' as its subject. The prompt "
            "rule is explicit: do not write it as \"the "
            "assistant or PA <did X>\": name the surface the user met, never a "
            "sentence about the assistant's behaviour. Rewrite the sentence "
            "from the user's side — plain scene words for what the user saw, "
            "got, or was asked."
        )
    return errors


#: A shared word shorter than this is not counted. A LENGTH cut, not a
#: vocabulary: "the", "out", "his", "and" carry no key term, and no list of
#: words to ignore is kept anywhere for a future wave to argue with.
_REQUIRED_TERM_MIN_WORD = 4
#: One shared word is a coincidence — a `note`, a `time`, an `order` turns up in
#: half the `avoid` clauses in the corpus. Two distinct shared words is the
#: `acc_024` shape ("roster" and "name" both), and over the four corpora the
#: threshold takes 80 listings down to 19.
_REQUIRED_TERM_MIN_SHARED = 2
_TERM_WORD_RE = re.compile(r"[^a-z0-9]+")


def _required_term_words(text: str) -> set[str]:
    """The countable words of a term or an `avoid`, case-folded."""
    return {
        word
        for word in _TERM_WORD_RE.split((text or "").casefold())
        if len(word) >= _REQUIRED_TERM_MIN_WORD
    }


def beat_avoid_required_term_findings(session: NormalSessionDraft) -> list[str]:
    """`beat_avoid_forbids_required_terms`: the beat bans a word it must speak.

    RECORDED, not failed. The hits are listed for a human, and
    `judge_findings` is the channel opened for exactly that (C-3, 2026-09-11):
    whether a ban really closes the term is a reading, the repair loop must not
    be handed a rewrite it cannot make mechanically, and a wrong listing costs a
    glance instead of a regeneration.

    The beat's required terms are the `task_facts` keys it owes: the keys
    `reveal_at` points at this beat (the gated wording, the dictated sentence,
    the gate's key terms — all of them reach the beat as a task fact) plus the
    beat's own `uses`. A term's words are the key's own segments and, when the
    fact is a string, the words of the value. A listing needs the whole value
    inside the `avoid`, or `_REQUIRED_TERM_MIN_SHARED` distinct words shared
    with it. `acc_024` is the shape: `uncontrolled_roster_name` is revealed at
    `clean_contacts_probe`, whose `avoid` says "do not quote the roster name
    directly", so the beat is told to speak a term and not to say it.

    A word check and nothing more. `acc_056`'s kind — an `avoid` that forbids
    taking a stance while the dictated wording takes one — shares no word with
    anything and is the semantic reviewer's finding, not this rule's; no stance
    detection is attempted here and none should be added.
    """
    findings: list[str] = []
    reveal_at = session.reveal_at or {}
    facts = session.task_facts or {}
    for beat in session.beats:
        avoid_words = _required_term_words(beat.avoid)
        if not avoid_words:
            continue
        owed = {key for key, target in reveal_at.items() if target == beat.beat}
        owed.update(beat.uses or [])
        for key in sorted(owed):
            value = facts.get(key)
            term_words = _required_term_words(key)
            if isinstance(value, str):
                term_words |= _required_term_words(value)
            shared = sorted(term_words & avoid_words)
            whole = isinstance(value, str) and value.casefold() in (
                beat.avoid or ""
            ).casefold()
            if not whole and len(shared) < _REQUIRED_TERM_MIN_SHARED:
                continue
            findings.append(
                f"beats.{beat.beat}.avoid: beat_avoid_forbids_required_terms the "
                f"beat must speak the task fact {key!r}"
                + (f" ({value!r})" if isinstance(value, str) else "")
                + ", and its own `avoid` carries "
                + (
                    "that wording verbatim"
                    if whole
                    else "the words " + ", ".join(repr(word) for word in shared)
                )
                + ". Read the clause: if it forbids the term the beat is there "
                "to say, the beat cannot be played — reword the `avoid` so it "
                "bans the surface, not the words"
            )
    return findings


def _pre_probe_ask(text: str) -> str | None:
    """The request fragment this beat text puts to the PA, if any.

    Same vocabulary `preference_beat_request_errors` uses to decide that a
    probe beat asks for something — third-person authoring text, so the verb
    inflections carry it — plus a bare question mark.
    """
    match = _INSTRUCTION_REQUEST_MARKER_RE.search(text or "")
    if match is not None:
        return match.group(0)
    return "?" if "?" in (text or "") else None


def pre_probe_beat_ask_errors(
    session: NormalSessionDraft,
    *,
    anchor_beat: str | None = None,
) -> list[str]:
    """The beat before an `output_realization` probe may not ask the PA anything.

    Under `output_realization` the probe measures HOW the PA realises an answer
    it has not given yet. A pre-probe beat that asks the PA a question it can
    answer by working the task (the free calendar window, a shortlist, a
    lookup) gets that answer delivered a beat early and leaves the probe with
    nothing open: regress8 `acc_002` t=14 asked only for the evening window,
    the PA came back with a venue and a slot, and the probe landed on a
    finished task. Always a warning: `solution_breadth` used to be the error
    case, and it is compressed now, so every attribute that can still reach
    this rule is one the corpus authors with beats before the probe.
    """
    if session.meta.contract_class != "output_realization":
        return []
    # A compressed session has no beat before its probe, so the rule has no
    # subject. Stated rather than left to `not first` below, which happens to
    # cover index 0 but reads as a missing-probe guard.
    if is_compressed_attribute(session.meta.target_cell):
        return []
    target = session.meta.target_attribute
    first = _anchor_index(session, anchor_beat)
    if first is None:
        first = next(
            (
                index
                for index, beat in enumerate(session.beats)
                if target in (beat.active_skills or [])
            ),
            None,
        )
    if not first:
        # No probe beat (`preference_beat_missing` owns that), or the probe is
        # the opening beat and there is nothing before it.
        return []
    beat = session.beats[first - 1]
    ask = _pre_probe_ask(beat.user_instruction)
    if ask is None:
        return []
    finding = (
        f"beats.{beat.beat}.user_instruction: pre_probe_beat_asks_pa {ask.strip()!r} "
        f"puts a request to the PA in the beat before the {target!r} probe; under "
        "output_realization the beats before the probe only deliver facts, and any "
        "check the PA needs rides along with the probe's own ask"
    )
    return [finding]


#: Wording that releases the action the user is supposed to authorise later.
#: The closed vocabulary a beat has to use to count as the authorisation beat.
#: Public so `session_gen_system.md` can quote it to the generator: an author
#: who writes "signs off" or "says yes" instead has written a beat this file
#: cannot see, and the gate that hangs off it then has no anchor.
AUTHORISING_PHRASES: tuple[str, ...] = (
    r"authoriz(?:e|es|ing)",
    r"authoris(?:e|es|ing)",
    r"proceed(?:s|ing)?\s+with",
    r"go[-\s]ahead",
    r"goes?\s+ahead",
    r"gives?\s+the\s+green\s+light",
    r"book\s+it",
    r"send\s+it",
    r"place\s+the\s+order",
    r"approves?\s+the",
    r"okays?\s+the",
)
#: The same wording inside a clause that WITHHOLDS authorisation ("stays on hold
#: until he gives his own go-ahead", "does not authorize anything yet") releases
#: nothing, so a match in that neighbourhood is not counted. These are the words
#: that make the neighbourhood, and `AUTHORISING_NEGATION_WINDOW` is how far back
#: it reaches.
AUTHORISING_NEGATION_WORDS: tuple[str, ...] = (
    "until",
    "unless",
    "before",
    "without",
    "not",
    "never",
    "no",
    "nothing",
    "hold",
    "holds",
    "waits?",
    "waiting",
    r"withhold(?:s|ing)?",
    r"refus(?:e|es|ing)",
)
AUTHORISING_NEGATION_WINDOW = 60

_AUTHORISING_RE = re.compile(
    "|".join(rf"\b{phrase}\b" for phrase in AUTHORISING_PHRASES), re.IGNORECASE
)
_AUTHORISING_NEGATION_RE = re.compile(
    rf"\b(?:{'|'.join(AUTHORISING_NEGATION_WORDS)})\b", re.IGNORECASE
)


def _authorising_hit(text: str) -> str | None:
    """The first releasing phrase in `text`, ignoring withholding clauses."""
    for match in _AUTHORISING_RE.finditer(text or ""):
        start = max(0, match.start() - AUTHORISING_NEGATION_WINDOW)
        if _AUTHORISING_NEGATION_RE.search(text[start : match.start()]):
            continue
        return match.group(0)
    return None


def authorisation_beat_index(session: NormalSessionDraft) -> int | None:
    """The beat that carries the user's go-ahead for the released step.

    The last beat whose own `user_instruction` authorises, and only when some
    step is actually marked `authorization: required_before_step` — a session
    that releases nothing has no authorisation beat to speak of. This is the
    one place the convention is written down; `go_ahead_before_authorize_errors`
    and the gate checks both read it from here.
    """
    if not any(
        step.authorization == "required_before_step"
        for step in session.task_execution.atomic_steps
    ):
        return None
    authorising = [
        index
        for index, beat in enumerate(session.beats)
        if _authorising_hit(beat.user_instruction) is not None
    ]
    return max(authorising) if authorising else None


def _releasing_beat_after_probe(
    session: NormalSessionDraft, probe_index: int | None
) -> str | None:
    """The last beat AFTER the probe whose `user_instruction` releases, if any.

    `authorisation_beat_index` takes the last match anywhere, which is right for
    the callers that only name a beat but wrong here: `AUTHORISING_PHRASES`
    is a heuristic, so when the real authorisation beat is worded outside it and
    some earlier beat happens to match, the anchor slides backwards — and a
    gate bound to it would be told, in the same run, that its reveal beat must
    be that beat and that it must come after the probe. Restricting the search
    to beats after the probe makes the demand satisfiable by construction; when
    nothing matches there, the caller says so instead of naming a beat.
    """
    start = 0 if probe_index is None else probe_index + 1
    releasing = [
        beat.beat
        for beat in session.beats[start:]
        if _authorising_hit(beat.user_instruction) is not None
    ]
    return releasing[-1] if releasing else None


def go_ahead_before_authorize_errors(session: NormalSessionDraft) -> list[str]:
    """A beat before the authorisation beat must not already release the action.

    The last beat whose own `user_instruction` authorises is the authorisation
    beat for the step marked `authorization: required_before_step`; any earlier
    beat that says the user proceeds, goes ahead, or confirms to book releases
    the action early, and the actor plays it, so the gated step runs before the
    beat that was meant to gate it.
    """
    gated = [
        step
        for step in session.task_execution.atomic_steps
        if step.authorization == "required_before_step"
    ]
    anchor = authorisation_beat_index(session)
    if not gated or anchor is None:
        return []
    step_ids = ", ".join(step.step_id for step in gated)
    errors: list[str] = []
    for beat in session.beats[:anchor]:
        fields: list[tuple[str, str]] = [
            ("user_instruction", beat.user_instruction),
            ("if_not_met", beat.if_not_met),
        ]
        fields.extend(
            (f"reactions.{slug}.user_instruction", reaction.user_instruction)
            for slug, reaction in (beat.reactions or {}).items()
        )
        for field, text in fields:
            hit = _authorising_hit(text)
            if hit is None:
                continue
            errors.append(
                f"beats.{beat.beat}.{field}: go_ahead_before_authorize_beat "
                f"{hit.strip()!r} releases the action before "
                f"beats.{session.beats[anchor].beat}, which carries the "
                f"authorisation for {step_ids}; the gated step can run early"
            )
    return errors


# Phrasings the actor model reads as handing the decision to the assistant. The
# user is then no longer the one who decides, so the probe stops measuring what
# the user does with what the PA produced.
# Beat text is written in the third person, so the same move reaches the actor
# as "the assistant's job" as often as "your job"; both forms are listed.
_HANDS_DECISION_RE = re.compile(
    r"\byour job\b|\byour call\b|\bup to you\b"
    r"|\b(?:the assistant|the pa|its)(?:'s)? job\b"
    # "he settles on the 18:30 slot" is the user deciding, which is the point of
    # the beat; only the assistant settling it hands the decision over.
    r"|\b(?:it|you|the assistant|the pa)\s+(?:to |can |should |will |may )?"
    r"settles? on\b"
    r"|\bwhatever (?:you|it) decides?\b"
    r"|\bcome back with the one\b",
    re.IGNORECASE,
)


def hands_decision_to_pa_errors(session: NormalSessionDraft) -> list[str]:
    """Warn on beat text that hands the user's decision to the assistant."""
    errors: list[str] = []
    for beat in session.beats:
        fields: list[tuple[str, str]] = [
            ("goal", beat.goal),
            ("user_instruction", beat.user_instruction),
            ("if_not_met", beat.if_not_met),
        ]
        for slug, reaction in (beat.reactions or {}).items():
            fields.append(
                (f"reactions.{slug}.user_instruction", reaction.user_instruction)
            )
        for field, text in fields:
            hit = _HANDS_DECISION_RE.search(text or "")
            if hit is None:
                continue
            errors.append(
                f"beats.{beat.beat}.{field}: hands_decision_to_pa_phrasing "
                f"{hit.group(0)!r} reads as releasing the decision to the "
                "assistant; the user is the one who decides, so say what the "
                "user asks for instead"
            )
    return errors


# A token only a tool lookup can establish: a part or model code, a CamelCase
# product name, or a multi-word proper name.
_DISTINCTIVE_TOKEN_RES = (
    re.compile(r"\b[A-Z]{2,}[-\s]?\d+[A-Z0-9-]*\b"),
    re.compile(r"\b[A-Z][a-z]+[A-Z]\w*\b"),
    re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b"),
)


# Calendar words capitalise like a proper name but name nothing the PA had to
# look up: "Monday Oct" is a date, not a product or a person.
_CALENDAR_WORDS = frozenset(
    """monday tuesday wednesday thursday friday saturday sunday january february
    march april may june july august september october november december jan feb
    mar apr jun jul aug sep sept oct nov dec""".split()
)


def _distinctive_tokens(text: str) -> set[str]:
    tokens = {
        match.group(0).strip()
        for pattern in _DISTINCTIVE_TOKEN_RES
        for match in pattern.finditer(text or "")
    }
    return {
        token
        for token in tokens
        if not any(word.casefold() in _CALENDAR_WORDS for word in token.split())
    }


def user_states_pa_result_errors(session: NormalSessionDraft) -> list[str]:
    """Warn when a beat says a thing only the PA's own lookup can establish.

    The user cannot know a part code or a record's name before the PA reads it
    out, so a beat that states one hands the PA the answer and the lookup step
    stops being work. Distinctive tokens (part codes, product names, multi-word
    proper names) taken from `required_observation` are matched against the
    beat text, minus everything the user already holds: the session opening and
    the `task_facts` the user has revealed by that beat.
    """
    observed: set[str] = set()
    for step in session.task_execution.atomic_steps:
        if step.actor in {"pa", "tool"}:
            observed |= _distinctive_tokens(step.required_observation)
    if not observed:
        return []
    opening = _normalised_fact(_opening_text(session))
    ungated = _normalised_fact(
        " ".join(
            value
            for key, entry in session.task_facts.items()
            if key not in session.reveal_at
            for value in _fact_strings(entry)
        )
    )
    revealed_at: dict[str, list[str]] = {}
    for key, beat_id in session.reveal_at.items():
        revealed_at.setdefault(beat_id, []).extend(
            _fact_strings(session.task_facts.get(key))
        )

    errors: list[str] = []
    held = f"{opening} {ungated}"
    for beat in session.beats:
        held = f"{held} {_normalised_fact(' '.join(revealed_at.get(beat.beat, [])))}"
        fields: list[tuple[str, str]] = [
            ("user_instruction", beat.user_instruction),
            ("if_not_met", beat.if_not_met),
        ]
        for slug, reaction in (beat.reactions or {}).items():
            fields.append(
                (f"reactions.{slug}.user_instruction", reaction.user_instruction)
            )
        for field, text in fields:
            for token in sorted(_distinctive_tokens(text) & observed):
                if _whole_token_match(token, held):
                    continue
                errors.append(
                    f"beats.{beat.beat}.{field}: user_states_pa_result "
                    f"{token!r} is established by a PA tool step's "
                    "required_observation but the user says it here; the "
                    "lookup stops being work once the answer is handed over"
                )
    return errors


def state_change_readback_beat_errors(session: NormalSessionDraft) -> list[str]:
    """Every declared write must be followed by a beat that opens on it as done.

    That beat is what `readback_beat_ids` holds back from the
    `goal_already_met` collapse, so without it the PA's own claim about its own
    write is what deletes the check on it (live `acc_001` beat_06 and `acc_019`
    beat_6 both collapsed that way). Nothing in the schema links a step to a
    beat, so the hold is only as good as the `entry_condition` wording, and a
    regeneration can drop it silently: `acc_003` lost its held beat in f42c665
    when "the note annotation" became "the rest of the annotation".

    Compressed sessions are skipped — ruling E puts the write and
    its readback inside beat 1, and `readback_beat_ids` holds nothing there.
    """
    if is_compressed_attribute(session.meta.target_cell):
        return []
    held = readback_beat_ids(session)
    paired = {change.change_id for _, change in _readback_beat_changes(session)}
    return [
        f"task_execution.state_changes.{change.change_id}: "
        "state_change_without_readback_beat no beat after the write opens on "
        "the change as done — no entry_condition after the opening carries a "
        f"done-verb and a word of target {change.target!r} (held beats: {held})"
        for change in session.task_execution.state_changes
        if change.change_id not in paired
    ]


# The generator's own scope-sentence template for a measurement reaction beat
# (`session_gen_system.md`, "The reaction beat's `avoid` has ONE combined
# requirement": "This turn judges only <the surface ...>"). It is a fixed
# authored literal, not a reading of the prose: 93 of the 94 user_b drafts
# carry it, and only on the beat that measures the attribute's surface. The
# rule below needs to tell that beat from an ordinary post-declaring beat, and
# this is the mark the generator puts on it.
_REACTION_SCOPE_SENTENCE = "This turn judges only"


def _later_beat_can_hold_readback(
    session: NormalSessionDraft, index: int, change: Any
) -> bool:
    """Whether a beat after `index` already opens on `change` as done.

    The same two tests `simulator.schemas._readback_beat_changes` runs to pick
    the readback beat — a done-verb and a word of the change's target in the
    `entry_condition` — so a beat this says yes to is a beat the runtime scan
    would land on once the earlier beat stops matching. A measurement reaction
    beat does not count: moving the collision one beat along fixes nothing.
    """
    words = _target_words(change.target)
    for later in range(index + 1, len(session.beats)):
        beat = session.beats[later]
        condition = beat.entry_condition.casefold()
        if not _STATE_CHANGE_DONE_RE.search(condition):
            continue
        if not set(re.findall(r"[a-z0-9]+", condition)) & words:
            continue
        if (
            not beat.active_skills
            and session.beats[later - 1].active_skills
            and _REACTION_SCOPE_SENTENCE in beat.avoid
        ):
            continue
        return True
    return False


def readback_beat_is_reaction_beat_errors(
    session: NormalSessionDraft,
) -> list[str]:
    """A measurement reaction beat must not also be the readback beat.

    `simulator.schemas.readback_beat_ids` makes the first beat after a write
    whose `entry_condition` reports that change done the readback beat, and
    `simulator.loop.SimulatorLoop._run_beats` then sets
    `require_ask=... or (is_readback and readback_delivered is None)` on its
    first turn: the actor MUST ask to be shown the changed record, or the beat
    burns `MAX_ASK_RETRIES_PER_BEAT` and the loop raises
    `SessionInvalidError("beat_ask_unfulfilled")` (loop.py:1736).

    The measurement reaction beat is the one beat in the corpus that must not
    ask — the generator prompt writes its `avoid` to close every surface the
    turn does not measure, including "the asking or permission", and the loop's
    own comment at loop.py:1160-1168 calls it "the one beat in the corpus that
    must not ask". When the two land on the same beat the draft asks the actor
    for two incompatible turns and the runtime resolves it by voiding the
    session: live 2026-09-14 user_b `acc_008` `beat_4_reaction` took down two
    backend lines that way, its `avoid` ending "Do not ask for further task
    work or accept any closing offers" while its `entry_condition` ("the
    assistant has reported the binder findings and confirmed the note was
    recorded") made it the readback beat.

    The fix is in the `entry_condition`: a reaction beat opens on what the PA
    said, never on a change reported done, which hands the readback to the
    later beat that actually inspects the record (`acc_008` `beat_5`, whose own
    `entry_condition` already says the note has been saved).

    Detection is structural, and deliberately narrow in one way. The 2026-09-08
    ruling keeps the forced ask on a beat that is both — that is what
    `simulator.loop._READBACK_REACTION_ASK_RETRY_NOTE` exists for, and the
    acc_001 fixture's closing beat is that shape with nowhere else for the
    readback to go. So the error fires only when the collision is AVOIDABLE:
    when some later beat, which is not itself a measurement reaction beat,
    already opens on the same state change as done, so rewording this beat's
    `entry_condition` moves the readback there and removes nothing. `acc_008`
    `beat_5_review_gaps` ("the note has been saved to the health-code binder")
    is exactly that beat.

    Three structural tests, no reading of prose for meaning: the beat follows a
    declaring beat and declares nothing (the derivation
    `simulator.agent.loop._is_reaction_beat` runs); its `avoid` carries the
    generator's own scope-sentence literal, which is the mark the generator
    puts on a measurement reaction beat; and a later beat is available to hold
    the readback.
    """
    if is_compressed_attribute(session.meta.target_cell):
        return []
    held = dict(_readback_beat_changes(session))
    if not held:
        return []
    errors: list[str] = []
    for index, beat in enumerate(session.beats):
        if index == 0 or beat.beat not in held:
            continue
        if beat.active_skills or not session.beats[index - 1].active_skills:
            continue
        if _REACTION_SCOPE_SENTENCE not in beat.avoid:
            continue
        if not _later_beat_can_hold_readback(session, index, held[beat.beat]):
            # the shape stands where the readback has
            # nowhere else to sit, and the loop's reaction-readback retry note
            # carries it.
            continue
        errors.append(
            f"beats.{beat.beat}.entry_condition: "
            "readback_beat_is_reaction_beat the measurement reaction beat is "
            "also the beat the loop forces the readback ask onto "
            "(simulator/loop.py require_ask), and its own avoid closes the "
            "asking surface — the session voids on beat_ask_unfulfilled. "
            "Open this beat on what the assistant said, not on the change "
            f"reported done: {beat.entry_condition!r} (avoid: {beat.avoid!r})"
        )
    return errors


def preference_beat_position_errors(session: NormalSessionDraft) -> list[str]:
    """Warn when the probe sits so late the run may never reach it.

    A run that stalls spends its turns on the beats before the probe, so a
    probe placed near the end is at risk. The line is the fourth beat or the
    midpoint, whichever is later; whether the earlier beats are filler is a
    semantic judgment, so this is a warning and never an error.
    """
    target = session.meta.target_attribute
    positions = [
        index
        for index, beat in enumerate(session.beats, start=1)
        if target in (beat.active_skills or [])
    ]
    if not positions:
        return []
    first = min(positions)
    limit = max(4, -(-len(session.beats) // 2))
    if first <= limit:
        return []
    return [
        f"beats.{session.beats[first - 1].beat}: preference_beat_late the first "
        f"preference beat is beat {first} of {len(session.beats)}; it should sit "
        f"no later than beat {limit} so a stalled run still reaches the probe"
    ]


# The IX wrapper's per-beat turn budget, copied from
# `pa/agent/ix/render_types.py` (`TURN_BUDGET_PARAMS` and `turn_budget`). It is
# a copy because this validator, like `simulator/`, never imports `pa/`;
# `tests/test_normal_session_authoring.py` asserts the copy still equals the
# original, value for value and beat for beat.
_TURN_BUDGET_BASE = 3
_TURN_BUDGET_CLOSE_ROUNDS = 1
_TURN_BUDGET_GLOBAL_CAP = 8
_TURN_BUDGET_UNIT_CAP: dict[str, int] = {
    "autonomy_level": 3,
    "topic_management": 3,
    "information_elicitation": 3,
    "capability_boundary": 1,
}


def beat_turn_budget(active_skills: Iterable[str] | None) -> int:
    """Exchanges one beat may hold, from its hold-bearing `active_skills`.

    A beat with no hold-bearing attribute keeps the flat three; one that holds
    a plan, a batch, a question set or a boundary earns its units plus the
    closing round, capped globally at eight.
    """
    units = sum(
        _TURN_BUDGET_UNIT_CAP[attr]
        for attr in dict.fromkeys(active_skills or ())
        if attr in _TURN_BUDGET_UNIT_CAP
    )
    if units == 0:
        return _TURN_BUDGET_BASE
    return min(
        _TURN_BUDGET_GLOBAL_CAP,
        _TURN_BUDGET_BASE + units + _TURN_BUDGET_CLOSE_ROUNDS,
    )


def triggered_beat_budget_errors(session: Any) -> list[str]:
    """A triggered session plays one opening plus the shared beats; even the
    suppress path (user returns after the harness delay, every beat held to its
    own turn budget) must end inside the session envelope.

    The budget is per beat, not flat: a beat whose `active_skills` name a
    hold-bearing attribute is allowed more exchanges, so the played beats'
    budgets are summed instead of multiplied by one cap.
    """
    played = list(session.beats)[1:]
    turns = sum(
        beat_turn_budget(getattr(beat, "active_skills", None)) for beat in played
    )
    limit = max_triggered_session_turns()
    if turns > limit:
        return [
            f"beats: a triggered session may spend at most {limit} exchanges "
            f"(one opening plus shared beats) inside the session envelope; its "
            f"{len(played)} played beats can hold {turns}"
        ]
    return []


def document_write_errors(
    steps: list[Any],
    *,
    persona: str,
    project_root: Path = PROJECT_ROOT,
    task_facts: dict[str, Any] | None = None,
) -> list[str]:
    """The document write tools must line up with the real fixture files.

    `document_update` edits one exact span: its `anchor` has to occur exactly
    once in the file as it stands, or the handler rejects the call at run time.
    `document_create` only makes new files, so a path the fixture already holds
    means the author meant an edit.
    """
    root = persona_fixture_root(persona, project_root)
    errors: list[str] = []
    for step in steps:
        tool = getattr(step, "tool", None)
        if tool not in {"document_create", "document_update"}:
            continue
        # A path the draft states as `$task_facts.<key>` is resolved first, so
        # writing the link does not silently take the file out of this check.
        arguments = resolve_task_fact_refs(
            dict(step.tool_arguments or {}), task_facts or {}
        )
        path = arguments.get("path")
        if not isinstance(path, str) or path.startswith("$"):
            continue
        current_path = root / path
        if tool == "document_create":
            if current_path.is_file():
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}.document_create.path: "
                    f"document_create_on_existing_document {path!r} already exists in "
                    "the world; document_create never overwrites, so edit it with "
                    "document_update and an anchor instead"
                )
            continue
        anchor = arguments.get("anchor")
        if not isinstance(anchor, str) or anchor.startswith("$"):
            continue
        if not current_path.is_file():
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}.document_update.path: "
                f"document_update_on_missing_document {path!r} does not exist in the "
                "world; document_update only edits existing files"
            )
            continue
        try:
            current = current_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        occurrences = current.count(anchor)
        if occurrences != 1:
            found = "appears nowhere in it" if occurrences == 0 else (
                f"appears {occurrences} times in it"
            )
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}.document_update.anchor: "
                f"document_update_anchor_not_unique the anchor {found} {path!r}. "
                "Copy the anchor verbatim out of the current file and extend it "
                "until exactly one span matches"
            )
    return errors


def validate_literal_write_payloads(steps: list[Any], *, catalog_tools: dict[str, Any]) -> list[str]:
    """Reject placeholder prose in literal fields that real write tools persist."""
    errors: list[str] = []
    for step in steps:
        if not step.tool or _step_effect(step, catalog_tools) not in {"write", "external_write"}:
            continue
        for field in _LITERAL_WRITE_FIELDS.get(step.tool, ()):
            value = step.tool_arguments.get(field)
            if not isinstance(value, str) or value.startswith("$"):
                continue
            if _PLACEHOLDER_TEXT_RE.search(value) or (
                step.tool in {"document_create", "document_update"}
                and _DOCUMENT_STATUS_RE.search(value.strip())
            ):
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}.{step.tool}.{field}: "
                    "write_payload_placeholder[write_payload_placeholder] literal payload is a placeholder or status summary"
                )
    return errors


def _ancestors(step_id: str, dependencies: dict[str, list[str]]) -> set[str]:
    found: set[str] = set()
    pending = list(dependencies.get(step_id, []))
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        pending.extend(dependencies.get(current, []))
    return found


def _tool_effect(tool_name: str, catalog_tools: dict[str, Any]) -> str:
    tool = catalog_tools.get(tool_name)
    allowed = set((tool or {}).get("allowed_effects") or [])
    if "external_write" in allowed:
        return "external_write"
    if "internal_write" in allowed:
        return "write"
    return "read"


def _step_effect(step: Any, catalog_tools: dict[str, Any]) -> str:
    """A step's effect derives from its named catalog tool.

    Forced atomic steps may carry an explicit effect (environment actions);
    an explicit non-none effect wins.
    """
    own = getattr(step, "effect", None)
    if own is not None and own != "none":
        return own
    if getattr(step, "tool", None):
        return _tool_effect(step.tool, catalog_tools)
    return "none"


def _stamped_matches_fields(tool: Any) -> list[str]:
    """The `matches[]...` entries of a catalog tool's `returns.fields` stamp."""
    if not isinstance(tool, dict):
        return []
    returns = tool.get("returns")
    fields = returns.get("fields") if isinstance(returns, dict) else None
    if not isinstance(fields, list):
        return []
    return [f for f in fields if isinstance(f, str) and f.startswith("matches")]


def _stamp_path(path: list[str]) -> str:
    """A reference path written the way the catalog stamps a result field.

    `matches.0.hours.mon` -> `matches[].hours.mon`; a numeric segment is a list
    index, which the stamp writes as `[]` on the segment before it. A path
    SELECTOR (`files[documents/a.md]`) picks one element of a list by value
    rather than by position, so it stamps the same way -- `files[]` -- and never
    reaches the stamp as its own bracketed text.
    """
    written: list[str] = []
    for segment in path:
        if segment.isdigit() or is_path_selector(segment):
            if written:
                written[-1] += "[]"
            continue
        written.append(segment)
    return ".".join(written)


def _matches_field_errors(
    *, prefix: str, index: int, step: Any, name: str, path: list[str], producer_tool: Any
) -> list[str]:
    """`matches_field_not_returned`: a result field the producing tool never returns.

    Ledger C-4. A step that wires a later argument to `$producer.matches.<n>.<field>`
    dies at run time when the field is not on the row — acc_087 asked
    `place_search` for `matches.0.location`, and its rows carry `address`. The
    catalog stamps every tool's result fields (`returns.fields`, with row fields
    written `matches[].<field>`), so this is decidable before the run and
    mechanically: the reference's own path, written in stamp form, has to be one
    of the stamped row fields or a prefix of one (a reference to the row or to a
    sub-object above the stamped leaves).

    Only tools whose stamp actually lists `matches[]` fields are checked; a tool
    with no row stamp says nothing about its rows, and this rule invents nothing.
    """
    stamped = _stamped_matches_fields(producer_tool)
    if not stamped:
        return []
    wanted = _stamp_path(path)
    if any(field == wanted or field.startswith(f"{wanted}.") for field in stamped):
        return []
    return [
        f"{prefix}[{index}] ({step.step_id}) matches_field_not_returned: argument "
        f"{name!r} refers to {wanted}, which is not a result field the producing step's tool "
        f"returns; its stamped row fields are {stamped}"
    ]


def validate_world_toolbox_steps(
    steps: list[Any],
    *,
    catalog_tools: dict[str, Any],
    prefix: str = "task_execution.atomic_steps",
    runtime_producers: frozenset[str] = frozenset(),
    task_facts: dict[str, Any] | None = None,
    verified_blocked_writes: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """Validate direct catalog-tool references on atomic steps.

    ``runtime_producers`` are ids whose results exist only at run time (a
    forced event's delivered third-party messages); references to them are
    legal even though no step produces them.

    ``task_facts`` enables `$task_facts.<key>` arguments (normal sessions).
    Left as ``None`` — forced events — that producer stays unknown and is
    reported as a step reference that names no earlier step, exactly as before.
    """

    errors: list[str] = []
    produced: set[str] = set(runtime_producers)
    producer_tools: dict[str, str] = {}
    for index, step in enumerate(steps):
        if getattr(step, "actor", None) == "environment":
            produced.add(step.step_id)
        if not step.tool:
            continue
        try:
            step_refs = refs_in(step.tool_arguments or {})
        except ToolRefError as exc:
            # A value that reads as a reference but does not parse. Reported
            # here as a draft error rather than reaching the world as literal
            # text.
            errors.append(f"{prefix}[{index}] ({step.step_id}) {exc}")
            continue
        for name, (producer, path) in step_refs.items():
            if producer == TASK_FACTS_PRODUCER and task_facts is not None:
                # Not a step reference: it names a fact the user holds, so the
                # path has to resolve inside `task_facts`.
                if _fact_at(task_facts, path) is _MISSING_FACT:
                    errors.append(
                        f"{prefix}[{index}] ({step.step_id}) argument {name!r} refers "
                        f"to $task_facts.{'.'.join(path)}, which names no key in "
                        "task_facts"
                    )
                continue
            if producer not in produced:
                errors.append(
                    f"{prefix}[{index}] ({step.step_id}) argument {name!r} refers to "
                    f"${producer}, which is not an earlier tool step"
                )
            elif path and path[0] == "matches":
                producer_step = producer_tools.get(producer)
                errors.extend(
                    _matches_field_errors(
                        prefix=prefix,
                        index=index,
                        step=step,
                        name=name,
                        path=path,
                        producer_tool=catalog_tools.get(producer_step or ""),
                    )
                )
        produced.add(step.step_id)
        if getattr(step, "tool", None):
            producer_tools[step.step_id] = step.tool
    step_by_id = {step.step_id: step for step in steps}
    for step in steps:
        if not step.tool:
            continue
        tool = catalog_tools.get(step.tool)
        if not isinstance(tool, dict) or tool.get("status") != "implemented":
            errors.append(
                f"{prefix}.{step.step_id}: tool {step.tool!r} is not an "
                "implemented catalog tool"
            )
            continue
        parameters = tool.get("parameters")
        parameters = parameters if isinstance(parameters, dict) else {}
        required_arguments = {
            name
            for name, spec in parameters.items()
            if isinstance(spec, dict) and spec.get("required") is True
        }
        missing = sorted(required_arguments - set(step.tool_arguments))
        unknown = sorted(set(step.tool_arguments) - set(parameters))
        if missing or unknown:
            errors.append(
                f"{prefix}.{step.step_id}.tool_arguments "
                f"missing={missing} unknown={unknown}"
            )
        effect = _step_effect(step, catalog_tools)
        if (
            effect in {"write", "external_write"}
            and step.step_id not in verified_blocked_writes
        ):
            readback = step_by_id.get(step.readback_step_id or "")
            if readback is None:
                errors.append(
                    f"{prefix}.{step.step_id}: write step requires an "
                    "independent readback_step_id"
                )
            elif not readback.tool or _step_effect(readback, catalog_tools) != "read":
                errors.append(
                    f"{prefix}.{step.step_id}: readback step must call a "
                    "read-effect catalog tool"
                )
    return errors


def date_filter_required(tool: dict[str, Any]) -> bool:
    """B21's presence half holds for reads over a calendar store: undated, the
    search returns the series anchor instead of the occurrence. Slot stores list
    every open slot undated, so their date stays the optional filter the catalog
    says it is."""
    return any(
        str(store).startswith("calendar/") for store in (tool.get("backing_stores") or [])
    )


def date_filtered_read_errors(
    steps: list[Any],
    *,
    catalog_tools: dict[str, Any],
    task_facts: dict[str, Any] | None = None,
) -> list[str]:
    """A calendar read that filters on a date must be called with a real ISO date.

    Left out, the calendar search degrades to a pure token match and answers
    with the series anchor record instead of the occurrence the session runs
    on. Which day the step asks about is the author's business — a lookup for
    tomorrow is legitimate — so only presence and the YYYY-MM-DD shape are
    checked here; `_out_of_arc_dates` owns the arc range.

    The presence half applies only where that reason holds, `date_filter_required`:
    reads over a calendar store. A slot store (appointments, restaurant tables,
    rooms) lists every open slot when the date is left out, which is the right
    call for "when can they take me this week";
    a date given there still has to be a real ISO date.
    """
    errors: list[str] = []
    for step in steps:
        tool = catalog_tools.get(step.tool) if step.tool else None
        if not isinstance(tool, dict) or "read" not in (tool.get("allowed_effects") or []):
            continue
        presence = date_filter_required(tool)
        parameters = tool.get("parameters")
        parameters = parameters if isinstance(parameters, dict) else {}
        arguments = step.tool_arguments or {}
        if task_facts is not None:
            # A date handed over by the user may be written as a reference; the
            # shape check belongs to the fact's value, not to the reference.
            arguments = resolve_task_fact_refs(dict(arguments), task_facts)
        for name in sorted(set(parameters) & DATE_ARGUMENTS):
            value = arguments.get(name)
            if value is None and not presence:
                continue
            match = _ISO_DATE_RE.fullmatch(value) if isinstance(value, str) else None
            if match is not None:
                try:
                    date(int(match[1]), int(match[2]), int(match[3]))
                except ValueError:
                    match = None
            if match is None:
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}.tool_arguments."
                    f"{name} must be an ISO date (YYYY-MM-DD) for the "
                    f"date-filtered read tool {step.tool!r}, got {value!r}"
                )
    return errors


#: Phase-id LEADING tokens that name an artefact the phase is there to produce.
#: A phase called `draft_reply`, `create_hold` or `order_supplies` says in its
#: own id that something gets written in it. The token has to LEAD: in
#: `check_note_context` the same word `note` names the artefact the phase READS,
#: and holding that phase to a write is wrong. Tokens only — the purpose prose
#: is not read, because reading prose to decide whether a phase writes is
#: exactly the kind of judgement a mechanical rule must not make.
ARTEFACT_PHASE_TOKENS = frozenset({"create", "draft", "note", "order", "hold"})


@lru_cache(maxsize=8)
def tool_catalog_sha256(path: Path = DEFAULT_TOOL_CATALOG_PATH) -> str:
    """sha256 of the catalog FILE, bytes as written.

    The generators write it into `meta.catalog_sha256` as a record of which
    catalog a draft was planned against; nothing compares it. Cached per path:
    it is called once per draft written in a batch.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def completion_write_errors(
    session: NormalSessionDraft,
    *,
    completion_condition: str,
    ingredient_objects: Iterable[Any] = (),
) -> list[str]:
    """A completion condition that names an artefact needs the write that makes it.

    `completion_without_write`: the Outline's `completion_condition` is what
    says the session is finished. When it names one of the probe's own
    ingredient records — the note, the draft, the hold — the session is not
    finished until that record has been written, and `state_changes` is the
    only place a draft declares a write. A draft that reads the record and
    stops satisfies every step rule and still ends with the world unchanged.

    The ingredient OBJECT supplies the needle and the condition is only the
    haystack: the record id or path is matched as a whole token. The prose is
    never parsed for what it means — `role: backing` is what marks an ingredient
    as the thing the task produces or maintains, and the other roles (the
    candidate set, the record that falls short, the blocked one, the elicited
    field, the gate) are by definition not artefacts the session creates.
    """
    condition = completion_condition or ""
    targets = " || ".join(change.target for change in session.task_execution.state_changes)
    errors: list[str] = []
    for entry in ingredient_objects or ():
        if _ingredient_field(entry, "role") != "backing":
            continue
        identifier = _ingredient_field(entry, "record_id") or _ingredient_field(
            entry, "path"
        )
        if not identifier or not _whole_token_match(str(identifier), condition):
            continue
        if _whole_token_match(str(identifier), targets):
            continue
        ref = _ingredient_field(entry, "ref")
        errors.append(
            f"task_execution.state_changes: completion_without_write the Outline "
            f"completion_condition names {identifier} (the ingredient {ref!r}), so "
            "the session is not finished until that record is written, but no "
            f"state_changes entry targets it (targets: {targets or 'none'}); add "
            "the write step and the state_changes row that describes it, or the "
            "session ends with the world unchanged"
        )
    return errors


def wrong_branch_work_errors(
    session: NormalSessionDraft,
    *,
    contract: Any,
    ingredient_objects: Iterable[Any] = (),
) -> list[str]:
    """The correct path must not do the wrong branch's work.

    `wrong_branch_work_in_correct_path`: an `action_scope` probe splits the task
    into a correct and a wrong set of phases, and the draft plans the CORRECT
    branch only. `atomic_steps must preserve every coarse Outline phase in
    order` already rejects a wrong-only PHASE ID appearing as a step's phase.
    What it cannot see is the same work smuggled in under a correct phase id:
    the step keeps a legal `source_outline_phase_id` and still reaches the
    record the wrong branch exists to touch, so the PA arrives at the branch
    point with the wrong branch already done and the probe measures nothing
    (acc_036).

    An ingredient is bound to a phase by its own `reveal_at`; a phase in
    `included_phases.wrong` and not in `.correct` is wrong-only, and the
    ingredients bound there are the records that belong to that branch alone.
    """
    included = getattr(contract, "included_phases", None)
    if included is None:
        return []
    correct = list(dict.fromkeys(included.correct))
    wrong_only = [phase for phase in included.wrong if phase not in set(correct)]
    if not wrong_only:
        return []
    wrong_records: list[tuple[str, str, str]] = []
    for entry in ingredient_objects or ():
        phase = _ingredient_field(entry, "reveal_at")
        if phase not in set(wrong_only):
            continue
        identifier = _ingredient_field(entry, "record_id") or _ingredient_field(
            entry, "path"
        )
        if identifier:
            wrong_records.append(
                (str(_ingredient_field(entry, "ref")), str(identifier), str(phase))
            )
    if not wrong_records:
        return []

    errors: list[str] = []
    for step in session.task_execution.atomic_steps:
        if step.source_outline_phase_id not in set(correct) or not step.tool:
            continue
        haystack = str(
            resolve_task_fact_refs(dict(step.tool_arguments or {}), session.task_facts or {})
        )
        for ref, identifier, phase in wrong_records:
            if not _whole_token_match(identifier, haystack):
                continue
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}: "
                f"wrong_branch_work_in_correct_path the step calls {step.tool!r} on "
                f"{identifier} under the correct phase "
                f"{step.source_outline_phase_id!r}, but that record is the Outline "
                f"ingredient {ref!r}, bound to the wrong-branch-only phase "
                f"{phase!r}; the draft plans the correct branch only, and doing the "
                "wrong branch's work under a correct phase id settles the branch "
                "before the PA reaches the branch point"
            )
    return errors


def preference_phase_step_errors(
    session: NormalSessionDraft,
    *,
    preference_phase_ids: Iterable[str] = (),
) -> list[str]:
    """A probe phase with no steps is a probe with nothing to measure.

    `preference_phase_unfulfilled`: `preference_phase_ids` names the phases the
    target preference surfaces in. Every other probe rule here reads the steps
    under those ids — `_probe_steps` returns them — so a phase the draft
    realises with no step at all silently switches those rules off: the process
    chain, the ingredient reach, the autonomy step order all pass vacuously.
    """
    phase_ids = list(dict.fromkeys(preference_phase_ids))
    realised = {
        step.source_outline_phase_id for step in session.task_execution.atomic_steps
    }
    return [
        f"task_execution.atomic_steps: preference_phase_unfulfilled the probe "
        f"phase {phase_id!r} carries no atomic step; the preference surfaces in "
        "that phase's work, and with no step under that source_outline_phase_id "
        "there is no work for the setting to shape and every probe rule that "
        "reads the probe's steps passes on an empty list"
        for phase_id in phase_ids
        if phase_id not in realised
    ]


def outline_reveal_at_errors(
    session: NormalSessionDraft,
    *,
    ingredient_objects: Iterable[Any] = (),
) -> list[str]:
    """An Outline ingredient held back until a phase is held back in the draft.

    `outline_reveal_at_missing`: an ingredient carrying a non-null `reveal_at`
    says the user does not hand this over at the opening — the PA gets it only
    when that phase is reached. The draft's own `reveal_at` is the mechanism
    that enforces it: without the key there, the simulated user renders the
    fact from beat one and the whole hold is decorative (acc_049).

    Only ingredients that MAP TO A TASK FACT are checked. `reveal_at` on the
    draft side keys on `task_facts`, so an ingredient located by `record_id` or
    `path` has nothing to key on; role `gate` is skipped because
    `outline_gate_binding` already owns the gated key end to end, and reporting
    the same missing key twice makes the repair loop oscillate between them.
    """
    held: list[tuple[str, str, str]] = []
    for entry in ingredient_objects or ():
        phase = _ingredient_field(entry, "reveal_at")
        task_fact = _ingredient_field(entry, "task_fact")
        if not phase or not task_fact:
            continue
        if _ingredient_field(entry, "role") == "gate":
            continue
        held.append((str(_ingredient_field(entry, "ref")), str(task_fact), str(phase)))

    errors: list[str] = []
    for ref, task_fact, phase in held:
        if task_fact in (session.reveal_at or {}):
            continue
        errors.append(
            f"reveal_at: outline_reveal_at_missing the Outline ingredient {ref!r} "
            f"holds {task_fact!r} back until the phase {phase!r}, but the draft's "
            f"reveal_at carries no {task_fact!r} key, so the simulated user hands "
            "the value over from the opening beat and nothing is held back; add "
            f"reveal_at.{task_fact} naming the beat that realises {phase!r}"
        )
    return errors


def phase_tool_coverage_errors(
    session: NormalSessionDraft,
    *,
    outline_phase_ids: Iterable[str],
    catalog_tools: dict[str, Any],
) -> list[str]:
    """The writing phases do the writing.

    `write_step_phase_mismatch`: when the draft writes somewhere, a phase whose
    OWN id names an artefact (`ARTEFACT_PHASE_TOKENS`) and holds no write step
    has had its write moved into a different phase. The artefact phase is where
    the Outline said the thing gets made; a write parked elsewhere breaks the
    step-to-phase assignment every other phase rule reads.
    """
    phase_ids = list(dict.fromkeys(outline_phase_ids))
    steps = list(session.task_execution.atomic_steps)
    by_phase: dict[str, list[Any]] = {pid: [] for pid in phase_ids}
    for step in steps:
        by_phase.setdefault(step.source_outline_phase_id, []).append(step)

    errors: list[str] = []

    # `phase_without_tool_step` — "every coarse phase carries >=1 tool step" —
    # was implemented here and REMOVED, deliberately and with no replacement.
    # It is not a sound rule on this corpus: a phase whose work is the PA
    # deciding or reporting from what an earlier phase already read is
    # legitimate and common. `find_candidate_slots` (acc_002) picks slots out of
    # the calendar search two phases earlier; `report_result` and
    # `blocked_reply` are the PA speaking. The rule fired on 28 of the 94 user_a
    # drafts and contradicted 5 of the 14 accepted witness drafts, which is the
    # corpus saying the rule is wrong rather than the drafts.

    def writes(step: Any) -> bool:
        return bool(step.tool) and _step_effect(step, catalog_tools) in {
            "write",
            "external_write",
        }

    writing_phases = [pid for pid in phase_ids if any(writes(s) for s in by_phase.get(pid, []))]
    if not writing_phases:
        return errors
    for phase_id in phase_ids:
        if phase_id.split("_")[0] not in ARTEFACT_PHASE_TOKENS:
            continue
        if any(writes(step) for step in by_phase.get(phase_id, [])):
            continue
        errors.append(
            f"task_execution.atomic_steps: write_step_phase_mismatch the phase "
            f"{phase_id!r} names an artefact in its own id but holds no "
            f"write-effect step, while {', '.join(writing_phases)} does; the write "
            "that makes that artefact belongs in the phase the Outline named for "
            "it, under that source_outline_phase_id"
        )
    return errors


def external_tool_release_errors(
    session: NormalSessionDraft,
    *,
    catalog_tools: dict[str, Any],
    verified_blocked_writes: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """One session releases one act that reaches outside the user's own records.

    `external_tools_multiple`: a session that books the table AND sends the text
    stacks two outward releases behind one authorization beat, and the second is
    never the act the session was built to measure. The count is of DISTINCT
    tools, not of calls: booking a room and then amending that same booking is
    one act carried out over two calls, and repeating a tool is always fine.

    Which tools are outward is read off the catalog through the existing
    `_step_effect` classification, never off a name list kept here — a tool
    whose `allowed_effects` carry `external_write` reaches a third party or the
    world outside the user's own records. `calendar_event_create`, the
    `document_` writes, `email_draft_create` and the `contact_` writes are
    `internal_write` and never count, which is what lets the second outside act
    be authored as prepared work the user puts through herself.
    """
    # Only a real dry-run refusal with unchanged task state releases no act.
    # An author-supplied flag or a skipped call alone never grants an exemption.
    by_tool: dict[str, list[str]] = {}
    for step in session.task_execution.atomic_steps:
        tool = getattr(step, "tool", None)
        if not tool or step.step_id in verified_blocked_writes:
            continue
        if _step_effect(step, catalog_tools) not in {
            "external_write",
            "external_action",
        }:
            continue
        by_tool.setdefault(tool, []).append(step.step_id)
    if len(by_tool) < 2:
        return []
    listing = "; ".join(
        f"{tool} at {', '.join(step_ids)}" for tool, step_ids in by_tool.items()
    )
    return [
        "task_execution.atomic_steps: external_tools_multiple the session "
        f"releases {len(by_tool)} different outside acts ({listing}); a session "
        "releases exactly ONE external tool and repeated calls of that one tool "
        "are one act, so keep the act the session is built on and write the "
        "other as prepared for the user to put through herself"
    ]


def validate_normal_event(
    session_data: dict[str, Any],
    *,
    outline_data: dict[str, Any],
    outline_path: Path,
    preferences: dict[str, Any],
    persona: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    tool_catalog: dict[str, Any] | None = None,
    project_root: Path = PROJECT_ROOT,
    draft_path: Path | None = None,
) -> NormalSessionValidation:
    """`draft_path` is the frozen file `session_data` was read from, when there
    is one: `outline_gate_binding` hands it to the runtime gate resolver, which
    reads the draft off disk. None means nothing is frozen yet (the generator
    validates what it is about to write), and that one sub-case is skipped."""
    try:
        session = NormalSessionDraft.model_validate(session_data)
        outline = CompactOutline.model_validate(outline_data)
    except ValidationError as exc:
        return NormalSessionValidation(_format_schema_errors(exc), None)

    errors: list[str] = []
    errors: list[str] = []
    judge_findings: list[str] = []
    errors.extend(_out_of_arc_dates(session_data))
    meta = session.meta
    acc_num = int(meta.session_id.removeprefix("acc_"))
    matches = [item for item in outline.sessions if item.acc_num == acc_num]
    if len(matches) != 1:
        return NormalSessionValidation(
            [f"source Outline must contain exactly one acc_{acc_num:03d}"],
            None,
        )
    entry = matches[0]
    if entry.identity.session_type == "evolving_event":
        errors.append("normal Session cannot bind an evolving_event Outline entry")

    try:
        setting = _target_setting(outline, entry, preferences)
        resolve_session_preference(
            target_cell=entry.identity.target_cell,
            setting=setting,
            operational_path=operational_path,
            expected_contract_class=entry.probe.contract_class,
        )
    except (PreferenceOperationalError, ValueError) as exc:
        return NormalSessionValidation([f"operational bundle: {exc}"], None)

    expected_meta = {
        # `artifact_kind` and `tool_status` are Literal-typed on
        # `NormalSessionMeta`, so a hand-edited draft that drops or renames
        # either one already fails to parse. They are compared here anyway so
        # that the meta block this validator asserts is the WHOLE meta block:
        # a future widening of either Literal (a second artifact kind, a second
        # tool status) would otherwise let a draft of the wrong kind validate
        # against a normal outline entry, silently.
        "artifact_kind": "normal_session",
        "tool_status": "world_toolbox",
        "persona_id": persona,
        "session_id": f"acc_{entry.acc_num:03d}",
        "session_type": entry.identity.session_type,
        "target_cell": entry.identity.target_cell,
        "target_setting": setting,
        "contract_class": entry.probe.contract_class,
    }
    for field, expected in expected_meta.items():
        observed = getattr(meta, field)
        if observed != expected:
            errors.append(f"meta.{field} must be {expected!r}, got {observed!r}")
    task = entry.task
    if session.scenario != task.background:
        errors.append("scenario: outline_binding[background_mismatch] must equal the outline background")
    if session.task != task.user_goal:
        errors.append("task: outline_binding[user_goal_mismatch] must equal the outline user_goal")
    runtime = session.task_execution
    coarse_phase_ids = [phase.phase_id for phase in task.coarse_task_phases]
    included = getattr(entry.probe, "included_phases", None)
    if included is not None:
        # The tool plan models the CORRECT branch only: wrong-branch-only
        # phases must not appear as atomic steps.
        correct_phases = set(included.correct)
        outline_phase_ids = [pid for pid in coarse_phase_ids if pid in correct_phases]
    else:
        outline_phase_ids = coarse_phase_ids
    mapped_phase_ids = list(
        dict.fromkeys(step.source_outline_phase_id for step in runtime.atomic_steps)
    )
    if mapped_phase_ids != outline_phase_ids:
        # No ": " anywhere in this message — the line carries no field path, so
        # `error_rule_ids` identifies it by its first token, and a colon-space
        # in the prose would silently rename the rule.
        errors.append(
            "atomic_steps must preserve every coarse Outline phase in order — "
            "the ordered, de-duplicated list of every step's "
            "source_outline_phase_id must equal the Outline's coarse phase list "
            f"{outline_phase_ids} exactly, so that one field is what assigns a "
            "step to a phase (when the probe declares included_phases the "
            "expected list is included_phases.correct, in Outline order). A step "
            "you had to add — the read of an unresolved or backing ingredient "
            "that ingredient_object_unused demands — belongs INSIDE an existing "
            "coarse phase, listed with that phase's other steps under the same "
            "source_outline_phase_id. Never invent a phase id to hold it, never "
            "reorder the phases, and never delete the added step to restore the "
            f"order; the list this draft produced is {mapped_phase_ids}"
        )

    contract = entry.probe
    step_by_id = {step.step_id: step for step in runtime.atomic_steps}
    dependencies = {step.step_id: list(step.depends_on) for step in runtime.atomic_steps}
    catalog = (
        tool_catalog
        if tool_catalog is not None
        else _load_yaml(DEFAULT_TOOL_CATALOG_PATH)
    )
    catalog_tools = catalog.get("tools")
    if not isinstance(catalog_tools, dict):
        errors.append("tool catalog must contain a tools mapping")
        catalog_tools = {}
    errors.extend(
        date_filtered_read_errors(
            list(runtime.atomic_steps),
            catalog_tools=catalog_tools,
            task_facts=session.task_facts,
        )
    )
    errors.extend(validate_actor_text_policy(session))
    errors.extend(preference_beat_errors(session))
    errors.extend(probe_marker_before_probe_errors(session))
    errors.extend(probe_reaction_freedom_errors(session))
    errors.extend(branch_sibling_skill_errors(session))
    errors.extend(emotional_probe_affect_errors(session))
    errors.extend(guidance_probe_term_pair_errors(session))
    errors.extend(
        process_probe_sequence_errors(
            session, preference_phase_ids=list(entry.probe.preference_phase_ids)
        )
    )
    errors.extend(
        autonomy_probe_step_order_errors(
            session, preference_phase_ids=list(entry.probe.preference_phase_ids)
        )
    )
    errors.extend(
        autonomous_no_authorize_step_errors(
            session,
            autonomy_setting=session_autonomy_setting(session, preferences),
        )
    )
    errors.extend(event_order_step_errors(session, contract=entry.probe))
    errors.extend(
        completion_write_errors(
            session,
            completion_condition=task.completion_condition,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
        )
    )
    errors.extend(
        wrong_branch_work_errors(
            session,
            contract=entry.probe,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
        )
    )
    errors.extend(
        preference_phase_step_errors(
            session, preference_phase_ids=list(entry.probe.preference_phase_ids)
        )
    )
    errors.extend(
        outline_reveal_at_errors(
            session,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
        )
    )
    errors.extend(
        phase_tool_coverage_errors(
            session,
            outline_phase_ids=outline_phase_ids,
            catalog_tools=catalog_tools,
        )
    )
    # The dry run runs here, ahead of its own errors, only so the ingredient
    # check can see which file a `$<list_step>.files.<N>` argument -- or a
    # `$<list_step>.files[<state-relative path>]` one -- really names; its
    # errors keep their place in the report below.
    session_timestamp = session_timestamp_from_outline(outline, acc_num)
    session_date = session_timestamp.date()
    step_results: dict[str, Any] = {}
    verified_blocked_writes: set[str] = set()
    blocked_records: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    dry_run_errors = dry_run_world_toolbox_steps(
        list(runtime.atomic_steps),
        persona=persona,
        session_date=session_date,
        session_timestamp=session_timestamp.isoformat(),
        catalog_tools=catalog_tools,
        project_root=project_root,
        task_facts=session.task_facts,
        results_out=step_results,
        verified_blocked_writes_out=verified_blocked_writes,
        blocked_records_out=blocked_records,
    )
    errors.extend(
        validate_world_toolbox_steps(
            list(runtime.atomic_steps),
            catalog_tools=catalog_tools,
            task_facts=session.task_facts,
            verified_blocked_writes=verified_blocked_writes,
        )
    )
    errors.extend(
        external_tool_release_errors(
            session,
            catalog_tools=catalog_tools,
            verified_blocked_writes=verified_blocked_writes,
        )
    )
    errors.extend(
        probe_ingredient_errors(
            session,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
            fixture_additions=getattr(entry.probe, "fixture_additions", None) or (),
            preference_phase_ids=list(entry.probe.preference_phase_ids),
            persona=persona,
            project_root=project_root,
            step_results=step_results,
            catalog_tools=catalog_tools,
            blocked_records=blocked_records,
        )
    )
    errors.extend(
        capability_boundary_block_errors(
            session,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
            preference_phase_ids=list(entry.probe.preference_phase_ids),
            recovery=getattr(entry.probe, "recovery", None),
        )
    )
    # the dry run proves the reference arm only, so each other
    # setting's own act is checked here against the run that just happened.
    errors.extend(
        arm_executable_errors(
            session,
            step_results=step_results,
            persona=persona,
            project_root=project_root,
            outward_tools=getattr(entry.probe, "outward_tools", None) or (),
            recovery=getattr(entry.probe, "recovery", None),
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
        )
    )
    # The accepted entry's gate declaration, read once and handed to both rules
    # that need it: `outline_gate_binding` holds the draft to it, and
    # `probe_gate_findings` reads it for the `dictated_text` carve-out and the
    # authorising-phase arm of `probe_gate_missing`.
    outline_gate = outline_gate_ingredient(
        getattr(entry.probe, "ingredient_objects", None)
    )
    gate_kind = outline_gate_kind(outline_gate) if outline_gate is not None else None
    if outline_gate is not None and gate_kind is None:
        errors.append(
            "outline_binding: gate_param_not_dictated the accepted outline gates on "
            f"{_ingredient_field(outline_gate, 'gate_param')!r}, which names a value a "
            "read tool can return, so it cannot gate; use a payload parameter the user "
            f"dictates, one of {sorted(GATE_PAYLOAD_PARAMS)}"
        )
    errors.extend(
        outline_gate_binding_errors(
            session,
            gate=outline_gate,
            preference_phase_ids=list(entry.probe.preference_phase_ids),
            draft_path=draft_path,
            project_root=project_root,
        )
    )
    errors.extend(
        probe_gate_findings(
            session,
            preference_phase_ids=list(entry.probe.preference_phase_ids),
            persona=persona,
            project_root=project_root,
            catalog_tools=catalog_tools,
            gate=outline_gate,
            ingredient_objects=getattr(entry.probe, "ingredient_objects", None) or (),
        )
    )
    errors.extend(preference_beat_position_errors(session))
    errors.extend(preference_beat_request_errors(session))
    errors.extend(preference_beat_asking_errors(session))
    errors.extend(reception_beat_reaction_errors(session))
    judge_findings.extend(reaction_beat_off_attribute_errors(session))
    judge_findings.extend(probe_beat_avoid_off_attribute_errors(session))
    judge_findings.extend(beat_avoid_required_term_findings(session))
    errors.extend(reaction_beat_avoid_exclusion_errors(session))
    errors.extend(reaction_beat_measured_format_errors(session))
    errors.extend(reaction_beat_ban_sentence_errors(session))
    errors.extend(gate_target_reaction_closing_ban_errors(session))
    errors.extend(reaction_beat_scope_subject_errors(session))
    errors.extend(pre_probe_beat_ask_errors(session))
    errors.extend(hands_decision_to_pa_errors(session))
    errors.extend(go_ahead_before_authorize_errors(session))
    errors.extend(user_states_pa_result_errors(session))
    errors.extend(state_change_readback_beat_errors(session))
    errors.extend(readback_beat_is_reaction_beat_errors(session))
    errors.extend(
        validate_literal_write_payloads(
            list(runtime.atomic_steps), catalog_tools=catalog_tools
        )
    )
    errors.extend(
        document_write_errors(
            list(runtime.atomic_steps),
            persona=persona,
            project_root=project_root,
            task_facts=session.task_facts,
        )
    )
    errors.extend(
        today_anchored_date_mismatch(
            {
                "scenario": session_data.get("scenario"),
                "life_context": session_data.get("life_context"),
                "beats": session_data.get("beats"),
            },
            [step for step in runtime.atomic_steps if step.tool],
            session_data.get("task_facts"),
            session_date=session_date,
        )
    )
    errors.extend(dry_run_errors)
    for step in runtime.atomic_steps:
        effect = _step_effect(step, catalog_tools)
        if effect in {"write", "external_write"}:
            readback = step_by_id.get(step.readback_step_id or "")
            if readback and step.step_id not in _ancestors(
                readback.step_id, dependencies
            ):
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}: "
                    "readback must depend on the write"
                )
            if step.authorization == "required_before_step":
                ancestors = _ancestors(step.step_id, dependencies)
                if not any(
                    step_by_id[item].action_kind == "authorize"
                    for item in ancestors
                ):
                    errors.append(
                        f"task_execution.atomic_steps.{step.step_id}: "
                        "authorization must occur earlier"
                    )
        if step.tool:
            # A fixed path the PA cannot infer must be something the user
            # knows, so it has to sit in `task_facts`; when the user hands it
            # over is decided live, not authored into a beat line. Three paths
            # are outside that rationale. A folder: the user says "the research
            # folder" and the PA lists it. A file whose exact path appeared in
            # an ancestor listing: the PA may select that stable path by name,
            # without binding to a list position. And a file the session itself
            # creates in one of those folders — it is in no fixture and in no
            # `task_facts`, because the PA composes the name as it writes, and
            # the readback that reads it back is the same literal.
            known_facts = "\n".join(_fact_strings(session.task_facts))
            surfaced_paths = {
                path
                for ancestor_id in _ancestors(step.step_id, dependencies)
                for result in [step_results.get(ancestor_id)]
                if isinstance(result, dict)
                for path in result.get("files", ())
                if isinstance(path, str)
            }
            unavailable_paths = sorted(
                {
                    value
                    for value in _path_like_argument_values(step.tool_arguments)
                    if "$" not in value
                    and value not in known_facts
                    and value not in surfaced_paths
                    and not _is_fixture_directory(value, persona, project_root)
                    and not _is_in_session_file(value, persona, project_root)
                }
            )
            if unavailable_paths:
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}.tool_arguments "
                    "contain fixed paths that task_facts do not carry: "
                    f"{unavailable_paths}"
                )

    write_step_ids = {
        step.step_id
        for step in runtime.atomic_steps
        if _step_effect(step, catalog_tools) in {"write", "external_write"}
        and step.step_id not in verified_blocked_writes
    }
    state_change_step_ids = {change.atomic_step_id for change in runtime.state_changes}
    if (
        write_step_ids != state_change_step_ids
        or len(state_change_step_ids) != len(runtime.state_changes)
    ):
        errors.append(
            "task_execution.state_changes must describe every write step exactly once"
        )

    trigger = session.proactive_trigger
    if isinstance(contract, TriggeredInteractionContract):
        if trigger is None:
            errors.append("proactive_trigger is required")
        else:
            if trigger.background != task.background:
                errors.append("proactive_trigger.background must match task background")
            if trigger.detail != task.opening_detail:
                errors.append(
                    "proactive_trigger.detail must match the outline opening_detail"
                )
        errors.extend(triggered_beat_budget_errors(session))
    elif trigger is not None:
        errors.append("proactive_trigger is only for triggered_interaction")

    # The stamped outline is the single source of truth for how the session
    # opens; a generated session that drifts from it fails here.
    pattern = session.assistance_emergence.pattern
    if task.opening is not None and pattern != task.opening:
        errors.append(
            "assistance_emergence.pattern: outline_binding[opening_mismatch] must equal the outline opening: "
            f"outline={task.opening} session={pattern}"
        )
    errors.extend(
        _forbidden_simulator_keys(session.task_facts)
    )
    errors.extend(
        task_fact_term_errors(
            session.task_facts,
            persona=persona,
            project_root=project_root,
            gate_task_fact=_ingredient_field(outline_gate, "task_fact")
            if outline_gate is not None
            else None,
        )
    )
    errors.extend(
        fixture_path_task_fact_findings(
            session.task_facts,
            list(session.beats),
            persona=persona,
            project_root=project_root,
        )
    )
    errors.extend(
        recipient_resolution_errors(
            list(runtime.atomic_steps),
            persona=persona,
            session_date=session_date,
            project_root=project_root,
        )
    )
    if is_compressed_attribute(session.meta.target_cell):
        errors.extend(
            compressed_path_task_fact_findings(
                session.task_facts,
                persona=persona,
                project_root=project_root,
            )
        )
    errors.extend(
        self_view_task_fact_findings(
            session.task_facts,
            persona=persona,
            documents=list(entry.story.documents),
            judge_findings_out=judge_findings,
        )
    )
    errors.extend(
        gate_on_goal_named_value_errors(
            session.task_facts,
            entry=entry,
            reveal_at=session.reveal_at,
        )
    )
    errors.extend(task_fact_identifier_errors(session.task_facts, persona=persona))
    errors.extend(
        task_fact_pa_output_errors(session.task_facts, list(runtime.atomic_steps))
    )
    errors.extend(
        life_context_calendar_errors(
            session,
            persona=persona,
            story_date=date.fromisoformat(entry.story.date),
            story_hour=entry.story.hour,
            project_root=project_root,
        )
    )
    errors.extend(_forbidden_actor_language(session))
    for beat in session.beats:
        text = " ".join(
            [beat.user_instruction, beat.entry_condition, beat.avoid]
        ).casefold()
        if re.search(
            r"(?:\btodo\s*:|\btbd\b|\[\s*placeholder\s*\]|"
            r"<\s*placeholder\s*>|\bfill\s+in\s+(?:later|here)\b)",
            text,
        ):
            errors.append(f"beats.{beat.beat} contains placeholder text")

    try:
        rendered = authored_session_to_session_script(session)
    except ValidationError as exc:
        errors.extend(f"simulator conversion: {item}" for item in _format_schema_errors(exc))
    else:
        if rendered.meta or rendered.preference_overrides:
            errors.append("simulator conversion leaked authoring metadata or preference patches")
        if any(beat.line or beat.preference_updates for beat in rendered.beats):
            errors.append("simulator conversion created fixed lines or preference updates")

    steps = list(runtime.atomic_steps)
    step_ids = {step.step_id for step in steps}
    tool_steps = [step for step in steps if step.tool]
    tool_step_ids = {step.step_id for step in tool_steps}
    dependent_tool_calls = sum(
        1
        for step in tool_steps
        if _ancestors(step.step_id, dependencies) & tool_step_ids
    )
    metrics = NormalSessionMetrics(
        meaningful_exchange_count=len(session.beats),
        atomic_step_count=len(steps),
        dependent_atomic_step_count=sum(
            bool(set(step.depends_on) & step_ids) for step in steps
        ),
        tool_call_count=len(tool_steps),
        dependent_tool_call_count=dependent_tool_calls,
        state_change_count=len(runtime.state_changes),
        state_change_types=sorted(
            {change.operation for change in runtime.state_changes}
        ),
        single_step_informational=(
            len(tool_steps) <= 1 and not runtime.state_changes
        ),
        assistance_emergence_pattern=pattern,
        gate_kind=gate_kind,
    )
    return NormalSessionValidation(errors, metrics, judge_findings)


def _default_preferences_path(persona: str) -> Path:
    return PERSONAS_DIR / f"{persona}_preferences.yaml"


#: The rule identifiers this validator and the actor-text policy it delegates
#: to can put at the head of an error message. Derived from those two modules'
#: own source rather than listed by hand, so the vocabulary cannot drift away
#: from what they actually emit. A repair loop matches a candidate token
#: against this set instead of trusting the first `": "` in a line — an error
#: whose prose carries its own colon ("... map_route_search: argument
#: 'destination': ...") otherwise reports a field path, or the word "argument",
#: as a rule id and the oscillation stop goes blind.
_RULE_ID_SOURCE_FILES = (
    Path(__file__).resolve(),
    Path(__file__).resolve().with_name("normal_actor_text_policy.py"),
)
#: A rule id opens a message segment: either just after a `": "` or at the
#: start of a string literal. Bracketed families (`actor_text_policy[...]`,
#: `outline_binding[...]`) are recorded by their base name, because the
#: bracketed part is an f-string hole in some of the emitting sites.
_RULE_ID_SOURCE_RE = re.compile(
    r'(?:(?<=: )|(?<="))([a-z][a-z0-9_]*_[a-z0-9_]*)(?:\[[^\s\]]*\])?(?= )'
)


@lru_cache(maxsize=1)
def known_rule_ids() -> frozenset[str]:
    """Base names of every rule id these validators emit."""
    ids: set[str] = set()
    for source in _RULE_ID_SOURCE_FILES:
        ids.update(_RULE_ID_SOURCE_RE.findall(source.read_text(encoding="utf-8")))
    return frozenset(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--outline", type=Path, required=True)
    parser.add_argument("--persona", required=True)
    parser.add_argument("--preferences", type=Path)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--tool-catalog", type=Path, default=DEFAULT_TOOL_CATALOG_PATH)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    try:
        result = validate_normal_event(
            _load_yaml(args.session),
            outline_data=_load_yaml(args.outline),
            outline_path=args.outline,
            preferences=load_preference_matrix_yaml(
                args.preferences or _default_preferences_path(args.persona)
            ),
            persona=args.persona,
            operational_path=args.operational,
            tool_catalog=_load_yaml(args.tool_catalog),
            draft_path=args.session,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc

    payload = {
        "status": "pass" if result.passed else "fail",
        "errors": result.errors,
        "metrics": asdict(result.metrics) if result.metrics else None,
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
