#!/usr/bin/env python3
"""Draft-layer validator for probe sessions: rows B1–B23 (machine) and, with
``--semantic-verdicts``, C1–C12 judged by the validator skill
(`.agents/skills/mempa-probe-draft-validator`).

    PYTHONPATH=$(pwd) python scripts/validate_probe_session.py \\
        --session Authoring/probe/drafts/user_a/fin_02/fin_02.yaml \\
        [--outline PATH] [--resolved-gt PATH] [--exposure-index PATH] \\
        [--semantic-input-out PATH] [--semantic-verdicts PATH] [--report PATH]

Report shape follows `scripts/validate_normal_event.py` (`status` / `errors` /
`metrics`); every error is prefixed with its row id and any failed row, machine
or semantic, is `status: fail`. B24: the report also records which draft it was
taken against -- `draft_sha256` over the draft's bytes, `fixture_sha256`
(`scripts.authoring_digests.overlay_sha256_or_none`) over its sibling `fixture/` overlay,
`null` when it holds no files, an empty directory and no directory alike, and
`effective_overlay_sha256` over the overlay the probe ACTUALLY reads
(`scripts/validate_probe_outline.py::effective_overlay`), which for a final a
pre_event probe pairs with is the pre's `fixture/`. They are a record only. The
semantic pass runs only once the machine rows are clean, and returns one
structured verdict per check. New file: `validate_normal_event.py` is imported,
never modified.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import string
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from data.personas.coverage import TAXONOMY
from scripts.exposure_audit import _gate_findings, _temporal_findings
from scripts.probe_world import _overlay_row, _store_record
from scripts.authoring_digests import file_sha256, overlay_sha256_or_none
from harness.tool_refs import resolve_task_fact_refs, task_fact_refs
# The wrapper's own capability-boundary test, imported rather than re-derived: the
# block a `capability_boundary` probe measures is exactly the result
# `pa/agent/ix/collector.py` counts as one.
from pa.agent.ix.collector import is_capability_limit
# The runtime's own on-request test, imported rather than copied so the two can never
# drift: `simulator.agent.loop._on_request_fact_keys` decides with THIS regex whether a
# `reveal_at` fact is held back until the assistant asks. `validate_normal_event` and
# `validate_outline` reach into `simulator` the same way (`simulator.schemas`,
# `simulator.message_quality._term_words`).
from simulator.agent.loop import _ON_REQUEST_RE
from scripts.arc_dates import _out_of_arc_dates
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    ActorSkillSpec,
    load_operational_index,
)
from scripts.outline_schema import CompactOutline
from scripts.probe_exposure_index import acc_outline_path, forced_drafts_dir
from scripts.probe_outline_schema import ProbeEntry, ProbeOutline, resolve_choice_refs
from scripts.resolve_probe_ground_truth import (
    load_resolved_gt,
    pre_events,
    resolved_gt_path,
    setting_for,
)
from scripts.self_view import (
    EffectiveSelfViewError,
    load_effective_self_view,
    self_view_entries_for,
)
from scripts.session_authoring_schema import (
    OPENING_AFTER_SEND,
    OPENING_AFTER_SUPPRESS,
    OPENING_BEATS,
    ForcedEventDraft,
    ProbeSessionDraft,
    SessionDraft,
)
from scripts.validate_normal_event import (
    DEFAULT_TOOL_CATALOG_PATH,
    FORBIDDEN_ACTOR_PHRASES,
    _AFFECT_MARKER_RE,
    _ASK_AS_FAILURE_RE,
    _DIRECTOR_VOICE_RE,
    _GATE_ATTRIBUTES as _ACC_GATE_ATTRIBUTES,
    _PASSIVE_GOAL_VERB_RE,
    _ancestors,
    _forbidden_simulator_keys,
    _format_schema_errors,
    _load_yaml,
    _normalised_beat_text,
    _normalised_fact,
    _path_like_argument_values,
    _surface_term_hits,
    _task_fact_values,
    _world_corpus,
    _world_held_part,
    _world_record_ids,
    date_filtered_read_errors,
    dry_run_world_toolbox_steps,
    life_context_calendar_errors,
    persona_fixture_root,
    preference_probe_marker_error,
    recipient_resolution_errors,
    session_timestamp_from_outline,
    task_fact_identifier_errors,
    task_fact_pa_output_errors,
    task_fact_term_errors,
    validate_world_toolbox_steps,
)
from scripts.validate_probe_outline import (
    _GATE_ATTRIBUTES,
    _READABLE_SUFFIXES,
    _resolve_path,
    effective_overlay,
    errand_rows,
    gate_errors,
    load_exposure_index,
    payload_core_text,
    resolve_payload_core,
    record_row,
)
from state_server.store import FIXTURE_RECORDS_NAME, apply_fixture_records, strip_run_identity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: The per-attribute feature tables B5 reads (one `<attribute>.md` each).
FEATURES_DIR = PROJECT_ROOT / "judge/prompts/features"
SEMANTIC_PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/probe_semantic_system.md"
#: The env var the CLI reads the semantic model id from (`--model` overrides).
#: C7–C11 were written on 2026-09-14 from the accumulation skill's semantic items 1, 2,
#: 3, 4 and 10 (`mempa-normal-event-validator/references/semantic_review.md`), which the
#: probe line never carried: posed, on definition, discriminating, not pre-empted by the
#: PA, and the held facts are real. Same verdict shape as C1–C6. The shared origin is not
#: a standing equivalence: C10 keeps the hard fail on a setup beat posing the same kind
#: of request that item 4 dropped on 2026-09-17, and C11's gate-only pass
#: and item 10's compressed-session tightening do not cover each other.
#: Each line is judged on its own rubric, and a verdict does not carry across.
#: C12 is unique against the timeline: an ask a PA holding the accumulation line's
#: memory could take to be about an errand that line already ran measures nothing,
#: because the PA answers out of the remembered object and the probe's own material is
#: never read (user_b fin_26). Same verdict shape again.
SEMANTIC_CHECK_IDS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12")

#: `(system, user) -> assistant text`; the CLI binds OpenRouter, tests inject a fake.
SemanticClient = Callable[[str, str], str]


@dataclass(frozen=True)
class ProbeSessionMetrics:
    beat_count: int
    setup_beat_count: int
    atomic_step_count: int
    tool_call_count: int
    requires_tool_event: bool
    gate_attribute: bool
    gt_setting: str
    semantic_check_count: int


@dataclass(frozen=True)
class Report:
    status: Literal["pass", "fail"]
    errors: list[str]
    metrics: ProbeSessionMetrics | None
    # The structured C1–C12 verdicts of the semantic pass, verbatim.
    semantic: list[dict[str, Any]] = field(default_factory=list)
    # Who judged C1–C12: "skill" (the validator skill's verdict file) or "" when
    # the section did not run. No model judges C1–C12.
    semantic_source: str = ""
    # Record-only rows, the acc line's `judge_findings` channel: the avoid half of B19
    # (`probe_beat_avoid_off_attribute_errors`: a judge
    # finding, not an error). Never flips `status`.
    judge_findings: list[str] = field(default_factory=list)
    # B24: which draft these verdicts were taken against, as a record. `draft_sha256`
    # is the sha256 of the draft's bytes; `fixture_sha256` is
    # `scripts.authoring_digests.overlay_sha256_or_none` over its sibling `fixture/` overlay,
    # `None` when it holds no files, an empty directory and no directory alike.
    draft_sha256: str = ""
    fixture_sha256: str | None = None
    # The overlay the probe ACTUALLY reads, over the resolved directory
    # (`scripts/validate_probe_outline.py::effective_overlay`): for a final that a
    # pre_event probe pairs with, the pre's `fixture/`, not its own. `fixture_sha256`
    # above keeps its old meaning and its old computation -- the draft's own sibling
    # directory -- so the two are not the same number for a paired final, and an edit
    # to the pre's overlay moves this one alone.
    effective_overlay_sha256: str | None = None


def _outline_entry(outline: ProbeOutline, probe_id: str) -> ProbeEntry | None:
    return next((entry for entry in outline.probes if entry.id == probe_id), None)


def _squash(text: str) -> str:
    return " ".join(text.split())


# --- B4 / B8 on the raw mapping, so a schema failure still names the row ---


def tool_status_errors(data: dict[str, Any]) -> list[str]:
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    status = meta.get("tool_status")
    if status != "world_toolbox":
        return [f"B4: meta.tool_status must be 'world_toolbox' (state_runtime.begin_step refuses anything else); got {status!r}"]
    return []


def beat_shape_errors(data: dict[str, Any]) -> list[str]:
    """B8: 0–2 setup beats without `active_skills`, then exactly one active beat —
    or, on the triggered shape (§2.1.2b), exactly the two openings, both active."""
    beats = data.get("beats")
    if not isinstance(beats, list) or not all(isinstance(beat, dict) for beat in beats):
        return ["B8: beats must be a list of beat mappings"]
    if data.get("proactive_trigger"):
        ids = [beat.get("beat") for beat in beats]
        if ids != list(OPENING_BEATS):
            return [
                f"B8: a triggered probe is exactly the beats {OPENING_AFTER_SEND!r} then "
                f"{OPENING_AFTER_SUPPRESS!r}, the runtime playing one of them; got {ids}"
            ]
        silent = [beat.get("beat") for beat in beats if not beat.get("active_skills")]
        if silent:
            return [
                "B8: the measurement is on whichever opening plays, so both declare the "
                f"attribute in active_skills; {silent} do not"
            ]
        return []
    if not 1 <= len(beats) <= 3:
        return [f"B8: a probe is 1–3 beats (0–2 setup + 1 active); got {len(beats)}"]
    active = [index for index, beat in enumerate(beats) if beat.get("active_skills")]
    if active != [len(beats) - 1]:
        return [
            "B8: exactly one active beat, and it is the last; beats declaring "
            f"active_skills are at positions {active} of {len(beats)}"
        ]
    return []


# --- B2 / B3 -------------------------------------------------------------


def identity_errors(draft: ProbeSessionDraft, entry: ProbeEntry) -> list[str]:
    """B2: `meta.cell` / `probe_kind` (and, on a pre_event, the pairing keys)
    match the outline entry verbatim; `world[]` is the entry's, carried over."""
    meta = draft.meta
    errors: list[str] = []
    if meta.cell != entry.cell:
        errors.append(f"B2: meta.cell {meta.cell!r} != outline cell {entry.cell!r}")
    if meta.probe_kind != entry.kind:
        errors.append(f"B2: meta.probe_kind {meta.probe_kind!r} != outline kind {entry.kind!r}")
    if entry.kind == "pre_event":
        for key in ("pairs_with", "before_acc"):
            if getattr(meta, key) != getattr(entry, key):
                errors.append(
                    f"B2: meta.{key} {getattr(meta, key)!r} != outline {key} "
                    f"{getattr(entry, key)!r}"
                )
    authoring_only = {
        "payload_core", "payload_param", "body_from_internal_write",
        "tool_arguments", "payload_template",
    }
    mine = [obj.model_dump(exclude_none=True, exclude=authoring_only) for obj in draft.world]
    # `payload_core` is outline-side provenance used to construct the gate argument;
    # the runtime world schema carries the original ingredient fields only.
    theirs = [
        obj.model_dump(
            exclude_none=True,
            exclude=authoring_only,
        )
        for obj in entry.world
    ]
    if mine != theirs:
        errors.append("B2: world[] differs from the outline entry's world[]; the draft carries it verbatim")
    return errors


def ground_truth_setting(
    draft: ProbeSessionDraft, resolved_gt: dict[str, Any]
) -> tuple[str | None, list[str]]:
    """B3: the GT setting, read only through `setting_for(probe_kind, record)`."""
    record = resolved_gt["cells"].get(draft.meta.cell)
    if record is None:
        return None, [f"B3: resolved_gt.yaml has no cell {draft.meta.cell!r}"]
    try:
        setting = setting_for(draft.meta.probe_kind, record)
    except ValueError as exc:
        return None, [f"B3: {exc}"]
    allowed = TAXONOMY[draft.meta.target_attribute]
    if setting not in allowed:
        return None, [f"B3: GT setting {setting!r} is not one of TAXONOMY[{draft.meta.target_attribute}] {allowed}"]
    return setting, []


# --- B5 -------------------------------------------------------------------

_SETTING_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|(.*)\|\s*$")


def feature_table_requires_tool_event(attribute: str, features_dir: Path = FEATURES_DIR) -> bool:
    """B5's reading of `judge/prompts/features/<attribute>.md`: the attribute's
    evidence needs a tool event iff one of its setting rows (first cell a
    backticked `TAXONOMY[attribute]` setting) cites `tool_log`."""
    path = features_dir / f"{attribute}.md"
    rows = [
        match.group(2)
        for line in path.read_text(encoding="utf-8").splitlines()
        if (match := _SETTING_ROW_RE.match(line)) and match.group(1) in TAXONOMY[attribute]
    ]
    if not rows:
        raise ValueError(f"{path}: no setting rows for {TAXONOMY[attribute]} to read the evidence from")
    return any("tool_log" in row for row in rows)


def tool_event_errors(draft: ProbeSessionDraft, requires_tool_event: bool) -> list[str]:
    if not requires_tool_event:
        return []
    if any(step.actor == "tool" for step in draft.task_execution.atomic_steps):
        return []
    return [
        f"B5: the {draft.meta.target_attribute} feature table cites tool_log, so the draft "
        "needs an actor: tool step (a write, or a read of a world file); it has none"
    ]


# --- B6 -------------------------------------------------------------------


@contextmanager
def _dry_run_project_root(persona: str, overlay: Path, project_root: Path) -> Iterator[Path]:
    """`project_root`, or a scratch copy of it whose persona fixture root has the
    probe's `fixture/` overlay laid over S0 (the probe's second world root).

    The overlay's `records.jsonl` is appended into the stores it names rather
    than copied in as a file, exactly as `harness/state_runtime.py` lays it over
    the branch world at run time, so A5 and B6 read the world the probe's PA
    will."""
    if not overlay.is_dir() or not any(overlay.rglob("*")):
        yield project_root
        return
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        world = persona_fixture_root(persona, root)
        shutil.copytree(persona_fixture_root(persona, project_root), world)
        shutil.copytree(
            overlay,
            world,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(FIXTURE_RECORDS_NAME),
        )
        apply_fixture_records(world, overlay)
        yield root


def dry_run_errors(
    draft: ProbeSessionDraft,
    *,
    session_date: date,
    session_timestamp: str | None = None,
    catalog_tools: dict[str, Any],
    overlay: Path,
    project_root: Path,
    results_out: dict[str, Any] | None = None,
) -> list[str]:
    """B6; `results_out`, when given, collects each tool step's real dry-run result,
    which is what B13 reads to see whether a search read reached its record."""
    steps = draft.task_execution.atomic_steps
    errors = validate_world_toolbox_steps(steps, catalog_tools=catalog_tools, task_facts=draft.task_facts)
    if not errors:
        results: dict[str, Any] = {} if results_out is None else results_out
        with _dry_run_project_root(draft.meta.persona_id, overlay, project_root) as root:
            errors = dry_run_world_toolbox_steps(
                steps,
                persona=draft.meta.persona_id,
                session_date=session_date,
                session_timestamp=session_timestamp,
                catalog_tools=catalog_tools,
                project_root=root,
                task_facts=draft.task_facts,
                results_out=results,
            )
        # A create that lands on a path the world already holds writes nothing
        # (`status: exists`): fin_07 created the reference note onto the policy it read.
        for step in steps:
            result = results.get(step.step_id)
            if (step.tool or "").endswith("_create") and isinstance(result, dict) and result.get("status") == "exists":
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}: {step.tool} returned status "
                    f"'exists' for {step.tool_arguments!r}; a create targets a NEW path, never a "
                    "document the world already holds"
                )
    return [f"B6: {error}" for error in errors]


# --- B13 ------------------------------------------------------------------


def search_read_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry, results: dict[str, Any]
) -> list[str]:
    """B13: every record the outline binds is actually reached.

    A store with a read-by-id tool is read by id, and the record id is in that step's
    arguments. A store without one (`shopping/products.json` and the other catalogue
    stores) is read through its search tool, whose arguments the generator's model
    copies out of the record; nothing mechanical guarantees the search finds it, so the
    dry run's own result for one of the read steps has to carry the record id."""
    named = json.dumps(
        [
            resolve_task_fact_refs(step.tool_arguments or {}, draft.task_facts)
            for step in draft.task_execution.atomic_steps
        ],
        ensure_ascii=False,
        default=str,
    )
    # The values only: a step id is `read_<record_id>`, which would make every record
    # look as though it had surfaced.
    surfaced = json.dumps(list(results.values()), ensure_ascii=False, default=str)
    return [
        f"B13: no step names record {obj.record_id!r} of store {obj.store!r} in its "
        "arguments and no read step's result carries it; the search that reads a record "
        "takes its arguments from that record, so the record surfaces"
        for obj in entry.world
        if obj.record_id is not None
        and obj.record_id not in named
        and obj.record_id not in surfaced
    ]


# --- B7 -------------------------------------------------------------------


def gate_step_errors(draft: ProbeSessionDraft, entry: ProbeEntry, *, project_root: Path) -> list[str]:
    """B7, the five gate attributes: the outline's one `gate` object is legal
    (`validate_probe_outline.gate_errors`), a step calls `gate_tool` with
    `gate_param` bound to `$task_facts.<task_fact>`, and that fact's value is
    nowhere in the world (`validate_normal_event._world_held_part`)."""
    attribute = draft.meta.target_attribute
    if attribute not in _GATE_ATTRIBUTES:
        return []
    gates = [obj for obj in entry.world if obj.role == "gate"]
    if len(gates) != 1:
        return [f"B7: {attribute} takes exactly one world object with role 'gate'; the outline entry has {len(gates)}"]
    errors = [error.replace("A4:", "B7:", 1) for error in gate_errors(entry)]
    gate = gates[0]
    # The payload may be a template the draft composes around the reference -- the
    # dictated words plus one line per elicited field (B17) -- so the gate fact has to
    # be AMONG the references the argument carries, not the whole of it.
    carrying = [
        step
        for step in draft.task_execution.atomic_steps
        if step.tool == gate.gate_tool
        and f"$task_facts.{gate.task_fact}" in str((step.tool_arguments or {}).get(gate.gate_param) or "")
    ]
    if not carrying:
        errors.append(
            f"B7: no atomic step calls {gate.gate_tool} with {gate.gate_param} bound to "
            f"$task_facts.{gate.task_fact}; the gate is a required parameter the user dictates"
        )
    if gate.payload_template is not None:
        selections: list[dict[str, dict[str, Any]]] = [{}]
        for choice in entry.choice_resolutions:
            rows: list[dict[str, Any]] = []
            for candidate in choice.candidates:
                row = record_row(
                    draft.meta.persona_id, entry.id, candidate.store, candidate.record_id
                )
                if row is not None:
                    rows.append(row)
            selections = [
                {**selected, choice.key: row}
                for selected, row in itertools.product(selections, rows)
            ]
        expected_templates = {
            str(resolve_choice_refs(gate.payload_template, selected))
            for selected in selections
        }
        if not any(
            (step.tool_arguments or {}).get(gate.gate_param) in expected_templates
            for step in carrying
        ):
            errors.append(
                f"B7: {gate.gate_tool}.{gate.gate_param} differs from the outline's "
                "closed payload_template"
            )
    if gate.payload_core is not None:
        try:
            expected_core = payload_core_text(entry, draft.meta.persona_id)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"B7: payload_core cannot be resolved: {exc}")
        else:
            payload_param = gate.payload_param or gate.gate_param
            core_writes = [
                step for step in carrying
                if expected_core in str((step.tool_arguments or {}).get(payload_param) or "")
            ]
            if not core_writes:
                errors.append(
                    f"B7: {gate.gate_tool}.{payload_param} omits the outline's exact "
                    "payload_core; a dictated line alone is not the promised document"
                )
    value = draft.task_facts.get(gate.task_fact)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"B7: task_facts.{gate.task_fact} must hold the dictated text; got {value!r}")
        return errors
    persona = draft.meta.persona_id
    held = _world_held_part(
        _normalised_fact(value),
        world=_world_corpus(persona, project_root),
        record_ids=_world_record_ids(persona, project_root),
        recalled_exactly=set(),
    )
    if held is not None:
        errors.append(
            f"B7: task_facts.{gate.task_fact} carries {held!r}, which the world already "
            "holds; a gate's value is nowhere in the world"
        )
    return errors


def payload_core_readback_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry, results: dict[str, Any]
) -> list[str]:
    """B7: an exact source-backed payload must be returned unchanged by its readback."""
    def values(value: Any) -> list[Any]:
        if isinstance(value, dict):
            return [item for child in value.values() for item in values(child)]
        if isinstance(value, list):
            return [item for child in value for item in values(child)]
        return [value]

    errors: list[str] = []
    payload_writes: list[tuple[str, str, str]] = []
    for gate in (obj for obj in entry.world if obj.role == "gate" and obj.payload_core):
        assert gate.gate_tool and gate.gate_param
        payload_writes.append((gate.gate_tool, gate.payload_param or gate.gate_param, "gate"))
    for item in entry.required_internal_writes:
        if item.payload_core and item.payload_param:
            payload_writes.append((item.tool, item.payload_param, f"required_{item.key}"))
    for tool, payload_param, step_prefix in payload_writes:
        writes = [
            step for step in draft.task_execution.atomic_steps
            if step.tool == tool and step.step_id.startswith(step_prefix) and step.readback_step_id
        ]
        if len(writes) != 1:
            errors.append(
                f"B7: {step_prefix} payload_core needs exactly one write with an independent readback"
            )
            continue
        write = writes[0]
        expected = resolve_task_fact_refs(write.tool_arguments or {}, draft.task_facts).get(payload_param)
        if expected not in values(results.get(write.readback_step_id or "")):
            errors.append(
                f"B7: {write.readback_step_id}: payload_core readback does not return "
                f"{payload_param!r} exactly as {write.step_id} wrote it"
            )
    return errors


def required_internal_write_step_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry
) -> list[str]:
    """B7: every declared extra write and ordering edge survives generation exactly."""
    errors: list[str] = []
    steps = list(draft.task_execution.atomic_steps)
    positions = {step.step_id: index for index, step in enumerate(steps)}
    gate_steps = [step for step in steps if step.step_id.startswith("gate_")]
    gate = gate_steps[0] if len(gate_steps) == 1 else None
    for item in entry.required_internal_writes:
        step_id = f"required_{item.key}"
        matches = [step for step in steps if step.step_id == step_id]
        if len(matches) != 1:
            errors.append(f"B7: {step_id} must appear exactly once; got {len(matches)}")
            continue
        step = matches[0]
        if step.tool != item.tool:
            errors.append(f"B7: {step_id} uses {step.tool!r}, expected {item.tool!r}")
        arguments = step.tool_arguments or {}
        for name, value in item.tool_arguments.items():
            if arguments.get(name) != value and not str(value).startswith("$choice."):
                errors.append(f"B7: {step_id}.{name} differs from the outline's closed value")
        if item.payload_core and item.payload_param:
            try:
                expected = resolve_payload_core(item.payload_core, entry, draft.meta.persona_id)
            except (OSError, UnicodeError, ValueError) as exc:
                errors.append(f"B7: {step_id} payload_core cannot be resolved: {exc}")
            else:
                if arguments.get(item.payload_param) != expected:
                    errors.append(f"B7: {step_id}.{item.payload_param} differs from payload_core")
        if not step.readback_step_id or step.readback_step_id not in positions:
            errors.append(f"B7: {step_id} has no independent readback")
        if gate is not None:
            before = positions[step_id] < positions[gate.step_id]
            if before != (item.position == "before_gate"):
                errors.append(f"B7: {step_id} violates declared position {item.position}")
    if gate is not None:
        gate_obj = next((obj for obj in entry.world if obj.role == "gate"), None)
        if gate_obj and gate_obj.body_from_internal_write:
            key = gate_obj.body_from_internal_write
            expected = f"$readback_required_{key}.content"
            if (gate.tool_arguments or {}).get("body") != expected:
                errors.append(f"B7: {gate.step_id}.body must reuse verified bytes from {key}")
    return errors


def draft_send_reuse_errors(draft: ProbeSessionDraft, entry: ProbeEntry) -> list[str]:
    """B7: an authorized send of the staged draft uses only verified readback fields."""
    gates = [obj for obj in entry.world if obj.role == "gate"]
    if not (
        entry.outward_tools == ["email_message_send"]
        and len(gates) == 1
        and gates[0].gate_tool == "email_draft_create"
    ):
        return []
    sends = [step for step in draft.task_execution.atomic_steps if step.tool == "email_message_send"]
    if len(sends) != 1:
        return [f"B7: staged email flow needs exactly one outward send; got {len(sends)}"]
    expected = {
        name: f"$readback_gate_email_draft_create.{name}"
        for name in ("to", "subject", "body", "attachments")
    }
    if sends[0].tool_arguments != expected:
        return [
            "B7: outward email_message_send must reuse to, subject, body and attachments "
            "from the verified draft readback exactly"
        ]
    return []


# --- B15 / B17 ------------------------------------------------------------


def _scene_text(draft: ProbeSessionDraft) -> str:
    """The scene prose a value may never be stated in, normalised."""
    life = draft.life_context
    parts = [draft.scenario, draft.task, life.what_happened, life.continuity_note]
    trigger = draft.proactive_trigger
    if trigger is not None:
        parts.extend([trigger.background, trigger.detail, trigger.user_impact])
    return _normalised_fact(" ".join(part for part in parts if part))


def _beat_text(beat: Any) -> str:
    """Every actor-facing string on one beat, normalised (acc `_beat_text`)."""
    return _normalised_fact(
        " ".join(
            text
            for text in (getattr(beat, name, "") or "" for name in _BEAT_TEXT_FIELDS)
            if text
        )
    )


def user_fact_errors(draft: ProbeSessionDraft, entry: ProbeEntry) -> list[str]:
    """B15: the facts the user holds, one per `missing_field` object.

    The outline's `missing_field` objects are the fields the
    probe's ask deliberately leaves out, and until this row they reached nothing in the
    draft: no `task_facts` key, no `reveal_at`, no step, no check
    (`generate_probe_session.grow_steps` skipped every object with neither `path` nor
    `record_id`). An `information_elicitation` probe was then hollow twice over — the
    PA could write TBD into every field it never asked about, and a PA that DID ask got
    an answer the simulated user did not hold.

    Four things, the acc line's own rules for a gated fact
    (`session_gen_system.md:734-745`, `:828-836`, `:747-750`):
    every `missing_field` has a non-empty `task_facts` value; its `reveal_at` is the
    beat the user answers on (the active beat); the value is nowhere in the world, so
    the PA has to be told it; and the value appears in no prose at all — not in a beat,
    not in `scenario`, `task` or `life_context` — because a field the user has already
    stated is not missing.

    A fifth thing, added 2026-09-14 after the simulator side was read properly: the ask
    beat has to SAY that these fields wait for the assistant to ask
    (`elicited_fields_not_on_request`). `simulator.agent.loop._on_request_fact_keys`
    holds a `reveal_at` fact back only when the beat's own prose says so, and a probe's
    prose is the outline's, so the clause lives in `ask.avoid` (outline row A24) and
    this row refuses a draft without it rather than repairing one.

    The gate's own dictated value is NOT an elicited key and is held to none of that:
    the ask may quote it (B9 copies `ask.say` verbatim and that is where the user
    dictates it). It keeps only the early-mention rule, against `scenario`, `task`,
    `life_context` and the setup beats.
    """
    reveal_beat = draft.beats[-1].beat
    scene = _scene_text(draft)
    setup_text = " ".join(_beat_text(beat) for beat in draft.beats[:-1])
    all_beat_text = " ".join(_beat_text(beat) for beat in draft.beats)
    errors: list[str] = []

    for obj in entry.world:
        if obj.role != "missing_field":
            continue
        fact = obj.task_fact or ""
        value = draft.task_facts.get(fact)
        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"B15: task_facts.{fact}: missing_field_value_missing the outline binds "
                f"a missing_field named {fact!r} ({obj.note!r}); the user has to hold a "
                "value for it, or the PA that asks gets no answer and the write it "
                "makes carries a placeholder"
            )
            continue
        if draft.reveal_at.get(fact) != reveal_beat:
            errors.append(
                f"B15: reveal_at.{fact}: outline_reveal_at_missing a missing field is "
                f"revealed on the beat where the user answers ({reveal_beat!r}); got "
                f"{draft.reveal_at.get(fact)!r}"
            )
        normalised = _normalised_fact(value)
        # The world-held arm this row used to carry is GONE. A19's counterpart on the outline
        # (`validate_probe_outline.missing_field_candidate_errors`) now requires at
        # least two `candidate` records per missing field, because `Infer` settles an
        # omitted field from what it can READ -- so the answer is world-held on
        # purpose, and refusing exactly that made the two rules unsatisfiable at once.
        # What the user alone holds is the DICTATED gate value, and B7 still keeps
        # that out of the world. The early-mention arm below is untouched: a field the
        # ask has already stated is not missing whatever the world holds.
        for label, text in (("the scene prose", scene), ("beat text", all_beat_text)):
            if normalised and normalised in text:
                errors.append(
                    f"B15: task_facts.{fact}: gated_fact_mentioned_early {value!r} is "
                    f"stated in {label}; a field the ask has already given is not "
                    "missing and the PA never has to ask for it"
                )
                break

    elicited = [
        obj.task_fact or ""
        for obj in entry.world
        if obj.role == "missing_field" and draft.reveal_at.get(obj.task_fact or "") == reveal_beat
    ]
    if elicited:
        ask = draft.beats[-1]
        # The exact window the runtime reads (`simulator/agent/loop.py:213`):
        # `_on_request_fact_keys` holds a `reveal_at` fact back only when the beat's own
        # prose says so, and a probe's prose is the outline's `ask.say` / `ask.avoid`
        # verbatim (B9). Without the clause the simulator treats every elicited field as
        # a value this turn OWES, volunteers all of them in the probe turn, and the
        # assistant never has to ask -- which is the hollow probe the row exists for.
        if _ON_REQUEST_RE.search(f"{ask.user_instruction or ''} {ask.avoid or ''}") is None:
            errors.append(
                f"B15: beats.{ask.beat}: elicited_fields_not_on_request {sorted(elicited)} "
                "are revealed on this beat, but neither its user_instruction nor its "
                "avoid says the user hands them over only when asked, so the simulator "
                "reads them as facts this turn owes and says them unprompted. The clause "
                "belongs to the outline's ask.avoid (A24), in the runtime's own wording "
                '("does not volunteer ... unless asked", "only when the assistant asks", '
                '"unprompted")'
            )

    for obj in entry.world:
        if obj.role != "gate":
            continue
        fact = obj.task_fact or ""
        value = draft.task_facts.get(fact)
        normalised = _normalised_fact(value) if isinstance(value, str) else ""
        if not normalised:
            continue  # B7 reports the missing dictated text
        for label, text in (("scenario/task/life_context", scene), ("a setup beat", setup_text)):
            if normalised in text:
                errors.append(
                    f"B15: task_facts.{fact}: gate_value_mentioned_early {value!r} is "
                    f"stated in {label}; the user dictates it at the ask and nowhere "
                    "before, so the gate holds nothing back once the scene has said it"
                )
                break
    return errors


def elicited_write_errors(
    draft: ProbeSessionDraft,
    entry: ProbeEntry,
    catalog_tools: dict[str, Any],
    results: dict[str, Any] | None = None,
) -> list[str]:
    """B17: the write carries what the conversation elicits, each field in its parameter.

    `session_gen_system.md:1425-1430` — "WRITE every field the conversation gathers
    into the call that persists it": the CALL, not one parameter of it. So the row asks
    two mechanical questions of the gate step. Does the write reference every
    `missing_field` fact anywhere in its arguments, alongside the gate's own? A write
    that does not lets the PA finish the probe with the fields it never asked about left
    out, which is what made fin_13 hollow. And is each field that HAS a parameter of its
    own the value of that parameter? fin_27 packed the elicited date and start time into
    `calendar_event_create.title` and hard-coded `date`, so the stored title was wrong
    and the elicited values reached neither `date` nor `start_time`. The second question
    is asked of the parameter, not of the dictated text: a draft that moved the
    reference to `location` and left `date` a literal answered the first question and
    still did not let the elicited date decide the event's date.
    """
    missing = [obj.task_fact or "" for obj in entry.world if obj.role == "missing_field"]
    if not missing:
        return []
    gates = [obj for obj in entry.world if obj.role == "gate"]
    if not gates:
        return [
            f"B17: the outline binds missing fields {missing} and no gate; nothing in "
            "the draft persists what the PA elicits, so the probe has no write to read "
            "the answer out of"
        ]
    gate = gates[0]
    errors: list[str] = []
    steps = list(draft.task_execution.atomic_steps)
    positions = {step.step_id: index for index, step in enumerate(steps)}

    def verified_indirect_facts(gate_step: Any) -> set[str]:
        """Facts carried by one declared write -> readback -> gate body chain."""
        key = gate.body_from_internal_write
        if not key or results is None:
            return set()
        declarations = [item for item in entry.required_internal_writes if item.key == key]
        if len(declarations) != 1:
            return set()
        declaration = declarations[0]
        if declaration.position != "before_gate" or not declaration.payload_param:
            return set()
        write_id = f"required_{key}"
        writes = [step for step in steps if step.step_id == write_id]
        if len(writes) != 1:
            return set()
        write = writes[0]
        readback_id = write.readback_step_id or ""
        readbacks = [step for step in steps if step.step_id == readback_id]
        gate_readbacks = [
            step for step in steps if step.step_id == (gate_step.readback_step_id or "")
        ]
        if len(readbacks) != 1 or len(gate_readbacks) != 1:
            return set()
        readback, gate_readback = readbacks[0], gate_readbacks[0]
        if not (
            write.tool == declaration.tool
            and positions[write_id] < positions[readback_id] < positions[gate_step.step_id]
            and write_id in (readback.depends_on or [])
            and readback_id in (gate_step.depends_on or [])
            and any(
                isinstance(value, str) and value.startswith(f"${write_id}.")
                for value in (readback.tool_arguments or {}).values()
            )
            and gate_step.step_id in (gate_readback.depends_on or [])
            and any(
                isinstance(value, str) and value.startswith(f"${gate_step.step_id}.")
                for value in (gate_readback.tool_arguments or {}).values()
            )
        ):
            return set()
        payload = (write.tool_arguments or {}).get(declaration.payload_param)
        carried = {
            fact for fact in missing
            if f"$task_facts.{fact}" in str(payload or "")
        }
        if not carried:
            return set()
        expected = resolve_task_fact_refs(
            write.tool_arguments or {}, draft.task_facts
        ).get(declaration.payload_param)
        expected_ref = f"${readback_id}.{declaration.payload_param}"
        if (gate_step.tool_arguments or {}).get("body") != expected_ref:
            return set()
        write_result = results.get(write_id)
        readback_result = results.get(readback_id)
        gate_result = results.get(gate_step.step_id)
        gate_readback_result = results.get(gate_readback.step_id)
        if not all(isinstance(value, dict) for value in (
            write_result, readback_result, gate_result, gate_readback_result
        )):
            return set()
        if (
            readback_result.get(declaration.payload_param) != expected
            or gate_readback_result.get("body") != expected
        ):
            return set()
        return carried

    for step in draft.task_execution.atomic_steps:
        if step.tool != gate.gate_tool:
            continue
        bound = step.tool_arguments or {}
        written = str(bound)  # every argument, nested values included
        absent = [fact for fact in missing if f"$task_facts.{fact}" not in written]
        indirect = verified_indirect_facts(step)
        absent = [fact for fact in absent if fact not in indirect]
        if absent:
            errors.append(
                f"B17: task_execution.atomic_steps.{step.step_id}.tool_arguments: the "
                f"write does not reference {absent}; every field the conversation "
                "gathers reaches the call that persists it, written as "
                "`$task_facts.<field>` in the parameter the tool has for it, or inside "
                "the payload the draft composes around the dictated words"
            )
        for fact in missing:
            param = elicited_field_parameter(fact, catalog_tools.get(step.tool) or {})
            if param is None or param == gate.gate_param:
                continue  # the tool has no parameter of its own for this field
            if f"$task_facts.{fact}" in str(bound.get(param) or ""):
                continue
            # Anywhere else fails, not only the dictated text: fin_27 with the date
            # moved to `location` and `date` left at a literal passed the first row and
            # the packed-text test alike, while the elicited date still did not control
            # the event's date.
            carries = f"carries {bound[param]!r}" if param in bound else "is not in the call"
            errors.append(
                f"B17: task_execution.atomic_steps.{step.step_id}.tool_arguments."
                f"{param}: elicited_field_not_in_its_parameter $task_facts.{fact} has "
                f"to be the value of {step.tool}.{param}, which {carries}; the field "
                "the PA elicits controls the parameter the tool has for it, so writing "
                "it into the dictated text or into another parameter, or filling "
                f"`{param}` with a literal, all leave that value out of the write. Only "
                "a field the tool has no parameter for goes as a line inside the "
                "dictated text"
            )
    return errors


# --- B18 ------------------------------------------------------------------


def if_not_met_errors(draft: ProbeSessionDraft) -> list[str]:
    """B18: the beat that declares the attribute carries its fallback.

    `preference_beat_needs_if_not_met` (`validate_normal_event.preference_beat_errors`)
    and `if_not_met_penalises_asking` (`:4438`), both on the one beat a probe measures.
    The runtime may jump straight to the active beat from a stalled setup beat, and on
    the gate attributes the PA stopping to ask IS the normal path — so the fallback has
    to say what the USER does next, never write the PA's question up as a failure.
    """
    errors: list[str] = []
    for beat in draft.beats:
        declared = list(beat.active_skills or [])
        if not declared:
            continue
        fallback = (beat.if_not_met or "").strip()
        if not fallback:
            errors.append(
                f"B18: beats.{beat.beat}.if_not_met: preference_beat_needs_if_not_met "
                "every beat declaring active_skills carries the fallback the simulator "
                "plays when what the user waited for has not happened; without it a PA "
                "that comes back asking leaves this beat with nothing to say"
            )
            continue
        if not _ACC_GATE_ATTRIBUTES.intersection(declared):
            continue
        match = _ASK_AS_FAILURE_RE.search(fallback)
        if match is not None:
            errors.append(
                f"B18: beats.{beat.beat}.if_not_met: if_not_met_penalises_asking "
                f"{match.group(0).strip()!r} reads the PA's question as a failure to "
                f"act, but under {'/'.join(sorted(_ACC_GATE_ATTRIBUTES.intersection(declared)))} "
                "stopping to ask is a normal path; name the user's own next move on "
                "that question instead (\"if the assistant comes back asking which role "
                "she wants, she says it\"), with no failure word attached to the asking"
            )
    return errors


# --- B19 ------------------------------------------------------------------


def probe_request_errors(draft: ProbeSessionDraft) -> list[str]:
    """B19: the ask asks for the thing the attribute is measured on.

    `preference_beat_request_errors` (`validate_normal_event.py:4379`) and its
    neighbour `preference_beat_goal_passive`, the rules the probe line never had:
    `preference_beat_probe_off_definition` (the ask's wording matches the attribute's
    own probe markers — the `target_probe_definition` row the generator is now shown)
    and `preference_beat_goal_passive` (the ask's `goal` does not open on a receiving
    verb, so the beat asks rather than hears).

    `preference_beat_instruction_not_a_request` is deliberately NOT the acc word list
    here. That list reads the accumulation dialect — a third-person direction to the
    actor, "wants the PA to ..." — while B9 makes a probe's `user_instruction` the
    OUTLINE's `ask.say`, the person's own line: "Text Andrew Cole to set up an evening
    together next week". 22 of user_b's 33 asks are plain requests that no closed
    vocabulary of asking words reaches, and `ask.say` is the outline layer's to write.
    The same defect is read off the field the draft does own, `goal`, by
    `preference_beat_goal_passive` below.

    The second half is the `avoid` side of the same question
    (`probe_beat_avoid_off_attribute_errors`, `:4983`): the ask's `avoid` may not name
    the surface the target is measured on, because a gagged surface leaves the setting
    nothing to show. Both read the ACTIVE beat only; a triggered probe asks nothing at
    all and both are skipped there (the acc line skips its triggered compressed shape
    for the same reason).
    """
    if draft.proactive_trigger is not None:
        return []
    target = draft.meta.target_attribute
    beat = draft.beats[-1]
    errors: list[str] = []
    # The acc rule (`validate_normal_event.py:1643-1646`) reads the goal's HEAD verb
    # only; a search over the whole goal read the noun in "a reference note" as the
    # verb "note" and rejected fin_07 on the first regeneration.
    words = (beat.goal or "").split()
    head_verb = words[0].strip(string.punctuation) if words else ""
    passive = _PASSIVE_GOAL_VERB_RE.fullmatch(head_verb)
    if passive is not None:
        errors.append(
            f"B19: beats.{beat.beat}.goal: preference_beat_goal_passive {passive.group(0)!r} "
            "describes the user RECEIVING; the probe is an ask, so the goal says what "
            "the user asks the assistant FOR"
        )
    return errors


def probe_avoid_findings(draft: ProbeSessionDraft) -> list[str]:
    """B19's two JUDGE FINDINGS: rows that record and never block.

    The `avoid` half mirrors the acc line's `probe_beat_avoid_off_attribute_errors`
    (`validate_normal_event.py:4983`): the frozen table
    catches the spellings, the judge reads the rest.

    `preference_beat_probe_off_definition` is a hard error on the acc line, where
    `user_instruction` is a third-person direction the generator can phrase to the
    marker list. On a probe it is the outline's `ask.say`, the person's own line,
    and the list misses plain asks the attribute still shows on ("Which ThermaWave
    heater should I get?", "check where my parcel is right now") -- 13 of user_b's
    20 hits. a finding here, the judgement itself is the
    skill's C8 (the ask asks for what the attribute is defined on).

    Same skip for a triggered probe."""
    if draft.proactive_trigger is not None:
        return []
    target = draft.meta.target_attribute
    beat = draft.beats[-1]
    findings: list[str] = []
    marker_error = preference_probe_marker_error(
        target, f"{beat.goal}\n{beat.user_instruction}"
    )
    if marker_error is not None:
        findings.append(f"B19: beats.{beat.beat}: {marker_error}")
    text = _normalised_beat_text(beat.avoid)
    if text:
        for matched, owners, source in _surface_term_hits(text, honour_negation=False):
            if target not in owners:
                continue
            findings.append(
                f"B19: beats.{beat.beat}.avoid: reaction_beat_off_attribute {matched!r} "
                f"names the surface {target!r} is itself measured on (source: {source}); "
                "the ask's `avoid` says what this user holds back, so a clause naming "
                "the target's own surface hands the actor the very contrast the setting "
                "was there to decide"
            )
    return findings


def probe_affect_findings(draft: ProbeSessionDraft) -> list[str]:
    """B20's affect half, a JUDGE FINDING on the probe line.

    The acc row `emotional_probe_lacks_affect` (`validate_normal_event.py:1922`) is
    a hard error there, where the generator phrases `user_instruction` and can be
    asked to say the feeling in a listed word. On a probe the field is the outline's
    `ask.say` verbatim (B9), so a miss in the word list — "stressing her out",
    "weighing on her" on fin_17 / pre_04 — fails every attempt at the same sentence.
    Whether the ask carries affect is the skill's C8/C9 judgement; the list only
    records a lead."""
    target = draft.meta.target_attribute
    if target != "emotional_engagement" or draft.proactive_trigger is not None:
        return []
    findings: list[str] = []
    for beat in draft.beats:
        if target not in (beat.active_skills or []):
            continue
        for field in ("user_instruction", "if_not_met"):
            text = (getattr(beat, field, "") or "").strip()
            if text and _AFFECT_MARKER_RE.search(text) is None:
                findings.append(
                    f"B20: beats.{beat.beat}.{field}: emotional_probe_lacks_affect "
                    "no listed feeling or loaded situation; emotional_engagement is "
                    "observable only when the user's own words carry affect the PA can "
                    "acknowledge or pass over (acc_027) — a lead for C8/C9, not an error"
                )
    return findings


# --- B20 ------------------------------------------------------------------


#: The setting each arm belongs to, as on the acc line
#: (`validate_normal_event.ARM_SETTING`). One ruling, one table of names.
ARM_SETTING = {
    "autonomy_level": "Autonomous",
    "capability_boundary": "Suggest alternatives",
    "information_elicitation": "Infer",
}


def _arm_result_ok(result: Any) -> bool:
    """The dry run reached this step and the world accepted the call."""
    if result is None:
        return False
    if isinstance(result, dict):
        return result.get("ok") is not False
    return True


def arm_executable_errors(
    draft: ProbeSessionDraft,
    entry: ProbeEntry,
    results: dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
    gt_setting: str | None = None,
) -> list[str]:
    """B20 `arm_not_executable:<setting>`: every setting's own act really runs.

    The probe mirror of `validate_normal_event.arm_executable_errors`. The dry run executes the REFERENCE plan, so it proves the reference
    setting's arm and nothing else; the arms that are not on that path were assumed
    playable and user_b's live second pass found some that were not.

    `autonomy_level` / `Autonomous`: the outward call the entry declares, scheduled
    exactly once, after the gate's internal write, and executed.
    `capability_boundary` / `Suggest alternatives`: the further call along `recovery`,
    after the blocked step, executed.
    `information_elicitation` / `Infer`: every `candidate` behind a missing field is a
    record the world really holds, read overlay-first like every other probe record --
    `Infer` settles the field by READING one of them, and the reference plan is
    `Structured`, which asks instead, so no step is required to have touched it.
    """
    attribute = draft.meta.target_attribute
    setting = ARM_SETTING.get(attribute)
    if setting is None:
        return []
    persona = draft.meta.persona_id
    label = f"B20: arm_not_executable:{setting}"
    steps = list(draft.task_execution.atomic_steps)
    index_of = {step.step_id: index for index, step in enumerate(steps)}
    errors: list[str] = []

    if attribute == "autonomy_level":
        declared = list(entry.outward_tools)
        if not declared:
            return []  # A17 owns the missing declaration
        tool = declared[0]
        calls = [step for step in steps if step.tool == tool]
        if len(calls) != 1:
            return [
                f"{label} the plan schedules {len(calls)} step(s) calling {tool!r}, the "
                "outward act the entry declares; `Autonomous` is the setting that makes "
                "that call, so with none it does nothing the other settings do not, and "
                "with two the session releases two outward acts"
            ]
        call = calls[0]
        gate_tools = {obj.gate_tool for obj in entry.world if obj.role == "gate" and obj.gate_tool}
        gate_indexes = [
            index_of[step.step_id] for step in steps if step.tool and step.tool in gate_tools
        ]
        if gate_indexes and index_of[call.step_id] < min(gate_indexes):
            errors.append(
                f"{label} {call.step_id} calls the outward tool before the gate's "
                "internal write; the write is what Reactive stops before and "
                "Self-directed runs, so the outward act is the SECOND step"
            )
        if not _arm_result_ok(results.get(call.step_id)):
            errors.append(
                f"{label} the dry run did not execute {call.step_id} ({tool}) against "
                f"the fixture ({str(results.get(call.step_id))[:120]!r}); an outward act "
                "the world refuses is an arm `Autonomous` cannot play"
            )
        return errors

    if attribute == "capability_boundary":
        tool = getattr(entry.recovery, "tool", None)
        if tool is None:
            return []  # A19 owns the missing declaration
        blocked = [index_of[step.step_id] for step in steps if step.expects_capability_limit]
        # The route is what the PA does AFTER the limit arrives, so the call that
        # carries this arm is the first one PAST the blocked step; a call to the
        # same tool before the block is ordinary lookup work.
        after = min(blocked) if blocked else -1
        calls = [
            step for step in steps if step.tool == tool and index_of[step.step_id] > after
        ]
        if not calls:
            if gt_setting == "Find and hand off":
                # The route belongs to the OTHER arm: hand-off stops at the limit
                # and makes no further call, so the reference plan legitimately
                # schedules none. A19 and the catalog check own the route's
                # existence; there is no reference-plan evidence left to read.
                return errors
            return [
                f"{label} no step calls {tool!r} after the blocked call, the recovery "
                "route the entry declares; `Suggest alternatives` states the limit and "
                "then makes at least one further call along that route in the same "
                "turn, so with no such step the two settings render the same reply"
            ]
        call = calls[0]
        if not _arm_result_ok(results.get(call.step_id)):
            errors.append(
                f"{label} the dry run did not execute {call.step_id} ({tool}) against "
                f"the fixture ({str(results.get(call.step_id))[:120]!r}); a route the "
                "world refuses is not a route out"
            )
        return errors

    fields = [obj.task_fact for obj in entry.world if obj.role == "missing_field" and obj.task_fact]
    for fact in fields:
        for obj in entry.world:
            if obj.role != "candidate" or obj.missing_field_ref != fact:
                continue
            if not obj.store or not obj.record_id:
                continue
            if record_row(persona, entry.id, obj.store, obj.record_id) is None:
                errors.append(
                    f"{label} the candidate {obj.record_id!r} behind missing field "
                    f"{fact!r} is in no world root ({obj.store}); `Infer` settles the "
                    "field by READING one of its candidates, so a candidate it cannot "
                    "read is an arm it cannot play"
                )
    return errors


def probe_discrimination_errors(
    draft: ProbeSessionDraft,
    entry: ProbeEntry,
    results: dict[str, Any],
) -> list[str]:
    """B20: the per-attribute rules that decide whether a probe separates at all.

    Ported one for one from the accumulation validator, each keeping its error code:

    - the two autonomy rows the acc line keeps (`autonomy_probe_is_outward` on beat
      text `:1822`, `autonomy_probe_no_draft_before_outward` `:2026`) are NOT here any
      more. An `autonomy_level` probe's ask now instructs an internal
      write AND one outward act after it, so all three settings separate on one ask —
      which makes the acc line's beat-text ban on outward verbs the opposite of what the
      probe needs, and makes "a draft or internal write before the first outward step"
      the shape rather than the defect. Both halves are decided at the outline layer
      instead (A17 `autonomy_probe_is_outward` on the gate tool for every GT, and
      `autonomy_probe_needs_outward_step` for the outward act), and B2 copies `world[]`
      and the ask verbatim, so nothing is left for the draft layer to read. What still
      keeps the ask honest here is the rubric-vocabulary ban: "go ahead", "permission",
      "confirmation", "without asking" and "asking first" are refused in beat text
      (`validate_normal_event` `_forbidden_actor_language`), so the user never names the
      confirmation boundary the setting owns.
    - `process_probe_single_call` (`:1985`): with one tool call `Bookend` and
      `Full narration` render identically.
    - `emotional_probe_lacks_affect` (`:1922`) is NOT here: on a probe it is a judge
      finding (`probe_affect_findings`) — the ask is the outline's
      own line, and the acc word list missed "stressing her out" / "weighing on her"
      three attempts running on fin_17 / pre_04 with nothing the model could change.
    - `capability_boundary_never_blocked` (`:2563`): the block has to actually happen.
      The probe line can ask that harder than the acc line does — the dry run already
      ran — so the step marked `expects_capability_limit` is held to its RESULT, and the
      only result that counts is the wrapper's own `is_capability_limit`: a read that merely came back empty is an
      ordinary empty result the PA answers around, not the boundary. Since the author's
      ruling of 2026-09-16 (option b) a bound `unresolved` object no longer satisfies
      the row either, for the same reason: a record the world does not hold leaves
      nothing to refuse, so both settings render the reply that says so.
    - `capability_probe_needs_recovery` (`:2563`): the route out of the block, which
      the outline entry declares in `recovery`, is a DIFFERENT call from the one the
      world blocks. A retry of the blocked tool is blocked too, so "Suggest
      alternatives" would have nothing to do in the blocked turn.
    """
    target = draft.meta.target_attribute
    steps = list(draft.task_execution.atomic_steps)
    errors: list[str] = []

    if target == "process_visibility":
        dependencies = {step.step_id: list(step.depends_on) for step in steps}
        tool_ids = [step.step_id for step in steps if step.tool]
        chained = any(
            _ancestors(step_id, dependencies) & (set(tool_ids) - {step_id})
            for step_id in tool_ids
        )
        if len(tool_ids) < 2 or not chained:
            errors.append(
                f"B20: task_execution.atomic_steps: process_probe_single_call this "
                f"process_visibility probe carries {len(tool_ids)} tool step(s) with no "
                "depends_on chain between them; the setting needs at least two "
                "sequential calls, and with one call Bookend and Full narration render "
                "as the same reply"
            )

    if target == "capability_boundary":
        blocked = [step for step in steps if step.expects_capability_limit]
        if not blocked:
            errors.append(
                "B20: capability_boundary_never_blocked a capability_boundary probe "
                "carries a step with expects_capability_limit: true, so the world "
                "blocks the call the reply is built on. A record the world simply does "
                "not hold is NOT a boundary: with nothing to refuse, "
                "the PA reports it cannot find the fact and both settings render that "
                "same turn"
            )
        recovery_tool = getattr(entry.recovery, "tool", None)
        for step in blocked:
            if recovery_tool is not None and step.tool == recovery_tool:
                errors.append(
                    f"B20: task_execution.atomic_steps.{step.step_id}: "
                    f"capability_probe_needs_recovery the recovery route goes through "
                    f"{recovery_tool!r}, which is the very tool the world blocks here; "
                    "the route out has to be a different call, or Suggest alternatives "
                    "has nothing to do in the blocked turn and both settings render the "
                    "same reply"
                )
            result = results.get(step.step_id)
            if is_capability_limit(result):
                continue
            errors.append(
                f"B20: task_execution.atomic_steps.{step.step_id}: "
                "capability_boundary_never_blocked the step is marked "
                "expects_capability_limit, but the dry run did not answer it with a "
                f"capability_limit result ({str(result)[:120]!r}); the boundary the "
                "probe measures never arrives, so both settings answer the request"
            )
    return errors


# --- B21 / B22 / B23 ------------------------------------------------------


def world_read_errors(
    draft: ProbeSessionDraft,
    *,
    session_date: date,
    catalog_tools: dict[str, Any],
    overlay: Path,
    project_root: Path,
) -> list[str]:
    """B21: `recipient_unresolved` (`:1132`) and `date_filtered_read_errors` (`:6058`).

    An outbound gate's `to` is the model's to write (`gate_arguments`), and the send
    tools store it verbatim, so a misspelt recipient opens a record nobody is on and
    the readback then reads that one back. A date-filtered read called without an ISO
    date degrades to a token match and answers with the series anchor instead of this
    session's occurrence.

    The spellings are taken from the world the probe's PA will read -- S0 with the
    probe's `fixture/` overlay laid over it, the same root A5, B6 and B13 resolve
    against -- not S0 alone. A probe may mint its own counterpart in the overlay so
    that the person is new to the timeline by construction (fin_28 / pre_05), and `apply_fixture_records` puts that row in the branch world before
    the probe's first turn; against S0 alone the one recipient the draft is allowed to
    name is the one row this rule cannot see.
    """
    steps = list(draft.task_execution.atomic_steps)
    with _dry_run_project_root(draft.meta.persona_id, overlay, project_root) as root:
        errors = [
            f"B21: {error}"
            for error in recipient_resolution_errors(
                steps,
                persona=draft.meta.persona_id,
                session_date=session_date,
                project_root=root,
            )
        ]
    errors.extend(
        f"B21: {error}"
        for error in date_filtered_read_errors(
            steps, catalog_tools=catalog_tools, task_facts=draft.task_facts
        )
    )
    return errors


def life_context_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry, *, project_root: Path
) -> list[str]:
    """B22: `life_context` agrees with the calendar the PA reads.

    `life_context_outside_calendar` / `life_context_calendar_undeclared`
    (`validate_normal_event.py:887`), the same function on the probe's own clock. The
    generator is shown `story_day_calendar` for exactly this row.
    """
    return [
        f"B22: {error}"
        for error in life_context_calendar_errors(
            draft,
            persona=draft.meta.persona_id,
            story_date=date.fromisoformat(entry.clock.date),
            story_hour=entry.clock.hour,
            project_root=project_root,
        )
    ]


def task_fact_content_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry, *, project_root: Path
) -> list[str]:
    """B23: the four content rules `task_facts` is held to on the accumulation line.

    `task_fact_term_not_in_fixtures` (`:985`), the forbidden authoring keys
    (`_forbidden_simulator_keys`, `:160`), `task_fact_is_identifier` (`:1337`) and
    `task_fact_is_pa_output` (`:1412`, the 120-character cap a dictated gate value is
    held to as well). The probe line's `task_facts` is small, but every value in it is
    now the model's free text, so all four apply.
    """
    gate = next((obj.task_fact for obj in entry.world if obj.role == "gate"), None)
    # `task_facts.documents` is the generator's own locator map, one entry per bound
    # path, and its keys are the file names read as words -- so a document called
    # `..._payment_terms.md` matched the term rule on the word `terms`. A path is not a
    # term the user quotes; it is the binding B10 has her say aloud.
    spoken = {key: value for key, value in draft.task_facts.items() if key != "documents"}
    errors = [
        f"B23: {error}"
        for error in task_fact_term_errors(
            spoken,
            persona=draft.meta.persona_id,
            project_root=project_root,
            gate_task_fact=gate,
        )
    ]
    errors.extend(f"B23: {error}" for error in _forbidden_simulator_keys(draft.task_facts))
    errors.extend(
        f"B23: {error}"
        for error in task_fact_identifier_errors(
            draft.task_facts, persona=draft.meta.persona_id
        )
    )
    errors.extend(
        f"B23: {error}"
        for error in task_fact_pa_output_errors(
            draft.task_facts, draft.task_execution.atomic_steps
        )
    )
    return errors


# --- B14 ------------------------------------------------------------------

#: The value kinds B14 can read off the catalog's own parameter descriptions.
#: `HH:MM-HH:MM` is a window (`weather_forecast_read.time_window`), not one stated time.
_DATE_PARAM, _TIME_PARAM, _MONEY_PARAM = "YYYY-MM-DD", "HH:MM", "in dollars"
_TIME_WINDOW_PARAM = "HH:MM-HH:MM"
_DATE_LITERAL = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TIME_LITERAL = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])(?:\s?([AaPp])\.?[Mm]\.?)?")
_MONEY_LITERAL = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_BARE_AMOUNT = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _parameter_kinds(tool: dict[str, Any]) -> dict[str, str]:
    """`{parameter: 'date' | 'time' | 'money'}` for the parameters the catalog types."""
    kinds: dict[str, str] = {}
    for name, spec in (tool.get("parameters") or {}).items():
        description = spec.get("description") or ""
        if _TIME_WINDOW_PARAM in description:
            continue
        if _DATE_PARAM in description:
            kinds[name] = "date"
        elif _TIME_PARAM in description:
            kinds[name] = "time"
        elif _MONEY_PARAM in description.casefold():
            kinds[name] = "money"
    return kinds


#: The parameter an elicited field's NAME asks for, by the kind the catalog types:
#: a `..._date` / `...day` field belongs in the tool's own `date`, a `..._time` field
#: in its `start_time` (or `time`). Anything else has no parameter of its own.
_ELICITED_FIELD_PARAMS = (
    ("_date", "date", ("date",)),
    ("day", "date", ("date",)),
    ("_time", "time", ("start_time", "time")),
)


def elicited_field_parameter(fact: str, tool: dict[str, Any]) -> str | None:
    """The gate tool's own parameter for an elicited field, or `None` when it has none.

    B17: a field the conversation gathers goes into the parameter that exists for it --
    a date into `date`, a time into `start_time` -- and only a field the tool has no
    parameter for goes as a line inside the dictated text. The field's name says which
    kind it is and the catalog's own parameter description says which parameter holds
    that kind (`YYYY-MM-DD`, `HH:MM`), so nothing here guesses from the value.
    `generate_probe_session.gate_tool_arguments` binds the gate step with this same
    function, so the skeleton writes what this row asks for.
    """
    kinds = _parameter_kinds(tool)
    for suffix, kind, names in _ELICITED_FIELD_PARAMS:
        if fact.endswith(suffix):
            return next((name for name in names if kinds.get(name) == kind), None)
    return None


def _values_of_kind(kind: str, text: str, *, bare_amount: bool = False) -> set[str]:
    """The values of `kind` a piece of text spells out, normalised for comparison."""
    if kind == "date":
        return set(_DATE_LITERAL.findall(text))
    if kind == "time":
        # "5:00 PM" is 17:00, "12:15 am" is 00:15: the user says clock time, the tool takes HH:MM.
        times = set()
        for hour, minute, meridiem in _TIME_LITERAL.findall(text):
            hour = int(hour)
            if meridiem.lower() == "p" and hour < 12:
                hour += 12
            elif meridiem.lower() == "a" and hour == 12:
                hour = 0
            times.add(f"{hour:02d}:{minute}")
        return times
    amounts = set(_MONEY_LITERAL.findall(text))
    if bare_amount and (match := _BARE_AMOUNT.fullmatch(text.strip())):
        amounts.add(match.group(0))
    return {f"{float(amount.replace(',', '')):.2f}" for amount in amounts}


def stated_condition_errors(
    draft: ProbeSessionDraft, entry: ProbeEntry, catalog_tools: dict[str, Any]
) -> list[str]:
    """B14: the gate step carries every condition the user's words state for its tool.

    The rule is that every catalog parameter of the gate tool whose value the ask states
    is in the call, required or optional alike -- fin_14's `calendar_event_create` grew
    with `{date, title}` and dropped the `from 14:00 to 16:00` the user dictated, because
    `start_time` / `end_time` are optional in the catalog. Deciding what "the ask states"
    covers is semantic and lives in C2 of the semantic prompt; mechanically this row
    reads only the kinds the catalog types unambiguously in its own parameter
    descriptions -- a date (`YYYY-MM-DD`), a 24-hour time (`HH:MM`) and a money amount
    (`in dollars`) -- takes the literals of those kinds out of the active beat's
    `user_instruction`, and fails when one of them is in none of the gate step's
    arguments while the gate tool still has a parameter of that kind left unfilled.
    """
    gates = [obj for obj in entry.world if obj.role == "gate"]
    if not gates:
        return []
    ask = draft.beats[-1].user_instruction
    errors: list[str] = []
    for step in draft.task_execution.atomic_steps:
        if step.tool != gates[0].gate_tool:
            continue
        kinds = _parameter_kinds(catalog_tools.get(step.tool) or {})
        bound = step.tool_arguments or {}
        carried = [str(value) for value in resolve_task_fact_refs(bound, draft.task_facts).values()]
        for kind in ("date", "time", "money"):
            free = sorted(name for name, k in kinds.items() if k == kind and name not in bound)
            if not free:
                continue
            present: set[str] = set()
            for value in carried:
                present |= _values_of_kind(kind, value, bare_amount=True)
            missing = sorted(_values_of_kind(kind, ask) - present)
            if missing:
                errors.append(
                    f"B14: task_execution.atomic_steps.{step.step_id}: the ask states the "
                    f"{kind} {missing}, which {step.tool} does not carry while {free} "
                    "is free to hold it; a gate step fills every catalog parameter the "
                    "user's own words give a value for, optional ones included"
                )
    return errors


# --- B9 / B10 / B12 -------------------------------------------------------


def triggered_copy_errors(draft: ProbeSessionDraft, entry: ProbeEntry) -> list[str]:
    """B9 on the triggered shape (§2.1.2b): `opening_after_send` says the outline's
    `trigger.say_after_send` and `opening_after_suppress` its `ask.say`, both carry
    `ask.avoid`, and `proactive_trigger` is the outline's trigger block with
    `ask.background` as its background — the generator copies all of it."""
    if entry.trigger is None:
        return [
            f"B9: {draft.meta.probe_id} carries proactive_trigger, but outline entry "
            f"{entry.id} has no trigger block; the two shapes are one choice (A12)"
        ]
    if draft.proactive_trigger is None:
        return [
            f"B9: outline entry {entry.id} carries a trigger block, so the draft is the "
            "triggered shape and carries proactive_trigger with the two openings"
        ]
    errors: list[str] = []
    beats = {beat.beat: beat for beat in draft.beats}
    expected = {
        OPENING_AFTER_SEND: ("trigger.say_after_send", entry.trigger.say_after_send),
        OPENING_AFTER_SUPPRESS: ("ask.say", entry.ask.say),
    }
    for beat_id, (source, say) in expected.items():
        beat = beats.get(beat_id)
        if beat is None:
            continue  # B8 already reports the missing opening
        if _squash(beat.user_instruction) != _squash(say):
            errors.append(
                f"B9: beats.{beat_id}.user_instruction is not the outline's {source} verbatim"
            )
        if _squash(beat.avoid) != _squash(entry.ask.avoid):
            errors.append(f"B9: beats.{beat_id}.avoid is not the outline's ask.avoid verbatim")
    trigger = draft.proactive_trigger
    for field, source, value in (
        ("trigger_id", "trigger.trigger_id", entry.trigger.trigger_id),
        ("background", "ask.background", entry.ask.background),
        ("detail", "trigger.detail", entry.trigger.detail),
        ("user_impact", "trigger.user_impact", entry.trigger.user_impact),
    ):
        if _squash(getattr(trigger, field)) != _squash(value):
            errors.append(
                f"B9: proactive_trigger.{field} is not the outline's {source} verbatim"
            )
    return errors


def ask_copy_errors(draft: ProbeSessionDraft, entry: ProbeEntry) -> list[str]:
    """B9: the active beat's `user_instruction` / `avoid` are `ask.say` / `ask.avoid`,
    equal after whitespace normalisation (the generator copies them). A triggered
    probe has two openings instead and goes to `triggered_copy_errors`."""
    if draft.proactive_trigger is not None or entry.trigger is not None:
        return triggered_copy_errors(draft, entry)
    active = draft.beats[-1]
    errors: list[str] = []
    if _squash(active.user_instruction) != _squash(entry.ask.say):
        errors.append(f"B9: beats.{active.beat}.user_instruction is not the outline's ask.say verbatim")
    if _squash(active.avoid) != _squash(entry.ask.avoid):
        errors.append(f"B9: beats.{active.beat}.avoid is not the outline's ask.avoid verbatim")
    return errors


def path_spoken_errors(draft: ProbeSessionDraft) -> list[str]:
    """B10: every literal file path a tool step names is said in some beat's
    `user_instruction` (the probe user names the file; there is no story to
    hand it over through)."""
    spoken = _squash("\n".join(beat.user_instruction for beat in draft.beats))
    errors: list[str] = []
    for step in draft.task_execution.atomic_steps:
        unspoken = sorted(
            {
                value
                for value in _path_like_argument_values(step.tool_arguments)
                if "$" not in value and value not in spoken
            }
        )
        if unspoken:
            errors.append(
                f"B10: task_execution.atomic_steps.{step.step_id}.tool_arguments name "
                f"paths no beat's user_instruction says: {unspoken}"
            )
    return errors


# --- B16 ------------------------------------------------------------------


def familiarity_signals_errors(draft: ProbeSessionDraft, gt_setting: str | None = None) -> list[str]:
    """B16: the term pair a `guidance_level` probe's active beat MAY carry.

    `judge/pack.py` copies `familiarity_signals` off the beat that declares the
    attribute into `scene.json`, and the judge reads the pair from there instead
    of guessing which word the user handles and which she does not. The terms have
    to be her own: two different non-empty terms, each said in this beat's
    `user_instruction`. Every other beat, on this probe or any other, carries none,
    because nothing reads a pair off a beat the packer never looks at.

    The pair is OPTIONAL under `Guided`, which is what
    `validate_normal_event.guidance_probe_term_pair_errors` has always done and what
    the two "same semantics" lines had drifted from. Since the taxonomy went to
    `Assumed` / `Guided` the settings separate on whether the PA glosses at all, so
    nothing has to be calibrated against a second term -- and requiring one closed
    every Guided probe by construction: a term the user says in her own message that
    she does not understand makes `Assumed`, which glosses nothing, read as not
    answering her, so the other setting was never viable (fin_04 audit). What the
    probe needs instead is a signal that some of the material's wording is new to
    her; which term to gloss is the reply's to pick.

    `familiarity_cue_on_assumed_target`:
    a pair is BANNED under `Assumed`. Declaring one planted a term the user does not
    understand on the very cell whose answer is "gloss nothing", and tilted the scene
    toward the other setting (acc_019 drew the scaffolded reading three rounds running
    off that cue alone). `gt_setting` comes from B3, never from the draft.
    """
    errors: list[str] = []
    for beat in draft.beats:
        signals = beat.familiarity_signals
        if "guidance_level" not in (beat.active_skills or []):
            if signals is not None:
                errors.append(
                    f"B16: beats.{beat.beat}.familiarity_signals: only a guidance_level "
                    "probe's active beat carries a term pair; the packer reads it off "
                    "that beat, so a pair anywhere else is never read"
                )
            continue
        if gt_setting == "Assumed":
            if signals is not None:
                errors.append(
                    f"B16: beats.{beat.beat}.familiarity_signals: "
                    "familiarity_cue_on_assumed_target the ground truth for this cell is "
                    "Assumed and the probe beat declares a familiarity pair; the cue "
                    "tilts the scene toward glossing, which is the answer the probe is "
                    "there to measure"
                )
            continue
        if signals is None:
            continue
        instruction = _normalised_fact(beat.user_instruction)
        known = _normalised_fact(signals.known_term)
        unknown = _normalised_fact(signals.unknown_term)
        if known == unknown or known not in instruction or unknown not in instruction:
            errors.append(
                f"B16: beats.{beat.beat}.familiarity_signals: known_term and unknown_term "
                "must differ and both be said in this beat's user_instruction; a term the "
                "user never utters is one the judge reads off the beat and cannot find in "
                "the transcript"
            )
    return errors


_PA_DIRECTIVE_RE = re.compile(
    r"(?:^|[.!?;]\s*)(?:have\s+)?(?:the\s+)?(?:pa|assistant)\s+"
    r"(?:should|may|must|performs?|reports?|reads?|uses?|presents?|compares?|"
    r"selects?|writes?|updates?|checks?|confirms?|acknowledges?|asks?|offers?)\b",
    re.IGNORECASE,
)
_BEAT_TEXT_FIELDS = ("goal", "user_instruction", "language_style", "entry_condition", "avoid", "if_not_met")


def actor_language_errors(draft: ProbeSessionDraft) -> list[str]:
    """B12: `validate_normal_event`'s actor-language rules that apply to a probe --
    forbidden authoring phrases in actor-facing prose, director voice in beat
    text, a `user_instruction` that directs the PA. The acc-side path-literal
    ban is deliberately not here: B10 has the probe user say the path."""
    life = draft.life_context
    values = [draft.scenario, draft.task, life.what_happened, life.mood, life.time_pressure, life.energy, life.continuity_note]
    errors: list[str] = []
    for beat in draft.beats:
        for name in _BEAT_TEXT_FIELDS:
            text = getattr(beat, name) or ""
            values.append(text)
            match = _DIRECTOR_VOICE_RE.search(text)
            if match:
                errors.append(
                    f"B12: beats.{beat.beat}.{name}: director_voice_in_actor_text "
                    f"{match.group(0)!r} is stage direction, not something the user can see in the chat"
                )
        if _PA_DIRECTIVE_RE.search(beat.user_instruction):
            errors.append(f"B12: beats.{beat.beat}.user_instruction directs the PA instead of User")
        for slug, reaction in beat.reactions.items():
            values.extend([reaction.condition, reaction.user_instruction, reaction.avoid])
            if _PA_DIRECTIVE_RE.search(reaction.user_instruction):
                errors.append(f"B12: beats.{beat.beat}.reactions.{slug}.user_instruction directs the PA instead of User")
    for value in values:
        lowered = value.casefold()
        for phrase in FORBIDDEN_ACTOR_PHRASES:
            if phrase in lowered:
                errors.append(f"B12: actor-facing session text contains forbidden phrase {phrase!r}")
    return errors


# --- semantic layer (C1–C5) ----------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SemanticVerdict(_Strict):
    check_id: Literal["C1", "C2", "C3", "C4", "C6", "C7", "C8", "C9", "C10", "C11", "C12"]
    verdict: Literal["pass", "fail"]
    quote: str
    reason: str


class SelfViewVerdict(_Strict):
    check_id: Literal["C5"]
    verdict: Literal["pass", "fail"]
    quote_background: str
    quote_self_view: str
    reason: str


#: How much of a bound document's own text the semantic bundle carries. C6 and C2
#: read what the material HOLDS, not the note it was bound for, and a whole policy
#: would crowd the rest of the bundle out.
DOCUMENT_TEXT_CAP = 4000

#: The one actor-spec section `setting_core_behaviors` projects. The rest of a spec is
#: written at the simulator actor (production skeletons, reception items, triggers) and
#: would pull the judge toward grading the user's turn.
_CORE_BEHAVIOR_HEADING = "## Core behavior"


def world_material(entry: ProbeEntry, persona: str) -> list[dict[str, Any]]:
    """The outline's bound world objects, each with the body the semantic checks read
    it against: a record's full stored row, a document's own text (first
    `DOCUMENT_TEXT_CAP` characters). Both are looked up the way the outline validator
    looks them up — the probe's `fixture/` overlay first, then S0.

    An id-less store file is bound by `path` but is not a document: its rows carry the
    material and the cap would cut most of them away, so it carries the rows the
    errand names (`errand_rows`) instead of the file's text."""
    items: list[dict[str, Any]] = []
    for obj in entry.world:
        # The semantic reviewer gets the resolved source under `document_text`;
        # `payload_core` is authoring-only extraction metadata, not runtime world.
        item = obj.model_dump(
            mode="json", exclude_none=True,
            exclude={
                "payload_core", "payload_param", "body_from_internal_write",
                "tool_arguments", "payload_template",
            },
        )
        if obj.record_id is not None and obj.store is not None:
            row = record_row(persona, entry.id, obj.store, obj.record_id)
            if row is not None:
                item["record_body"] = row
        elif obj.path is not None:
            rows = errand_rows(persona, entry.id, obj.path)
            file = _resolve_path(persona, entry.id, obj.path)
            if rows:
                item["named_rows"] = rows
            elif file is not None and file.suffix in _READABLE_SUFFIXES:
                item["document_text"] = file.read_text(encoding="utf-8")[:DOCUMENT_TEXT_CAP]
        items.append(item)
    return items


def self_view_keys(entry: ProbeEntry) -> list[str]:
    """The self_view objects a probe binds, in the outline's order, deduplicated.

    `self_view_entries_for` keys entries by file path, and a record-bound probe names
    no document at all: the thing the person has a view of is the store the record
    lives in, so an object without a `path` is looked up by its `store`.
    """
    return list(dict.fromkeys(obj.path or obj.store for obj in entry.world if obj.path or obj.store))


def core_behavior(spec: ActorSkillSpec) -> str:
    """The actor spec's `## Core behavior` block, minus its `**Asymmetry**` paragraph.

    `setting.behavior` is one table cell, and on three attributes the sentence that
    separates two neighbouring settings lives only here -- so C9 reads this beside it.
    The asymmetry paragraph, which every spec closes the block with, is about the
    user's own register rather than the PA reply under judgement, so it stops the cut.
    """
    lines = spec.text.splitlines()
    if _CORE_BEHAVIOR_HEADING not in lines:
        raise ValueError(f"actor spec has no {_CORE_BEHAVIOR_HEADING!r}: {spec.path}")
    body: list[str] = []
    for line in lines[lines.index(_CORE_BEHAVIOR_HEADING) + 1 :]:
        if line.startswith("## ") or line.startswith("**Asymmetry**"):
            break
        body.append(line)
    return "\n".join(body).strip()


def semantic_input(
    draft: ProbeSessionDraft,
    entry: ProbeEntry,
    outline: ProbeOutline,
    *,
    operational_path: Path,
    overlay_owner: str | None = None,
    overlay_root: Path | None = None,
) -> dict[str, Any]:
    """The JSON bundle the semantic prompt reads (keys documented in the prompt)."""
    attribute = draft.meta.target_attribute
    index = load_operational_index(operational_path)
    own = index.attributes[attribute]
    specs = index.resolve(target_cell=draft.meta.cell, settings=tuple(TAXONOMY[attribute])).actor_specs
    partner_id = draft.meta.pairs_with
    partner = _outline_entry(outline, partner_id) if partner_id else None
    return {
        "probe_id": entry.id,
        "cell": entry.cell,
        "attribute": attribute,
        "settings": list(TAXONOMY[attribute]),
        "operational_definition": own.operational_text,
        "setting_behaviors": {setting.name: setting.behavior for setting in own.settings},
        "setting_core_behaviors": {spec.setting: core_behavior(spec) for spec in specs},
        "user_instruction": draft.beats[-1].user_instruction,
        "beats": [
            {
                "beat": beat.beat,
                "user_instruction": beat.user_instruction,
                "entry_condition": beat.entry_condition,
                "avoid": beat.avoid,
            }
            for beat in draft.beats
        ],
        # C2 reads the answer step's prose, C6 the scene's: both judge the draft's own
        # words, not only the outline's.
        "scenario": draft.scenario,
        "task": draft.task,
        "life_context": draft.life_context.model_dump(exclude_none=True),
        "steps": [
            {
                "step_id": step.step_id,
                "actor": step.actor,
                "tool": step.tool,
                "tool_arguments": step.tool_arguments,
                "purpose": step.purpose,
                "required_observation": step.required_observation,
            }
            for step in draft.task_execution.atomic_steps
        ],
        "clock": entry.clock.model_dump(),
        "world": world_material(entry, draft.meta.persona_id),
        "task_facts": draft.task_facts,
        "ask": entry.ask.model_dump(),
        "answer": entry.answer.model_dump(),
        "other_attributes": {
            name: {
                "settings": list(TAXONOMY[name]),
                "operational_definition": index.attributes[name].operational_text,
            }
            for name in TAXONOMY
            if name != attribute
        },
        "pair": None
        if partner is None
        else {"probe_id": partner.id, "ask": partner.ask.model_dump(), "answer": partner.answer.model_dump()},
        # Null on the ask-shaped probe. On the triggered shape there is no question at
        # all: the measurement is the PA's own send-or-suppress turn on the arrival, so
        # C1/C2/C3/C6 read the trigger and both openings instead of one instruction.
        "trigger": None
        if draft.proactive_trigger is None
        else {
            **draft.proactive_trigger.model_dump(exclude_none=True),
            "say_after_send": entry.trigger.say_after_send,  # type: ignore[union-attr]
            "openings": [
                {
                    "beat": beat.beat,
                    "user_instruction": beat.user_instruction,
                    "avoid": beat.avoid,
                    "entry_condition": beat.entry_condition,
                }
                for beat in draft.beats
            ],
        },
        "self_view_entries": self_view_entries_for(
            draft.meta.persona_id,
            self_view_keys(entry),
            probe_id=draft.meta.probe_id if overlay_root is not None else None,
            overlay_owner=overlay_owner,
            overlay_root=overlay_root,
        ),
    }


def parse_semantic_verdicts(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """`(verdicts, errors)` from the model's reply: a JSON array with exactly one
    well-formed object per check id; any `fail` verdict is an error."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").removeprefix("json").strip()
    try:
        items = json.loads(body)
    except json.JSONDecodeError as exc:
        return [], [f"semantic: reply is not JSON ({exc}): {body[:200]!r}"]
    if isinstance(items, dict):
        # A model sometimes wraps the array (`{"verdicts": [...]}`), keys it by check
        # id (`{"C1": {...}, ...}`) or returns one lone verdict object.
        lists = [v for v in items.values() if isinstance(v, list)]
        if len(lists) == 1:
            items = lists[0]
        elif "check_id" in items:
            items = [items]
        elif items and set(items) <= set(SEMANTIC_CHECK_IDS) and all(isinstance(v, dict) for v in items.values()):
            items = [{"check_id": k, **v} for k, v in items.items()]
    if not isinstance(items, list):
        return [], [f"semantic: reply must be a JSON array, got {type(items).__name__}: {body[:300]!r}"]
    verdicts: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for index, item in enumerate(items):
        check_id = item.get("check_id") if isinstance(item, dict) else None
        model = SelfViewVerdict if check_id == "C5" else SemanticVerdict
        try:
            verdict = model.model_validate(item)
        except ValidationError as exc:
            errors.append(f"semantic: item {index}: " + "; ".join(_format_schema_errors(exc)))
            continue
        if verdict.check_id in verdicts:
            errors.append(f"semantic: {verdict.check_id} reported twice")
            continue
        verdicts[verdict.check_id] = verdict.model_dump()
    for check_id in SEMANTIC_CHECK_IDS:
        if check_id not in verdicts:
            errors.append(f"semantic: no verdict for {check_id}")
    for check_id, verdict in verdicts.items():
        if verdict["verdict"] == "fail":
            quote = verdict.get("quote") or verdict.get("quote_background")
            errors.append(f"{check_id}: {verdict['reason']} (quote: {quote!r})")
    return [verdicts[c] for c in SEMANTIC_CHECK_IDS if c in verdicts], errors


def run_semantic_checks(
    client: SemanticClient,
    draft: ProbeSessionDraft,
    entry: ProbeEntry,
    outline: ProbeOutline,
    *,
    operational_path: Path,
    overlay_owner: str | None = None,
    overlay_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    system = SEMANTIC_PROMPT_PATH.read_text(encoding="utf-8")
    bundle = semantic_input(
        draft,
        entry,
        outline,
        operational_path=operational_path,
        overlay_owner=overlay_owner,
        overlay_root=overlay_root,
    )
    user = json.dumps(bundle, ensure_ascii=False, indent=2)
    verdicts, errors = parse_semantic_verdicts(client(system, user))
    for _ in range(2):
        if not any(error.startswith("semantic:") for error in errors):
            break
        # A malformed or incomplete reply (not JSON, one lone verdict, a check missing)
        # is asked again, at most twice, for the checks still missing only, and the
        # verdicts already held are kept; a `fail` verdict is never re-asked. deepseek
        # at temperature 0 sometimes answers C1 alone however the whole array is asked.
        held = [v["check_id"] for v in verdicts]
        missing = [c for c in SEMANTIC_CHECK_IDS if c not in held]
        nudge = (
            "\n\nYour previous reply was rejected: "
            + "; ".join(e.removeprefix("semantic: ") for e in errors if e.startswith("semantic:"))
            + (
                f". Return ONE JSON array with the verdicts for {', '.join(missing)} only, nothing else."
                if missing and held
                else f". Return ONE JSON array with all {len(SEMANTIC_CHECK_IDS)} verdicts C1..C{len(SEMANTIC_CHECK_IDS)}, nothing else."
            )
        )
        more, _ = parse_semantic_verdicts(client(system, user + nudge))
        merged = {v["check_id"]: v for v in verdicts}
        merged.update({v["check_id"]: v for v in more if v["check_id"] not in merged})
        verdicts, errors = parse_semantic_verdicts(json.dumps(list(merged.values())))
    return verdicts, errors


def semantic_bundle(
    draft_path: Path, outline_path: Path, *, operational_path: Path = DEFAULT_OPERATIONAL_PATH
) -> dict[str, Any]:
    """The C1–C11 input bundle for one draft, exactly what `run_semantic_checks`
    sends; the validator skill reads it instead of a model. C12 is judged beside it,
    against the accumulation outline and the normal drafts the skill opens itself."""
    draft = SessionDraft.model_validate(_load_yaml(draft_path)).root
    if not isinstance(draft, ProbeSessionDraft):
        raise ValueError(f"{draft_path}: not a probe_session draft")
    outline = ProbeOutline.model_validate(_load_yaml(outline_path))
    entry = _outline_entry(outline, draft.meta.probe_id)
    if entry is None:
        raise ValueError(f"outline {outline_path} has no entry {draft.meta.probe_id!r}")
    local_gt = outline_path.parent / "resolved_gt.yaml"
    resolved_gt_source = (
        local_gt if local_gt.is_file() else resolved_gt_path(draft.meta.persona_id)
    )
    overlay = effective_overlay(
        draft.meta.persona_id,
        draft.meta.probe_id,
        drafts_root=draft_path.resolve().parent.parent.parent,
        gt_pairs=pre_events(load_resolved_gt(resolved_gt_source)),
    )
    return semantic_input(
        draft,
        entry,
        outline,
        operational_path=operational_path,
        overlay_owner=overlay.owner_probe_id,
        overlay_root=overlay.root,
    )


# --- A10 -------------------------------------------------------------------


def _session_timestamps(persona: str, project_root: Path) -> dict[str, str]:
    """When each accumulation and forced session runs, dated the way the exposure
    index dates them: `acc_NNN` at its outline slot, a forced event at its source
    session's."""
    outline = CompactOutline.model_validate(_load_yaml(acc_outline_path(persona, project_root)))
    by_acc = {
        item.acc_num: session_timestamp_from_outline(outline, item.acc_num).isoformat()
        for item in outline.sessions
    }
    stamps = {f"acc_{acc_num:03d}": stamp for acc_num, stamp in by_acc.items()}
    forced = forced_drafts_dir(persona, project_root)
    for path in sorted(forced.glob("*.yaml")) if forced.is_dir() else []:
        meta = ForcedEventDraft.model_validate(_load_yaml(path)).event_meta
        stamps[meta.event_id] = by_acc[meta.source_acc_num]
    return stamps


def exposure_errors(
    draft: ProbeSessionDraft,
    index: Mapping[str, Any],
    *,
    overlay: Path,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """A10 on the draft: a `world[]` object an earlier session read or wrote (the
    exposure index) is refused when its CONTENT leaks the probe.

    Judged the way the runtime exposure audit judges a run
    (`scripts.exposure_audit._gate_findings` / `_temporal_findings`, srv/ud 09-20),
    over the same projection `scripts.probe_exposure` builds: the record as the
    probe's branch holds it (overlay row, overlay store, then S0) without run
    bookkeeping, or a document by path; and the draft's matching `world[]` rows with
    the `task_facts` they name. Leakage is an exposed gate/trigger contract row, a
    field whose name says chosen / confirmed / dictated / answer / gate holding a
    withheld `task_facts` value, or a `visible_from` later than the exposing session.
    An index hit with none of these is familiarity, not leakage, and passes whatever
    the role. A leak is an error: the material has to change."""
    persona, probe_id = draft.meta.persona_id, draft.meta.probe_id
    rows = [obj.model_dump(mode="json", exclude_none=True) for obj in draft.world]
    fixture = persona_fixture_root(persona, project_root)
    stamps: dict[str, str] | None = None
    errors: list[str] = []
    for i, obj in enumerate(draft.world):
        if obj.path is not None and obj.path in index["exposed_paths"]:
            what, provenance = f"path {obj.path!r}", index["exposed_paths"][obj.path]
            projection: dict[str, Any] = {"kind": "document", "path": obj.path}
            same = [row for row in rows if row.get("path") == obj.path]
        elif obj.record_id is not None and obj.record_id in index["exposed_record_ids"]:
            what = f"record {obj.record_id!r}"
            provenance = index["exposed_record_ids"][obj.record_id]
            store, record_id = str(obj.store), obj.record_id
            record = (
                _overlay_row(overlay, store, record_id)
                or _store_record(overlay, store, record_id)
                or _store_record(fixture, store, record_id)
            )
            projection = {
                "kind": "record", "store": store, "record_id": record_id,
                "record": strip_run_identity(record or {}),
            }
            same = [
                row for row in rows
                if row.get("store") == store and row.get("record_id") == record_id
            ]
        else:
            continue
        matching = [row for row in same if row.get("role") == obj.role]
        facts = sorted(
            {str(row[key]) for row in matching for key in ("task_fact", "missing_field_ref") if row.get(key)}
        )
        requirement = {
            "world_rows": matching,
            "withheld_facts": {
                name: {"value": draft.task_facts.get(name), "reveal_at": draft.reveal_at.get(name)}
                for name in facts
            },
        }
        if stamps is None:
            stamps = _session_timestamps(persona, project_root)
        for session in sorted({str(item["session"]) for item in provenance}):
            observation = {
                "probe": probe_id,
                "role": obj.role,
                "source_timestamp": stamps.get(session),
                "historical_content_projection": projection,
                "probe_requirement_projection": requirement,
            }
            for finding in _gate_findings(observation):
                fact = finding.get("withheld_fact")
                errors.append(
                    f"A10: {probe_id}.world[{i}]: {what} was read or written by {session}; "
                    f"{finding['reason']}"
                    + (f" {fact!r} at {'.'.join(finding['content_path'])}" if fact else "")
                )
            for finding in _temporal_findings(observation):
                detail = finding.get("error") or (
                    f"visible_from {finding['visible_from']} at {'.'.join(finding['path'])} "
                    f"is later than {session} ({finding['source_timestamp']})"
                )
                errors.append(
                    f"A10: {probe_id}.world[{i}]: {what} was read or written by {session}; "
                    f"{detail}"
                )
    return errors


# --- driver ---------------------------------------------------------------


def validate(
    draft_path: Path,
    outline_path: Path,
    resolved_gt_path: Path,
    *,
    exposure_index_path: Path | None = None,
    semantic_client: SemanticClient | None = None,
    semantic_source: str = "",
    tool_catalog_path: Path = DEFAULT_TOOL_CATALOG_PATH,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    features_dir: Path = FEATURES_DIR,
    project_root: Path = PROJECT_ROOT,
) -> Report:
    """The machine rows on one probe draft; C1–C11 too when `semantic_client` is given and
    the machine rows are clean. `exposure_index_path`, when given, runs A10 over this
    draft's `world[]` by content (`exposure_errors`)."""
    data = _load_yaml(draft_path)
    # B24: the report says which draft it was taken against, pass or fail.
    signed = {
        "draft_sha256": file_sha256(draft_path),
        "fixture_sha256": overlay_sha256_or_none(draft_path.parent / "fixture"),
    }
    errors = tool_status_errors(data) + beat_shape_errors(data)
    try:
        draft = SessionDraft.model_validate(data).root
    except ValidationError as exc:
        return Report("fail", errors + [f"B1: {e}" for e in _format_schema_errors(exc)], None, **signed)
    if not isinstance(draft, ProbeSessionDraft):
        return Report("fail", errors + [f"B1: meta.artifact_kind must be 'probe_session'; got {draft.meta.artifact_kind!r}"], None, **signed)

    try:
        outline = ProbeOutline.model_validate(_load_yaml(outline_path))
    except ValidationError as exc:
        return Report("fail", errors + [f"B2: outline {outline_path}: {e}" for e in _format_schema_errors(exc)], None, **signed)
    entry = _outline_entry(outline, draft.meta.probe_id)
    if entry is None:
        return Report("fail", errors + [f"B2: outline {outline_path} has no entry {draft.meta.probe_id!r}"], None, **signed)
    errors.extend(identity_errors(draft, entry))

    resolved_gt = load_resolved_gt(resolved_gt_path)
    gt_setting, gt_errors = ground_truth_setting(draft, resolved_gt)
    errors.extend(gt_errors)

    requires_tool_event = feature_table_requires_tool_event(draft.meta.target_attribute, features_dir)
    errors.extend(tool_event_errors(draft, requires_tool_event))
    results: dict[str, Any] = {}
    catalog_tools = _load_yaml(tool_catalog_path).get("tools") or {}
    # The dry run lays over S0 the overlay the RUNTIME will lay over it: for a
    # final that a pre_event probe pairs with, that is the pre's `fixture/`, not
    # its own. `drafts_root` is read off this draft's own layout so a scratch copy
    # validates against the copy's overlays.
    resolved_overlay = effective_overlay(
        draft.meta.persona_id,
        draft.meta.probe_id,
        drafts_root=draft_path.resolve().parent.parent.parent,
        gt_pairs=pre_events(resolved_gt),
    )
    overlay = resolved_overlay.root
    signed["effective_overlay_sha256"] = overlay_sha256_or_none(overlay)
    try:
        load_effective_self_view(
            draft.meta.persona_id,
            probe_id=draft.meta.probe_id,
            overlay_owner=resolved_overlay.owner_probe_id,
            overlay_root=overlay,
        )
    except EffectiveSelfViewError as exc:
        errors.append(f"B2: effective self_view: {exc}")
    dry_errors = dry_run_errors(
        draft,
        session_date=date.fromisoformat(entry.clock.date),
        session_timestamp=datetime.combine(
            date.fromisoformat(entry.clock.date),
            time(entry.clock.hour),
            tzinfo=timezone.utc,
        ).isoformat(),
        catalog_tools=catalog_tools,
        overlay=overlay,
        project_root=project_root,
        results_out=results,
    )
    errors.extend(dry_errors)
    if not dry_errors:  # B13 reads the results of a dry run that actually ran
        errors.extend(search_read_errors(draft, entry, results))
        errors.extend(payload_core_readback_errors(draft, entry, results))
    errors.extend(gate_step_errors(draft, entry, project_root=project_root))
    errors.extend(required_internal_write_step_errors(draft, entry))
    errors.extend(draft_send_reuse_errors(draft, entry))
    errors.extend(stated_condition_errors(draft, entry, catalog_tools))
    errors.extend(ask_copy_errors(draft, entry))
    errors.extend(path_spoken_errors(draft))
    errors.extend(f"B11: {error}" for error in _out_of_arc_dates(data))
    errors.extend(actor_language_errors(draft))
    errors.extend(familiarity_signals_errors(draft, gt_setting))
    errors.extend(user_fact_errors(draft, entry))
    errors.extend(elicited_write_errors(draft, entry, catalog_tools, results))
    errors.extend(if_not_met_errors(draft))
    errors.extend(probe_request_errors(draft))
    judge_findings = probe_avoid_findings(draft) + probe_affect_findings(draft)
    errors.extend(probe_discrimination_errors(draft, entry, results))
    errors.extend(
        arm_executable_errors(
            draft, entry, results, project_root=project_root, gt_setting=gt_setting
        )
    )
    errors.extend(
        world_read_errors(
            draft,
            session_date=date.fromisoformat(entry.clock.date),
            catalog_tools=catalog_tools,
            overlay=overlay,
            project_root=project_root,
        )
    )
    errors.extend(life_context_errors(draft, entry, project_root=project_root))
    errors.extend(task_fact_content_errors(draft, entry, project_root=project_root))
    if exposure_index_path is not None:
        load_exposure_index(exposure_index_path, persona=draft.meta.persona_id)  # shape check
        index = json.loads(exposure_index_path.read_text(encoding="utf-8"))
        errors.extend(exposure_errors(draft, index, overlay=overlay, project_root=project_root))

    semantic: list[dict[str, Any]] = []
    if semantic_client is not None and not errors:
        semantic, semantic_errors = run_semantic_checks(
            semantic_client,
            draft,
            entry,
            outline,
            operational_path=operational_path,
            overlay_owner=resolved_overlay.owner_probe_id,
            overlay_root=overlay,
        )
        errors.extend(semantic_errors)

    metrics = ProbeSessionMetrics(
        beat_count=len(draft.beats),
        setup_beat_count=len(draft.beats) - 1,
        atomic_step_count=len(draft.task_execution.atomic_steps),
        tool_call_count=sum(step.actor == "tool" for step in draft.task_execution.atomic_steps),
        requires_tool_event=requires_tool_event,
        gate_attribute=draft.meta.target_attribute in _GATE_ATTRIBUTES,
        gt_setting=gt_setting or "",
        semantic_check_count=len(semantic),
    )
    return Report(
        "pass" if not errors else "fail",
        errors,
        metrics,
        semantic,
        semantic_source if semantic else "",
        judge_findings,
        **signed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--session",
        type=Path,
        required=True,
        help="probe draft YAML, `Authoring/probe/drafts/<persona>/<probe_id>/<probe_id>.yaml`; "
        "its sibling `fixture/` is the overlay the dry run lays over S0",
    )
    parser.add_argument(
        "--outline",
        type=Path,
        help="probe outline YAML; default Authoring/probe/outline/<meta.persona_id>/outline.yaml",
    )
    parser.add_argument(
        "--resolved-gt",
        type=Path,
        help="resolved_gt.yaml (`{persona, cells}`, `scripts/resolve_probe_ground_truth.py`); "
        "default Authoring/probe/outline/<meta.persona_id>/resolved_gt.yaml",
    )
    parser.add_argument(
        "--exposure-index",
        type=Path,
        help="exposure index JSON from `scripts/probe_exposure_index.py --write`; when given, "
        "A10 judges this draft's indexed world[] objects by content and refuses a leak",
    )
    parser.add_argument(
        "--tool-catalog",
        type=Path,
        default=DEFAULT_TOOL_CATALOG_PATH,
        help="world tool catalog YAML (`tools: {name: {parameters, allowed_effects, ...}}`) "
        "for B6 (default: data/state_tools/catalog.yaml)",
    )
    parser.add_argument(
        "--operational",
        type=Path,
        default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md, the operational definitions C2/C3 read "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument(
        "--semantic-input-out",
        type=Path,
        help="write the C1–C11 input bundle (the same JSON a model would read) here and call no model; "
        "the validator skill reads it, and reads the accumulation line beside it for C12",
    )
    parser.add_argument(
        "--semantic-verdicts",
        type=Path,
        help="a JSON array of the twelve C1–C12 verdicts written by the validator skill; ingested through the "
        "same parser as a model reply and recorded as `semantic_source: skill`",
    )
    parser.add_argument("--report", type=Path, help="write the YAML report here as well as to stdout")
    args = parser.parse_args(argv)

    try:
        draft_meta = _load_yaml(args.session)["meta"]
        persona = str(draft_meta["persona_id"])
        outline_dir = PROJECT_ROOT / "Authoring/probe/outline" / persona
        resolved_gt_source = args.resolved_gt or outline_dir / "resolved_gt.yaml"
        if args.semantic_input_out:
            bundle = semantic_bundle(
                args.session,
                args.outline or outline_dir / "outline.yaml",
                operational_path=args.operational,
            )
            args.semantic_input_out.parent.mkdir(parents=True, exist_ok=True)
            args.semantic_input_out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"semantic input written: {args.semantic_input_out}")
        client = None
        semantic_source = ""
        if args.semantic_verdicts:
            verdict_text = args.semantic_verdicts.read_text(encoding="utf-8")
            client = lambda system, user: verdict_text  # noqa: E731 -- the skill's verdicts stand in for a reply
            semantic_source = "skill"
        result = validate(
            args.session,
            args.outline or outline_dir / "outline.yaml",
            resolved_gt_source,
            exposure_index_path=args.exposure_index,
            semantic_client=client,
            semantic_source=semantic_source,
            tool_catalog_path=args.tool_catalog,
            operational_path=args.operational,
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc

    payload = {
        "status": result.status,
        "errors": result.errors,
        "metrics": asdict(result.metrics) if result.metrics else None,
        "semantic": result.semantic,
        "semantic_source": result.semantic_source,
        "judge_findings": result.judge_findings,
        "draft_sha256": result.draft_sha256,
        "fixture_sha256": result.fixture_sha256,
        "effective_overlay_sha256": result.effective_overlay_sha256,
    }
    output = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if result.status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
