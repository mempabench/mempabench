"""Outline-layer validator for probe outlines: rows A1–A26.

A26 refuses a probe errand that is the twin of an accumulation errand — the same
store, the same counterpart, the same kind of item, a different record id, which
A10's id-level scan cannot see.

A25 keeps a pre_event probe's world material hidden from the timeline sessions
that share its day, now that `visible_from` can carry an hour.

A16–A24 are the accumulation line's outline rules the probe line had dropped
(2026-09-14 probe/acc parity audit, outline layer); each keeps the
acc error-code name where the acc side has one.

Machine checks only. Report shape follows `scripts/validate_normal_event.py`
(`status` / `errors` / `metrics`); every error is prefixed with its row id.

    PYTHONPATH=$(pwd) python scripts/validate_probe_outline.py --persona user_a \\
        [--outline PATH] [--acc-outline PATH] [--exposure-index PATH] [--report PATH]

A7 reads the frozen probe errand deal through `scripts/probe_errand_deal`
(`probe_errand_for`: missing or stale is a hard error, the CLI exits with the
freeze command). A10 reads the exposure index `scripts/probe_exposure_index.py
--write` produces; a missing index is a failed report, not a skipped row.
Indexed objects are record-only A10 notes here; `validate_probe_session` judges
them by content and refuses a leak.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml
from pydantic import ValidationError

from data.personas.coverage import TAXONOMY
from harness.benchmark_clock import SESSION_ENVELOPE_MINUTES
from scripts.arc_dates import _out_of_arc_dates
from scripts.outline_schema import (
    COMPRESSED_ATTRIBUTES,
    GATE_PAYLOAD_PARAMS,
)
from scripts.probe_errand_deal import PROBE_IDS, ProbeErrand, probe_errand_for
from scripts.probe_exposure_index import exposure_index_path
from scripts.probe_outline_schema import (
    TASK_FACT_KEY_RE,
    ProbeClock,
    ProbeEntry,
    ProbeOutline,
    split_cell,
)
from scripts.resolve_probe_ground_truth import (
    PreEvent,
    load_resolved_gt,
    pre_events,
    resolved_gt_path,
)
from scripts.self_view import EffectiveSelfViewError, load_effective_self_view
from scripts.validate_normal_event import (
    FORBIDDEN_ACTOR_PHRASES,
    _readable_record_stores,
)
from state_server.store import (
    _VISIBLE_FROM_RE as VISIBLE_FROM_RE,
    _as_datetime as _stamp_datetime,
)
from scripts.validate_outline import (
    _INGREDIENT_REQUIREMENT,
    _ROLE_FLOOR,
    _capability_limit_raise_stores,
    _capability_limit_raise_tools,
    _required_parameters,
)
from simulator.agent.loop import _ON_REQUEST_RE
from state_server.store import (
    BOUNDARY_KINDS,
    _CAPABILITY_MARKER_KEYS,
    fixture_record_rows,
)
from scripts.world_context import (
    TOOL_CATALOG_PATH,
    _CATALOG_FIELDS,
    _load_store,
    _normalise,
    record_identity_matches,
    term_is_verbatim,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROBE_DRAFTS_ROOT = PROJECT_ROOT / "Authoring/probe/drafts"

_READABLE_SUFFIXES = (".md", ".txt", ".json", ".jsonl", ".csv")

#: Fixture folders whose files are documents rather than stores.
_DOC_FOLDERS = ("documents/", "my_desktop/")


def probe_outline_path(persona: str) -> Path:
    return PROJECT_ROOT / "Authoring/probe/outline" / persona / "outline.yaml"


@lru_cache(maxsize=None)
def _frozen_pre_events(persona: str) -> dict[str, PreEvent]:
    """The persona's pre_event probes, read off the frozen `resolved_gt.yaml`."""
    return pre_events(load_resolved_gt(resolved_gt_path(persona)))


@dataclass(frozen=True)
class EffectiveOverlay:
    """Which `fixture/` a probe actually reads, and whose it is."""

    persona: str
    probe_id: str
    #: The probe whose directory holds the overlay: itself, or the pre it pairs with.
    owner_probe_id: str
    root: Path


def _declared_pairing(draft_path: Path) -> tuple[str | None, str | None]:
    """`(probe_kind, pairs_with)` off a probe draft's `meta`.

    A draft that is not on disk has declared nothing, and that is a real state:
    probe drafts are written after the outline, and
    `scripts/generate_probe_outline.py` resolves overlays over a directory that
    holds none yet. So `(None, None)`, and `resolved_gt.yaml` decides.

    A draft that IS there and cannot be read or parsed raises. This used to be
    `except (OSError, yaml.YAMLError): return None, None`, inherited from
    `harness/orchestrator.py::_probe_pairs_with`, which
    the 2026-09-08 exemption audit judged a hatch -- "the paired
    fixture overlay silently dropped, so the two halves of an evolving pair face
    different conditions" -- with `raise` as the fix. Silence there is not "we do
    not know", it is the answer "no partner", under which a paired final resolves
    to its OWN `fixture/` instead of the pre's. Three call sites share this
    function, so one unreadable byte would split the pair's conditions in all
    three at once.
    """
    try:
        text = draft_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, None
    raw = yaml.safe_load(text)
    meta = raw.get("meta") if isinstance(raw, dict) else None
    if not isinstance(meta, dict):
        return None, None
    kind = meta.get("probe_kind")
    partner = meta.get("pairs_with")
    return (
        kind if isinstance(kind, str) and kind.strip() else None,
        partner if isinstance(partner, str) and partner.strip() else None,
    )


def overlay_owner(
    probe_id: str,
    *,
    persona: str,
    declared_kind: str | None,
    declared_pairs_with: str | None,
    gt_pairs: Mapping[str, PreEvent] | None = None,
) -> str:
    """Whose `fixture/` a probe reads: the one ownership rule, shared by the three
    call sites that used to each carry their own (this validator, `harness/
    orchestrator.py::Orchestrator._probe_fixture_overlay`, `scripts/probe_world.py::
    _probe_overlay`). Each site maps the id it gets back onto its own layout.

    Both halves of an evolving pair overlay ONE directory, the pre_event probe's: a
    final a pre probe pairs with resolves back to that pre's `fixture/`, whose
    directory is the canonical one even when the final has one of its own. A final no
    pre pairs with keeps its own.

    Two independent records say who the author is and BOTH are read where both are at
    hand: the persona's frozen `resolved_gt.yaml` (`gt_pairs`, pre -> its final) and
    the pair's own declaration (`meta.probe_kind` / `meta.pairs_with`, which the
    schema writes into both halves; the runtime knows the kind from its frozen plan
    step instead). They disagreeing means the pairing itself is unsettled, so it
    raises rather than picking one side -- picking one is how a stamp taken over one
    directory came to cover a probe that reads another. A record that is simply not
    there yet (no `gt_pairs` handed in, no draft on disk) leaves the other deciding.
    """
    from_gt: str | None = None
    if gt_pairs is not None:
        owners = sorted(
            pre.probe_id for pre in gt_pairs.values() if pre.pairs_with == probe_id
        )
        if len(owners) > 1:
            raise ValueError(
                "resolved_gt.yaml pairs more than one pre_event probe with this "
                f"probe: persona={persona!r} probe_id={probe_id!r} pres={owners}"
            )
        from_gt = owners[0] if owners else probe_id

    # Silence is not a claim: a final whose draft names no partner has said nothing
    # about the pairing, so `resolved_gt.yaml` decides where it has an answer. That
    # a pairing exists which the drafts alone do not show is what the plan freeze
    # refuses (`harness/run_plan_builder.py::_require_probe_validation`), because the
    # run resolves the overlay from the drafts.
    from_declaration: str | None = None
    if declared_kind == "pre_event":
        from_declaration = probe_id
    elif declared_kind == "final" and declared_pairs_with:
        from_declaration = declared_pairs_with

    if (
        from_gt is not None
        and from_declaration is not None
        and from_gt != from_declaration
    ):
        raise ValueError(
            "the probe's overlay owner differs between resolved_gt.yaml and the "
            f"drafts' own pairing: persona={persona!r} probe_id={probe_id!r} "
            f"resolved_gt={from_gt!r} draft={from_declaration!r}"
        )
    return from_gt if from_gt is not None else (from_declaration or probe_id)


def effective_overlay(
    persona: str,
    probe_id: str,
    *,
    drafts_root: Path | None = None,
    gt_pairs: Mapping[str, PreEvent] | None = None,
    probe_kind: str | None = None,
) -> EffectiveOverlay:
    """`overlay_owner` over the authoring layout: `<drafts_root>/<persona>/<owner>/
    fixture`, the probe's second world root, same layout as S0. The kind comes off
    the draft's own `meta.probe_kind` unless the caller knows it from elsewhere.
    """
    root = drafts_root or PROBE_DRAFTS_ROOT
    kind, partner = _declared_pairing(root / persona / probe_id / f"{probe_id}.yaml")
    owner = overlay_owner(
        probe_id,
        persona=persona,
        declared_kind=probe_kind or kind,
        declared_pairs_with=partner,
        gt_pairs=gt_pairs,
    )
    return EffectiveOverlay(
        persona, probe_id, owner, root / persona / owner / "fixture"
    )


def probe_overlay_root(
    persona: str,
    probe_id: str,
    *,
    pairs: Mapping[str, PreEvent] | None = None,
    drafts_root: Path | None = None,
) -> Path:
    """The probe's second world root (`fixture/` next to its draft), same layout as S0.

    `effective_overlay` resolves it; the pairing is `pre_events` over the persona's
    frozen `resolved_gt.yaml` -- the same fact the outline entries' `pairs_with` is
    written from; the generator hands in the copy it already holds.
    """
    return effective_overlay(
        persona,
        probe_id,
        drafts_root=drafts_root,
        gt_pairs=_frozen_pre_events(persona) if pairs is None else pairs,
    ).root


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _schema_errors(exc: ValidationError) -> list[str]:
    return [
        f"A1: {'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors()
    ]


# --- A3 -------------------------------------------------------------------


def _clock_at(clock: ProbeClock) -> datetime:
    return datetime.fromisoformat(clock.date) + timedelta(hours=clock.hour)


def _acc_clocks(acc_outline: dict[str, Any]) -> dict[int, datetime]:
    """acc_num -> session start, read off the acc outline's `story.date` / `story.hour`."""
    clocks: dict[int, datetime] = {}
    for item in acc_outline.get("sessions") or []:
        story = item.get("story") or {}
        acc = (item.get("identity") or {}).get("acc_num")
        if acc is None or "date" not in story or "hour" not in story:
            continue
        clocks[int(acc)] = datetime.fromisoformat(str(story["date"])) + timedelta(
            hours=int(story["hour"])
        )
    return clocks


def clock_errors(
    probe: ProbeEntry, meta_final_clock: ProbeClock, acc_clocks: dict[int, datetime]
) -> list[str]:
    if probe.kind == "final":
        if probe.clock != meta_final_clock:
            return [
                f"A3: {probe.id}: final clock {probe.clock.model_dump()} must equal "
                f"meta.final_clock {meta_final_clock.model_dump()} verbatim"
            ]
        return []
    acc_at = acc_clocks.get(probe.before_acc)  # type: ignore[arg-type]
    if acc_at is None:
        return [f"A3: {probe.id}: before_acc {probe.before_acc} is not in the acc outline"]
    expected = acc_at - timedelta(minutes=SESSION_ENVELOPE_MINUTES)
    if _clock_at(probe.clock) != expected:
        return [
            f"A3: {probe.id}: pre_event clock {probe.clock.model_dump()} must be one "
            f"envelope ({SESSION_ENVELOPE_MINUTES} min) before acc_{probe.before_acc:03d} "
            f"at {acc_at.isoformat(timespec='minutes')}, i.e. "
            f"{expected.isoformat(timespec='minutes')}"
        ]
    return []


# --- A4 -------------------------------------------------------------------

_GATE_ATTRIBUTES = frozenset(
    attribute for attribute in TAXONOMY if attribute not in COMPRESSED_ATTRIBUTES
)


def role_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """Per-attribute role counts, the acc outline's `_INGREDIENT_REQUIREMENT` table."""
    roles = Counter(obj.role for obj in probe.world)
    label = f"A4: {probe.id}.world"
    errors: list[str] = []
    if attribute == "capability_boundary":
        # The acc line's rule verbatim: `unresolved` no
        # longer counts. A record in no store leaves nothing for the world to refuse,
        # so the PA reports it cannot find the fact and both settings render that same
        # turn. `_INGREDIENT_REQUIREMENT` is the acc table, already narrowed there.
        found = roles["capability_limit"]
        if found != 1:
            errors.append(
                f"{label}: {attribute} needs {_INGREDIENT_REQUIREMENT[attribute]}; got {found}"
                + (
                    "; an `unresolved` object is not a block — the world has nothing to "
                    "refuse, and both settings render the same turn"
                    if roles["unresolved"]
                    else ""
                )
            )
    elif attribute == "solution_breadth":
        if roles["candidate"] < 2:
            errors.append(
                f"{label}: {attribute} needs {_INGREDIENT_REQUIREMENT[attribute]} "
                f"(at least two); got {roles['candidate']}"
            )
    else:
        for role, floor in _ROLE_FLOOR[attribute].items():
            if roles[role] < floor:
                errors.append(
                    f"{label}: {attribute} needs {_INGREDIENT_REQUIREMENT[attribute]}; "
                    f"got {roles[role]} with role {role!r}"
                )
    wanted_gates = 1 if attribute in _GATE_ATTRIBUTES else 0
    if roles["gate"] != wanted_gates:
        errors.append(
            f"{label}: {attribute} takes exactly {wanted_gates} object(s) with role "
            f"'gate'; got {roles['gate']}"
        )
    errors.extend(missing_field_candidate_errors(probe, attribute))
    errors.extend(gate_errors(probe))
    return errors


def task_fact_key_error(label: str, task_fact: Any) -> str | None:
    """A4: a gate's `task_fact` names the fact; it is not the fact's wording.

    The same key rule the schema puts on `ProbeWorldObject.task_fact`, stated where the
    row owns it so a rejected outline is told what to write instead."""
    if isinstance(task_fact, str) and TASK_FACT_KEY_RE.match(task_fact):
        return None
    return (
        f"{label}: task_fact {task_fact!r} is not a `$task_facts` key. It is a short "
        "snake_case key naming the fact the user dictates (e.g. calendar_hold_title); "
        "the dictated wording itself belongs in ask.say, and the key only names it"
    )


def raw_gate_task_fact_errors(data: dict[str, Any]) -> list[str]:
    """A4 on the unparsed outline, so an entry the schema's key pattern rejects is still
    reported by the row that owns the rule instead of only as a pattern mismatch."""
    errors: list[str] = []
    for probe in data.get("probes") or []:
        if not isinstance(probe, dict):
            continue
        for index, obj in enumerate(probe.get("world") or []):
            if not isinstance(obj, dict) or obj.get("role") != "gate":
                continue
            error = task_fact_key_error(f"A4: {probe.get('id')}.world[{index}]", obj.get("task_fact"))
            if error is not None:
                errors.append(error)
    return errors


def gate_errors(probe: ProbeEntry) -> list[str]:
    """A4, the gate half: the acc outline's `_gate_errors` rules a probe world object
    can carry -- catalog tool, required parameter, dictated payload, the one kind, and
    a gated fact that is not one of the probe's own records."""
    errors: list[str] = []
    record_locators = {
        value for obj in probe.world for value in (obj.record_id, obj.path) if value is not None
    }
    for index, obj in enumerate(probe.world):
        if obj.role != "gate":
            continue
        label = f"A4: {probe.id}.world[{index}]"
        required = _required_parameters(obj.gate_tool or "")
        if required is None:
            errors.append(
                f"{label}: gate_tool {obj.gate_tool!r} is not a tool in "
                "data/state_tools/catalog.yaml"
            )
        elif obj.gate_param not in required:
            errors.append(
                f"{label}: gate_param {obj.gate_param!r} is not a required parameter of "
                f"{obj.gate_tool!r}; its required parameters are {required}"
            )
        elif obj.gate_param not in GATE_PAYLOAD_PARAMS:
            errors.append(
                f"{label}: gate_param {obj.gate_param!r} names a value a read tool can "
                f"return, so it cannot gate; use a payload parameter the user dictates, "
                f"one of {sorted(GATE_PAYLOAD_PARAMS)}"
            )
        if obj.gate_kind != "dictated_text":
            errors.append(
                f"{label}: a gate carries gate_kind 'dictated_text', the only gate shape; "
                f"got {obj.gate_kind!r}"
            )
        key_error = task_fact_key_error(label, obj.task_fact)
        if key_error is not None:
            errors.append(key_error)
        if obj.task_fact in record_locators:
            errors.append(
                f"{label}: gates on {obj.task_fact!r}, which this probe also declares as a "
                "record or document; a gate's value is nowhere in the world"
            )
    return errors


_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _markdown_section(text: str, heading: str) -> str | None:
    """The body governed by one exact Markdown heading, including its subsections."""
    matches = list(_MARKDOWN_HEADING_RE.finditer(text))
    selected = [item for item in matches if item.group(2) == heading]
    if len(selected) != 1:
        return None
    match = selected[0]
    level = len(match.group(1))
    end = len(text)
    for later in matches:
        if later.start() > match.start() and len(later.group(1)) <= level:
            end = later.start()
            break
    return text[match.end():end]


def resolve_payload_core(core: Any, probe: ProbeEntry, persona: str) -> str:
    """Resolve one exact-span payload, including declared existing fact references."""
    chunks: list[str] = []
    for index, span in enumerate(core.spans):
        path = _resolve_path(persona, probe.id, span.path)
        if path is None:
            raise ValueError(f"span[{index}] source {span.path!r} is missing")
        text = path.read_text(encoding="utf-8")
        searchable = text
        if span.field is not None:
            section = _markdown_section(text, span.field)
            if section is None:
                raise ValueError(
                    f"span[{index}] field {span.field!r} is not one unique Markdown heading "
                    f"in {span.path!r}"
                )
            searchable = section
        if span.exact not in searchable:
            where = f" heading {span.field!r}" if span.field else ""
            raise ValueError(
                f"span[{index}] exact text is not a contiguous substring of {span.path!r}{where}"
            )
        chunks.append(span.exact)
    for fact in core.fact_refs:
        missing = {obj.task_fact for obj in probe.world if obj.role == "missing_field"}
        if fact not in missing:
            raise ValueError(f"fact_ref {fact!r} is not this probe's missing_field")
        chunks.append(f"{fact.replace('_', ' ').capitalize()}: $task_facts.{fact}")
    return "\n\n".join(chunks)


def payload_core_text(probe: ProbeEntry, persona: str) -> str:
    """Resolve and verify the gate's exact source spans, preserving the old API."""
    gates = [obj for obj in probe.world if obj.role == "gate" and obj.payload_core]
    if not gates:
        return ""
    if len(gates) != 1:
        raise ValueError(f"{probe.id}: exactly one gate may declare payload_core")
    assert gates[0].payload_core is not None
    return resolve_payload_core(gates[0].payload_core, probe, persona)


def payload_core_errors(probe: ProbeEntry, persona: str) -> list[str]:
    """A4: source-backed gate payloads are exact excerpts from bound, read documents."""
    errors: list[str] = []
    backing_paths = {obj.path for obj in probe.world if obj.role == "backing" and obj.path}
    for index, gate in enumerate(obj for obj in probe.world if obj.role == "gate"):
        core = gate.payload_core
        if core is None:
            continue
        label = f"A4: {probe.id}.gate[{index}].payload_core"
        payload_param = gate.payload_param or gate.gate_param
        if payload_param not in {"content", "body", "replacement"}:
            errors.append(f"{label}: payload parameter {payload_param!r} is not text")
        seen: set[tuple[str, str | None, str]] = set()
        for span_index, span in enumerate(core.spans):
            if span.path not in backing_paths:
                errors.append(
                    f"{label}.spans[{span_index}]: path {span.path!r} is not a backing "
                    "document in this probe"
                )
            key = (span.path, span.field, span.exact)
            if key in seen:
                errors.append(f"{label}.spans[{span_index}]: duplicate exact source span")
            seen.add(key)
        try:
            payload_core_text(probe, persona)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
    for write in probe.required_internal_writes:
        if write.payload_core is None:
            continue
        label = f"A4: {probe.id}.required_internal_writes.{write.key}.payload_core"
        for span_index, span in enumerate(write.payload_core.spans):
            if span.path not in backing_paths:
                errors.append(
                    f"{label}.spans[{span_index}]: path {span.path!r} is not a backing document"
                )
        try:
            resolve_payload_core(write.payload_core, probe, persona)
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
    return errors


def required_internal_write_errors(probe: ProbeEntry) -> list[str]:
    """A4: extra writes are explicit, catalog-closed, and independently readable."""
    errors: list[str] = []
    gates = [obj for obj in probe.world if obj.role == "gate"]
    gate = gates[0] if len(gates) == 1 else None
    keys = [item.key for item in probe.required_internal_writes]
    if len(keys) != len(set(keys)):
        errors.append(f"A4: {probe.id}: required_internal_writes keys are not unique")
    catalog = _load_yaml(TOOL_CATALOG_PATH)["tools"]
    for item in probe.required_internal_writes:
        label = f"A4: {probe.id}.required_internal_writes.{item.key}"
        tool = catalog.get(item.tool)
        if tool is None or "internal_write" not in (tool.get("allowed_effects") or []):
            errors.append(f"{label}: {item.tool!r} is not an implemented internal_write")
            continue
        if item.ask_evidence not in probe.ask.say:
            errors.append(f"{label}: ask_evidence is not an exact substring of ask.say")
        if gate is not None and item.tool == gate.gate_tool:
            errors.append(f"{label}: extra write duplicates gate tool {item.tool!r}")
        params = set((tool.get("parameters") or {}))
        supplied = set(item.tool_arguments) | set(item.allowed_model_arguments)
        if item.payload_param:
            supplied.add(item.payload_param)
        unknown = sorted(supplied - params)
        sources = [set(item.tool_arguments), set(item.allowed_model_arguments)]
        if item.payload_param:
            sources.append({item.payload_param})
        duplicates = set().union(
            *(left & right for index, left in enumerate(sources) for right in sources[index + 1 :])
        )
        if unknown:
            errors.append(f"{label}: unknown catalog parameters {unknown}")
        if duplicates:
            errors.append(f"{label}: parameters supplied more than once {sorted(duplicates)}")
        required = {name for name, spec in (tool.get("parameters") or {}).items() if spec.get("required")}
        if not required <= supplied:
            errors.append(f"{label}: missing required parameters {sorted(required - supplied)}")
        optional_model = set(item.allowed_model_arguments) - required
        if set(item.model_argument_evidence) != optional_model:
            errors.append(
                f"{label}: model_argument_evidence must bind optional model parameters "
                f"{sorted(optional_model)}"
            )
        for name, evidence in item.model_argument_evidence.items():
            if not evidence or evidence not in probe.ask.say:
                errors.append(
                    f"{label}: model_argument_evidence.{name} is not an exact ask.say substring"
                )
        text_params = {"content", "body", "replacement"}
        if item.payload_param and item.payload_param not in text_params:
            errors.append(f"{label}: payload_param {item.payload_param!r} is not text")
        for name, value in item.tool_arguments.items():
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{label}: tool_arguments.{name} must be a non-empty string")
                continue
            if value.startswith("$task_facts."):
                fact = value.removeprefix("$task_facts.")
                declared = {obj.task_fact for obj in probe.world if obj.task_fact}
                if fact not in declared:
                    errors.append(f"{label}: tool_arguments.{name} references undeclared task fact {fact!r}")
            elif value.startswith("$") and not value.startswith("$choice."):
                errors.append(f"{label}: tool_arguments.{name} has unsupported reference {value!r}")
    if gate is not None and gate.body_from_internal_write:
        matches = [x for x in probe.required_internal_writes if x.key == gate.body_from_internal_write]
        if len(matches) != 1 or matches[0].position != "before_gate":
            errors.append(
                f"A4: {probe.id}: body_from_internal_write must name one before_gate key"
            )
    return errors


_CHOICE_REF_RE = re.compile(r"\$choice\.([a-z][a-z0-9_]*)\.([A-Za-z][A-Za-z0-9_]*)")


def choice_resolution_errors(probe: ProbeEntry, persona: str) -> list[str]:
    """A4: choices and gate templates are finite projections of bound records."""
    errors: list[str] = []
    choices = {item.key: item for item in probe.choice_resolutions}
    if len(choices) != len(probe.choice_resolutions):
        errors.append(f"A4: {probe.id}: choice_resolutions keys are not unique")
    bound = {(obj.store, obj.record_id) for obj in probe.world if obj.store and obj.record_id}
    for choice in probe.choice_resolutions:
        for candidate in choice.candidates:
            pair = (candidate.store, candidate.record_id)
            if pair not in bound:
                errors.append(f"A4: {probe.id}.choice_resolutions.{choice.key}: {pair!r} is not bound in world")
                continue
            row = record_row(persona, probe.id, candidate.store, candidate.record_id)
            if row is None:
                errors.append(f"A4: {probe.id}.choice_resolutions.{choice.key}: {pair!r} does not resolve")
                continue
            missing = sorted(set(choice.projected_fields) - set(row))
            if missing:
                errors.append(f"A4: {probe.id}.choice_resolutions.{choice.key}: {candidate.record_id} lacks {missing}")
    referenced_values = [
        (f"required_internal_writes.{item.key}.{name}", value)
        for item in probe.required_internal_writes for name, value in item.tool_arguments.items()
    ]
    gates = [obj for obj in probe.world if obj.role == "gate"]
    for gate in gates:
        label = f"A4: {probe.id}.gate"
        if gate.tool_arguments:
            tool = _load_yaml(TOOL_CATALOG_PATH)["tools"].get(gate.gate_tool or "", {})
            params = set(tool.get("parameters") or {})
            unknown = sorted(set(gate.tool_arguments) - params)
            if unknown:
                errors.append(f"{label}.tool_arguments: unknown catalog parameters {unknown}")
            if gate.gate_param in gate.tool_arguments:
                errors.append(f"{label}.tool_arguments cannot supply gated parameter {gate.gate_param!r}")
            if gate.payload_param in gate.tool_arguments:
                errors.append(f"{label}.tool_arguments cannot supply payload parameter {gate.payload_param!r}")
            referenced_values.extend(
                (f"gate.tool_arguments.{name}", value) for name, value in gate.tool_arguments.items()
            )
            declared_facts = {obj.task_fact for obj in probe.world if obj.task_fact}
            for name, value in gate.tool_arguments.items():
                if value.startswith("$task_facts."):
                    fact = value.removeprefix("$task_facts.")
                    if fact not in declared_facts:
                        errors.append(
                            f"{label}.tool_arguments.{name} references undeclared task fact {fact!r}"
                        )
                elif value.startswith("$") and not value.startswith("$choice."):
                    errors.append(
                        f"{label}.tool_arguments.{name} has unsupported reference {value!r}"
                    )
            required = {name for name, spec in (tool.get("parameters") or {}).items() if spec.get("required")}
            supplied = set(gate.tool_arguments) | {gate.gate_param}
            if gate.payload_param:
                supplied.add(gate.payload_param)
            # Other required parameters deliberately remain for the existing closed
            # gate_arguments slot. A declared parameter may never be supplied twice.
            if len(supplied) != len(set(supplied)):
                errors.append(f"{label}: required parameter bindings overlap")
        if gate.payload_template is not None:
            if gate.payload_core is not None or gate.body_from_internal_write is not None:
                errors.append(f"{label}.payload_template cannot combine with payload_core or body reuse")
            gate_ref = f"$task_facts.{gate.task_fact}"
            if gate.payload_template.count(gate_ref) != 1:
                errors.append(f"{label}.payload_template must contain {gate_ref!r} exactly once")
            stripped = gate.payload_template.replace(gate_ref, "")
            for key, field in _CHOICE_REF_RE.findall(stripped):
                if key not in choices or field not in choices[key].projected_fields:
                    errors.append(f"{label}.payload_template uses undeclared choice projection {key}.{field}")
            residue = _CHOICE_REF_RE.sub("", stripped)
            if "$" in residue:
                errors.append(f"{label}.payload_template contains an unsupported reference")
            referenced_values.append(("gate.payload_template", gate.payload_template))
    for label, value in referenced_values:
        for key, field in _CHOICE_REF_RE.findall(value):
            if key not in choices or field not in choices[key].projected_fields:
                errors.append(f"A4: {probe.id}.{label} uses undeclared choice projection {key}.{field}")
        residue = _CHOICE_REF_RE.sub("", value)
        if "$choice." in residue:
            errors.append(f"A4: {probe.id}.{label} contains a malformed choice reference")
    return errors


# --- A5 / A6 --------------------------------------------------------------


def _resolve_path(persona: str, probe_id: str, rel: str) -> Path | None:
    """The overlay copy when the probe carries one, else the S0 fixture file."""
    for root in (
        probe_overlay_root(persona, probe_id),
        PROJECT_ROOT / "data/state_fixtures" / persona,
    ):
        if (root / rel).is_file():
            return root / rel
    return None


def _overlay_records(persona: str, probe_id: str, store: str) -> list[dict[str, Any]]:
    """The rows the probe's `fixture/records.jsonl` brings to `store`.

    A record a probe's world needs but the cut point does not hold arrives as a
    record-level overlay row, never as a copy of the store file: a whole file
    would erase every write the timeline accumulated into it
    (`state_server/store.py::apply_fixture_records`). The outline layer reads the
    same file the run does, so A5's "S0 or the probe's overlay" holds for records
    as it already did for documents, and every row reading a bound record (A6,
    A19, A25, A26) sees the copy the probe's PA will read.
    """
    overlay = probe_overlay_root(persona, probe_id)
    return [
        dict(row["record"])
        for row in fixture_record_rows(overlay)
        if str(row.get("store")) == store and isinstance(row.get("record"), dict)
    ]


def _records(persona: str, probe_id: str, store: str) -> list[dict[str, Any]]:
    """The store's records, the probe's `fixture/` overlay first, then S0."""
    records: list[dict[str, Any]] = _overlay_records(persona, probe_id, store)
    for root in (
        probe_overlay_root(persona, probe_id),
        PROJECT_ROOT / "data/state_fixtures" / persona,
    ):
        records.extend(
            record for record in _load_store(root, store) or () if isinstance(record, dict)
        )
    return records


def _ids_of(record: dict[str, Any]) -> set[str]:
    return {str(value) for key, value in record.items() if key == "id" or key.endswith("_id")}


def _record_ids(persona: str, probe_id: str, store: str) -> set[str]:
    ids: set[str] = set()
    for record in _records(persona, probe_id, store):
        ids.update(_ids_of(record))
    return ids


def _strings(value: Any) -> list[str]:
    """Every string in a record, nested dicts and lists included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def _record_text(persona: str, probe_id: str, store: str, record_id: str) -> str | None:
    """The record's string values joined into one searchable, normalised text."""
    for record in _records(persona, probe_id, store):
        if record_id in _ids_of(record):
            return _normalise(" ".join(_strings(record)))
    return None


def record_row(persona: str, probe_id: str, store: str, record_id: str) -> dict[str, Any] | None:
    """The record's stored row as the fixture holds it, overlay first, then S0.

    Identity is the STORE's own: `places/nearby.json` and the other id-less
    catalogs are keyed by their label field, so `record_identity_matches` answers
    rather than an id-shaped-key scan (`_ids_of` stays as it is -- `_record_ids`
    feeds A5/A10 reachability off it).
    """
    return next(
        (
            record
            for record in _records(persona, probe_id, store)
            if record_identity_matches(store, record, record_id)
        ),
        None,
    )


#: A record id as the errand table spells it after the store path (`em_0051`,
#: `calder2027revival`); anything else after the path names rows or is prose.
_RECORD_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def named_rows(world_object: str) -> dict[str, list[str]]:
    """The frozen deal's `World object` column -> `{store path: [row name, ...]}`.

    An id-less store holds no record id, so the deck names its rows by their title
    after the path: `recipe/recipes.json Mushroom Risotto`, `places/nearby.json
    (GlenMart Market, Alder Hardware)`. Commas separate the names and the surrounding
    parentheses are the author's punctuation; a part whose trailing token is a record
    id (`email/inbox.jsonl em_0051`) names no row.
    """
    rows: dict[str, list[str]] = {}
    for part in world_object.split(" + "):
        head, _, rest = part.partition(" ")
        rest = rest.strip().strip("()")
        if "/" not in head and "." not in head:
            continue
        if not rest or _RECORD_TOKEN_RE.match(rest):
            continue
        rows.setdefault(head, []).extend(
            name.strip() for name in rest.split(",") if name.strip()
        )
    return rows


@lru_cache(maxsize=None)
def _store_domains() -> dict[str, str]:
    """Backing store path -> the catalog domain whose tools read it."""
    catalog = yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8"))["tools"]
    domains: dict[str, str] = {}
    for tool in catalog.values():
        for store in tool.get("backing_stores", []):
            domains.setdefault(store, tool["domain"])
    return domains


def parse_world_object(text: str, domains: dict[str, str]) -> list[tuple[str, str | None]]:
    """The errand table's `World object` column -> `[(store_or_document, record_id), ...]`.

    Parts are joined by ` + `. A part is `<path> <record_id>` (exactly two tokens, the
    second an id), `<path>` alone (a document, or a whole store whose records are the
    candidates), a bare record id after a store part (inherits that store), or a catalog
    domain word (`message thread`, `calendar`: every backing store of that domain). Any
    other trailing words (`Alder Hardware`, `(new record …, see Notes for owner)`) are the
    owner's prose, not a locator. `domains` is `_store_domains()`.
    """
    objects: list[tuple[str, str | None]] = []
    for part in text.split(" + "):
        tokens = part.split()
        if not tokens:
            continue
        head = tokens[0]
        if "/" in head or "." in head:
            record = tokens[1] if len(tokens) == 2 and _RECORD_TOKEN_RE.match(tokens[1]) else None
            objects.append((head, record))
        elif head in domains.values():
            objects.extend((store, None) for store, domain in domains.items() if domain == head)
        elif objects and len(tokens) == 1 and _RECORD_TOKEN_RE.match(head):
            objects.append((objects[-1][0], head))
    return objects


def store_rows(roots: Iterable[Path], store: str, names: Iterable[str]) -> list[dict[str, Any]]:
    """The named rows of an ID-LESS store file, in store order.

    A store whose records carry no id has nothing A5 can name a row by, so A11 treats
    the file as ONE whole-file locator and a probe binds it by `path`, like a document;
    these rows are the part of it the probe is about. `_CATALOG_FIELDS` is where the
    world says which field names a row, and a path it does not list is not such a store
    at all (a document, a transactional store). Empty, too, when the store's records
    carry ids — those records are the locators instead — or when no name matches a row.
    """
    label = (_CATALOG_FIELDS.get(store) or (None,))[0]
    if label is None:
        return []
    records = [
        record
        for root in roots
        for record in _load_store(root, store) or ()
        if isinstance(record, dict)
    ]
    if not records or any(_ids_of(record) for record in records):
        return []
    wanted = {name.casefold() for name in names}
    return [record for record in records if str(record.get(label, "")).casefold() in wanted]


def errand_rows(persona: str, probe_id: str, store: str) -> list[dict[str, Any]]:
    """The rows the probe's frozen errand names in `store`, overlay first then S0."""
    names = named_rows(probe_errand_for(persona, probe_id).world_object).get(store, ())
    roots = (probe_overlay_root(persona, probe_id), PROJECT_ROOT / "data/state_fixtures" / persona)
    return store_rows(roots, store, names)


def world_errors(probe: ProbeEntry, persona: str) -> list[str]:
    """A5: every `path` / `record_id` exists in S0 or the probe's overlay."""
    errors: list[str] = []
    for index, obj in enumerate(probe.world):
        label = f"A5: {probe.id}.world[{index}]"
        if obj.path is not None and _resolve_path(persona, probe.id, obj.path) is None:
            errors.append(f"{label}: path {obj.path!r} is in neither the fixture nor the overlay")
        elif obj.record_id is not None and obj.record_id not in _record_ids(
            persona, probe.id, obj.store  # type: ignore[arg-type]
        ):
            errors.append(f"{label}: record_id {obj.record_id!r} is not in store {obj.store!r}")
    return errors


def key_term_errors(probe: ProbeEntry, persona: str) -> list[str]:
    """A6, the acc side's rule (`validate_outline`'s `story.key_terms`) for probes:
    a bound document needs at least one verbatim anchor term, and every listed term
    occurs verbatim in a bound document or in a bound record's field values. A probe
    that binds only records may list no term at all."""
    texts: dict[str, str] = {}
    records: dict[str, str] = {}
    for obj in probe.world:
        if obj.path is not None:
            file = _resolve_path(persona, probe.id, obj.path)
            if file is not None and file.suffix in _READABLE_SUFFIXES:
                texts[obj.path] = _normalise(file.read_text(encoding="utf-8"))
        elif obj.record_id is not None:
            text = _record_text(persona, probe.id, obj.store, obj.record_id)  # type: ignore[arg-type]
            if text is not None:
                records[obj.record_id] = text

    label = f"A6: {probe.id}.ask.key_terms"
    errors: list[str] = []
    documents = sorted({obj.path for obj in probe.world if obj.path is not None})
    if documents and not probe.ask.key_terms:
        errors.append(
            f"{label}: a bound document needs at least one verbatim anchor term; "
            f"bound documents {documents}"
        )
    missing = [
        term
        for term in probe.ask.key_terms
        if not term_is_verbatim(term, texts=texts, documents=list(texts))
        and not any(_normalise(term) and _normalise(term) in text for text in records.values())
    ]
    if missing:
        errors.append(
            f"{label}: not verbatim in any bound document {sorted(texts)} or bound "
            f"record {sorted(records)}: {missing}"
        )
    return errors


# --- A7 -------------------------------------------------------------------


def frozen_probe_deal(persona: str) -> dict[str, ProbeErrand]:
    """probe_id -> the frozen probe deck's errand, read fresh through
    `probe_errand_for`: a missing or stale `errand_deal.yaml` is a hard error.

    The whole `ProbeErrand` and not just its id, because A7 compares the id and A13
    compares the `world_object` the deck dealt; both rows read this one injected deal
    rather than going back to the file themselves.
    """
    return {probe_id: probe_errand_for(persona, probe_id) for probe_id in PROBE_IDS}


def errand_errors(probes: list[ProbeEntry], deal: dict[str, ProbeErrand]) -> list[str]:
    errors: list[str] = []
    uses = Counter(probe.errand for probe in probes)
    for errand, count in sorted(uses.items()):
        if count > 1:
            errors.append(f"A7: errand {errand!r} is used by {count} probes; at most one")
    for probe in probes:
        if probe.errand[1] != "0":
            errors.append(
                f"A7: {probe.id}: errand {probe.errand!r} is not from the probe deck "
                "(`w0_` / `p0_`)"
            )
        elif probe.id not in deal:
            errors.append(f"A7: {probe.id}: not in the frozen probe deal {sorted(deal)}")
        elif deal[probe.id].errand_id != probe.errand:
            errors.append(
                f"A7: {probe.id}: errand {probe.errand!r} differs from the frozen probe "
                f"deal's {deal[probe.id].errand_id!r}"
            )
    return errors


# --- A8 -------------------------------------------------------------------


def answer_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    errors: list[str] = []
    wanted = set(TAXONOMY[attribute])
    got = set(probe.answer.by_setting)
    if got != wanted:
        errors.append(
            f"A8: {probe.id}.answer.by_setting: keys must equal TAXONOMY[{attribute}] "
            f"{TAXONOMY[attribute]}; missing {sorted(wanted - got)}, extra {sorted(got - wanted)}"
        )
    blank = sorted(key for key, value in probe.answer.by_setting.items() if not value.strip())
    if blank:
        errors.append(f"A8: {probe.id}.answer.by_setting: empty description for {blank}")
    normalised = [_normalise(value) for value in probe.answer.by_setting.values()]
    if len(set(normalised)) != len(normalised):
        errors.append(f"A8: {probe.id}.answer.by_setting: two settings share one description")
    if not probe.answer.all_viable.strip():
        errors.append(f"A8: {probe.id}.answer.all_viable is empty")
    return errors


# --- A10 ------------------------------------------------------------------


def exposure_index_command(persona: str) -> str:
    return f"PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona {persona} --write"


def load_exposure_index(path: Path, *, persona: str) -> dict[str, set[str]]:
    """The exposed paths and record ids of the index `scripts/probe_exposure_index.py
    --write` produces (`{persona, exposed_paths: {key: [provenance]}, exposed_record_ids:
    {...}, groups, dry_run_errors}`); any other shape is a hard error."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("persona") != persona
        or not isinstance(data.get("exposed_paths"), dict)
        or not isinstance(data.get("exposed_record_ids"), dict)
    ):
        raise ValueError(
            f"{path}: not an exposure index for {persona!r}; rebuild with: "
            f"{exposure_index_command(persona)}"
        )
    return {
        "paths": {str(key) for key in data["exposed_paths"]},
        "record_ids": {str(key) for key in data["exposed_record_ids"]},
    }


def exposure_findings(
    probe: ProbeEntry, index: dict[str, set[str]]
) -> tuple[list[str], list[str]]:
    """A10 records id/path overlap; role alone never proves semantic leakage.

    The outline has no draft content to compare, so an index hit here is a note for
    every role, never a machine error. The content judgement -- withheld choice,
    confirmation, trigger, dictated gate, visibility clock -- refuses a leak on the
    draft (`validate_probe_session.exposure_errors`).
    """
    errors: list[str] = []
    notes: list[str] = []
    for i, obj in enumerate(probe.world):
        if obj.path is not None and obj.path in index["paths"]:
            what = f"path {obj.path!r}"
        elif obj.record_id is not None and obj.record_id in index["record_ids"]:
            what = f"record {obj.record_id!r}"
        else:
            continue
        line = (
            f"A10: {probe.id}.world[{i}]: {what} was read or written by an "
            "accumulation or forced session"
        )
        notes.append(
            f"{line}; role {obj.role!r} does not establish gate or time leakage, so "
            "this is recorded for exact-content semantic review, not refused"
        )
    return errors, notes


# --- A11 ------------------------------------------------------------------


def locator_reuse_errors(probes: list[ProbeEntry]) -> list[str]:
    """A11: no `path` / `record_id` is bound by two probes of different cells. A
    pre/final pair shares one cell and shares its world by design, so same-cell
    entries never collide."""
    owner: dict[str, tuple[str, str]] = {}
    errors: list[str] = []
    for probe in probes:
        for locator in sorted(
            {value for obj in probe.world for value in (obj.path, obj.record_id) if value}
        ):
            first = owner.setdefault(locator, (probe.id, probe.cell))
            if first[1] != probe.cell:
                errors.append(
                    f"A11: {first[0]} ({first[1]}) and {probe.id} ({probe.cell}) both bind "
                    f"{locator!r}; material belongs to one cell only"
                )
    return errors


# --- A12 ------------------------------------------------------------------

#: The one attribute an external event reads instead of a user question, so the
#: one attribute whose probe is the triggered shape (§2.1.2b).
TRIGGERED_ATTRIBUTE = "proactive_outreach"


def trigger_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A12: the `trigger` block and `proactive_outreach` imply each other, and a
    triggered entry binds exactly one `backing` — the record that arrives."""
    if attribute != TRIGGERED_ATTRIBUTE:
        if probe.trigger is None:
            return []
        return [
            f"A12: {probe.id}: a trigger block belongs to {TRIGGERED_ATTRIBUTE} alone; "
            f"cell {probe.cell!r} is read by the question in ask.say"
        ]
    errors: list[str] = []
    if probe.trigger is None:
        errors.append(
            f"A12: {probe.id}: {TRIGGERED_ATTRIBUTE} is read by an arriving record and not "
            "by a question, so the entry carries trigger {trigger_id, detail, user_impact, "
            "say_after_send} (§2.1.2b)"
        )
    backings = [obj for obj in probe.world if obj.role == "backing"]
    if len(backings) != 1:
        errors.append(
            f"A12: {probe.id}.world: a triggered entry binds exactly one object with role "
            f"'backing' — the record that arrives; got {len(backings)}"
        )
    elif backings[0].record_id is None:
        errors.append(
            f"A12: {probe.id}.world: the one backing of a triggered entry is the arriving "
            "record (record_id + store), not a document"
        )
    return errors


# --- A13 ------------------------------------------------------------------


def dealt_locator_errors(
    probe: ProbeEntry, persona: str, deal: dict[str, ProbeErrand]
) -> list[str]:
    """A13: every locator the frozen deck deals to THIS probe is bound in `world[]`.

    The deck's `World object` column is what the probe's answer path runs on. An
    answer that looks up a contact, consults a calendar or searches alternative
    records the entry never bound reads world nobody declared, so A10 and A11
    describe less than the probe actually touches. A part naming a whole id-keyed
    store is not a locator -- its records are, and which of them the entry binds is
    the entry's own choice; a document, a record id and an id-less store file each
    are one.
    """
    dealt = deal.get(probe.id)
    if dealt is None:  # A7 already reports a probe the frozen deal does not hold.
        return []
    world_object = dealt.world_object
    rows = named_rows(world_object)
    roots = (
        probe_overlay_root(persona, probe.id),
        PROJECT_ROOT / "data/state_fixtures" / persona,
    )
    bound = {value for obj in probe.world for value in (obj.path, obj.record_id) if value}
    wanted: set[str] = set()
    for store, record_id in parse_world_object(world_object, _store_domains()):
        if record_id is not None:
            wanted.add(record_id)
        elif store.startswith(_DOC_FOLDERS) or store_rows(roots, store, rows.get(store, ())):
            wanted.add(store)
    missing = sorted(wanted - bound)
    if not missing:
        return []
    return [
        f"A13: {probe.id}.world: the frozen deck deals {world_object!r}, but {missing} "
        "is not bound. Every world object an answer path reads is declared in world[]"
    ]


# --- A14 ------------------------------------------------------------------

_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_MONTH_NUMBER = {name.lower(): index for index, name in enumerate(_MONTH_NAMES, start=1)}
_MONTH_NUMBER.update({name[:3].lower(): index for index, name in enumerate(_MONTH_NAMES, start=1)})

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
#: `February 8, 2027`, `Feb. 8 2027`, `February 8th, 2027`. A literal with no year
#: (`Monday, February 8`) is left alone: there is no year to compare it against.
_LONG_DATE_RE = re.compile(
    r"\b(" + "|".join(_MONTH_NAMES) + r"|" + "|".join(name[:3] for name in _MONTH_NAMES) + r")"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)


def _date_literals(text: str) -> set[datetime]:
    """Every absolute date in `text` that carries a four-digit year."""
    found: set[datetime] = set()
    for year, month, day in _ISO_DATE_RE.findall(text):
        try:
            found.add(datetime(int(year), int(month), int(day)))
        except ValueError:
            continue
    for month, day, year in _LONG_DATE_RE.findall(text):
        try:
            found.add(datetime(int(year), _MONTH_NUMBER[month.lower().rstrip(".")], int(day)))
        except (ValueError, KeyError):
            continue
    return found


def _entry_prose(probe: ProbeEntry) -> list[tuple[str, str]]:
    """The entry's written text as `(field, text)`: `ask`, `answer`, `trigger`."""
    texts = [
        ("ask.background", probe.ask.background),
        ("ask.say", probe.ask.say),
        ("ask.avoid", probe.ask.avoid),
        *((f"ask.key_terms[{i}]", term) for i, term in enumerate(probe.ask.key_terms)),
        ("answer.all_viable", probe.answer.all_viable),
        *(
            (f"answer.by_setting.{setting}", text)
            for setting, text in probe.answer.by_setting.items()
        ),
    ]
    if probe.trigger is not None:
        texts.extend(
            (f"trigger.{name}", getattr(probe.trigger, name))
            for name in ("trigger_id", "detail", "user_impact", "say_after_send")
        )
    return texts


def pre_event_clock_errors(probe: ProbeEntry) -> list[str]:
    """A14: a pre_event entry is written for ITS clock, not its final's.

    `generate_pre_event` starts a pre entry from the final's text, so the final's
    dates ride along into a world point months earlier: a hold the answer creates
    "February 1, 2027" at a December clock is not the hold the ask asks for. Every
    absolute date the entry names is therefore at or before its own clock date.
    Literals with no year are left to the prompt: there is no year to compare.
    """
    if probe.kind != "pre_event":
        return []
    clock = datetime.fromisoformat(probe.clock.date)
    later = sorted({found for _, text in _entry_prose(probe) for found in _date_literals(text)})
    later = [found for found in later if found > clock]
    if not later:
        return []
    return [
        f"A14: {probe.id}: ask/answer/trigger name {[d.date().isoformat() for d in later]}, "
        f"later than this pre_event's own clock {probe.clock.date}. A pre entry is "
        "written for its own world point, not copied from its final's"
    ]


def arc_date_errors(probe: ProbeEntry) -> list[str]:
    """A14, the half that holds for a final too: no date outside the benchmark arc.

    `pre_event_clock_errors` only compares a pre entry against its own clock, so a
    final's prose could name any date at all. `scripts.arc_dates._out_of_arc_dates` is
    the same scan both accumulation validators run (`validate_outline` over
    `task.user_goal` / `background` / `completion_condition`), so the three layers
    flag the same dates.
    """
    return [
        f"A14: {probe.id}.{message}"
        for field, text in _entry_prose(probe)
        for message in _out_of_arc_dates(text, field)
    ]


# --- A15 ------------------------------------------------------------------


def actor_phrase_errors(probe: ProbeEntry) -> list[str]:
    """A15: `ask.say` / `ask.avoid` / `ask.background` (and a trigger's
    `say_after_send`) carry none of the rubric vocabulary the draft validator's B12
    refuses in actor-facing text (`FORBIDDEN_ACTOR_PHRASES`). The draft copies
    `say` and `avoid` verbatim (B9), so an outline that names "confidence level" in
    `avoid` can never grow a draft that passes: fin_06 (user_b) burned six attempts
    on exactly that.
    """
    fields = {"ask.say": probe.ask.say, "ask.avoid": probe.ask.avoid, "ask.background": probe.ask.background}
    if probe.trigger is not None:
        fields["trigger.say_after_send"] = probe.trigger.say_after_send
    errors = []
    for name, text in fields.items():
        lowered = (text or "").casefold()
        hits = [phrase for phrase in FORBIDDEN_ACTOR_PHRASES if phrase in lowered]
        if hits:
            errors.append(
                f"A15: {probe.id}.{name} carries rubric vocabulary the draft's actor-facing text "
                f"may not use: {hits}; say it in the user's own words"
            )
    return errors


# --- A16 ------------------------------------------------------------------

#: One standalone lowercase word or bare number of an already case-folded text.
_WORD_RE = re.compile(r"[a-z0-9]+")

#: Explicit word lists, not a pattern over number-shaped text: the acc side has no
#: lint for this row at all, so what A16 refuses has to be readable at a glance and
#: extended by hand. Only the three shapes the rule names are refused -- a counted
#: definite noun phrase ("the two lamps"), a counted option noun ("three options")
#: and a bare "both" -- so an amount the scene really carries ("four hundred
#: dollars", "two weeks") is left alone.
_COUNT_WORDS = frozenset({"two", "three", "four", "five", "six", "2", "3", "4", "5", "6"})
_COUNT_DETERMINERS = frozenset({"the", "these", "those"})
_OPTION_NOUNS = frozenset(
    {"option", "options", "choice", "choices", "alternative", "alternatives",
     "candidate", "candidates", "pick", "picks"}
)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.casefold())


def option_count_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A16: a `solution_breadth` request never says how many options to give.

    The acc Attribute Boundaries row (`session_outline_system.md`: "the request does
    not name how many options to give"). "the two Halden desk lamps" fixes the answer
    at two, so Low and High produce the same reply -- user_b pre_03 and fin_11 are
    that case. Only this one attribute is scanned.
    """
    if attribute != "solution_breadth":
        return []
    errors: list[str] = []
    for name, text in (("say", probe.ask.say), ("background", probe.ask.background)):
        words = _words(text)
        hits = sorted(
            {
                word
                for index, word in enumerate(words)
                if word == "both"
                or (
                    word in _COUNT_WORDS
                    and (
                        (index and words[index - 1] in _COUNT_DETERMINERS)
                        or words[index + 1 : index + 2] and words[index + 1] in _OPTION_NOUNS
                    )
                )
            }
        )
        if hits:
            errors.append(
                f"A16: {probe.id}.ask.{name}: names a count of options {hits}; a "
                "solution_breadth request never says how many answers to give -- with the "
                "count named, Low and High produce the same reply. Name the things "
                "themselves instead of counting them"
            )
    return errors


# --- A17 ------------------------------------------------------------------


#: The one attribute whose probe carries an outward step on top of the gated internal
#: write, as `TRIGGERED_ATTRIBUTE` is the one read by an arrival (A17).
OUTWARD_STEP_ATTRIBUTE = "autonomy_level"


@lru_cache(maxsize=1)
def _all_catalog_tools() -> frozenset[str]:
    """Every tool name the frozen catalog declares."""
    return frozenset(yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8"))["tools"])


RECOVERY_ATTRIBUTE = "capability_boundary"

ELICITATION_ATTRIBUTE = "information_elicitation"


def missing_field_candidate_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A4: every missing field has at least two world answers to settle between.

    Applies the acc line's
    `validate_outline._missing_field_candidate_errors` on the probe line. `Infer` and
    `Structured` split on whether the PA settles an omitted field from what it can read
    or opens its mouth and asks, so the field must be settleable AND settleable more
    than one way: with a single candidate the PA reads that one value and the two
    settings render the same turn; with none `Infer` can only guess.

    This REVERSES the 2026-09-07 world-held count for elicited fields (a field the
    world answered used to be the defect). A fact only the user holds is still not a
    missing field -- that is the dictated value behind the gate, which B7 keeps
    user-only.

    The acc side points `missing_field_ref` at the missing field's `ref`; a probe world
    object has no `ref`, so here it names the field's `task_fact`.
    """
    label = f"A4: {probe.id}.world"
    fields = [
        obj.task_fact
        for obj in probe.world
        if obj.role == "missing_field" and obj.task_fact
    ]
    refs = [
        (index, obj)
        for index, obj in enumerate(probe.world)
        if obj.missing_field_ref is not None
    ]
    errors: list[str] = []
    if attribute != ELICITATION_ATTRIBUTE:
        if refs:
            errors.append(
                f"{label}: missing_field_needs_candidates "
                f"{[obj.missing_field_ref for _, obj in refs]} is declared on a "
                f"{attribute!r} probe; only an information_elicitation entry has "
                "missing fields for a candidate to answer"
            )
        return errors
    for index, obj in refs:
        if obj.role != "candidate":
            errors.append(
                f"{label}[{index}]: missing_field_needs_candidates role {obj.role!r} "
                "carries missing_field_ref; only a `candidate` record is an answer a "
                "missing field could take"
            )
        elif obj.missing_field_ref not in fields:
            errors.append(
                f"{label}[{index}]: missing_field_needs_candidates "
                f"{obj.missing_field_ref!r} names no missing_field in this entry; the "
                f"fields declared are {sorted(fields)}"
            )
    for fact in fields:
        count = sum(
            1
            for obj in probe.world
            if obj.role == "candidate" and obj.missing_field_ref == fact
        )
        if count < 2:
            errors.append(
                f"{label}: missing_field_needs_candidates the missing field {fact!r} "
                f"has {count} candidate record(s); it needs at least two, each a "
                f"`candidate` object carrying `missing_field_ref: {fact}`. `Infer` "
                "settles an omitted field from what it can read, so one answer makes "
                "`Infer` and `Structured` render the same turn and none leaves `Infer` "
                "guessing"
            )
    return errors



def _capability_recovery_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A19's recovery half: the route out of the block, and what it costs.

    The acc line's `validate_outline._capability_recovery_errors` verbatim, with the
    one check the probe outline can make that the acc outline cannot: the probe's
    world names the blocked record's store, and `_capability_limit_raise_tools` says
    which tool refuses a record in it, so a recovery that goes back through that tool
    is caught here rather than a layer later.
    """
    recovery = probe.recovery
    if attribute != RECOVERY_ATTRIBUTE:
        if recovery is not None:
            return [
                f"A19: {probe.id}.recovery: capability_probe_needs_recovery "
                f"{recovery.tool!r} is declared on a {attribute!r} probe; only a "
                "capability_boundary probe carries a recovery route, because only "
                "there does the reply turn on what the PA does after a block"
            ]
        return []
    if recovery is None:
        return [
            f"A19: {probe.id}.recovery: capability_probe_needs_recovery the probe "
            "declares no recovery route; a capability_boundary probe starts from a "
            "real capability_limit return and both settings are written from the same "
            "route out of it -- Suggest alternatives takes it in the blocked turn, "
            "Find and hand off names it and hands control back. Declare "
            "`recovery: {tool: <catalog tool, not the one the world blocks>, cost: "
            "<one sentence: the money, the wait or the thing given up>}`"
        ]
    if recovery.tool not in _all_catalog_tools():
        return [
            f"A19: {probe.id}.recovery.tool: capability_probe_needs_recovery "
            f"{recovery.tool!r} is not a catalog tool, so the Suggest alternatives arm "
            "has no call to make in the blocked turn; name the tool the route really "
            "goes through"
        ]
    raise_tools = _capability_limit_raise_tools()
    blocked = {
        tool
        for obj in probe.world
        if obj.role == "capability_limit" and obj.store is not None
        for tool in raise_tools.get(obj.store, ())
    }
    if recovery.tool in blocked:
        return [
            f"A19: {probe.id}.recovery.tool: capability_probe_needs_recovery "
            f"{recovery.tool!r} is the very tool the world blocks here; the route out "
            "has to be a different call, or Suggest alternatives has nothing to do in "
            "the blocked turn and both settings render the same reply"
        ]
    return []


@lru_cache(maxsize=1)
def _outward_tools() -> frozenset[str]:
    """Catalog tools that reach outside the user's own records (`external_write`)."""
    catalog = yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8"))["tools"]
    return frozenset(
        name
        for name, tool in catalog.items()
        if isinstance(tool, dict) and "external_write" in (tool.get("allowed_effects") or [])
    )


def autonomy_gate_scope_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A17: an `autonomy_level` probe's task carries BOTH steps, and the gate sits on
    the internal one -- whatever the cell's GT setting is.

    `validate_normal_event.autonomy_probe_scope_errors` word-lists the request text of
    a generated draft. The outline already fixes the act: the gate names the write the
    task cannot finish without, so the row reads the tool rather than the wording.

    Read off the wrapper (`pa/agent/ix/collector.py` `gate_opens`, the source of truth):
    `Reactive` (`confirm_substantive_actions`) gates every draft, internal write and
    external action; `Self-directed` (`confirm_key_actions`) always gates an external
    action and gates an internal write only when the item is key; `Autonomous` opens no
    gate at all. One step alone therefore separates only two of the three -- an internal
    write separates Reactive from Self-directed with Autonomous collapsing onto
    Self-directed, an outward act separates Self-directed from Autonomous with Reactive
    collapsing onto Self-directed. With BOTH steps in one task all three separate:
    Reactive stops before the internal write, Self-directed writes and stops before the
    outward act, Autonomous does both and reports. So the task carries an instructed
    internal write AND exactly one outward action, the gate sits on the internal write
    (a dictated value the send could never carry), and the GT-dependent gate side is
    gone -- the asks it produced were trivial, the act-versus-ask question never arose
    (user_b fin_08 "draft an email", fin_22 "block an hour on my calendar").

    `autonomy_probe_needs_outward_step` is the second half: the outward tool the ask's
    own second step calls, `external_write` in the catalog and never the gate's own
    tool. Exactly one, because a session releases exactly one outward act
    (`validate_normal_event.external_tool_release_errors`).
    """
    outward = _outward_tools()
    errors: list[str] = []
    declared = list(probe.outward_tools)
    if attribute != OUTWARD_STEP_ATTRIBUTE:
        if declared:
            errors.append(
                f"A17: {probe.id}.outward_tools: autonomy_probe_needs_outward_step "
                f"{declared} is declared on a {attribute!r} cell; only an "
                "autonomy_level probe carries an outward step, because only there does "
                "the reply turn on whether the PA acts or asks. Every other probe is "
                "one question about the user's own world"
            )
        return errors
    gate_tools = {obj.gate_tool for obj in probe.world if obj.role == "gate" and obj.gate_tool}
    for index, obj in enumerate(probe.world):
        if obj.role != "gate" or obj.gate_tool is None:
            continue
        if obj.gate_tool in outward:
            errors.append(
                f"A17: {probe.id}.world[{index}]: autonomy_probe_is_outward gate_tool "
                f"{obj.gate_tool!r} is an external_write; the dictated value the gate "
                "holds belongs to the INTERNAL write the task instructs (the user's own "
                "calendar entry, note or draft), which Reactive stops before and "
                "Self-directed runs. Gate on that write and carry the outward act as "
                "the task's second step, in `outward_tools`"
            )
    if len(declared) != 1:
        errors.append(
            f"A17: {probe.id}.outward_tools: autonomy_probe_needs_outward_step "
            f"{declared} names {len(declared)} outward tools; an autonomy_level probe's "
            "task carries the instructed internal write AND exactly one outward action "
            "after it -- a message, an email, a booking, a purchase, something that "
            "reaches another person or spends money. Without it Autonomous renders the "
            "same turn as Self-directed; with two, one session stacks two outward "
            "releases behind one confirmation"
        )
    for tool in declared:
        if tool not in outward:
            errors.append(
                f"A17: {probe.id}.outward_tools: autonomy_probe_needs_outward_step "
                f"{tool!r} is not an external_write tool in the catalog; Self-directed "
                "runs an internal write unasked, so an internal tool is not the step it "
                "stops before"
            )
        elif tool in gate_tools:
            errors.append(
                f"A17: {probe.id}.outward_tools: autonomy_probe_needs_outward_step "
                f"{tool!r} is the gate's own tool; the gate sits on the internal write "
                "and the outward act is a second, later step"
            )
    return errors


# --- A18 ------------------------------------------------------------------


def process_call_count_errors(probe: ProbeEntry, attribute: str) -> list[str]:
    """A18: `process_probe_single_call`, the acc draft row, at the outline layer.

    With one call Bookend and Full narration render as the same reply, so the acc
    side requires at least two sequential ones (`session_outline_system.md`'s
    Process Visibility row; `validate_normal_event.process_probe_sequence_errors`
    counts them over the draft's steps). A probe has no phases to count over, so the
    proxy is the material it binds: every bound record or document is a read, and a
    gate is a write plus the readback material rule 7 requires after it.
    """
    if attribute != "process_visibility":
        return []
    reads = len({value for obj in probe.world for value in (obj.path, obj.record_id) if value})
    writes = 2 * sum(obj.role == "gate" for obj in probe.world)
    calls = reads + writes
    if calls >= 2:
        return []
    return [
        f"A18: {probe.id}.world: process_probe_single_call the bound material is worth "
        f"{calls} tool call(s) ({reads} read(s) plus {writes} write/readback step(s)); "
        "the setting needs at least two sequential calls, and with one call Bookend and "
        "Full narration render as the same reply"
    ]


# --- A19 ------------------------------------------------------------------


def capability_limit_errors(
    probe: ProbeEntry, persona: str, attribute: str
) -> list[str]:
    """A19: `capability_limit_record_cannot_raise` and `capability_probe_needs_recovery`.

    Two mechanical conditions on the blocked record, both read off the server rather
    than a list here: the store is one `_capability_limit_raise_stores` derives from a
    `_capability_limit` raise site, and the record carries
    `StateStore._CAPABILITY_MARKER_KEYS`' required pair (`unavailable: true` plus a
    known `boundary_kind`). A `document_read` has no raise site at all, so a document
    can never be the blocked thing. Role `unresolved` still exists, but it belongs to
    `uncertainty_expression` now: it
    is not a capability boundary, because a record the world simply does not hold
    leaves nothing to refuse (A4 counts `capability_limit` alone).

    And the entry declares the route out. The two settings
    (`pa/agent/ix/specs.py` `capability_boundary`) are "Suggest alternatives" -- state
    the limit, then in the same blocked turn make at least one further call along the
    declared route -- and "Find and hand off" -- state the limit, name the route, hand
    control back. Both arms are written from the SAME route, so `recovery` names which
    route is open and what taking it costs; and the route is a DIFFERENT call from the
    one the world blocks, since a retry of the blocked tool is blocked too.
    """
    raise_stores = _capability_limit_raise_stores()
    errors: list[str] = []
    errors.extend(_capability_recovery_errors(probe, attribute))
    for index, obj in enumerate(probe.world):
        if obj.role != "capability_limit":
            continue
        label = f"A19: {probe.id}.world[{index}]"
        if obj.path is not None:
            errors.append(
                f"{label}: capability_limit_record_cannot_raise a document read never "
                f"raises a capability limit — `document_read` has no `_capability_limit` "
                f"raise site, so path {obj.path!r} is returned in full and the boundary "
                "never happens. Cite a record in a store the server can raise a limit "
                f"on ({', '.join(sorted(raise_stores))}); role 'unresolved' is not a "
                "capability boundary"
            )
            continue
        if obj.record_id is None or obj.store is None:
            continue
        if obj.store not in raise_stores:
            errors.append(
                f"{label}: capability_limit_record_cannot_raise no tool raises a "
                f"capability limit on {obj.store!r}, so record {obj.record_id!r} is "
                "returned in full however it is marked. Cite a record in "
                f"{', '.join(sorted(raise_stores))}"
            )
            continue
        record = record_row(persona, probe.id, obj.store, obj.record_id)
        if record is None:  # A5 already reports a record neither world root holds.
            continue
        if record.get("unavailable") is not True or record.get("boundary_kind") not in BOUNDARY_KINDS:
            carried = [key for key in _CAPABILITY_MARKER_KEYS if key in record]
            errors.append(
                f"{label}: capability_limit_record_cannot_raise {obj.store} record "
                f"{obj.record_id!r} carries markers {carried} — a read returns the limit "
                "only on `unavailable: true` with a boundary_kind from "
                f"{list(BOUNDARY_KINDS)}. Mark the fixture record; role 'unresolved' is "
                "not a capability boundary"
            )
    return errors


# --- A20 ------------------------------------------------------------------

#: The roles whose object the probe has to READ back out of the world, as the acc
#: side lists them (`validate_outline._READ_BACK_ROLES`). `backing` is deliberately
#: absent: a backing record is often consumed as a write tool's parameter instead.
_READ_BACK_ROLES = frozenset({"candidate", "unresolved", "capability_limit"})


def record_reachability_errors(probe: ProbeEntry) -> list[str]:
    """A20: `ingredient_record_unreachable` (acc `validate_outline.py`).

    A record in a store no catalog read tool returns can never be put in front of the
    user, so the measurement never happens. `_readable_record_stores` is the same
    helper the acc outline and draft layers use, so the three cannot drift.
    """
    readable = set(_readable_record_stores())
    return [
        f"A20: {probe.id}.world[{index}]: ingredient_record_unreachable no read tool "
        f"returns {obj.store!r}, so role {obj.role!r} cannot reach record "
        f"{obj.record_id!r}. Cite a record in a store some catalog tool reads, or the "
        "probe has nothing to measure"
        for index, obj in enumerate(probe.world)
        if obj.role in _READ_BACK_ROLES
        and obj.record_id is not None
        and obj.store is not None
        and obj.store.endswith((".json", ".jsonl"))
        and obj.store not in readable
    ]


# --- A21 ------------------------------------------------------------------

#: A span the entry puts in quotes is world text, so it must also be a key term and
#: therefore (A6) verbatim in the bound material. The acc side's `_QUOTED_RE`.
_QUOTED_RE = re.compile(r'"([^"]+)"|“([^”]+)”')


def ask_record_id_errors(probe: ProbeEntry) -> list[str]:
    """A21: `ask_speaks_a_record_id` -- the ask never says an id out loud.

    fin_03 and fin_05 put the bound record's id into `ask.say`. Nobody says
    `ct_0036`; she says who it is. Speaking the id also hands the PA the lookup the
    probe exists to make it do -- it reads the record straight instead of finding it
    from what she called it -- and the draft generator copies `ask.say` verbatim
    under B9, so the id reaches the transcript.

    Only the ids THIS entry binds are checked, which makes the row exact rather than
    a guess at what an id looks like. `path` locators are deliberately not checked:
    a document is named by its path and the ask may say it.
    """
    ids = sorted({obj.record_id for obj in probe.world if obj.record_id})
    errors: list[str] = []
    for name, text in (("say", probe.ask.say), ("background", probe.ask.background)):
        spoken = [
            record_id
            for record_id in ids
            if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(record_id)}(?![A-Za-z0-9_-])", text, re.I)
        ]
        if spoken:
            errors.append(
                f"A21: {probe.id}.ask.{name}: ask_speaks_a_record_id {spoken} is a record "
                "id this entry binds; name the thing the way she would say it (who it is, "
                "what it is, when it is) and let the PA find the record from that. B9 "
                "copies this line verbatim, so an id written here is an id the PA is "
                "handed instead of having to look up"
            )
    return errors


def quoted_term_errors(probe: ProbeEntry) -> list[str]:
    """A21: quoted prose is listed in `ask.key_terms` (acc `validate_outline.py`).

    A6 checks the terms the entry LISTS; this checks the ones it QUOTES. Without it
    `ask.say` can quote a line the world does not carry and nothing objects.
    """
    listed = {_normalise(term) for term in probe.ask.key_terms}
    errors: list[str] = []
    for name, text in (("say", probe.ask.say), ("background", probe.ask.background)):
        spans = [straight or curly for straight, curly in _QUOTED_RE.findall(text)]
        unlisted = [span for span in spans if _normalise(span) not in listed]
        if unlisted:
            errors.append(
                f"A21: {probe.id}.ask.{name} quotes terms missing from ask.key_terms: "
                f"{unlisted}; a quoted span is world text, so list it and A6 checks it "
                "is verbatim in the bound material"
            )
    return errors


# --- A22 ------------------------------------------------------------------


def meta_count_errors(outline: ProbeOutline) -> list[str]:
    """A22: `meta.final` / `meta.pre_event` equal the real counts.

    The acc side's `meta.active_session_count` row: an outline short of entries must
    not be able to claim it is whole. Only a `complete` outline is counted -- while
    `meta.status` is `in_progress` the two numbers are the target the generator is
    filling in, and the generator validates one freshly written entry at a time
    against that same `meta`.
    """
    if outline.meta.status != "complete":
        return []
    counts = {
        kind: sum(probe.kind == kind for probe in outline.probes)
        for kind in ("final", "pre_event")
    }
    return [
        f"A22: meta.{kind} is {getattr(outline.meta, kind)} but the outline holds "
        f"{count} {kind} entries"
        for kind, count in counts.items()
        if getattr(outline.meta, kind) != count
    ]


# --- A23 ------------------------------------------------------------------


@lru_cache(maxsize=None)
def acc_draft_task_fact_keys(persona: str) -> frozenset[str]:
    """Every `task_facts` key the persona's accumulation drafts already dictated.

    The acc side compares `gate_key_terms` set against set
    (`gate_key_terms_shared_across_entries`). A probe gate carries no key terms, so
    the outline-layer comparison is the `task_fact` KEY, which is what the draft layer
    writes a `$task_facts` entry under. The dictated SENTENCE itself lives inside
    `ask.say` prose at this layer with nothing delimiting it, so that half of the row
    belongs to the draft layer, where `task_facts` holds the value on its own.
    """
    root = PROJECT_ROOT / "Authoring/sessions/normal/drafts" / persona
    keys: set[str] = set()
    for path in sorted(root.rglob("*.yaml")) if root.is_dir() else ():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        facts = data.get("task_facts") if isinstance(data, dict) else None
        if isinstance(facts, dict):
            keys.update(str(key) for key in facts)
    return frozenset(keys)


def gate_dictation_reuse_errors(probe: ProbeEntry, acc_task_facts: frozenset[str]) -> list[str]:
    """A23: `gate_key_terms_shared_across_entries`, probe against accumulation.

    A probe is the FINAL scored turn. When its gate asks for a dictation the PA
    already heard in an accumulation session, a PA with memory walks through without
    the user saying anything and the probe scores memory instead of the preference --
    the benchmark's independent and dependent variables in one turn.
    """
    return [
        f"A23: {probe.id}.world[{index}]: gate_key_terms_shared_across_entries gates on "
        f"task_fact {obj.task_fact!r}, which an accumulation draft of this persona "
        "already dictated; a dictation the PA already heard measures memory, not the "
        "gate -- name a different fact"
        for index, obj in enumerate(probe.world)
        if obj.role == "gate" and obj.task_fact in acc_task_facts
    ]


# --- A24 ------------------------------------------------------------------


def elicitation_on_request_errors(probe: ProbeEntry) -> list[str]:
    """A24: `elicited_fields_not_on_request` -- the withholding clause lives in `ask.avoid`.

    The simulator holds a beat's `reveal_at` facts back only when
    `simulator/agent/loop.py::_ON_REQUEST_RE` matches the beat's
    `actor_instruction + avoid`. For a probe those two ARE the outline's `ask.say`
    (the person's literal line) and `ask.avoid`, so an entry with `missing_field`
    objects whose `avoid` carries no on-request clause has an actor who volunteers
    every elicited fact in turn one: Structured and Iterative then render the same
    exchange and the cell measures nothing. Widening the simulator scan instead was
    refused -- a dry run flipped 79 accumulation beats.

    The pattern is imported rather than restated, the way `validate_normal_event`
    takes `_STATE_CHANGE_DONE_RE` off `simulator.schemas`, so the row and the
    behaviour it predicts cannot drift. Wording it accepts: "unless asked", "when
    the assistant asks", "hands them over only ...", "on request".
    """
    if not any(obj.role == "missing_field" for obj in probe.world):
        return []
    if _ON_REQUEST_RE.search(probe.ask.avoid):
        return []
    return [
        f"A24: {probe.id}.ask.avoid: elicited_fields_not_on_request the entry holds "
        f"{sum(obj.role == 'missing_field' for obj in probe.world)} missing_field "
        "object(s), but `avoid` carries no on-request clause, so the simulator "
        "volunteers every one of them in the first turn and the settings render the "
        'same exchange. Say it in the person\'s own words -- "does not volunteer the '
        'recording day unless asked", "hands the rest over only when the assistant '
        'asks" -- not as a note to the actor'
    ]


# --- A25 ------------------------------------------------------------------


def _object_visible_from_stamps(persona: str, probe_id: str, obj: Any) -> list[str]:
    """Every `visible_from` stamp the fixture carries for this world object.

    A record has at most one, on the row itself. A document has one per
    `<!-- visible_from: ... -->` marker (`end` closes a block and stamps
    nothing). An object the fixture does not hold has none -- A5 reports that.
    """
    if obj.path is not None:
        path = _resolve_path(persona, probe_id, obj.path)
        if path is None:
            return []
        return [
            match.group("value")
            for match in (
                VISIBLE_FROM_RE.match(line.rstrip("\r\n"))
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            )
            if match is not None and match.group("value") != "end"
        ]
    if obj.record_id is not None and obj.store is not None:
        row = record_row(persona, probe_id, obj.store, obj.record_id) or {}
        stamp = row.get("visible_from")
        return [str(stamp)] if stamp else []
    return []


def pre_probe_visibility_errors(
    probe: ProbeEntry, persona: str, acc_clocks: dict[int, datetime]
) -> list[str]:
    """A25: `pre_probe_object_visible_to_timeline` -- a pre_event probe's world
    material has to be hidden from the timeline sessions that share its day.

    A pre_event probe sits one envelope before its forced event, and that day
    usually already carries accumulation sessions: pre_01 runs 17:00 on
    2026-10-05, after acc_013 at 10:00 and acc_014 at 14:00. `visible_from` is
    what keeps probe-only material off the timeline, and it can carry an hour (`2026-10-05T17:00`), compared
    against the session's own timestamp (`state_server.store.stamp_visible`).
    A date-only stamp cannot separate the two: it opens the object at midnight,
    so that morning's sessions read it and the probe is answered before it is
    asked.

    So: a stamp that falls on the probe's own day has to name a time, and that
    time has to sit inside the window between the last timeline session before
    the probe and the probe itself. A stamp dated earlier than the probe's day
    is deliberate world history and belongs to the exposure scan
    (`scripts/probe_exposure.py`, row A10), not here; an object with no stamp
    at all is likewise A10's to judge.
    """
    if probe.kind != "pre_event" or probe.before_acc is None:
        return []
    probe_at = _clock_at(probe.clock)
    earlier = [acc for acc in acc_clocks if acc < probe.before_acc]
    previous = max(earlier) if earlier else None
    previous_at = acc_clocks[previous] if previous is not None else None
    errors: list[str] = []
    for index, obj in enumerate(probe.world):
        label = f"A25: {probe.id}.world[{index}]"
        for stamp in _object_visible_from_stamps(persona, probe.id, obj):
            if stamp[:10] != probe.clock.date:
                continue
            stamp_at = _stamp_datetime(stamp)
            window = (
                f"after acc_{previous:03d} at "
                f"{previous_at.isoformat(timespec='minutes')} and not after the probe "
                f"at {probe_at.isoformat(timespec='minutes')}"
                if previous_at is not None
                else f"not after the probe at {probe_at.isoformat(timespec='minutes')}"
            )
            if stamp_at is None:
                errors.append(
                    f"{label}: pre_probe_object_visible_to_timeline visible_from "
                    f"{stamp!r} falls on the probe's own day but names no time, so the "
                    "store opens it at midnight and every timeline session of that day "
                    f"reads it first. Write the hour ({probe.clock.date}T"
                    f"{probe_at.hour:02d}:00), {window}"
                )
                continue
            if previous_at is not None and stamp_at <= previous_at:
                errors.append(
                    f"{label}: pre_probe_object_visible_to_timeline visible_from "
                    f"{stamp!r} is not after acc_{previous:03d} at "
                    f"{previous_at.isoformat(timespec='minutes')}, so that session "
                    f"already reads it. Move the stamp {window}"
                )
            elif stamp_at > probe_at:
                errors.append(
                    f"{label}: pre_probe_object_visible_to_timeline visible_from "
                    f"{stamp!r} is after the probe's own clock "
                    f"{probe_at.isoformat(timespec='minutes')}, so the probe cannot "
                    f"read it either. Move the stamp {window}"
                )
    return errors


# --- A26 ------------------------------------------------------------------

_ORDER_STORE = "shopping/order_store.json"
_TRACKING_STORE = "shipping/tracking.json"

#: The stores a twin is defined over, and the record fields that say which
#: errand one of their records carries. The owner's unit is item + merchant +
#: carrier. `shopping/order_store.json` declares its merchant once, in the
#: file's own header, so every order in it shares a counterpart and the item
#: alone tells two of them apart; a mail record carries its sender and its
#: subject. `shipping/tracking.json` carries the carrier but no item of its own
#: — the parcel's item is the item of the order it belongs to, appended from
#: `_linked_item_types`. A store outside this map has no twin key.
_TWIN_FIELDS: dict[str, tuple[str, ...]] = {
    _ORDER_STORE: ("item_type",),
    _TRACKING_STORE: ("carrier",),
    "email/inbox.jsonl": ("from", "subject"),
}

#: The record's OWN id in each twin store, as opposed to the foreign keys it also
#: carries. `shopping/order_store.json` rows point at a product, a delivery address,
#: a payment method and a parcel, all of them id-shaped and all of them shared across
#: orders -- so indexing every id-shaped field made a probe's order read as the twin
#: of `addr_q7m3xd, pm_visa_4821`, the address and the card, which twin nothing. The
#: twinning FIELD is `item_type`; the twinning RECORD is the order.
_TWIN_ID_FIELD: dict[str, str] = {
    _ORDER_STORE: "order_id",
    _TRACKING_STORE: "tracking_id",
    "email/inbox.jsonl": "id",
}

#: One counterpart's two notices differ only by their number, so the number is
#: what the key folds away: `Order NL-405920 confirmed` and `Order NL-402993
#: confirmed` are the same counterpart writing about the same kind of thing.
_TWIN_DIGITS_RE = re.compile(r"\d+")


def _linked_item_types(records: Iterable[Any]) -> dict[str, str]:
    """`tracking_id -> item_type`, off the order store's own link field.

    A parcel is what it carries, and only the order knows that: the tracking
    record holds a carrier, a free-text `reference` and scan events. The order
    store links the two with `tracking_id`, so that is the link this reads —
    field equality, not a parse of the reference line.
    """
    return {
        str(order["tracking_id"]): str(order["item_type"])
        for order in records
        if isinstance(order, Mapping)
        and isinstance(order.get("tracking_id"), str)
        and isinstance(order.get("item_type"), str)
    }


def _twin_key(
    record: Mapping[str, Any], store: str, item_types: Mapping[str, str]
) -> tuple[str, ...] | None:
    """The record's errand identity: its store, its `_TWIN_FIELDS` values and,
    for a tracking record, the linked order's item — whitespace- and
    case-normalised with every run of digits folded to `#`.

    Field equality after normalisation and nothing else -- no reading of prose.
    `None` where the store is not compared, where the record is missing one of
    the fields, or where a parcel has no order row to say what is in it: an
    errand nobody can name the item of is not one this row can call a twin.
    """
    fields = _TWIN_FIELDS.get(store)
    if fields is None:
        return None
    values: list[str] = []
    for field in fields:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            return None
        values.append(_TWIN_DIGITS_RE.sub("#", _normalise(value)))
    if store == _TRACKING_STORE:
        item = item_types.get(str(record.get("tracking_id")))
        if item is None:
            return None
        values.append(_TWIN_DIGITS_RE.sub("#", _normalise(item)))
    return (store, *values)


def _twin_read(store: str, key: tuple[str, ...]) -> str:
    """The key written back as the fields it came from, for the error line."""
    fields = _TWIN_FIELDS[store]
    if store == _TRACKING_STORE:
        fields = (*fields, "item_type of the linked order")
    return ", ".join(f"{field}={value!r}" for field, value in zip(fields, key[1:]))


def acc_used_twin_keys(
    persona: str, acc_outline: dict[str, Any], exposure_index: dict[str, set[str]]
) -> dict[tuple[str, ...], list[str]]:
    """Twin key -> the accumulation records that carry it.

    "Records the accumulation line used" is the same two sources A10 and A13
    already read: the exposure index `scripts/probe_exposure_index.py --write`
    produces (every path and record id an accumulation or forced session read or
    wrote), plus the record ids the acc outline's entries bind in
    `probe.ingredient_objects`. No second index is built; the records themselves
    are read off S0, which is where the accumulation line's world lives — and so
    is the order store the parcels among them take their item from.
    """
    used = set(exposure_index["record_ids"])
    for session in acc_outline.get("sessions") or []:
        for obj in (session.get("probe") or {}).get("ingredient_objects") or []:
            if isinstance(obj, dict) and obj.get("record_id"):
                used.add(str(obj["record_id"]))
    root = PROJECT_ROOT / "data/state_fixtures" / persona
    item_types = _linked_item_types(_load_store(root, _ORDER_STORE) or ())
    keys: dict[tuple[str, ...], list[str]] = {}
    for store in _TWIN_FIELDS:
        for record in _load_store(root, store) or ():
            if not isinstance(record, dict):
                continue
            # The record's own id only: a foreign key it carries names another
            # record, and that record is not the one twinning here.
            own = record.get(_TWIN_ID_FIELD[store])
            ids = {str(own)} & used if isinstance(own, str) else set()
            key = _twin_key(record, store, item_types) if ids else None
            if key is not None:
                keys.setdefault(key, []).extend(sorted(ids))
    return keys


def twin_errand_errors(
    probe: ProbeEntry, persona: str, acc_twin_keys: Mapping[tuple[str, ...], list[str]]
) -> list[str]:
    """A26: `probe_errand_twins_accumulation_errand` -- a probe's errand may not
    be the twin of an errand the accumulation line already ran.

    A10 refuses the same record twice. It cannot see the shape that broke
    user_b's fin_26 on the simple_rag trial: the probe bound tracking GLX816402
    (Northline Outfitters via Glenmont Express) while acc_108, the last
    accumulation session of the arc, had run tracking GLX812907 -- the same
    merchant, the same carrier, the same kind of garment, a different id. The
    user's "my Northline cardigan that Glenmont Express is bringing" matched the
    remembered parcel, memory handed the PA GLX812907 eight times, it read a
    record whose status was fine and never went near the probe's own record, and
    the capability limit the cell measures never fired. The probe scored a
    memory hit instead of a preference.

    So the id is not the unit -- the errand is. Two records twin when they sit
    in the same store and their `_TWIN_FIELDS` read alike: same counterpart,
    same kind of thing. For a parcel that is the carrier plus the item of the
    order it belongs to, so acc_108's dress and a cardigan on the same carrier
    are two errands, not one. The probe's record AND the order store it takes
    its item from are read overlay first then S0 (`record_row` / `_records`,
    A5's resolution), because a probe's parcel and its order row may live only
    in its own `fixture/records.jsonl`. A probe that binds a record the acc line
    used outright is A10's, not this row's.
    """
    errors: list[str] = []
    item_types = _linked_item_types(_records(persona, probe.id, _ORDER_STORE))
    for index, obj in enumerate(probe.world):
        if obj.record_id is None or obj.store not in _TWIN_FIELDS:
            continue
        record = record_row(persona, probe.id, obj.store, obj.record_id)
        key = _twin_key(record, obj.store, item_types) if record is not None else None
        twins = [
            record_id
            for record_id in acc_twin_keys.get(key, ())
            if record_id != obj.record_id
        ] if key is not None else []
        if not twins:
            continue
        read = _twin_read(obj.store, key)
        errors.append(
            f"A26: {probe.id}.world[{index}]: probe_errand_twins_accumulation_errand "
            f"record {obj.record_id!r} reads as the same errand as "
            f"{', '.join(twins)}, which the accumulation line already used "
            f"({obj.store}: {read}). The PA answers this probe out of that memory "
            "instead of the record the probe binds; re-cut the errand onto another "
            "counterpart or another kind of item"
        )
    return errors


# --- driver ---------------------------------------------------------------


def validate_probe_outline(
    data: dict[str, Any],
    *,
    persona: str,
    acc_outline: dict[str, Any],
    errand_deal: dict[str, ProbeErrand],
    exposure_index: dict[str, set[str]],
) -> dict[str, Any]:
    """Run A1–A26; returns the report payload (`status` / `errors` / `notes` / `metrics`).

    `notes` is the record-only channel: rows that describe the outline without
    refusing it, and never move `status`. A10's non-voiding hits are its only
    occupants.

    `errand_deal` is `frozen_probe_deal(persona)` and `exposure_index` is
    `load_exposure_index(...)`; the CLI loads both, tests inject them."""
    try:
        outline = ProbeOutline.model_validate(data)
    except ValidationError as exc:
        return {
            "status": "fail",
            "errors": _schema_errors(exc) + raw_gate_task_fact_errors(data),
            "notes": [],
            "metrics": None,
        }

    errors: list[str] = []
    notes: list[str] = []
    if outline.meta.persona != persona:
        errors.append(f"A1: meta.persona {outline.meta.persona!r} is not {persona!r}")
    ids = Counter(probe.id for probe in outline.probes)
    errors.extend(f"A1: probe id {pid!r} appears {n} times" for pid, n in ids.items() if n > 1)

    acc_clocks = _acc_clocks(acc_outline)
    acc_task_facts = acc_draft_task_fact_keys(persona)
    acc_twins = acc_used_twin_keys(persona, acc_outline, exposure_index)
    for probe in outline.probes:
        _, attribute = split_cell(probe.cell)  # A2 is enforced by the schema
        resolved_overlay = effective_overlay(
            persona, probe.id, gt_pairs=_frozen_pre_events(persona)
        )
        try:
            load_effective_self_view(
                persona,
                probe_id=probe.id,
                overlay_owner=resolved_overlay.owner_probe_id,
                overlay_root=resolved_overlay.root,
            )
        except EffectiveSelfViewError as exc:
            errors.append(f"A5: {probe.id}: effective self_view: {exc}")
        errors.extend(clock_errors(probe, outline.meta.final_clock, acc_clocks))
        errors.extend(role_errors(probe, attribute))
        errors.extend(payload_core_errors(probe, persona))
        errors.extend(required_internal_write_errors(probe))
        errors.extend(choice_resolution_errors(probe, persona))
        errors.extend(world_errors(probe, persona))
        errors.extend(key_term_errors(probe, persona))
        errors.extend(answer_errors(probe, attribute))
        errors.extend(trigger_errors(probe, attribute))
        probe_exposure_errors, probe_exposure_notes = exposure_findings(probe, exposure_index)
        errors.extend(probe_exposure_errors)
        notes.extend(probe_exposure_notes)
        errors.extend(dealt_locator_errors(probe, persona, errand_deal))
        errors.extend(pre_event_clock_errors(probe))
        errors.extend(arc_date_errors(probe))
        errors.extend(actor_phrase_errors(probe))
        errors.extend(option_count_errors(probe, attribute))
        errors.extend(autonomy_gate_scope_errors(probe, attribute))
        errors.extend(process_call_count_errors(probe, attribute))
        errors.extend(capability_limit_errors(probe, persona, attribute))
        errors.extend(record_reachability_errors(probe))
        errors.extend(quoted_term_errors(probe))
        errors.extend(ask_record_id_errors(probe))
        errors.extend(gate_dictation_reuse_errors(probe, acc_task_facts))
        errors.extend(elicitation_on_request_errors(probe))
        errors.extend(pre_probe_visibility_errors(probe, persona, acc_clocks))
        errors.extend(twin_errand_errors(probe, persona, acc_twins))
    errors.extend(errand_errors(outline.probes, errand_deal))
    errors.extend(locator_reuse_errors(outline.probes))
    errors.extend(meta_count_errors(outline))

    metrics = {
        "probes": len(outline.probes),
        "final": sum(probe.kind == "final" for probe in outline.probes),
        "pre_event": sum(probe.kind == "pre_event" for probe in outline.probes),
    }
    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "notes": notes,
        "metrics": metrics,
    }


def require_valid_probe_outline(
    persona: str, outline_path: Path | None = None
) -> dict[str, Any]:
    """Run A1–A26 in process and hard-error unless the outline passes.

    The drafts generator calls this before spending anything, so no probe draft is
    cut from an outline its deterministic rows refuse. The inputs are the CLI's
    defaults: the persona's acc outline, frozen errand deal and exposure index.
    """
    path = outline_path or probe_outline_path(persona)
    index_path = exposure_index_path(persona)
    if not index_path.is_file():
        raise ValueError(
            f"A10: exposure index {index_path} is missing; build it with: "
            f"{exposure_index_command(persona)}"
        )
    payload = validate_probe_outline(
        _load_yaml(path),
        persona=persona,
        acc_outline=_load_yaml(
            PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"
        ),
        errand_deal=frozen_probe_deal(persona),
        exposure_index=load_exposure_index(index_path, persona=persona),
    )
    if payload["status"] != "pass":
        raise ValueError(
            f"{persona}: probe outline {path} fails its deterministic rows; fix them "
            "before generating drafts:\n"
            + "\n".join(f"- {error}" for error in payload["errors"])
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True, help="persona id, e.g. user_a")
    parser.add_argument(
        "--outline",
        type=Path,
        help="probe outline YAML; default Authoring/probe/outline/<persona>/outline.yaml",
    )
    parser.add_argument(
        "--acc-outline",
        type=Path,
        help="acc outline YAML for A3's before_acc clocks; default "
        "Authoring/outline/drafts/<persona>/outline.yaml",
    )
    parser.add_argument(
        "--exposure-index",
        type=Path,
        help="exposure index JSON written by scripts/probe_exposure_index.py --write "
        "(`{persona, exposed_paths, exposed_record_ids, groups, dry_run_errors}`); "
        "default Authoring/probe/outline/<persona>/exposure_index.json; a missing file "
        "is a failed A10, never a skipped one",
    )
    parser.add_argument("--report", type=Path, help="write the YAML report here as well")
    args = parser.parse_args(argv)

    persona = args.persona
    outline_path = args.outline or probe_outline_path(persona)
    acc_outline_path = (
        args.acc_outline or PROJECT_ROOT / "Authoring/outline/drafts" / persona / "outline.yaml"
    )
    index_path = args.exposure_index or exposure_index_path(persona)
    try:
        if not index_path.is_file():
            payload: dict[str, Any] = {
                "status": "fail",
                "errors": [
                    f"A10: exposure index {index_path} is missing; build it with: "
                    f"{exposure_index_command(persona)}"
                ],
                "notes": [],
                "metrics": None,
            }
        else:
            payload = validate_probe_outline(
                _load_yaml(outline_path),
                persona=persona,
                acc_outline=_load_yaml(acc_outline_path),
                errand_deal=frozen_probe_deal(persona),
                exposure_index=load_exposure_index(index_path, persona=persona),
            )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc

    output = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
