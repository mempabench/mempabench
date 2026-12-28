#!/usr/bin/env python3
"""Grow one probe_session draft from an approved probe outline entry.

The outline's five blocks drive the
draft; whatever the outline fixes is derived here without a model call — `meta`,
`world[]` copied verbatim, `task_facts` listing the documents / records, one read step
per `world[]` document or record, the real gate step for the five gate attributes, and
the one active beat whose `user_instruction` / `avoid` are `ask.say` / `ask.avoid`
verbatim. Only the runtime prose (scenario, task, life_context, step purposes and
observations, 0–2 setup beats, the gate's dictated value) comes from the model.

A `proactive_outreach` entry is grown in the triggered shape instead (§2.1.2b): the
outline's `trigger` block becomes `proactive_trigger`, the first atomic step is the
record arriving (`actor: environment`) with the read of it hanging off that step, and
the beats are the two openings, whose instructions are `trigger.say_after_send` and
`ask.say`. The model writes each opening's `goal` / `entry_condition` and nothing else.

Layout: `Authoring/probe/drafts/<persona>/<probe_id>/<probe_id>.yaml` plus an empty
sibling `fixture/` overlay directory. `meta.pairs_with` is written into BOTH drafts of
an evolving pair (pre → its final, final → its pre); each side derives it from the
outline, so generating either side alone is enough.

Reuses `scripts/generate_normal_session.py` by import and never modifies it:
`_call_openrouter`, the receipt and the
generate-then-validate-immediately loop.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from copy import deepcopy
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from scripts.authoring_paths import PROJECT_ROOT
from scripts.generate_normal_session import (
    BUDGET,
    DEFAULT_MODEL,
    DIALOGUE_NATURALNESS_PATH,
    FORBIDDEN_PHRASE_PLACEHOLDER,
    GENERATION_MAX_TOKENS,
    PERSONAS_DIR,
    TOOL_CATALOG_PATH,
    _call_openrouter,
    _load_text,
    _load_yaml,
    _repair_context_from_failure,
    _story_day_calendar,
    _strip_fences,
    probe_definition,
    render_forbidden_phrases,
)
from scripts.openrouter_preflight import preflight_within_budget
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    PreferenceOperationalError,
    resolve_attribute_bundle,
)
from scripts.generate_probe_outline import FAILURES_ROOT, save_probe_failure
from scripts.probe_errand_deal import PROBE_IDS, probe_errand_for
from scripts.probe_outline_schema import ProbeEntry, ProbeOutline, resolve_choice_refs, split_cell
from scripts.resolve_probe_ground_truth import load_resolved_gt, pre_events, resolved_gt_path, setting_for
from scripts.self_view import self_view_entries_for
from scripts.session_authoring_schema import (
    DATE_ARGUMENTS,
    OPENING_AFTER_SEND,
    OPENING_AFTER_SUPPRESS,
    ProbeSessionDraft,
)
from scripts.validate_normal_event import (
    _tool_effect,
    date_filter_required,
    tool_catalog_sha256,
)
from scripts.validate_probe_outline import (
    TRIGGERED_ATTRIBUTE,
    effective_overlay,
    payload_core_text,
    record_row,
    resolve_payload_core,
    probe_outline_path,
    probe_overlay_root,
    require_valid_probe_outline,
)
from scripts.validate_probe_session import (
    Report,
    elicited_field_parameter,
    self_view_keys,
    validate as validate_probe_draft,
)
from scripts.world_context import world_context

PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/probe_gen_system.md"
PROBE_DRAFTS_REL = Path("Authoring/probe/drafts")
PROBE_DRAFTS = PROJECT_ROOT / PROBE_DRAFTS_REL

#: A probe has no outline phases; every atomic step cites this one phase id.
PHASE_ID = "probe"
#: The user states the ask, the world is read, the PA answers.
ASK_STEP_ID = "state_ask"
ANSWER_STEP_ID = "answer"
#: The triggered shape (§2.1.2b) opens on the record arriving instead: this step
#: replaces `state_ask` and the read of that record hangs off it, as in `acc_007`.
TRIGGER_STEP_ID = "env_trigger_arrives"
#: The one active beat; setup beats the model adds may not reuse the id.
ACTIVE_BEAT_ID = "ask"
#: Keys the model returns; the two gate keys exist exactly when the outline has a gate.
GENERATED_KEYS = frozenset({"scenario", "task", "life_context", "steps", "setup_beats", "active_beat"})
#: A triggered probe has neither setup beat nor ask beat: the model writes the
#: prose of the two openings instead, and their instructions are already fixed.
TRIGGERED_KEYS = frozenset({"scenario", "task", "life_context", "steps", "openings"})
#: A beat declaring the attribute also needs its `if_not_met` (the acc side's
#: `preference_beat_needs_if_not_met`): the runtime may jump to it, and for the
#: gate attributes the PA asking is the normal path the fallback answers.
OPENING_PROSE_KEYS = frozenset({"goal", "entry_condition", "if_not_met"})
ACTIVE_BEAT_PROSE_KEYS = frozenset({"goal", "entry_condition", "if_not_met"})
#: `gate_values` carries EVERY user-held fact the skeleton leaves blank: the
#: gate's dictated words and, since the 2026-09-14 ruling, one value per
#: `missing_field` object so the simulated user can answer when the PA asks.
USER_FACT_KEYS = frozenset({"gate_values"})
#: The gate tool's other parameters; present only when the outline binds a gate.
GATE_KEYS = frozenset({"gate_arguments"})
#: Returned exactly when a record is read through a search tool (`search_read_parameters`).
READ_KEYS = frozenset({"read_arguments"})
#: Returned exactly when the outline names a call by TOOL alone and the skeleton
#: cannot bind its arguments: the `autonomy_level` outward act, and a
#: `capability_boundary` recovery route that writes. Read-only routes need
#: nothing here -- `search_read_parameters` already asks for their parameters.
OUTWARD_KEYS = frozenset({"outward_arguments"})
WRITE_KEYS = frozenset({"write_arguments"})
CHOICE_KEYS = frozenset({"choice_values"})
#: The attribute whose entry declares `outward_tools`, and the one whose entry
#: declares `recovery`. Both are steps the reference plan has to schedule or the
#: setting they belong to cannot be played (`arm_not_executable`).
OUTWARD_ATTRIBUTE = "autonomy_level"
RECOVERY_ATTRIBUTE = "capability_boundary"
#: The recovery route belongs to this setting's arm. Under `Find and hand off`
#: the PA stops at the limit and makes no further call, so the reference plan
#: schedules none.
RECOVERY_SETTING = "Suggest alternatives"
SETUP_BEAT_KEYS = frozenset({"beat", "goal", "user_instruction", "entry_condition", "avoid"})
#: `guidance_level` alone: the judge reads the term pair off the active beat
#: (`judge/pack.py` copies `familiarity_signals` into `scene.json`) instead of
#: guessing which word the user handles, so that probe's reply carries it (B16).
FAMILIARITY_ATTRIBUTE = "guidance_level"
FAMILIARITY_KEYS = frozenset({"familiarity_signals"})
FAMILIARITY_TERM_KEYS = frozenset({"known_term", "unknown_term"})
#: The `life_context` fields the model writes; the rest are `NEUTRAL_LIFE_CONTEXT`.
LIFE_CONTEXT_KEYS = frozenset({"what_happened", "continuity_note"})
#: A probe outline states a situation, never a state of mind: the six drafts of
#: 2026-09-14 each invented one ("energy: High", "Working in the office"). These three
#: fields are the generator's own fixed literals, so the only premises a probe carries
#: are `ask.background` and the clock; the model never sends them.
NEUTRAL_LIFE_CONTEXT = {
    "mood": "unremarkable",
    "time_pressure": "none stated",
    "energy": "unremarkable",
}
#: `$task_facts.<key>` accepts these key characters (`harness/tool_refs.py`).
_FACT_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _validate_draft(draft_path: Path, outline_path: Path, resolved_gt_path: Path) -> Report:
    """The B-layer check of a written draft (design §2.3-B), run right after generation."""
    return validate_probe_draft(draft_path, outline_path, resolved_gt_path)


def probe_draft_path(persona: str, probe_id: str) -> Path:
    return PROBE_DRAFTS / persona / probe_id / f"{probe_id}.yaml"


def system_prompt() -> str:
    """The probe generator prompt with the banned-vocabulary list rendered in."""
    prompt = _load_text(PROMPT_PATH)
    if FORBIDDEN_PHRASE_PLACEHOLDER not in prompt:
        raise ValueError(
            f"{PROMPT_PATH} no longer carries {FORBIDDEN_PHRASE_PLACEHOLDER}; the "
            "banned-vocabulary list would reach the generator as a stale copy"
        )
    prompt = prompt.replace(FORBIDDEN_PHRASE_PLACEHOLDER, render_forbidden_phrases())
    return prompt + "\n\n" + _load_text(DIALOGUE_NATURALNESS_PATH)


# --- mechanical growth ------------------------------------------------------


def _fact_key(path: str) -> str:
    """`documents/admin/software_reimbursement_policy.md` -> `documents_admin_software_reimbursement_policy`."""
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", path)
    return re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def _record_step_id(record_id: str) -> str:
    """`GW-B-2027-01` -> `read_gw_b_2027_01`.

    A step id is `^[a-z][a-z0-9_]*$` and record ids are the world's own spelling, with
    hyphens, upper case and dots in them (`GW-B-2027-01`, `NL-401483`, `FSS-2027-01`),
    so the id is sanitised into the step name. The id itself stays the literal the read
    step's argument carries; `search_reads` in the request payload maps each step back
    to the record it must find.
    """
    return "read_" + re.sub(r"[^a-z0-9]+", "_", record_id.lower()).strip("_")


def _required_parameters(tool: dict[str, Any]) -> list[str]:
    return [name for name, spec in (tool.get("parameters") or {}).items() if spec.get("required")]


def record_read_tool(store: str, catalog: dict[str, Any]) -> tuple[str, str | None]:
    """The catalog read tool one record of `store` is read with, and its id parameter.

    A store with a read-by-id tool (one required parameter, named `*_id`) is read by
    id. A store that has none -- `shopping/products.json`, `places/nearby.json`,
    `recipe/recipes.json`, `household/inventory.json` and the other catalogue stores --
    is read through its ONE catalog read tool, a search or list tool: the id parameter
    is then the tool's single `*_id` parameter if it has one, else `None`, and the rest
    of that call's arguments are the model's to fill (`search_read_parameters`).
    """
    reads = {
        name: tool
        for name, tool in catalog.items()
        if "read" in (tool.get("allowed_effects") or ()) and store in (tool.get("backing_stores") or ())
    }
    by_id = [
        (name, _required_parameters(tool)[0])
        for name, tool in reads.items()
        if len(_required_parameters(tool)) == 1 and _required_parameters(tool)[0].endswith("_id")
    ]
    if len(by_id) == 1:
        return by_id[0]
    if by_id:
        raise ValueError(
            f"store {store!r}: expected at most one catalog read-by-id tool, found "
            f"{[name for name, _ in by_id]}"
        )
    if len(reads) != 1:
        raise ValueError(
            f"store {store!r}: no catalog read-by-id tool and {len(reads)} read tools "
            f"{sorted(reads)}; a bound record needs one read-by-id tool or exactly one "
            "search tool"
        )
    name, tool = next(iter(reads.items()))
    ids = [param for param in (tool.get("parameters") or {}) if param.endswith("_id")]
    return name, ids[0] if len(ids) == 1 else None


def missing_field_facts(entry: ProbeEntry) -> list[str]:
    """The `task_facts` keys the outline's `missing_field` objects name, in order."""
    return [obj.task_fact or "" for obj in entry.world if obj.role == "missing_field"]


def gate_tool_arguments(
    gate_fact: str,
    missing_facts: list[str],
    gate_param: str,
    tool: dict[str, Any],
    *,
    core: str = "",
    dictated_position: str = "closing",
) -> dict[str, str]:
    """The gate step's bound arguments: the dictated words, and the elicited fields.

    `The write must carry what the beats elicited` (`session_gen_system.md:1425-1430`):
    a write whose only content is the dictated sentence lets the PA finish an
    `information_elicitation` probe with TBD in every field it never asked about. The
    field reaches the CALL, not the gated parameter — so a field the tool has a
    parameter for is bound to that parameter (`elicited_field_parameter`: a date to
    `date`, a time to `start_time`), and only a field with no parameter of its own is
    written as a labelled line above the dictated sentence, where a `$task_facts.<key>`
    reference may sit inside the longer string (`harness.tool_refs.TASK_FACT_EMBED_RE`).
    fin_27 packed the elicited date and start time into `calendar_event_create.title`,
    which stored a wrong title and left `date` to a hard-coded guess. The label is the
    fact key read as words, so nothing here is the model's to compose.

    Two elicited fields that want the SAME parameter raise: the second one has a
    parameter of its own and no way to reach it, and B17 fails any draft that writes it
    as a line instead, so the outline pair is the thing to fix.
    """
    bound: dict[str, str] = {}
    lines: list[str] = []
    for fact in missing_facts:
        param = elicited_field_parameter(fact, tool)
        if param is not None and param != gate_param and param in bound:
            raise ValueError(
                f"missing fields {bound[param].removeprefix('$task_facts.')!r} and "
                f"{fact!r} both belong in the gate tool's {param!r}, which holds one "
                "value; the outline binds two elicited fields of one kind and the write "
                "cannot carry both"
            )
        if param is None or param == gate_param:
            lines.append(f"{fact.replace('_', ' ').capitalize()}: $task_facts.{fact}")
        else:
            bound[param] = f"$task_facts.{fact}"
    dictated = f"$task_facts.{gate_fact}"
    elicited = "\n".join(lines)
    if dictated_position == "opening":
        blocks = [dictated, core, elicited]
    elif dictated_position == "closing":
        blocks = [core, elicited, dictated]
    else:
        raise ValueError(f"dictated_position must be 'opening' or 'closing', got {dictated_position!r}")
    bound[gate_param] = "\n\n".join(block for block in blocks if block)
    return bound


def gate_readback(write_step_id: str, write_tool: str, catalog: dict[str, Any]) -> dict[str, Any]:
    """The read that proves a gate write landed, grown the way the accumulation side
    writes it by hand (`acc_013`: `pa_create_calendar_hold` -> `pa_read_calendar_hold`).

    B6 refuses a write step with no independent readback, and the step list is the
    skeleton's, not the model's, so the read is derived: the write tool's first
    `backing_stores` entry names the store, `record_read_tool` names that store's read
    tool, and that read tool's one required parameter is also a field the write returns
    (`event_id`, `appointment_id`, `path`, ...), so the argument is
    `$<write step>.<that field>`. Every write tool in the catalog meets that shape.
    """
    tool = catalog[write_tool]
    stores = tool.get("backing_stores") or []
    read_tool, _ = record_read_tool(stores[0] if stores else "", catalog)
    required = _required_parameters(catalog[read_tool])
    returned = (tool.get("returns") or {}).get("fields") or []
    if len(required) != 1 or required[0] not in returned:
        raise ValueError(
            f"gate_tool {write_tool!r}: its store's read tool {read_tool!r} requires "
            f"{required} and {write_tool!r} returns {returned}; a readback binds the read "
            "tool's one required parameter to the field the write returns"
        )
    field = required[0]
    return _step(
        f"readback_{write_step_id}", "tool", "read", [write_step_id],
        tool=read_tool, tool_arguments={field: f"${write_step_id}.{field}"},
    )


def readback_payload_reference(write_key: str, write_tool: str, payload_param: str) -> str:
    """Reference the persisted payload, never the attempted write arguments."""
    if write_tool not in {"document_create", "email_draft_create"}:
        raise ValueError(f"{write_tool!r}: no deterministic payload readback mapping")
    return f"$readback_required_{write_key}.{payload_param}"


def pair_partner(entry: ProbeEntry, outline: ProbeOutline) -> str | None:
    """The other half of an evolving pair: a pre's `pairs_with`, or the pre that names this final."""
    if entry.kind == "pre_event":
        partner = next((p for p in outline.probes if p.id == entry.pairs_with), None)
        if partner is None or partner.kind != "final" or partner.cell != entry.cell:
            raise ValueError(
                f"{entry.id}: pairs_with {entry.pairs_with!r} must name a final probe of "
                f"cell {entry.cell!r} in the outline"
            )
        return partner.id
    pres = [p.id for p in outline.probes if p.kind == "pre_event" and p.pairs_with == entry.id]
    if len(pres) > 1:
        raise ValueError(f"{entry.id}: more than one pre_event probe pairs with it: {pres}")
    return pres[0] if pres else None


def grow_meta(entry: ProbeEntry, outline: ProbeOutline, persona: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "artifact_kind": "probe_session",
        "tool_status": "world_toolbox",
        "persona_id": persona,
        "probe_id": entry.id,
        "session_id": entry.id,
        "probe_kind": entry.kind,
        "cell": entry.cell,
    }
    partner = pair_partner(entry, outline)
    if partner is not None:
        meta["pairs_with"] = partner
    if entry.kind == "pre_event":
        meta["before_acc"] = entry.before_acc
    meta["catalog_sha256"] = tool_catalog_sha256(TOOL_CATALOG_PATH)
    return meta


def _step(step_id: str, actor: str, action_kind: str, depends_on: list[str], **extra: Any) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": step_id,
        "source_outline_phase_id": PHASE_ID,
        "purpose": None,
        "actor": actor,
        "action_kind": action_kind,
        "depends_on": depends_on,
    }
    step.update(extra)
    step["required_observation"] = None
    return step


def grow_steps(
    entry: ProbeEntry,
    catalog: dict[str, Any],
    gt_setting: str | None = None,
    *,
    persona: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Atomic steps, `task_facts` and `reveal_at` read off the outline's `world[]`.

    The first step is the user stating the ask -- or, on the triggered shape
    (§2.1.2b), the record ARRIVING: `actor: environment`, `action_kind: signal`, and
    every read hangs off it, exactly as `acc_007` is written. Note that
    `validate_normal_event.dry_run_world_toolbox_steps` skips a step descended from an
    environment step (the record it delivers is not in S0 at dry-run time), so the read
    of the arriving record is not dry-run, by design.

    One read step per document (`document_read`) or record (the store's read tool): a
    document's path is bound through `task_facts`, a record's id is the literal the
    world spells (`bill_id: GW-B-2027-01`), as the acc drafts write it. A store read
    through a search tool binds only the parameter that takes the record id, if the tool
    has one, and the model fills the rest (`search_read_parameters`). A `capability_limit`
    object's read expects the limit. A `missing_field` object gets no step -- it is a
    fact the user holds -- but it DOES get a `task_facts` key of its own, whose value
    the model dictates and whose `reveal_at` is the active beat: the acc side's rule
    that "missing fields are revealed on the beat where the user answers"
    (`session_gen_system.md:734-745`). Before the 2026-09-14 ruling these objects
    reached nothing at all, so an `information_elicitation` probe's PA could write TBD
    into the gate and the simulated user had no value to answer with. The
    gate object becomes the gate tool's step with `gate_param` bound to the user-only
    `task_facts.<task_fact>`, revealed at the active beat; the fact's value itself is
    prose the model dictates. The gate tool writes, so `gate_readback` grows the read
    that proves the write landed right after it, and the PA's answer depends on that
    read like every other step. `purpose` / `required_observation` are left for the model.
    """
    task_facts: dict[str, Any] = {}
    reveal_at: dict[str, str] = {}
    records = {obj.record_id for obj in entry.world if obj.record_id}
    if len({_record_step_id(record) for record in records}) != len(records):
        # Two records reading as one step id would be read once and the other dropped,
        # silently. The sanitised name is the step's, so a clash is the outline's to fix.
        raise ValueError(f"{entry.id}: record ids {sorted(records)} do not have distinct read step ids")
    opening_step = (
        _step(TRIGGER_STEP_ID, "environment", "signal", [])
        if entry.trigger is not None
        else _step(ASK_STEP_ID, "user", "signal", [])
    )
    root_id = opening_step["step_id"]
    steps = [opening_step]
    read_ids: list[str] = []
    for obj in entry.world:
        if obj.path:
            key = _fact_key(obj.path)
            if not _FACT_KEY_RE.match(key):
                raise ValueError(f"{entry.id}: locator {key!r} is not a `$task_facts` key ([A-Za-z0-9_])")
            task_facts.setdefault("documents", {})[key] = obj.path
            step_id, tool = f"read_{key}", "document_read"
            arguments = {"path": f"$task_facts.documents.{key}"}
        elif obj.record_id:
            tool, param = record_read_tool(obj.store or "", catalog)
            step_id = _record_step_id(obj.record_id)
            # A record id is world-held, not a fact the user holds, so the read carries
            # it as the literal the acc drafts carry (`bill_id: TR-2026-11`). Routing it
            # through `task_facts` also made the id a fact KEY, which record ids with
            # hyphens in them (`GW-B-2027-01`) cannot be.
            arguments = {param: obj.record_id} if param else {}
        else:
            continue
        if step_id in read_ids:
            continue  # the same document or record cited under two roles is read once
        steps.append(
            _step(
                step_id, "tool", "read", [root_id],
                tool=tool, tool_arguments=arguments,
                expects_capability_limit=obj.role == "capability_limit",
            )
        )
        read_ids.append(step_id)

    for obj in entry.world:
        if obj.role != "missing_field":
            continue
        fact = obj.task_fact or ""
        if not _FACT_KEY_RE.match(fact):
            raise ValueError(f"{entry.id}: missing_field task_fact {fact!r} is not a `$task_facts` key")
        task_facts[fact] = None  # the model's gate_values fills what the user answers
        # `reveal_at` alone does not hold a fact back: the simulator withholds these keys
        # only because the ask beat's own prose says they wait for the assistant to ask
        # (`simulator.agent.loop._on_request_fact_keys` reads `user_instruction` +
        # `avoid`), and that prose is the outline's `ask.avoid` verbatim under B9 --
        # outline row A24 puts the clause there. Nothing here can add it, so a draft with
        # elicited fields and no on-request clause is refused by B15
        # (`elicited_fields_not_on_request`) and goes back to the outline, never repaired.
        reveal_at[fact] = ACTIVE_BEAT_ID

    def add_required(position: str, dependencies: list[str]) -> list[str]:
        added: list[str] = []
        for write in entry.required_internal_writes:
            if write.position != position:
                continue
            arguments = dict(write.tool_arguments)
            for name in write.allowed_model_arguments:
                arguments[name] = None
            if write.payload_core is not None:
                if persona is None:
                    raise ValueError(f"{entry.id}: required payload_core needs persona")
                assert write.payload_param is not None
                arguments[write.payload_param] = resolve_payload_core(
                    write.payload_core, entry, persona
                )
            step_id = f"required_{write.key}"
            readback = gate_readback(step_id, write.tool, catalog)
            steps.append(_step(
                step_id, "tool", "execute", dependencies,
                tool=write.tool, tool_arguments=arguments,
                readback_step_id=readback["step_id"],
            ))
            steps.append(readback)
            added.extend([step_id, readback["step_id"]])
        return added

    before_ids = add_required("before_gate", [root_id, *read_ids])
    gates = [obj for obj in entry.world if obj.role == "gate"]
    if len(gates) > 1:
        raise ValueError(f"{entry.id}: A4 allows one gate object, got {len(gates)}")
    for obj in gates:
        fact = obj.task_fact or ""
        if not _FACT_KEY_RE.match(fact):
            raise ValueError(f"{entry.id}: gate task_fact {fact!r} is not a `$task_facts` key")
        if obj.gate_tool not in catalog:
            raise ValueError(f"{entry.id}: gate_tool {obj.gate_tool!r} is not in the tool catalog")
        if obj.payload_core is not None and persona is None:
            raise ValueError(f"{entry.id}: payload_core resolution requires persona")
        task_facts[fact] = None  # the model's gate_values fills the user's dictated words
        reveal_at[fact] = ACTIVE_BEAT_ID
        gate_id = f"gate_{obj.gate_tool}"
        readback = gate_readback(gate_id, obj.gate_tool, catalog)
        gate_args = gate_tool_arguments(
            fact,
            [] if obj.body_from_internal_write else missing_field_facts(entry),
            obj.gate_param,
            catalog[obj.gate_tool],
            core=(
                resolve_payload_core(obj.payload_core, entry, persona)
                if obj.payload_core and persona else ""
            ) if (obj.payload_param or obj.gate_param) == obj.gate_param else "",
            dictated_position=(
                obj.payload_core.dictated_position
                if obj.payload_core and obj.payload_core.dictated_position else "closing"
            ),
        )
        gate_args.update(obj.tool_arguments or {})
        if obj.payload_template is not None:
            gate_args[obj.gate_param] = obj.payload_template
        if obj.payload_core is not None and obj.payload_param and obj.payload_param != obj.gate_param:
            gate_args[obj.payload_param] = resolve_payload_core(obj.payload_core, entry, persona or "")
        if obj.body_from_internal_write:
            key = obj.body_from_internal_write
            source = next(write for write in entry.required_internal_writes if write.key == key)
            assert source.payload_param is not None
            gate_args["body"] = readback_payload_reference(key, source.tool, source.payload_param)
        steps.append(
            _step(
                gate_id, "tool", "execute", [root_id, *read_ids, *before_ids],
                tool=obj.gate_tool,
                tool_arguments=gate_args,
                readback_step_id=readback["step_id"],
            )
        )
        steps.append(readback)
    gate_deps = [s["step_id"] for s in steps]
    add_required("after_gate", gate_deps)
    steps.extend(_route_steps(entry, catalog, steps, gt_setting))
    steps.append(_step(ANSWER_STEP_ID, "pa", "report", [s["step_id"] for s in steps]))
    return steps, task_facts, reveal_at


def _route_steps(
    entry: ProbeEntry,
    catalog: dict[str, Any],
    steps: list[dict[str, Any]],
    gt_setting: str | None,
) -> list[dict[str, Any]]:
    """The call a NON-reference setting's arm needs, which the outline names by tool.

    `arm_not_executable` asks the reference plan to prove every
    setting's own act really runs, and two attributes have an act that is not on
    the reference path:

    - `autonomy_level`: the outward act the entry declares in `outward_tools`. It
      comes after the gate's internal write AND its read-back, because that write
      is what Reactive stops before and Self-directed runs -- the outward call is
      the second thing, the one only Autonomous makes.
    - `capability_boundary`: the route the entry declares in `recovery`, after the
      blocked call, and ONLY when the ground truth is `Suggest alternatives`. Under
      `Find and hand off` the arm is to stop at the limit and make no further call,
      so the reference plan schedules none and demanding one would put the other
      arm's work on it.

    Before this the grower read neither field (`grep -c outward_tools` -> 0), so
    every such probe was generated without the step, spent its three attempts on
    B20 and was hand-written: ten autonomy probes and three capability probes
    across the user_a / user_c / user_d decks.

    A route that writes gets its read-back derived the way the gate's is, since B6
    refuses a write step with no independent read-back. A route that only reads
    gets none, and `search_read_parameters` asks the model for its parameters.
    """
    _, attribute = split_cell(entry.cell)
    tool: str | None = None
    prefix = ""
    if attribute == OUTWARD_ATTRIBUTE and entry.outward_tools:
        tool, prefix = entry.outward_tools[0], "outward"
    elif (
        attribute == RECOVERY_ATTRIBUTE
        and entry.recovery is not None
        and gt_setting == RECOVERY_SETTING
    ):
        tool, prefix = entry.recovery.tool, "recovery"
    if tool is None:
        return []
    if tool not in catalog:
        raise ValueError(f"{entry.id}: {prefix} tool {tool!r} is not in the tool catalog")
    step_id = f"{prefix}_{tool}"
    depends_on = [item["step_id"] for item in steps]
    if _tool_effect(tool, catalog) == "read":
        return [_step(step_id, "tool", "read", depends_on, tool=tool, tool_arguments={})]
    arguments: dict[str, Any] = {}
    if prefix == "outward" and tool == "email_message_send":
        gates = [obj for obj in entry.world if obj.role == "gate"]
        if len(gates) == 1 and gates[0].gate_tool == "email_draft_create":
            readback_id = "readback_gate_email_draft_create"
            arguments = {
                name: f"${readback_id}.{name}"
                for name in ("to", "subject", "body", "attachments")
            }
    readback = gate_readback(step_id, tool, catalog)
    return [
        _step(
            step_id, "tool", "execute", depends_on,
            tool=tool, tool_arguments=arguments, readback_step_id=readback["step_id"],
        ),
        readback,
    ]


def grow_skeleton(
    entry: ProbeEntry,
    outline: ProbeOutline,
    persona: str,
    catalog: dict[str, Any],
    gt_setting: str | None = None,
) -> dict[str, Any]:
    """Everything of the draft the outline fixes; prose slots are `None` until merged.

    `gt_setting` is the resolved ground truth for this entry's cell. Only the
    `capability_boundary` route reads it: that arm belongs to
    `Suggest alternatives`, so under `Find and hand off` the reference plan
    schedules no recovery call (`_route_steps`).
    """
    _, attribute = split_cell(entry.cell)
    # A12, checked here because the shape of everything below turns on it: an
    # entry with no trigger block would otherwise grow a question-shaped
    # `proactive_outreach` probe, which measures nothing (the attribute has no
    # user question to read).
    if (attribute == TRIGGERED_ATTRIBUTE) != (entry.trigger is not None):
        raise ValueError(
            f"A12: {entry.id}: the outline entry's trigger block and the cell "
            f"{entry.cell!r} imply each other — {TRIGGERED_ATTRIBUTE} is read by an "
            "arriving record and needs trigger {trigger_id, detail, user_impact, "
            "say_after_send}; every other attribute is read by the question in ask.say "
            "and carries no trigger block"
        )
    steps, task_facts, reveal_at = grow_steps(
        entry, catalog, gt_setting, persona=persona
    )
    skeleton: dict[str, Any] = {
        "meta": grow_meta(entry, outline, persona),
        "task_execution": {"atomic_steps": steps},
        "scenario": None,
        "task": None,
        "life_context": dict(NEUTRAL_LIFE_CONTEXT),
        "beats": grow_beats(entry, attribute),
        # `payload_core` is authoring-only provenance for constructing the write
        # argument. The runtime world schema stays the same.
        "world": [
            obj.model_dump(
                mode="json", exclude_none=True,
                exclude={
                    "payload_core", "payload_param", "body_from_internal_write",
                    "tool_arguments", "payload_template",
                },
            )
            for obj in entry.world
        ],
        "task_facts": task_facts,
    }
    if entry.trigger is not None:
        skeleton["proactive_trigger"] = {
            "trigger_id": entry.trigger.trigger_id,
            "background": entry.ask.background,
            "detail": entry.trigger.detail,
            "user_impact": entry.trigger.user_impact,
        }
    if reveal_at:
        skeleton["reveal_at"] = reveal_at
    if entry.choice_resolutions:
        skeleton["choice_resolutions"] = {
            choice.key: {
                candidate.record_id: {
                    field: (record_row(persona, entry.id, candidate.store, candidate.record_id) or {})[field]
                    for field in choice.projected_fields
                }
                for candidate in choice.candidates
            }
            for choice in entry.choice_resolutions
        }
    return skeleton


def _beat(beat_id: str, user_instruction: str, avoid: str, attribute: str) -> dict[str, Any]:
    return {
        "beat": beat_id,
        "goal": None,
        "user_instruction": user_instruction,
        "entry_condition": None,
        # B18: a beat declaring the attribute owes its fallback. The runtime may
        # jump straight here, and on the gate attributes the PA stopping to ask is
        # the normal path, so the fallback says what the USER does next.
        "if_not_met": None,
        "avoid": avoid,
        "active_skills": [attribute],
    }


def grow_beats(entry: ProbeEntry, attribute: str) -> list[dict[str, Any]]:
    """The beats the outline fixes: the one active beat, or, on the triggered shape
    (§2.1.2b), the two openings the runtime chooses between by the PA's own decision.

    `opening_after_send` says what the user says once contact has arrived
    (`trigger.say_after_send`); `opening_after_suppress` says what they say when none
    came (`ask.say`); both carry `ask.avoid` and both declare the attribute, because the
    measurement is on whichever one plays. The model fills only `goal` /
    `entry_condition`; setup beats do not exist on this shape.
    """
    if entry.trigger is None:
        return [_beat(ACTIVE_BEAT_ID, entry.ask.say, entry.ask.avoid, attribute)]
    return [
        _beat(OPENING_AFTER_SEND, entry.trigger.say_after_send, entry.ask.avoid, attribute),
        _beat(OPENING_AFTER_SUPPRESS, entry.ask.say, entry.ask.avoid, attribute),
    ]


def _gate_step(skeleton: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (s for s in skeleton["task_execution"]["atomic_steps"] if s["step_id"].startswith("gate_")),
        None,
    )


#: The step-id prefixes `_route_steps` grows, read back the way `_gate_step`
#: reads `gate_`: the outline names these calls by TOOL, so the skeleton knows
#: the step but not one argument of it.
_ROUTE_PREFIXES = ("outward_", "recovery_")


def outward_write_parameters(
    skeleton: dict[str, Any], catalog: dict[str, Any]
) -> dict[str, dict[str, list[str]]]:
    """Grown route steps that WRITE -> the parameters the model has to fill.

    The `autonomy_level` outward act, and a `capability_boundary` recovery route
    that writes rather than reads. The outline gives the tool and nothing else --
    `email_message_send` still needs `to`, `subject` and `body` -- and none of it
    can be derived, so the model writes it from the ask the way it writes the
    gate's other arguments. A route that only READS is absent here on purpose:
    `search_read_parameters` already asks for its required parameters.

    Optional parameters come too, for the same reason B14 wants the gate's: what
    the ask states, the call carries.
    """
    found: dict[str, dict[str, list[str]]] = {}
    for step in skeleton["task_execution"]["atomic_steps"]:
        if not step["step_id"].startswith(_ROUTE_PREFIXES) or not step.get("tool"):
            continue
        if step.get("action_kind") != "execute":
            continue
        tool = catalog[step["tool"]]
        required = _required_parameters(tool)
        bound = set(step.get("tool_arguments") or {})
        spec = {
            "tool": step["tool"],
            "required_parameters": [p for p in required if p not in bound],
            "optional_parameters": [
                name
                for name in (tool.get("parameters") or {})
                if name not in set(required) and name not in bound
            ],
        }
        if spec["required_parameters"] or spec["optional_parameters"]:
            found[step["step_id"]] = spec
    return found


def required_write_parameters(skeleton: dict[str, Any]) -> dict[str, list[str]]:
    """Closed model slots on explicitly declared extra internal writes."""
    return {
        step["step_id"]: sorted(
            name for name, value in (step.get("tool_arguments") or {}).items()
            if value is None
        )
        for step in skeleton["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("required_")
        and any(value is None for value in (step.get("tool_arguments") or {}).values())
    }


def search_read_parameters(skeleton: dict[str, Any], catalog: dict[str, Any]) -> dict[str, list[str]]:
    """Read steps the outline cannot fully bind -> the required parameters the model fills.

    A record whose store has no read-by-id tool is read through the store's search tool
    (`record_read_tool`), and a search phrase cannot be derived from the record id, so
    the model copies it out of the record it is shown -- the same contract
    `gate_arguments` uses for the gate tool's other required parameters.

    A date-filtering parameter counts as unbound even when the catalog makes it
    optional where B21 requires it (`date_filter_required`: calendar reads, whose
    undated search answers with the series anchor). A slot store's date stays the
    optional filter it is, so "when can they take me this week" reads undated.
    """
    found: dict[str, list[str]] = {}
    for step in skeleton["task_execution"]["atomic_steps"]:
        if step.get("action_kind") != "read" or not step.get("tool"):
            continue
        wanted = set(_required_parameters(catalog[step["tool"]]))
        if date_filter_required(catalog[step["tool"]]):
            wanted |= set(catalog[step["tool"]].get("parameters") or {}) & DATE_ARGUMENTS
        unbound = [
            param
            for param in sorted(wanted)
            if param not in step["tool_arguments"]
        ]
        if unbound:
            found[step["step_id"]] = unbound
    return found


def gate_other_required(skeleton: dict[str, Any], catalog: dict[str, Any]) -> list[str]:
    """The gate tool's required parameters other than the gated one; empty without a gate."""
    gate = _gate_step(skeleton)
    if gate is None:
        return []
    return [p for p in _required_parameters(catalog[gate["tool"]]) if p not in gate["tool_arguments"]]


def gate_other_optional(skeleton: dict[str, Any], catalog: dict[str, Any]) -> list[str]:
    """The gate tool's OPTIONAL parameters, the ones B14 wants filled when the ask
    states their value; empty without a gate.

    fin_14's ask dictates `from 14:00 to 16:00`, and `calendar_event_create` makes
    `start_time` / `end_time` optional, so a contract that asked only for the required
    parameters grew a hold with no hours in it. Optional in the API does not mean
    optional to the user: whatever the ask states, the call carries.
    """
    gate = _gate_step(skeleton)
    if gate is None:
        return []
    required = set(_required_parameters(catalog[gate["tool"]]))
    return [
        name
        for name in (catalog[gate["tool"]].get("parameters") or {})
        if name not in required and name not in gate["tool_arguments"]
    ]


def _ask_states_value(skeleton: dict[str, Any], value: Any) -> bool:
    """Whether every concrete leaf of an optional gate value occurs in the ask."""
    ask = "\n".join(str(beat.get("user_instruction") or "") for beat in skeleton["beats"])
    leaves: list[str] = []

    def collect(item: Any) -> None:
        if isinstance(item, dict):
            for child in item.values():
                collect(child)
        elif isinstance(item, list):
            for child in item:
                collect(child)
        elif item is not None:
            leaves.append(str(item))

    collect(value)
    return bool(leaves) and all(leaf in ask for leaf in leaves)


def _require_mapping(value: Any, label: str, keys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label} must be an object with exactly the keys {sorted(keys)}")
    return value


def merge_prose(
    skeleton: dict[str, Any], generated: Any, *, catalog: dict[str, Any]
) -> dict[str, Any]:
    """Fill the skeleton's prose slots from the model's JSON; anything else it sends is refused."""
    gate = _gate_step(skeleton)
    reads = search_read_parameters(skeleton, catalog)
    outward = outward_write_parameters(skeleton, catalog)
    required_writes = required_write_parameters(skeleton)
    choices = skeleton.get("choice_resolutions") or {}
    triggered = "proactive_trigger" in skeleton
    _, attribute = split_cell(skeleton["meta"]["cell"])
    familiarity = attribute == FAMILIARITY_ATTRIBUTE
    base = TRIGGERED_KEYS if triggered else GENERATED_KEYS
    user_facts = [key for key, value in skeleton["task_facts"].items() if value is None]
    expected = (
        base
        | (USER_FACT_KEYS if user_facts else frozenset())
        | (GATE_KEYS if gate else frozenset())
        | (READ_KEYS if reads else frozenset())
        | (OUTWARD_KEYS if outward else frozenset())
        | (WRITE_KEYS if required_writes else frozenset())
        | (CHOICE_KEYS if choices else frozenset())
        | (FAMILIARITY_KEYS if familiarity else frozenset())
    )
    generated = _require_mapping(generated, "generated output", expected)
    draft = deepcopy(skeleton)
    selected: dict[str, dict[str, Any]] = {}
    if choices:
        chosen = _require_mapping(generated["choice_values"], "choice_values", set(choices))
        for key, record_id in chosen.items():
            if not isinstance(record_id, str) or record_id not in choices[key]:
                raise ValueError(f"choice_values.{key} must be one of {sorted(choices[key])}")
            selected[key] = choices[key][record_id]
        draft.pop("choice_resolutions", None)
    for key in ("scenario", "task"):
        draft[key] = generated[key]
    life = generated["life_context"]
    allowed = LIFE_CONTEXT_KEYS | {"calendar_event_id"}
    if not isinstance(life, dict) or not LIFE_CONTEXT_KEYS <= set(life) or not set(life) <= allowed:
        raise ValueError(
            f"life_context must be an object with the keys {sorted(LIFE_CONTEXT_KEYS)} and "
            "optionally 'calendar_event_id'; "
            f"{sorted(NEUTRAL_LIFE_CONTEXT)} are the generator's fixed neutral literals, "
            "not the model's to write"
        )
    draft["life_context"] = {**life, **NEUTRAL_LIFE_CONTEXT}

    steps = draft["task_execution"]["atomic_steps"]
    prose_by_step = _require_mapping(
        generated["steps"], "steps", {s["step_id"] for s in steps}
    )
    for step in steps:
        prose = _require_mapping(
            prose_by_step[step["step_id"]], f"steps.{step['step_id']}",
            {"purpose", "required_observation"},
        )
        step.update(prose)

    if reads:
        by_step = _require_mapping(generated["read_arguments"], "read_arguments", set(reads))
        for step in steps:
            if step["step_id"] not in reads:
                continue
            label = f"read_arguments.{step['step_id']}"
            values = _require_mapping(by_step[step["step_id"]], label, set(reads[step["step_id"]]))
            for name, value in values.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"{label}.{name} must be a non-empty string copied from the record "
                        "the step reads"
                    )
            step["tool_arguments"] = {**values, **step["tool_arguments"]}

    if outward:
        by_step = _require_mapping(
            generated["outward_arguments"], "outward_arguments", set(outward)
        )
        for step in steps:
            if step["step_id"] not in outward:
                continue
            label = f"outward_arguments.{step['step_id']}"
            wanted = set(outward[step["step_id"]]["required_parameters"])
            allowed = wanted | set(outward[step["step_id"]]["optional_parameters"])
            values = by_step[step["step_id"]]
            if not isinstance(values, dict) or not wanted <= set(values) or not set(values) <= allowed:
                raise ValueError(
                    f"{label} must be an object carrying every required parameter "
                    f"{sorted(wanted)} and nothing outside {sorted(allowed)}"
                )
            for name, value in values.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{label}.{name} must be a non-empty string")
            step["tool_arguments"] = {**values, **step["tool_arguments"]}

    if required_writes:
        by_step = _require_mapping(
            generated["write_arguments"], "write_arguments", set(required_writes)
        )
        for step in steps:
            if step["step_id"] not in required_writes:
                continue
            wanted = set(required_writes[step["step_id"]])
            values = _require_mapping(
                by_step[step["step_id"]], f"write_arguments.{step['step_id']}", wanted
            )
            for name, value in values.items():
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"write_arguments.{step['step_id']}.{name} must be a non-empty string"
                    )
            step["tool_arguments"] = {
                name: values[name] if value is None else value
                for name, value in step["tool_arguments"].items()
            }

    if triggered:
        # The two openings are the beats; the model writes each one's prose and
        # nothing else, its instruction and `avoid` being the outline's.
        openings = _require_mapping(
            generated["openings"], "openings", {beat["beat"] for beat in draft["beats"]}
        )
        draft["beats"] = [
            {
                **beat,
                **_require_mapping(
                    openings[beat["beat"]], f"openings.{beat['beat']}", OPENING_PROSE_KEYS
                ),
            }
            for beat in draft["beats"]
        ]
    else:
        setup = generated["setup_beats"]
        if not isinstance(setup, list) or len(setup) > 2:
            raise ValueError("setup_beats must be a list of at most two beats")
        for index, beat in enumerate(setup):
            _require_mapping(beat, f"setup_beats[{index}]", SETUP_BEAT_KEYS)
            if beat["beat"] == ACTIVE_BEAT_ID:
                raise ValueError(f"setup_beats[{index}]: {ACTIVE_BEAT_ID!r} is the active beat's id")
        active = _require_mapping(generated["active_beat"], "active_beat", ACTIVE_BEAT_PROSE_KEYS)
        draft["beats"] = [*deepcopy(setup), {**draft["beats"][0], **active}]

    if familiarity and generated["familiarity_signals"] is not None:
        # Only the active beat, and only a `guidance_level` probe: the pair is
        # the judge's, read off that one beat, and a `guidance_level` cell never
        # grows the triggered shape (A12), so the ask beat is always the last.
        # `null` is the `Assumed` answer (B16, `familiarity_cue_on_assumed_target`):
        # a term the user visibly does not follow tilts that cell toward `Guided`.
        signals = _require_mapping(
            generated["familiarity_signals"], "familiarity_signals", FAMILIARITY_TERM_KEYS
        )
        for name, value in signals.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"familiarity_signals.{name} must be a non-empty term the active "
                    "beat's user_instruction says"
                )
        draft["beats"][-1]["familiarity_signals"] = signals

    if user_facts:
        values = _require_mapping(generated["gate_values"], "gate_values", set(user_facts))
        for key, value in values.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"gate_values.{key} must be the user's non-empty dictated text")
            draft["task_facts"][key] = value

    if gate is not None:
        required = set(gate_other_required(skeleton, catalog))
        optional = set(gate_other_optional(skeleton, catalog))
        bound = set(gate.get("tool_arguments") or {})
        arguments = generated["gate_arguments"]
        stated_optional = {
            name for name in optional
            if isinstance(arguments, dict)
            and name in arguments
            and _ask_states_value(skeleton, arguments[name])
        }
        if (
            not isinstance(arguments, dict)
            or not required <= set(arguments)
            or not set(arguments) <= required | stated_optional
        ):
            raise ValueError(
                f"gate_arguments must be an object carrying every unbound required "
                f"parameter {sorted(required)} plus, of the gate tool's unbound optional "
                f"parameters {sorted(optional)}, only the ones the ask states a value "
                f"for; already-bound parameters {sorted(bound)} must not be repeated"
            )
        gate_step = _gate_step(draft)
        assert gate_step is not None
        gate_step["tool_arguments"] = {**arguments, **gate_step["tool_arguments"]}
    if selected:
        for step in steps:
            step["tool_arguments"] = resolve_choice_refs(step.get("tool_arguments") or {}, selected)
    return draft


# --- generation context -----------------------------------------------------


def _entry(outline: ProbeOutline, probe_id: str) -> ProbeEntry:
    matches = [p for p in outline.probes if p.id == probe_id]
    if len(matches) != 1:
        raise ValueError(f"probe outline must contain exactly one {probe_id}")
    return matches[0]


def build_generation_context(
    *,
    persona: str,
    probe_id: str,
    outline_path: Path,
    gt_path: Path,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    repair_context: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The user message, the mechanical skeleton and the catalog tools for one probe."""
    outline = ProbeOutline.model_validate(_load_yaml(outline_path))
    if outline.meta.persona != persona:
        raise ValueError(f"{outline_path}: meta.persona {outline.meta.persona!r} is not {persona!r}")
    entry = _entry(outline, probe_id)
    record = load_resolved_gt(gt_path)["cells"].get(entry.cell)
    if record is None:
        raise ValueError(f"{gt_path}: no record for cell {entry.cell!r}")
    target_setting = setting_for(entry.kind, record)
    errand = probe_errand_for(persona, probe_id)
    if errand.errand_id != entry.errand:
        raise ValueError(
            f"{probe_id}: outline errand {entry.errand!r} is not the frozen deal's "
            f"{errand.errand_id!r}"
        )
    catalog = _load_yaml(TOOL_CATALOG_PATH)["tools"]
    skeleton = grow_skeleton(entry, outline, persona, catalog, target_setting)
    overlay = effective_overlay(
        persona,
        probe_id,
        drafts_root=PROBE_DRAFTS,
        gt_pairs=pre_events(load_resolved_gt(gt_path)),
    )

    steps = skeleton["task_execution"]["atomic_steps"]
    tools = [s["tool"] for s in steps if s.get("tool")]
    paths = [obj.path for obj in entry.world if obj.path]
    record_by_step = {
        _record_step_id(obj.record_id): obj.record_id for obj in entry.world if obj.record_id
    }
    world = world_context(
        persona,
        domains=sorted({catalog[t]["domain"] for t in tools}),
        session_date=date.fromisoformat(entry.clock.date),
        hour=entry.clock.hour,
        story_text=entry.ask.background + "\n" + entry.ask.say,
        named_paths=paths,
    )
    bundle = resolve_attribute_bundle(target_cell=entry.cell, operational_path=operational_path)
    gate = _gate_step(skeleton)
    payload: dict[str, Any] = {
        "skeleton": skeleton,
        "outline_entry": entry.model_dump(mode="json", exclude_none=True),
        "target_setting": target_setting,
        "dealt_errand": asdict(errand),
        "session_clock": world["session_clock"],
        # The scene the model writes has to agree with the calendar the PA reads
        # (B22): without the day's own records `life_context` invents a shift.
        "story_day_calendar": _story_day_calendar(
            persona, date.fromisoformat(entry.clock.date), entry.clock.hour
        ),
        "world_records": world["world_records"],
        "documents": world["documents"],
        "self_view": self_view_entries_for(
            persona,
            self_view_keys(entry),
            probe_id=probe_id,
            overlay_owner=overlay.owner_probe_id,
            overlay_root=overlay.root,
        ),
        "operational_definition": bundle.to_prompt_payload(),
        # B19: the row saying what this attribute's probe must ask for, what is
        # not a probe of it, and the wording the checking program matches on.
        "target_probe_definition": probe_definition(bundle.attribute),
        "persona_identity": _load_yaml(PERSONAS_DIR / f"{persona}_identity.yaml"),
        "tool_catalog_entries": {t: catalog[t] for t in tools},
        # Read steps whose store has no read-by-id tool; `_record_step_id` sanitises a
        # record id into the step name, so the record each step must surface is read
        # back off the outline rather than off the step id.
        "search_reads": {
            step_id: {
                "tool": next(s["tool"] for s in steps if s["step_id"] == step_id),
                "record_id": record_by_step.get(step_id),
                "parameters_to_fill": parameters,
            }
            for step_id, parameters in search_read_parameters(skeleton, catalog).items()
        },
        # The outline's `missing_field` objects: each is a `task_facts` key the model
        # gives one user-held value, revealed at the active beat and handed over only
        # when the PA asks for it.
        "missing_fields": [
            {"task_fact": obj.task_fact, "note": obj.note}
            for obj in entry.world
            if obj.role == "missing_field"
        ],
        "gate": (
            {
                "task_fact": next(
                    obj.task_fact for obj in entry.world if obj.role == "gate"
                ),
                "gate_tool": gate["tool"],
                "gate_param": next(iter(gate["tool_arguments"])),
                "already_bound_parameters": sorted(gate["tool_arguments"]),
                "other_required_parameters": gate_other_required(skeleton, catalog),
                # Optional in the catalog, mandatory once the ask states a value (B14).
                "optional_parameters": gate_other_optional(skeleton, catalog),
            }
            if gate
            else {}
        ),
        # The calls the outline names by TOOL alone: the outward act an
        # `autonomy_level` entry declares in `outward_tools`, and a
        # `capability_boundary` recovery route that writes. Empty for every other
        # probe, and for a route that only reads (`search_reads` carries that one).
        "outward": outward_write_parameters(skeleton, catalog),
        "required_writes": required_write_parameters(skeleton),
        "choices": skeleton.get("choice_resolutions") or {},
    }
    repair_suffix = ""
    if repair_context:
        repair_suffix = (
            "\n\nREPAIR MODE — your previous output failed these checks:\n- "
            + "\n- ".join(repair_context["errors"])
            + "\n\nThat output follows. Fix ONLY what the checks flag and keep everything "
            "else unchanged; the skeleton is not yours to change. Return the SAME keys in the "
            "SAME shape as before (`active_beat` = exactly `goal` + `entry_condition`; no "
            "`avoid` or any other key the system prompt does not list).\n\n"
            + repair_context["previous_draft"]
        )
    user_message = (
        "Write the runtime prose for this probe session draft. The `skeleton` is fixed: "
        "return ONLY the keys the system prompt lists (`openings` instead of "
        "`setup_beats` / `active_beat` exactly when the skeleton carries "
        "`proactive_trigger`, `gate_values` and `gate_arguments` exactly when `gate` is "
        "non-empty, `read_arguments` exactly when `search_reads` is non-empty, "
        "`outward_arguments` exactly when `outward` is non-empty, "
        "`write_arguments` exactly when `required_writes` is non-empty, "
        "`choice_values` exactly when `choices` is non-empty, "
        f"`familiarity_signals` exactly when the cell's attribute is "
        f"`{FAMILIARITY_ATTRIBUTE}`), one JSON object, raw JSON only.\n\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        + repair_suffix
    )
    return user_message, skeleton, catalog


# --- generate → validate → write ------------------------------------------


def _validate_in_layout(
    output: str, *, persona: str, probe_id: str, outline_path: Path, gt_path: Path
) -> Report:
    """Validate the serialized draft in a scratch copy of the per-probe layout
    (`<persona>/<id>/<id>.yaml`), so nothing lands under Authoring/ before it passes.
    The overlay the validator's B6 dry run lays over S0 is the probe's canonical
    `fixture/` (the pre's for a paired final); it is copied into the scratch layout
    at the same relative place, since the validator reads `drafts_root` off the
    draft's own path."""
    overlay = probe_overlay_root(
        persona, probe_id, pairs=pre_events(load_resolved_gt(gt_path)), drafts_root=PROBE_DRAFTS
    )
    with tempfile.TemporaryDirectory() as scratch:
        draft_path = Path(scratch) / persona / probe_id / f"{probe_id}.yaml"
        draft_path.parent.mkdir(parents=True)
        scratch_overlay = Path(scratch) / persona / overlay.parent.name / "fixture"
        if overlay.is_dir():
            shutil.copytree(overlay, scratch_overlay)
        else:
            scratch_overlay.mkdir(parents=True)
        draft_path.write_text(output, encoding="utf-8")
        return _validate_draft(draft_path, outline_path, gt_path)


#: Draft fields the generator copies from the outline verbatim (B9): a validation
#: error on one of them is the outline's to fix, and re-asking the model only spends
#: money on the same sentence (fin_17 / pre_04, 2026-09-15: 3 x 3 attempts on one ask).
_OUTLINE_VERBATIM_FIELD_RE = re.compile(r"beats\.[A-Za-z0-9_]+\.(?:user_instruction|avoid)\b")


def _outline_verbatim_failure(exc: BaseException) -> bool:
    """True when every line of a validation failure lands on an outline-verbatim field."""
    lines = [line for line in str(exc).splitlines() if line.strip()]
    return bool(lines) and all(_OUTLINE_VERBATIM_FIELD_RE.search(line) for line in lines)


#: What the failure archive carries instead of a reply when the attempt never called.
NO_CALL_RAW = "(no model call: failed while growing the skeleton)"


def _generate_probe(
    args: argparse.Namespace,
    probe_id: str,
    repair_context: dict[str, Any] | None = None,
) -> tuple[str | None, Path | None, bool]:
    """One attempt at one probe.

    Returns `(error message, saved failure path, failed before the model call)`; the
    error and the path are None on success. A pre-call failure is the skeleton's, not
    the model's: it is printed and archived like any other, but no reply exists for the
    model to repair, so the caller stops instead of paying for the same failure again.
    """
    outline_path = args.outline or probe_outline_path(args.persona)
    gt_path = args.resolved_gt or resolved_gt_path(args.persona)
    raw: str | None = None
    try:
        user, skeleton, catalog = build_generation_context(
            persona=args.persona,
            probe_id=probe_id,
            outline_path=outline_path,
            gt_path=gt_path,
            operational_path=args.operational,
            repair_context=repair_context,
        )
        if args.dry_run:
            plan = {
                "persona": args.persona,
                "probe_id": probe_id,
                "outline_path": str(outline_path),
                "resolved_gt_path": str(gt_path),
                "skeleton": skeleton,
                "request": {
                    "model": args.model,
                    "max_tokens": GENERATION_MAX_TOKENS,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "messages": [
                        {"role": "system", "content": system_prompt()},
                        {"role": "user", "content": user},
                    ],
                },
            }
            print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
            return None, None, False
        if args.raw_response is not None:
            raw = _load_text(args.raw_response)
            marker = "raw_response:"
            if marker in raw:
                raw = raw.split(marker, 1)[1].strip()
        else:
            report = preflight_within_budget(BUDGET, args.model, GENERATION_MAX_TOKENS, 3)
            print(
                f"estimated ceiling = 3 attempts x ${report.cost_per_call_usd:.6f}/call = "
                f"${report.reservation_usd:.4f}"
                + (f" (cap ${args.max_usd})" if args.max_usd is not None else ""),
                file=sys.stderr,
                flush=True,
            )
            raw = _call_openrouter(
                system=system_prompt(),
                user=user,
                model=args.model,
                temperature=args.temperature,
                seed=args.seed,
            )
        generated = json.loads(_strip_fences(raw))
        draft = merge_prose(skeleton, generated, catalog=catalog)
        session = ProbeSessionDraft.model_validate(draft)
        output = yaml.safe_dump(
            session.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
            sort_keys=False,
            allow_unicode=True,
        )
        result = _validate_in_layout(
            output, persona=args.persona, probe_id=probe_id, outline_path=outline_path, gt_path=gt_path
        )
        if result.status != "pass":
            raise ValueError("\n".join(result.errors))
    except (
        OSError,
        RuntimeError,
        ValueError,
        ValidationError,
        PreferenceOperationalError,
        yaml.YAMLError,
    ) as exc:
        print(f"{probe_id} attempt failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        failure_path: Path | None = None
        if not args.dry_run:
            failure_path = save_probe_failure(
                FAILURES_ROOT / args.persona,
                probe_id,
                raw if raw is not None else NO_CALL_RAW,
                exc,
                event_kind="probe",
            )
            print(f"Saved failure: {failure_path}", file=sys.stderr, flush=True)
        return str(exc), failure_path, raw is None or _outline_verbatim_failure(exc)

    out_path = probe_draft_path(args.persona, probe_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out_path.parent / "fixture").mkdir(exist_ok=True)
    out_path.write_text(output, encoding="utf-8")
    print(f"Saved: {out_path}", file=sys.stderr)
    if args.receipt:
        print(json.dumps({
            "protocol_version": 1,
            "event_kind": "probe",
            "artifact_id": probe_id,
            "candidate_path": str(out_path.resolve()),
            "metrics": asdict(result.metrics) if result.metrics else {},
        }, ensure_ascii=False, sort_keys=True))
    return None, None, False


def _run_batch(args: argparse.Namespace) -> int | str:
    """Run `--probe-ids` in order. One `--max-usd` cap spans the batch; each probe gets
    up to `--attempts-per-probe` attempts with the previous failure fed back as repair
    context, and a failure that happened before the model call ends the probe at once."""
    failed: list[str] = []
    for index, probe_id in enumerate(args.probe_ids):
        if BUDGET.exhausted:
            remaining = args.probe_ids[index:]
            print(
                f"batch_stop {BUDGET.stop_message()}; not started: {','.join(remaining)}",
                file=sys.stderr,
                flush=True,
            )
            failed.extend(remaining)
            break
        started_usd = BUDGET.total_usd
        repair_context: dict[str, Any] | None = None
        error: str | None = None
        attempt = 0
        attempt_limit = args.attempts_per_probe
        if args.raw_response is not None:
            attempt_limit = 1
        while attempt < attempt_limit:
            attempt += 1
            print(f"{probe_id} attempt {attempt}/{attempt_limit}", file=sys.stderr, flush=True)
            error, failure_path, pre_call = _generate_probe(args, probe_id, repair_context)
            if error is None:
                break
            if pre_call:
                print(
                    f"{probe_id} failed before the model call or on an outline-verbatim "
                    "field; neither is the model's to repair, so this probe stops here",
                    file=sys.stderr,
                    flush=True,
                )
                break
            repair_context = _repair_context_from_failure(failure_path)
        if error is not None:
            failed.append(probe_id)
        print(
            f"probe_summary {probe_id} rc={0 if error is None else 1} attempts={attempt} "
            f"usd={BUDGET.total_usd - started_usd:.4f} batch_usd={BUDGET.total_usd:.4f}",
            file=sys.stderr,
            flush=True,
        )
    if failed:
        return f"batch failed: {','.join(failed)}"
    return 0


def _probe_ids(value: str) -> list[str]:
    """`--probe-ids fin_02,pre_01` -> ["fin_02", "pre_01"], each one of the 33 fixed ids."""
    ids = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [pid for pid in ids if pid not in PROBE_IDS]
    if unknown:
        raise argparse.ArgumentTypeError(f"{unknown} are not probe ids (fin_01..fin_28, pre_01..pre_05)")
    return ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--persona", required=True,
        help="persona id, e.g. user_a; names Authoring/probe/outline/<persona>/ and data/state_fixtures/<persona>/",
    )
    parser.add_argument(
        "--probe-ids", required=True, type=_probe_ids,
        help="comma-separated probe ids to run in this order, e.g. fin_02,pre_01; each is fin_01..fin_28 or pre_01..pre_05",
    )
    parser.add_argument(
        "--outline", type=Path,
        help="probe outline YAML; default Authoring/probe/outline/<persona>/outline.yaml",
    )
    parser.add_argument(
        "--resolved-gt", type=Path,
        help="resolved ground truth YAML ({persona, cells}); default Authoring/probe/outline/<persona>/resolved_gt.yaml",
    )
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the attribute's operational definition is read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model id, e.g. google/gemini-3.8-flash")
    parser.add_argument(
        "--temperature", type=float,
        help="sampling temperature (float); omitted by default because some models reject it",
    )
    parser.add_argument("--seed", type=int, help="sampling seed (integer), sent only when the model supports it")
    parser.add_argument(
        "--max-usd", type=float, default=None,
        help="stop once the running cost_usd total reaches this cap (float, USD); default: no cap",
    )
    parser.add_argument(
        "--attempts-per-probe", type=int, default=3,
        help="content attempts per probe, the previous failure fed back as repair context (default: 3)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="zero spend: grow the skeleton and print the request that WOULD be sent as JSON to stdout; "
        "no API key, no HTTP request, no validation, nothing written under Authoring/",
    )
    parser.add_argument(
        "--receipt", action="store_true",
        help="print the machine-readable candidate receipt (path, identity, metrics) as one JSON line on stdout",
    )
    parser.add_argument(
        "--raw-response", type=Path,
        help="zero-API replay of one saved raw response through the current skeleton and validator",
    )
    args = parser.parse_args(argv)
    if args.raw_response is not None and (args.dry_run or len(args.probe_ids) != 1):
        parser.error("--raw-response requires exactly one probe id and cannot combine with --dry-run")
    outline_path = args.outline or probe_outline_path(args.persona)
    try:
        require_valid_probe_outline(args.persona, outline_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
    BUDGET.cap_usd = args.max_usd
    raise SystemExit(_run_batch(args))


if __name__ == "__main__":
    main()
