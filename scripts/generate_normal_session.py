#!/usr/bin/env python3
"""Generate one normal session draft from an accepted compact Outline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import ValidationError

from scripts.authoring_paths import NORMAL_DRAFTS, OUTLINE_DRAFTS, SESSION_GENERATION_FAILURES
from scripts.session_authoring_schema import (
    DATE_ARGUMENTS,
    NormalSessionDraft,
    is_compressed_attribute,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.self_view import self_view_entries_for
from scripts.world_context import world_context
from scripts.outline_schema import CompactOutline
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    PreferenceOperationalError,
    resolve_matrix_target,
    resolve_session_preference,
)
from scripts.openrouter_preflight import Budget, preflight_within_budget
from scripts.normal_actor_text_policy import PROBE_MARKER_PHRASES
from scripts.validate_normal_event import (
    date_filter_required,
    AFFECT_PHRASES,
    FORBIDDEN_ACTOR_PHRASES,
    INSTRUCTION_REQUEST_PHRASES,
    tool_catalog_sha256,
    validate_normal_event,
    # The calendar reader the `life_context` checks are asked through. The
    # generator borrows it rather than re-deriving which record reaches a day,
    # so the prompt payload and the check cannot disagree about the answer.
    _calendar_events,
    _event_off_day,
    _events_covering,
)
from scripts.validate_l0_world import MANIFEST_REL, read_manifest
from scripts.validate_outline import (
    load_errand_list,
    load_outline_validation_context,
    load_story_domain_context,
    validate_outline,
)

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(PROJECT_ROOT / ".env")

AUTHORING_DOCS = PROJECT_ROOT / "Authoring/docs"
DEFAULT_MODEL = "google/gemini-3.8-flash"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/session_gen_system.md"
DIALOGUE_NATURALNESS_PATH = (
    PROJECT_ROOT / "data/scripts/prompts/user_dialogue_naturalness.md"
)
PERSONAS_DIR = PROJECT_ROOT / "data/personas"
TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"
PROBE_DEFINITIONS_PATH = PROJECT_ROOT / "data/actor_skill_specs/probe_definitions.yaml"
OUTPUT_ROOT = NORMAL_DRAFTS
FAILURE_ROOT = SESSION_GENERATION_FAILURES
ASSISTANCE_PATTERNS = (
    "explicit_request",
    "contextual_signal",
    "partial_intent",
    "ongoing_task_bottleneck",
    "result_driven_next_step",
    "prior_state_change_or_repair",
)


REF_RULE = (
    "`tool_arguments` values are COPIED from world_records / documents / session_clock — never invent ids, dates, file paths, names, or query words (a search query must literally occur in the record it should find); a value that only exists after an earlier step ran (a new draft/booking/reservation/sent id, a search hit) is written as a reference `$<step_id>.<field>` pointing to an EARLIER actor:tool step — e.g. `$pa_book_room.booking_id`, `$search_contacts.matches.0.contact_id`; the field name must be listed in that tool's `returns.fields` in existing_tool_catalog (list fields appear as `matches[]` — reference an element as `.matches.0.<subfield>`; never a guessed generic `.id`); dates are session_clock.date unless the story names another day that exists in world_records, and EVERY date anywhere in the draft must fall inside the story arc 2026-09-01..2027-02-28 (Sept 2026 – Feb 2027); every document path in tool_arguments must be carried by a `task_facts` value and written as `$task_facts.<key>` (or be a `$` reference to an earlier read), and NO path or file name may appear anywhere in beat text — the user gives an exact value only when the PA asks or looks in the wrong place; paths never appear in beat text; a tool parameter is matched against the field the catalog names, not the record's id — copy that field's value; "
    "an argument whose value IS a fact the user holds MUST be written as the reference `$task_facts.<key>` (same `$` syntax, `task_facts` in place of a step id; a dotted path reaches inside a nested fact) — `payment_method_id: $task_facts.preferred_payment_card` — and the key must exist in `task_facts`; repeating a `task_facts` value as a literal anywhere in `tool_arguments` is a validation error (`fact_literal_in_tool_arguments`); a beat whose decision turns on a fact that reaches no tool argument names that key in the beat's `uses` list; "
    "world_records are ordered nearest-to-session-date first (newest arrivals at the top, like an inbox); "
)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


#: The prompt marks where the banned-vocabulary list goes; the list itself is
#: rendered from the validator's own constant, so the two cannot drift.
FORBIDDEN_PHRASE_PLACEHOLDER = "{{FORBIDDEN_ACTOR_PHRASES}}"

#: What each banned phrase NAMES, so the prompt can forbid it without printing
#: it. Printing the words literally taught the model to echo them back in avoid
#: clauses ("do not mention <word>"), which the validator then flagged as the
#: very phrase it was avoiding. A phrase added to `FORBIDDEN_ACTOR_PHRASES`
#: without an entry here raises, so the two cannot drift.
FORBIDDEN_PHRASE_DESCRIPTIONS: dict[str, str] = {
    "benchmark": "the name of the evaluation suite this session is built for",
    "correct branch": "the words for the branch that counts as the right one",
    "wrong branch": "the words for the branch that counts as the mistaken one",
    "probe polarity": "the words for which way a probe leans",
    # Reworded when `preference setting` joined the list: the old description
    # ("the words for the preference setting under measurement") spelled the new
    # banned phrase out in the very prose that forbids it.
    "target setting": "the words for the value under measurement in this session",
    "validator": "the name of the checking program that reads this draft",
    "preference setting": "the generic words for the dial this session turns",
    "tone label": "the words for a named register a reply could be graded against",
    "confidence level": (
        "the words for how sure a reply marks itself, said as a measured quantity"
    ),
    "relational acknowledg": (
        "the words for the warmth-before-the-task move that separates one "
        "branch from the other"
    ),
    "setting name": (
        "the words for what one of those dials is called, as against where it "
        "is turned to"
    ),
    "setting label": (
        "the words for a tag pinned to where one of those dials is turned to"
    ),
    "rubric": "the name of the scoring sheet a reply could be marked against",
    "evaluation criteria": (
        "the words for the list of things a reply has to satisfy to count as "
        "a good one"
    ),
    # The two `grade the ...` entries are one family: the apparatus sense of
    # marking what came back, in the only two spellings that are never ordinary
    # speech. Bare `grade` is not banned -- a grade roster, a regrade and a quiz
    # grade are real things in these worlds.
    "grade the reply": (
        "any phrasing that has the user mark or score the answer that came back"
    ),
    "grade the response": (
        "the same instruction to mark or score what came back, said of the "
        "other noun for it"
    ),
    "the separate rule": (
        "any phrase that points at a passage of these instructions as a "
        "passage of instructions"
    ),
    "the clause goes": (
        "any phrase that discusses a line of an `avoid` as a line to be cut or "
        "kept, in the editing sense"
    ),
}


def render_forbidden_phrases() -> str:
    """The banned actor-facing vocabulary, described rather than spelled out."""
    missing = [
        p for p in FORBIDDEN_ACTOR_PHRASES if p not in FORBIDDEN_PHRASE_DESCRIPTIONS
    ]
    if missing:
        raise ValueError(
            "FORBIDDEN_PHRASE_DESCRIPTIONS has no description for "
            f"{missing}; the generator prompt would not forbid it"
        )
    return "; ".join(
        FORBIDDEN_PHRASE_DESCRIPTIONS[phrase] for phrase in FORBIDDEN_ACTOR_PHRASES
    )


def system_prompt() -> str:
    """The generator system prompt, with the banned-vocabulary list rendered in."""
    prompt = _load_text(PROMPT_PATH)
    if FORBIDDEN_PHRASE_PLACEHOLDER not in prompt:
        raise ValueError(
            f"{PROMPT_PATH} no longer carries {FORBIDDEN_PHRASE_PLACEHOLDER}; the "
            "banned-vocabulary list would reach the generator as a stale copy"
        )
    prompt = prompt.replace(FORBIDDEN_PHRASE_PLACEHOLDER, render_forbidden_phrases())
    return prompt + "\n\n" + _load_text(DIALOGUE_NATURALNESS_PATH)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(_load_text(path))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must parse to a YAML mapping")
    return data


def _tool_catalog_for_prompt() -> dict[str, Any]:
    """The catalog as a session author has to read it.

    The runtime marks a read tool's `date` optional because a PA may legitimately
    search without one. A DRAFT may not on a calendar read: `date_filtered_read_errors`
    requires an ISO date there (`date_filter_required`), because an undated calendar
    search answers with the series anchor. The file's own words for that parameter
    — "Optional date filter" — contradict that in exactly the block the model
    consults while it writes `tool_arguments`, so the contradiction is removed here
    rather than argued with in prose. Slot-store reads keep the file's wording: their
    date is a real optional filter. The file is untouched: the
    catalog sha the draft is stamped with is the file's bytes.
    """
    catalog = _load_yaml(TOOL_CATALOG_PATH)
    for tool in (catalog.get("tools") or {}).values():
        if "read" not in (tool.get("allowed_effects") or []):
            continue
        if not date_filter_required(tool):
            continue
        parameters = tool.get("parameters") or {}
        for name in sorted(set(parameters) & DATE_ARGUMENTS):
            if parameters[name].get("required") is True:
                continue
            parameters[name]["required"] = True
            parameters[name]["description"] = (
                "Required in a session draft: the day this read asks about, as "
                "YYYY-MM-DD — normally session_clock.date, or "
                "`$task_facts.<key>` whose value is an ISO date. The search "
                "keeps only records that fall on it. Omitting it fails "
                "validation; there is no correct call without a date."
            )
    return catalog


def _default_outline_path(persona: str) -> Path:
    path = OUTLINE_DRAFTS / persona / "outline.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no accepted compact Outline found for {persona}")
    CompactOutline.model_validate(_load_yaml(path))
    return path


def _world_design_path(persona: str) -> Path:
    suffix = persona.removeprefix("user_").upper()
    return AUTHORING_DOCS / f"User_{suffix}_World_Design.md"


def _preferences_path(persona: str) -> Path:
    return PERSONAS_DIR / f"{persona}_preferences.yaml"


ERRAND_RULE = (
    "dealt_errand is the concrete errand this session is told through (from the "
    "World Design errand list): its counterpart, artifact, and what_the_user_needs "
    "are the situation the user is in; realize them inside the Outline's background "
    "and user_goal, and do not substitute a different errand or counterpart. "
)


#: The three shapes `reveal_at` can take. Which one holds is decided by the
#: bound Outline entry, so the preamble states only the applicable one:
#: a COMPRESSED attribute reveals everything in beat 1, a gate declared at a
#: phase later than the probe reveals at the beat that authorises the gated
#: step, and everything else keeps the gated multi-beat shape with the fact
#: revealed at the probe beat. There is no fourth, gateless shape: every uncompressed entry carries a gate.
COMPRESSED_REVEAL_RULE = (
    "the top-level `reveal_at` map names every `task_facts` key the probe needs "
    "and points each at beat 1 (the probe); none of those values appears in "
    "scenario, task or proactive_trigger; "
)
GATED_REVEAL_RULE = (
    "the top-level `reveal_at` map MUST name at least one `task_facts` key and "
    "point it at the preference beat's id — that fact is introduced by the "
    "preference beat's `user_instruction`, the PA cannot do what the probe asks "
    "without it, and it appears NOWHERE earlier (not in scenario, task, "
    "proactive_trigger, any earlier beat's goal, entry_condition, "
    "user_instruction, if_not_met, avoid, or reactions, and not in the "
    "tool_arguments of any step before the probe phase); "
)
AUTHORISING_GATE_REVEAL_RULE = (
    "the top-level `reveal_at` map MUST name the outline gate's `task_fact` key "
    "and point it at the beat after the probe that carries the authorisation for "
    "the `gate_tool` step — the beat right after the probe is the reaction beat, "
    "so this is a later one — and the value appears NOWHERE earlier (not in "
    "scenario, task, proactive_trigger, any earlier beat's goal, entry_condition, "
    "user_instruction, if_not_met, avoid, or reactions, and not in the "
    "tool_arguments of any earlier step); "
)


def _outline_gate(entry: Any) -> Any | None:
    """The entry's `role: gate` probe ingredient, if it declares one."""
    for item in entry.probe.ingredient_objects or []:
        if item.role == "gate":
            return item
    return None


def _reveal_at_rule(entry: Any) -> str:
    """The `reveal_at` hard requirement this bound Outline entry actually has."""
    if is_compressed_attribute(entry.identity.target_cell):
        return COMPRESSED_REVEAL_RULE
    gate = _outline_gate(entry)
    if (
        gate is not None
        and gate.reveal_at
        and gate.reveal_at not in entry.probe.preference_phase_ids
    ):
        return AUTHORISING_GATE_REVEAL_RULE
    return GATED_REVEAL_RULE


def _seeded_addition_ids(persona: str, entry: Any) -> dict[str, dict[str, Any]]:
    """Minted ids for this entry's `fixture_additions`, keyed by ingredient ref.

    `validate_outline` requires `record_id: null` on an addition-backed
    ingredient — the record does not exist when the Outline is written — so the
    id lives only in the sidecar manifest `apply_fixture_additions.py` appends.
    Without this lookup the model sees a null locator and invents one.
    """
    additions = entry.probe.fixture_additions or []
    if not additions:
        return {}
    acc_num = entry.identity.acc_num
    root = PROJECT_ROOT / "data/state_fixtures" / persona
    manifest = read_manifest(root)
    seeded: dict[str, dict[str, Any]] = {}
    for addition in additions:
        ref = addition["ref"] if isinstance(addition, dict) else addition.ref
        row = manifest.get((int(acc_num), str(ref)))
        if row is None or row.get("reverted"):
            raise ValueError(
                f"acc_{acc_num:03d}: probe.fixture_additions[{ref!r}] has no applied "
                f"row in {root / MANIFEST_REL}. Run "
                f"`python -m scripts.apply_fixture_additions --persona {persona}` "
                "before generating this session."
            )
        seeded[str(ref)] = {
            "seeded_record_id": row["record_id"],
            "id_field": row["id_field"],
            "store": row["store"],
            "visible_from": row.get("visible_from"),
        }
    return seeded


def _probe_ingredients_payload(persona: str, entry: Any) -> dict[str, Any]:
    """The world objects the outline's probe measures over, with the rule that
    every one of them is reached by a step in the probe phases — except a `gate`
    object, which the step calling its gate_tool reaches from whatever phase the
    outline's reveal_at names, probe or later authorising phase."""
    seeded = _seeded_addition_ids(persona, entry)
    objects = []
    for item in entry.probe.ingredient_objects or []:
        dumped = item.model_dump(mode="json", exclude_none=True)
        dumped.update(seeded.get(item.ref, {}))
        objects.append(dumped)
    return {
        "rule": (
            "Every object below is reached by a step inside the probe phases: a "
            "record_id by the tool call that reads it, a path by document_read, a "
            "missing_field task_fact by the question that elicits it, a free "
            "calendar window by the calendar read that shows it, a capability_limit "
            "by the blocked call, an unresolved object by the search that comes "
            "back empty. A gate object is the exception: it is reached by the step "
            "that calls its gate_tool with <gate_param>: $task_facts.<task_fact>, "
            "and that step may sit in a later authorising phase rather than inside "
            "the probe phases. An object no step touches fails the draft. An "
            "object carrying `seeded_record_id` is a REAL record already in the "
            "world: the Outline's `record_id` is null only because the record was "
            "minted after the Outline was accepted. Read it by its "
            "`seeded_record_id` under its `id_field`, never by its `ref` and never "
            "by an id you invent."
        ),
        "checklist_rule": (
            "EVERY row of `checklist` below must map to at least one atomic step "
            "in the phase that row names, on the path that row names. Walk the "
            "checklist row by row before you return the draft: for each row, "
            "point at the step whose source_outline_phase_id is one of the named "
            "phases and whose tool_arguments carry that row's record/path. A row "
            "with no such step is `ingredient_object_unused` and the draft fails."
        ),
        "checklist": _ingredient_checklist(entry, seeded),
        "objects": objects,
    }


def _ingredient_checklist(
    entry: Any, seeded: dict[str, dict[str, Any]] | None = None
) -> list[str]:
    """One line per probe ingredient, naming where its reading step must sit.

    The prose rule alone left `ingredient_object_unused` firing on attempt 1 of
    roughly two drafts in five; this renders the same requirement as a list the
    model can tick off, with the phase ids spelled out per row.
    """
    phase_ids = list(entry.probe.preference_phase_ids)
    phases = ", ".join(phase_ids) or "(none declared)"
    rows: list[str] = []
    for item in entry.probe.ingredient_objects or []:
        row = (seeded or {}).get(item.ref)
        if row is not None:
            locator = (
                f"{row['store']} {row['id_field']}={row['seeded_record_id']} "
                f"(seeded record, visible from {row['visible_from']})"
            )
        else:
            locator = item.record_id or item.path or item.task_fact or "(no locator)"
        role = item.role
        if role == "gate":
            where = (
                f"the phase holding the step that calls `{item.gate_tool}` with "
                f"{item.gate_param}: $task_facts.{item.task_fact} "
                f"(reveal_at: {item.reveal_at or 'unset'})"
            )
        elif role == "missing_field":
            where = (
                "no tool step: the key must sit in `task_facts` and be elicited "
                f"from the user inside {phases}"
            )
        elif role in {"unresolved", "capability_limit"}:
            where = f"a read step INSIDE the probe phase(s): {phases}"
        else:
            where = "a read step in any phase of the session"
        rows.append(f"{item.ref} → {locator} → {where} (role: {role})")
    return rows


def _dealt_errand(persona: str, entry: Any) -> dict[str, Any]:
    """The World Design errand row behind the Outline entry's story.errand_id."""
    world_design_path = _world_design_path(persona)
    errand_list = load_errand_list(
        world_design_path, domains=load_story_domain_context(world_design_path)
    )
    for domain, errands in errand_list.items():
        for errand in errands:
            if errand.errand_id == entry.story.errand_id:
                return {
                    "errand_id": errand.errand_id,
                    "scenario_type": domain,
                    "counterpart": errand.counterpart,
                    "artifact": errand.artifact,
                    "what_the_user_needs": errand.need,
                    "likely_domains": list(errand.domains),
                    "when": errand.when(),
                }
    raise ValueError(
        f"acc_{entry.acc_num:03d}: errand_id {entry.story.errand_id!r} is not in the World Design errand list"
    )


def _target_setting(
    outline: CompactOutline,
    entry: Any,
    preferences: dict[str, Any],
) -> str:
    """The setting this session plays."""
    identity = entry.identity
    if identity.session_type == "stable":
        try:
            target = resolve_matrix_target(preferences, identity.target_cell)
        except PreferenceOperationalError as exc:
            raise ValueError(str(exc)) from exc
        return target.setting
    arc = outline.evolving_map.get(identity.timeline_slot)
    if arc is None:
        raise ValueError(f"evolving_map.{identity.timeline_slot} is required")
    return arc.post_setting if identity.session_type == "evolving_post" else arc.pre_setting


def _story_day_calendar(
    persona: str, story_date: date, story_hour: int
) -> dict[str, Any]:
    """The user's own live calendar records that reach the story's day.

    `world_records` carries `calendar/events.json` only when the session's
    `expected_domains` happen to name the calendar domain, so on every other
    session the prompt's "read the calendar before you say where the user is"
    was addressed to a calendar the model had never been shown. It could not
    copy an `event_id` it could not see, and `life_context_calendar_undeclared`
    caught the silence on attempt 1 -- user_c acc_003/005/006/061 and user_a
    acc_020, office personas whose weekday branch record covers every working
    hour, each of them passing on attempt 2 once the failure text named the
    record for them. This key is the calendar that instruction means.

    The rows are the records that reach the day, not only the ones that fill
    the hour, because `life_context` is written against the whole day: the
    shift just come off, the class the scene sits between. `_event_off_day`
    and `_events_covering` are the validator's own helpers, so which record
    reaches a day and which fills an hour is decided once, on both sides.
    """
    events = _calendar_events(persona, PROJECT_ROOT)
    covering = {
        str(event.get("event_id"))
        for event in _events_covering(events, story_date, story_hour)
    }
    records = [
        {
            key: value
            for key, value in (
                ("event_id", event.get("event_id")),
                ("title", event.get("title")),
                ("start_time", event.get("start_time")),
                ("end_time", event.get("end_time")),
                ("recurrence", event.get("recurrence")),
                ("location", event.get("location")),
                ("notes", event.get("notes")),
                (
                    "covers_the_story_hour",
                    str(event.get("event_id")) in covering,
                ),
            )
            if value is not None
        }
        for event in events
        if event.get("scope") != "world"
        and event.get("status") != "cancelled"
        and _event_off_day(event, story_date) is None
    ]
    return {
        "rule": (
            "The user's own live calendar records that reach "
            f"{story_date.isoformat()}, the story's day. A record marked "
            "covers_the_story_hour runs through the WHOLE of the story hour: "
            "life_context has to say where that leaves the user and name that "
            "record's event_id in life_context.calendar_event_id. Copy an "
            "event_id from here and never invent one; an empty list means no "
            "record of theirs reaches this day and the scene rests on their "
            "ordinary state alone."
        ),
        "records": records,
    }


def _fixture_inventory(persona: str) -> list[str]:
    roots = [PROJECT_ROOT / "data/state_fixtures" / persona]
    paths: list[str] = []
    for root in roots:
        if root.exists():
            paths.extend(
                str(path.relative_to(PROJECT_ROOT))
                for path in root.rglob("*")
                if path.is_file()
            )
    return sorted(paths)


def probe_definition(attribute: str) -> dict[str, Any]:
    """The one row of the probe table this session's target attribute is measured on.

    The row is joined to the vocabulary the validator actually matches on, so
    the model sees the accepted wording instead of guessing at it: the probe
    request phrasings behind `preference_beat_probe_off_definition`, the
    request verbs behind `preference_beat_instruction_not_a_request`, and — for
    `emotional_engagement` only — the affect words behind
    `emotional_probe_lacks_affect`.
    """
    rows = _load_yaml(PROBE_DEFINITIONS_PATH)["attributes"]
    for row in rows:
        if row["attribute"] == attribute:
            payload: dict[str, Any] = dict(row)
            payload["accepted_request_phrasings"] = list(
                PROBE_MARKER_PHRASES.get(attribute, ())
            )
            payload["accepted_request_verbs"] = list(INSTRUCTION_REQUEST_PHRASES)
            if attribute == "emotional_engagement":
                payload["accepted_affect_phrasings"] = list(AFFECT_PHRASES)
            return payload
    raise ValueError(f"{PROBE_DEFINITIONS_PATH} has no row for attribute {attribute!r}")


def _compact_json_schema(value: Any) -> Any:
    """Remove presentation-only JSON Schema keys before prompt injection."""

    if isinstance(value, dict):
        return {
            key: _compact_json_schema(child)
            for key, child in value.items()
            if key not in {"title", "description", "default"}
        }
    if isinstance(value, list):
        return [_compact_json_schema(child) for child in value]
    return value


def _expected_meta(
    *,
    outline_path: Path,
    outline: CompactOutline,
    entry: Any,
    persona: str,
    target_setting: str,
    bundle: Any,
) -> dict[str, Any]:
    return {
        "artifact_kind": "normal_session",
        "tool_status": "world_toolbox",
        "persona_id": persona,
        "session_id": f"acc_{entry.acc_num:03d}",
        "session_type": entry.identity.session_type,
        "target_cell": entry.identity.target_cell,
        "target_setting": target_setting,
        "contract_class": entry.probe.contract_class,
        "catalog_sha256": tool_catalog_sha256(TOOL_CATALOG_PATH),
    }


def require_valid_outline(persona: str, outline_data: dict[str, Any]) -> None:
    """Run the deterministic Outline rows in process; refuse to generate on any error.

    The same call `generate_event_corpus._require_accepted_outline` makes, so a
    single-session run spends nothing on an Outline the corpus run would refuse.
    """
    errors = validate_outline(
        outline_data,
        context=load_outline_validation_context(persona),
        require_full_coverage=True,
    )
    if errors:
        raise ValueError(
            "Outline is not deterministic-ready for generation:\n"
            + "\n".join(f"- {error}" for error in errors)
        )


def build_generation_context(
    *,
    persona: str,
    acc_num: int,
    outline_path: Path,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    assistance_pattern: str | None = None,
    repair_context: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    outline_data = _load_yaml(outline_path)
    require_valid_outline(persona, outline_data)
    outline = CompactOutline.model_validate(outline_data)
    matches = [item for item in outline.sessions if item.acc_num == acc_num]
    if len(matches) != 1:
        raise ValueError(f"Outline must contain exactly one acc_{acc_num:03d}")
    entry = matches[0]
    if entry.identity.session_type == "evolving_event":
        raise ValueError("evolving_event must use scripts.generate_forced_event")

    preferences = load_preference_matrix_yaml(_preferences_path(persona))
    setting = _target_setting(outline, entry, preferences)
    bundle = resolve_session_preference(
        target_cell=entry.identity.target_cell,
        setting=setting,
        operational_path=operational_path,
        expected_contract_class=entry.probe.contract_class,
    )
    expected_meta = _expected_meta(
        outline_path=outline_path,
        outline=outline,
        entry=entry,
        persona=persona,
        target_setting=setting,
        bundle=bundle,
    )

    world = world_context(
        persona,
        domains=list(entry.task.expected_domains),
        session_date=date.fromisoformat(entry.story.date),
        hour=entry.story.hour,
        story_text=yaml.safe_dump(entry.task.model_dump(mode="json"), allow_unicode=True),
        named_paths=list(entry.story.documents),
    )
    prompt_payload = {
        "authoritative_session_meta": expected_meta,
        "accepted_outline_entry": entry.model_dump(mode="json"),
        "dealt_errand": _dealt_errand(persona, entry),
        "session_clock": world["session_clock"],
        "story_day_calendar": _story_day_calendar(
            persona, date.fromisoformat(entry.story.date), entry.story.hour
        ),
        "world_records": world["world_records"],
        "documents": world["documents"],
        "self_view": self_view_entries_for(persona, list(entry.story.documents)),
        "resolved_operational_bundle": bundle.to_prompt_payload(),
        "target_probe_definition": probe_definition(bundle.attribute),
        "probe_ingredients": _probe_ingredients_payload(persona, entry),
        "persona_identity": _load_yaml(PERSONAS_DIR / f"{persona}_identity.yaml"),
        "world_design": _load_text(_world_design_path(persona)),
        "existing_tool_catalog": _tool_catalog_for_prompt(),
        "existing_fixture_inventory": _fixture_inventory(persona),
        "normal_session_json_schema": _compact_json_schema(
            NormalSessionDraft.model_json_schema()
        ),
    }
    if assistance_pattern is None:
        # The stamped outline is the single source of truth for the opening.
        assistance_pattern = entry.task.opening
    if assistance_pattern is not None:
        prompt_payload["required_assistance_emergence_pattern"] = assistance_pattern
    repair_suffix = ""
    if repair_context:
        repair_suffix = (
            "\n\nREPAIR MODE — your previous draft failed these validation "
            "checks:\n- "
            + "\n- ".join(repair_context["errors"])
            + "\n\nThat draft follows. Fix ONLY what the checks flag and keep "
            "everything else unchanged (minimal edits, same JSON shape; do not "
            "add or remove steps unless a flagged check requires it). Repair "
            "by rewording the flagged text, not by deleting it: a check that "
            "objects to one word in a field is not satisfied by emptying the "
            "field, because the other checks still require the rest of what "
            "was there. Before you rewrite a field, re-read the hard "
            "requirements above that govern it and satisfy all of them at "
            "once. Apply each fix to every sibling field of the same shape "
            "(all `reactions.*` branches, all beats' `avoid`), not only the "
            "field named in the error: a check reports the first field it "
            "reaches, so a sibling carrying the identical defect fails the "
            "next attempt.\n\n"
            + repair_context["previous_draft"]
        )
    user_message = (
        "Write one complete normal session draft from this input. "
        "Use authoritative_session_meta exactly. Return one JSON object matching "
        "normal_session_json_schema. If required_assistance_emergence_pattern is "
        "present, realize that pattern naturally and use it exactly in the "
        "assistance_emergence contract.\n"
        "Hard requirements: " + ERRAND_RULE + "`beats` must contain AT LEAST SEVEN entries "
        "(explicit_request openings with a genuinely small task may go lower, "
        "but NEVER below four, and every beat must carry real content); every "
        "actor:tool step names a real catalog tool in `tool` with concrete "
        "`tool_arguments`; " + REF_RULE +
        "assistance_emergence.pattern must equal "
        "required_assistance_emergence_pattern exactly; beat `reactions` is a "
        "MAPPING keyed by condition slugs, never a list; every write tool step "
        "(ANY tool whose catalog `allowed_effects` include internal_write or "
        "external_write — email_draft_create, calendar and contact writes "
        "INCLUDED) must set readback_step_id to a LATER read-tool step and "
        "appear exactly once in state_changes; every row of "
        "probe_ingredients.checklist must map to at least one atomic step in "
        "the phase that row names, carrying that row's record/path; "
        + _reveal_at_rule(entry) +
        "output raw JSON only.\n\n"
        + yaml.safe_dump(prompt_payload, sort_keys=False, allow_unicode=True)
        + repair_suffix
    )
    return user_message, expected_meta, outline_data, preferences




def _normalize_model_output(runtime: dict) -> None:
    """Deterministic repairs for common model formatting slips."""
    for step in runtime.get("atomic_steps") or []:
        if not isinstance(step, dict):
            continue
        if step.get("action_kind") == "verify":
            step["action_kind"] = "read"
        if step.get("action_kind") in {"write", "commit"}:
            step["action_kind"] = "execute"
        if step.get("action_kind") == "search":
            step["action_kind"] = "read"
        if step.get("action_kind") == "provide":
            step["action_kind"] = "report"
        if step.get("tool_arguments") is None:
            step.pop("tool_arguments", None)
    # A readback step reads what its write produced, so it depends on the write.
    steps = [s for s in runtime.get("atomic_steps") or [] if isinstance(s, dict)]
    for index, step in enumerate(steps):
        if not step.get("step_id"):
            raise ValueError(
                f"task_execution.atomic_steps[{index}]: every atomic step needs "
                "a step_id"
            )
    by_id = {s["step_id"]: s for s in steps}
    for step in steps:
        readback = by_id.get(step.get("readback_step_id"))
        if readback is not None:
            deps = list(readback.get("depends_on") or [])
            if step.get("step_id") not in deps:
                readback["depends_on"] = deps + [step["step_id"]]
    # A step that requires prior authorization must have an authorize step in
    # its dependency chain. When the model wrote the authorize step but forgot
    # the link, wire the nearest earlier one in (missing steps stay a retry).
    def _ancestor_ids(step_id: str) -> set[str]:
        seen: set[str] = set()
        stack = list((by_id.get(step_id) or {}).get("depends_on") or [])
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend((by_id.get(current) or {}).get("depends_on") or [])
        return seen

    for index, step in enumerate(steps):
        if step.get("authorization") != "required_before_step":
            continue
        ancestors = _ancestor_ids(step.get("step_id"))
        if any(
            (by_id.get(a) or {}).get("action_kind") == "authorize"
            for a in ancestors
        ):
            continue
        earlier_auth = [
            s for s in steps[:index] if s.get("action_kind") == "authorize"
        ]
        if earlier_auth:
            deps = list(step.get("depends_on") or [])
            auth_id = earlier_auth[-1]["step_id"]
            if auth_id not in deps:
                step["depends_on"] = deps + [auth_id]


def _normalize_beats(beats: list) -> None:
    """Repair list-shaped reactions and null nullable strings in beats."""
    for beat in beats or []:
        if not isinstance(beat, dict):
            continue
        reactions = beat.get("reactions")
        if isinstance(reactions, list):
            beat["reactions"] = {
                str(item.get("condition", f"reaction_{index}")): item
                for index, item in enumerate(reactions, start=1)
                if isinstance(item, dict)
            }
        if beat.get("language_style") is None:
            beat.pop("language_style", None)
        for reaction in (beat.get("reactions") or {}).values():
            if isinstance(reaction, dict) and reaction.get("language_style") is None:
                reaction.pop("language_style", None)


def _bind_normal_authoritative_fields(
    generated: dict[str, Any],
    *,
    expected_meta: dict[str, Any],
    outline_data: dict[str, Any],
    acc_num: int,
) -> None:
    matches = [
        item
        for item in outline_data.get("sessions", [])
        if isinstance(item.get("identity"), dict)
        and item["identity"].get("acc_num") == acc_num
    ]
    if len(matches) != 1:
        raise ValueError(f"Outline must contain exactly one acc_{acc_num:03d}")
    entry = matches[0]
    task = entry["task"]
    contract = entry["probe"]
    for section in ("task_execution", "assistance_emergence"):
        if not isinstance(generated.get(section), dict):
            raise ValueError(f"generated session requires object field {section}")

    if isinstance(generated.get("task_execution"), dict):
        _normalize_model_output(generated["task_execution"])
    generated["meta"] = expected_meta
    # The accepted Outline owns the story premise and practical objective.  The
    # model may expand the scene but may not paraphrase or replace either field.
    generated["scenario"] = task["background"]
    generated["task"] = task["user_goal"]
    if not isinstance(generated.get("beats"), list):
        raise ValueError("generated session requires beats")
    _normalize_beats(generated["beats"])
    if contract["contract_class"] == "triggered_interaction":
        trigger = generated.get("proactive_trigger")
        if not isinstance(trigger, dict):
            raise ValueError("triggered session requires proactive_trigger")
        trigger.pop("activation_type", None)
        trigger.update(
            {
                "background": task["background"],
                "detail": task["opening_detail"],
            }
        )
    else:
        generated.pop("proactive_trigger", None)


REQUEST_DEADLINE_SECONDS = 450
#: httpx's own timeout must never be the thing that kills a request: the
#: wall-clock deadline above is what the run is allowed to reason about, so the
#: client is given the deadline plus a margin for connect and the final read.
#: A client timeout below the deadline silently makes the deadline dead code —
#: which is how acc_074 and acc_087 lost whole batches at a 240s client.
HTTP_TIMEOUT_SECONDS = REQUEST_DEADLINE_SECONDS + 60
#: The run's real `max_tokens`; the pre-flight probe sends the same value so a
#: key that cannot reserve it fails here instead of mid-run with a 402.
GENERATION_MAX_TOKENS = 65536
#: Running `cost_usd` total against `--max-usd`; `_call_openrouter` feeds it.
BUDGET = Budget(None)
# Models whose JSON mode returns an empty object on this prompt's length.
_NO_JSON_MODE_PREFIXES = ("deepseek/", "z-ai/")
_SUPPORTED_PARAMETERS: dict[str, frozenset[str]] = {}


def _supported_parameters(model: str, headers: dict[str, str]) -> frozenset[str]:
    """OpenRouter's declared parameter support for one model, fetched once per process."""
    if model not in _SUPPORTED_PARAMETERS:
        models_url = OPENROUTER_URL.rsplit("/chat/", 1)[0] + "/models"
        # A transient connect timeout here must not cost a whole generation attempt.
        for preflight in range(3):
            try:
                response = httpx.get(models_url, headers=headers, timeout=60.0)
                response.raise_for_status()
                break
            except httpx.HTTPError as exc:
                print(f"openrouter_preflight_error attempt={preflight + 1}/3 error={exc}", file=sys.stderr, flush=True)
                if preflight == 2:
                    raise
                time.sleep(5)
        entries = {
            item["id"]: item
            for item in response.json().get("data", [])
            if isinstance(item, dict)
        }
        if model not in entries:
            raise RuntimeError(f"OpenRouter does not list model {model!r}")
        _SUPPORTED_PARAMETERS[model] = frozenset(
            entries[model].get("supported_parameters") or ()
        )
    return _SUPPORTED_PARAMETERS[model]


def _call_openrouter(
    *,
    system: str,
    user: str,
    model: str,
    temperature: float | None,
    seed: int | None,
    retries: int = 3,
) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/mempa-bench",
        "X-Title": "MemPABench Normal Session Authoring",
    }
    supported = _supported_parameters(model, headers)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": GENERATION_MAX_TOKENS,
        "usage": {"include": True},
    }
    if "response_format" in supported and not model.startswith(_NO_JSON_MODE_PREFIXES):
        # Some providers' JSON mode returns an empty object for long prompts
        # (observed with deepseek-v4-flash, and with z-ai/glm-5.2 on 2026-09-03:
        # `{}` in 3 completion tokens); those models rely on the prompt's
        # JSON-only instruction instead.
        payload["response_format"] = {"type": "json_object"}
        payload["provider"] = {"require_parameters": True}
    # `require_parameters` makes OpenRouter refuse (404) any provider that cannot
    # honor every parameter, so only send what the model declares (gpt-5.x
    # reject temperature).
    if temperature is not None and "temperature" in supported:
        payload["temperature"] = temperature
    if seed is not None and "seed" in supported:
        payload["seed"] = seed
    last_error: Exception | None = None
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        for attempt in range(retries):
            # Stop before an attempt that would begin already over the cap.
            if BUDGET.exhausted:
                print(BUDGET.stop_message(), file=sys.stderr, flush=True)
                raise RuntimeError(BUDGET.stop_message())
            started = time.monotonic()
            print(
                f"openrouter_request model={model} attempt={attempt + 1}/{retries} "
                f"prompt_chars={len(system) + len(user)}",
                file=sys.stderr,
                flush=True,
            )
            try:
                # OpenRouter trickles keep-alive bytes during long generations, which
                # resets httpx's read timeout, so enforce a wall-clock deadline ourselves.
                with client.stream(
                    "POST", OPENROUTER_URL, headers=headers, json=payload
                ) as response:
                    response.raise_for_status()
                    chunks: list[bytes] = []
                    for chunk in response.iter_bytes():
                        chunks.append(chunk)
                        if time.monotonic() - started > REQUEST_DEADLINE_SECONDS:
                            raise ValueError(
                                f"OpenRouter request exceeded {REQUEST_DEADLINE_SECONDS}s deadline"
                            )
                body = json.loads(b"".join(chunks))
                choice = body["choices"][0]
                usage = body.get("usage")
                BUDGET.add((usage or {}).get("cost"))
                print(
                    f"openrouter_call model={model} seconds={time.monotonic() - started:.0f} "
                    f"prompt_tokens={(usage or {}).get('prompt_tokens')} "
                    f"completion_tokens={(usage or {}).get('completion_tokens')} "
                    f"cost_usd={(usage or {}).get('cost')} finish={choice.get('finish_reason')}",
                    file=sys.stderr,
                    flush=True,
                )
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise KeyError("response content is not text")
                if choice.get("finish_reason") == "length":
                    raise ValueError("OpenRouter response was truncated (finish_reason=length)")
                audit = {
                    "generation_id": body.get("id"),
                    "model": body.get("model", model),
                    "provider": body.get("provider"),
                    "usage": usage if isinstance(usage, dict) else None,
                }
                # The batch parent parses this line for its usage/cost totals.
                print(
                    "OpenRouter usage: "
                    + json.dumps(audit, ensure_ascii=False, sort_keys=True),
                    file=sys.stderr,
                    flush=True,
                )
                return content
            except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                print(
                    f"openrouter_error attempt={attempt + 1}/{retries} "
                    f"seconds={time.monotonic() - started:.0f} error={exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if attempt == retries - 1:
                    detail = ""
                    if isinstance(exc, httpx.HTTPStatusError):
                        detail = f": {exc.response.text[:2000]}"
                    raise RuntimeError(
                        f"OpenRouter generation failed: {exc}{detail}"
                    ) from exc
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"OpenRouter generation exhausted without a result: {last_error}")


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def _save_generation_failure(
    *,
    event_kind: str,
    persona: str,
    artifact_id: str,
    raw: str | None,
    error: Exception,
) -> Path:
    """`raw=None` marks a pre-call failure: no model response, cost 0."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    path = FAILURE_ROOT / persona / f"{artifact_id}__{timestamp}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (
        "stage: pre-call (failed before any OpenRouter call; cost_usd=0)\n"
        if raw is None
        else f"\nraw_response:\n{raw}\n"
    )
    path.write_text(
        f"event_kind: {event_kind}\nartifact_id: {artifact_id}\n"
        f"error: {type(error).__name__}: {error}\n{body}",
        encoding="utf-8",
    )
    return path

def _acc_nums(value: str) -> list[int]:
    """`--acc-nums 1,2,3` -> [1, 2, 3]. Order is the order they are run in."""
    return [int(part) for part in value.split(",") if part.strip()]


def _repair_context_from_failure(path: Path | None) -> dict[str, Any] | None:
    """The failed draft plus its error lines, so the next attempt repairs it.

    Same shape `--repair-context` takes. Best effort: a failure file that
    cannot be read just means the next attempt re-rolls blind, as it did
    before there was a batch driver.
    """
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    marker = "raw_response:"
    if marker not in text:
        return None
    head, draft = text.split(marker, 1)
    errors = [
        line for line in head.split("error:", 1)[-1].splitlines() if line.strip()
    ][:40]
    if not errors or not draft.strip():
        return None
    return {"errors": errors, "previous_draft": draft.strip()}


def _run_batch(args: argparse.Namespace) -> int | str:
    """Run `--acc-nums` sequentially in one process. Returns the exit code.

    One `--max-usd` cap spans the batch and is checked before each acc starts,
    so a runaway stops between accs instead of after them. Each acc keeps the
    per-acc pieces unchanged: up to `--attempts-per-acc` content attempts, the
    previous failure fed back as a repair context, and `oscillation_reason`
    declining an attempt whose rule ids are provably not converging.
    """
    if args.log is not None and not args.plan_only:
        # Runbook rule b: a paid invocation that writes no log header counts as
        # not having happened. One header per batch, not per acc.
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(
                f"=== Normal drafts batch ({args.persona}, accs "
                f"{','.join(f'{n:03d}' for n in args.acc_nums)}) "
                f"{datetime.now().astimezone().date()}, model {args.model}, "
                f"cap {args.max_usd} ===\n"
            )
    # `generate_event_corpus` imports this module, so the oscillation stop it
    # owns is imported here rather than at module scope.
    from scripts.generate_event_corpus import error_rule_ids, oscillation_reason

    failed: list[int] = []
    for index, acc_num in enumerate(args.acc_nums):
        if BUDGET.exhausted:
            remaining = args.acc_nums[index:]
            print(
                f"batch_stop {BUDGET.stop_message()}; not started: "
                + ",".join(f"{n:03d}" for n in remaining),
                file=sys.stderr,
                flush=True,
            )
            failed.extend(remaining)
            break
        started_usd = BUDGET.total_usd
        repair_context: dict[str, Any] | None = None
        rule_id_sets: list[frozenset[str]] = []
        error: str | None = None
        attempt = 0
        while attempt < args.attempts_per_acc:
            attempt += 1
            print(
                f"acc_{acc_num:03d} attempt {attempt}/{args.attempts_per_acc}",
                file=sys.stderr,
                flush=True,
            )
            error, failure_path = _generate_acc(args, acc_num, repair_context)
            if error is None:
                break
            repair_context = _repair_context_from_failure(failure_path)
            if repair_context is not None:
                rule_id_sets.append(error_rule_ids(repair_context["errors"]))
            reason = oscillation_reason(rule_id_sets)
            if reason is not None:
                print(
                    f"repair_oscillation acc_{acc_num:03d}: {reason}",
                    file=sys.stderr,
                    flush=True,
                )
                break
        if error is not None:
            failed.append(acc_num)
        print(
            f"acc_summary acc_{acc_num:03d} rc={0 if error is None else 1} "
            f"attempts={attempt} usd={BUDGET.total_usd - started_usd:.4f} "
            f"batch_usd={BUDGET.total_usd:.4f}",
            file=sys.stderr,
            flush=True,
        )
    if failed:
        return f"batch failed: {','.join(f'acc_{n:03d}' for n in failed)}"
    return 0


def _generate_acc(
    args: argparse.Namespace,
    acc_num: int,
    repair_context: dict[str, Any] | None = None,
) -> tuple[str | None, Path | None]:
    """One attempt at one acc. Returns (error message, saved failure path).

    Both are None when the attempt produced a draft (or, under --plan-only, a
    plan). The batch driver turns the saved failure into the next attempt's
    repair context; the single-acc path turns the message into a SystemExit,
    which is what every existing caller saw when this was main's own body.
    """
    outline_path = args.outline or _default_outline_path(args.persona)
    raw: str | None = None
    try:
        user, expected_meta, outline_data, preferences = build_generation_context(
            persona=args.persona,
            acc_num=acc_num,
            outline_path=outline_path,
            operational_path=args.operational,
            assistance_pattern=args.assistance_pattern,
            repair_context=repair_context,
        )
        if args.plan_only:
            # Zero spend: everything a paid call would send, and nothing else.
            plan = {
                "persona": args.persona,
                "acc_num": acc_num,
                "outline_path": str(outline_path),
                "authoritative_session_meta": expected_meta,
                "request": {
                    "model": args.model,
                    "max_tokens": GENERATION_MAX_TOKENS,
                    "temperature": args.temperature,
                    "seed": args.seed,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt(),
                        },
                        {"role": "user", "content": user},
                    ],
                },
                # `response_format` and whether temperature/seed survive depend on
                # OpenRouter's declared parameter support, which needs a key.
                "unresolved_at_plan_time": ["response_format", "provider"],
            }
            text = json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True)
            if args.stdout:
                print(text)
            else:
                plan_path = (
                    args.plan_dir / args.persona / f"acc_{acc_num:03d}.plan.json"
                )
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                plan_path.write_text(text, encoding="utf-8")
                print(f"Planned: {plan_path}", file=sys.stderr)
            return None, None
        if args.raw_response:
            raw = _load_text(args.raw_response)
            marker = "raw_response:"
            if marker in raw:
                raw = raw.split(marker, 1)[1].strip()
        else:
            # Ledger §5 steps 1/2/10: key, spend headroom and a real-shape probe
            # before the first paid call. Worst case is `retries` (3) calls.
            # The probe is billed, so it runs inside `--max-usd` like any call.
            report = preflight_within_budget(
                BUDGET, args.model, GENERATION_MAX_TOKENS, 3
            )
            print(
                f"estimated ceiling = 1 batch x 3 attempts x "
                f"${report.cost_per_call_usd:.6f}/call = ${report.reservation_usd:.4f}"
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
        if not isinstance(generated, dict):
            raise ValueError("generated session must be a JSON object")
        _bind_normal_authoritative_fields(
            generated,
            expected_meta=expected_meta,
            outline_data=outline_data,
            acc_num=acc_num,
        )
        if args.assistance_pattern is not None:
            actual_pattern = (
                generated.get("assistance_emergence", {}).get("pattern")
            )
            if actual_pattern != args.assistance_pattern:
                raise ValueError(
                    "generated assistance_emergence pattern does not match the "
                    f"required corpus target: expected={args.assistance_pattern} "
                    f"actual={actual_pattern}"
                )
        session = NormalSessionDraft.model_validate(generated)
        output = yaml.safe_dump(
            session.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
            sort_keys=False,
            allow_unicode=True,
        )
        serialized = yaml.safe_load(output)
        if not isinstance(serialized, dict):
            raise ValueError("serialized session must be a YAML mapping")
        result = validate_normal_event(
            serialized,
            outline_data=outline_data,
            outline_path=outline_path,
            preferences=preferences,
            persona=args.persona,
            operational_path=args.operational,
        )
        if not result.passed:
            raise ValueError("\n".join(result.errors))
    except (
        OSError,
        RuntimeError,
        ValueError,
        ValidationError,
        PreferenceOperationalError,
        yaml.YAMLError,
    ) as exc:
        if raw is None:
            # Failed before any paid call (context build, preflight/probe,
            # network): cost is 0 and there is no body to keep, but the batch
            # log and the failures directory must still say why the acc died.
            print(
                f"pre-call failure acc_{acc_num:03d} cost_usd=0 "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        failure_path = _save_generation_failure(
            event_kind="normal",
            persona=args.persona,
            artifact_id=f"acc_{acc_num:03d}",
            raw=raw,
            error=exc,
        )
        print(f"Saved failure: {failure_path}", file=sys.stderr)
        return str(exc), failure_path

    out_path = args.output or OUTPUT_ROOT / args.persona / f"acc_{acc_num:03d}.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output, encoding="utf-8")
    print(f"Saved: {out_path}", file=sys.stderr)
    findings_path = _write_judge_findings(out_path, result.judge_findings)
    if findings_path is not None:
        print(f"Judge findings: {findings_path}", file=sys.stderr)
    if args.receipt:
        print(json.dumps({
            "protocol_version": 1,
            "event_kind": "normal",
            "artifact_id": f"acc_{acc_num:03d}",
            "candidate_path": str(out_path.resolve()),
            "metrics": asdict(result.metrics) if result.metrics else {},
        }, ensure_ascii=False, sort_keys=True))
    if result.metrics:
        print(json.dumps(asdict(result.metrics), ensure_ascii=False), file=sys.stderr)
    return None, None


def _write_judge_findings(draft_path: Path, findings: list[str]) -> Path | None:
    """Carry an accepted draft's `judge_findings` to disk beside the draft.

    The draft is not failed on these findings, so the in-process path — which reads `result.errors` only —
    dropped them and the judge replay had no per-draft copy to read.

    `<stem>.judge_findings.json`, not `.yaml`: the drafts directory is swept
    with `*.yaml` globs (`normal_review_report.py`,
    `generate_authoring_review.py`) that would read a YAML sidecar as one more
    draft. The `judge_findings` key is the validator CLI's `--report` key, so
    the replay reads one shape from either source.

    No findings means no file, and a stale one from an earlier attempt is
    removed: the drafts already on disk are unchanged, and a regenerated draft
    never inherits the previous attempt's findings.
    """
    findings_path = draft_path.with_suffix(".judge_findings.json")
    if not findings:
        findings_path.unlink(missing_ok=True)
        return None
    findings_path.write_text(
        json.dumps({"judge_findings": findings}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return findings_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--acc-num", type=int)
    parser.add_argument(
        "--acc-nums",
        type=_acc_nums,
        help=(
            "Comma-separated acc numbers to run sequentially in this process, "
            "e.g. --acc-nums 1,2,3. One --max-usd cap and one generation-log "
            "header cover the whole batch; each acc gets its own repair loop "
            "and its own oscillation stop."
        ),
    )
    parser.add_argument(
        "--attempts-per-acc",
        type=int,
        default=3,
        help="Content attempts per acc in a --acc-nums batch (default: 3).",
    )
    parser.add_argument(
        "--log",
        type=Path,
        help=(
            "Generation log the batch header is appended to (runbook rule b). "
            "The per-call `openrouter_call ...` lines stay on stderr; tee them "
            "into the same file."
        ),
    )
    parser.add_argument("--outline", type=Path)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--receipt",
        action="store_true",
        help="Emit the machine-readable candidate receipt used by the batch parent.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--temperature",
        type=float,
        help="Optional; omitted by default because GPT-5.5 structured output rejects it",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--assistance-pattern", choices=ASSISTANCE_PATTERNS)
    parser.add_argument(
        "--raw-response",
        type=Path,
        help="Reuse a saved raw model response instead of making an API request.",
    )
    parser.add_argument(
        "--repair-context",
        type=Path,
        help=(
            "JSON file with {errors, previous_draft} from a failed attempt; "
            "the model repairs that draft with minimal edits."
        ),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help=(
            "Zero spend: build the generation context and the request payload "
            "that WOULD be sent, write it to "
            "<plan-dir>/<persona>/acc_NNN.plan.json, and exit 0. No API key, no "
            "HTTP request, no budget accounting. An outline entry that fails "
            "context building exits 1 with the message. Sweep a whole persona "
            "with: for n in $(seq 1 110); do python -m "
            "scripts.generate_normal_session --persona user_a --acc-num $n "
            "--plan-only --plan-dir tmp/plans || echo \"acc_$n FAIL\"; done"
        ),
    )
    parser.add_argument(
        "--plan-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help="Directory the --plan-only file is written under (default: the draft output root).",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="With --plan-only, print the plan to stdout instead of writing a file.",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help=(
            "Stop the run once the running cost_usd total reaches this cap. "
            "Default: no cap."
        ),
    )
    args = parser.parse_args()
    BUDGET.cap_usd = args.max_usd
    if args.acc_nums:
        raise SystemExit(_run_batch(args))
    if args.acc_num is None:
        raise SystemExit("--acc-num or --acc-nums is required")
    repair_context = None
    if args.repair_context:
        repair_context = json.loads(args.repair_context.read_text(encoding="utf-8"))
    error, _ = _generate_acc(args, args.acc_num, repair_context)
    if error is not None:
        raise SystemExit(error)


if __name__ == "__main__":
    main()

