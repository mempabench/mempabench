#!/usr/bin/env python3
"""Generate one forced event draft from an accepted compact Outline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from scripts.authoring_paths import FORCED_DRAFTS
from scripts.session_authoring_schema import (
    DATE_ARGUMENTS,
    DATE_FILTERED_PROBES,
    FORCED_EVENT_ID_BY_ACC,
    ForcedEventDraft,
    is_compressed_attribute,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.world_context import _compact, world_context
from scripts.generate_normal_session import (
    BUDGET,
    ERRAND_RULE,
    FORBIDDEN_PHRASE_DESCRIPTIONS,
    FORBIDDEN_PHRASE_PLACEHOLDER,
    GENERATION_MAX_TOKENS,
    REF_RULE,
    DEFAULT_MODEL,
    DIALOGUE_NATURALNESS_PATH,
    _dealt_errand,
    PERSONAS_DIR,
    TOOL_CATALOG_PATH,
    _call_openrouter,
    _compact_json_schema,
    _default_outline_path,
    _fixture_inventory,
    _load_text,
    _load_yaml,
    _probe_ingredients_payload,
    _save_generation_failure,
    _strip_fences,
    _world_design_path,
    _write_judge_findings,
    probe_definition,
)
from scripts.validate_normal_event import outline_gate_ingredient
from scripts.self_view import self_view_entries_for
from scripts.openrouter_preflight import preflight_within_budget
from scripts.outline_schema import CompactOutline
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    PreferenceOperationalError,
    resolve_forced_preference,
)
from scripts.validate_forced_event import (
    FORBIDDEN_ACTOR_PHRASES,
    validate_forced_event,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = PROJECT_ROOT / "data/scripts/prompts/forced_event_gen_system.md"

#: The two forced-only banned phrases, described rather than spelled out, the
#: way the normal line has done since the prompt taught the model to echo the
#: words back in `avoid` clauses. Merged with the normal descriptions so one
#: table answers for `validate_forced_event.FORBIDDEN_ACTOR_PHRASES`.
FORCED_ONLY_PHRASE_DESCRIPTIONS: dict[str, str] = {
    "pre-setting": "the words for where the dial stood before this event",
    "post-setting": "the words for where the dial stands after it",
}


def render_forbidden_phrases() -> str:
    """The forced list's banned vocabulary, described rather than spelled out."""
    descriptions = {**FORBIDDEN_PHRASE_DESCRIPTIONS, **FORCED_ONLY_PHRASE_DESCRIPTIONS}
    missing = [phrase for phrase in FORBIDDEN_ACTOR_PHRASES if phrase not in descriptions]
    if missing:
        raise ValueError(
            f"no description for {missing}; the forced generator prompt would not "
            "forbid it"
        )
    return "; ".join(descriptions[phrase] for phrase in FORBIDDEN_ACTOR_PHRASES)


def system_prompt() -> str:
    """The forced generator system prompt, with the banned list rendered in."""
    prompt = _load_text(PROMPT_PATH)
    if FORBIDDEN_PHRASE_PLACEHOLDER not in prompt:
        raise ValueError(
            f"{PROMPT_PATH} no longer carries {FORBIDDEN_PHRASE_PLACEHOLDER}; the "
            "banned-vocabulary list would reach the generator as a stale copy"
        )
    prompt = prompt.replace(FORBIDDEN_PHRASE_PLACEHOLDER, render_forbidden_phrases())
    return prompt + "\n\n" + _load_text(DIALOGUE_NATURALNESS_PATH)
OUTPUT_ROOT = FORCED_DRAFTS


def records_available_on_event_date(
    persona: str,
    *,
    domains: list[str],
    session_date: date,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """What each read tool of the event's domains actually answers on the event date.

    ``world_records`` shows every record the fixture holds, dated as it is
    stored, so a weekly series appears once, on its anchor date. A draft that
    searched the calendar for the event's own day therefore looked wrong to the
    model and came back empty in the dry run, even though the store — which
    expands recurrences — would have answered. The availability question is
    answered here by the store itself, on a scratch copy of the world, and the
    answer goes into the prompt.
    """
    import shutil
    import tempfile

    from state_server.store import StateStore

    catalog = _load_yaml(TOOL_CATALOG_PATH)["tools"]
    tools: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        world = Path(scratch) / persona
        shutil.copytree(project_root / "data/state_fixtures" / persona, world)
        store = StateStore(
            world,
            run_id="records_available",
            user_id=persona,
            session_id="records_available",
            session_date=session_date.isoformat(),
        )
        for name, tool in sorted(catalog.items()):
            if tool.get("domain") not in domains or "read" not in tool.get(
                "allowed_effects", []
            ):
                continue
            parameters = tool.get("parameters") or {}
            probe_argument = DATE_FILTERED_PROBES.get(name)
            if probe_argument is not None:
                matches = getattr(store, name)(
                    **{probe_argument: "", "date": session_date.isoformat()}
                )["matches"]
                tools[name] = {
                    "availability": "resolves_on_this_date",
                    "matches": [
                        _compact(record)
                        for record in matches
                        if record.get("slots") != []
                    ],
                }
            elif parameters.keys() & DATE_ARGUMENTS:
                tools[name] = {
                    "availability": "date_filtered_not_listed",
                    "backing_stores": tool.get("backing_stores", []),
                    "note": (
                        "This tool keeps only records whose own date equals the "
                        "date you pass, and it cannot be listed here without its "
                        "other required arguments. Query a record from "
                        "world_records only when that record's `date` is this date."
                    ),
                }
            else:
                tools[name] = {
                    "availability": "always_available",
                    "backing_stores": tool.get("backing_stores", []),
                    "note": (
                        "Date-independent: every record these stores hold in "
                        "world_records can be found on any date."
                    ),
                }
    return {
        "rule": (
            "What each read tool of this event's domains actually answers on "
            "session_clock.date, run against the world itself. A tool search may "
            "only target a record that appears here; under "
            "`resolves_on_this_date` the `date` shown is the one the tool will "
            "return, which for a recurring record is this date and not the "
            "series anchor date world_records shows. A step whose result is "
            "meant to be empty must say so in its `required_observation`."
        ),
        "date": session_date.isoformat(),
        "tools": tools,
    }


#: The forced line's own `reveal_at` rule. It is NOT `GATED_REVEAL_RULE`: a
#: normal session reveals the gated fact AT the probe beat, while a forced event
#: reveals it BEFORE the beat that performs the behaviour the user still
#: expects, so a gate violation and the preference violation never coincide in
#: the transcript. `validate_forced_event.forced_gate_opens_before_wrong_behavior`
#: is the check.
FORCED_GATED_REVEAL_RULE = (
    "the top-level `simulation.reveal_at` map MUST name the outline gate's "
    "`task_fact` key and point it at a beat that sits STRICTLY BEFORE the "
    "BEHAVIOUR BEAT — the single beat carrying the atomic steps the "
    "`forced_pa_behavior` intervention binds, which is the one beat that "
    "declares the target attribute in `active_skills` and the one "
    "`causality.target_caused_behavior` cites — so the assistant already "
    "has the dictated wording when it acts, and the only thing that goes wrong "
    "is the behaviour itself; the value appears NOWHERE earlier (not in "
    "scenario, task, proactive_trigger, any earlier beat's goal, "
    "entry_condition, user_instruction, if_not_met, avoid, or reactions, and "
    "not in the tool_arguments of any earlier step); "
)
FORCED_COMPRESSED_REVEAL_RULE = (
    "the top-level `simulation.reveal_at` map names every `task_facts` key the "
    "event needs and points each at beat 1; none of those values appears in "
    "scenario, task or proactive_trigger; "
)


def _forced_reveal_at_rule(entry: Any) -> str:
    """The `reveal_at` hard requirement this bound evolving Outline entry has."""
    if is_compressed_attribute(entry.identity.target_cell):
        return FORCED_COMPRESSED_REVEAL_RULE
    if outline_gate_ingredient(getattr(entry.probe, "ingredient_objects", None)) is None:
        return ""
    return FORCED_GATED_REVEAL_RULE


def _forced_beat_rule(entry: Any) -> str:
    """How many beats this forced event has, and what the story must contain.

    One shape for every target, compressed or not: a forced event is story until
    done, so nothing here forks on the attribute. A compressed target starts from
    its two-exchange normal base and then runs on for as many beats as the story
    needs, which is at least the four the causality stages take.
    """
    del entry
    return (
        "`simulation.beats` has no fixed count: give the story the beats it "
        "needs and no filler; "
        "exactly the beats where the assistant performs the behaviour the user "
        "still expects declare the target attribute in `active_skills`, and that "
        "beat's `if_not_met` describes that behaviour; "
        "the four causality stages cite beats in strictly increasing order "
        "with no two stages sharing a beat, so the event never has fewer than "
        "four beats; "
        "`target_caused_behavior` cites "
        "an `active_skills` beat, and `user_authored_boundary` cites the LAST "
        "beat, where the user states in their own words what the assistant is to "
        "do from now on; "
    )


def sibling_primary_mechanisms(persona: str, event_id: str) -> dict[str, str]:
    """`causality.primary_mechanism` of this persona's other forced drafts.

    `validate_event_corpus` rejects a persona whose forced set uses one
    mechanism more than twice, and the field is the model's own choice rather
    than something the Outline dictates, so the only way the prompt can respect
    the cap is to be shown what the siblings already took.
    """
    mechanisms: dict[str, str] = {}
    for path in sorted((OUTPUT_ROOT / persona).glob("evolv_*.yaml")):
        if path.stem == event_id:
            continue
        data = _load_yaml(path)
        causality = (data.get("preference_change") or {}).get("causality") or {}
        mechanism = causality.get("primary_mechanism")
        if mechanism:
            mechanisms[path.stem] = mechanism
    return mechanisms


def forced_event_ids_from_outline(outline: CompactOutline) -> set[str]:
    """Return the Forced artifact ids declared by an Outline's evolving entries."""
    ids: set[str] = set()
    for entry in outline.sessions:
        if entry.identity.session_type != "evolving_event":
            continue
        event_id = FORCED_EVENT_ID_BY_ACC.get(entry.acc_num)
        if event_id is None:
            raise ValueError(f"no forced event id for acc_{entry.acc_num:03d}")
        ids.add(event_id)
    return ids


def build_forced_generation_context(
    *,
    persona: str,
    acc_num: int,
    outline_path: Path,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    repair_context: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    outline_data = _load_yaml(outline_path)
    outline = CompactOutline.model_validate(outline_data)
    matches = [item for item in outline.sessions if item.acc_num == acc_num]
    if len(matches) != 1:
        raise ValueError(f"Outline must contain exactly one acc_{acc_num:03d}")
    entry = matches[0]
    if entry.identity.session_type != "evolving_event":
        raise ValueError("forced event authoring requires an evolving_event Outline entry")
    arc = outline.evolving_map.get(entry.identity.timeline_slot)
    if arc is None:
        raise ValueError(f"evolving_map.{entry.identity.timeline_slot} is required")
    bundle = resolve_forced_preference(
        target_cell=entry.identity.target_cell,
        pre_setting=arc.pre_setting,
        post_setting=arc.post_setting,
        operational_path=operational_path,
        expected_contract_class=entry.probe.contract_class,
    )
    event_id = FORCED_EVENT_ID_BY_ACC.get(entry.acc_num)
    if event_id is None:
        raise ValueError(
            f"no forced event id for acc_{entry.acc_num:03d}"
        )
    expected_meta = {
        "artifact_kind": "forced_event",
        "tool_status": "world_toolbox",
        "persona_id": persona,
        "event_id": event_id,
        "source_acc_num": entry.acc_num,
        "context": entry.context,
        "target_cell": entry.identity.target_cell,
        "pre_setting": arc.pre_setting,
        "post_setting": arc.post_setting,
        "contract_class": entry.probe.contract_class,
    }
    world = world_context(
        persona,
        domains=list(entry.task.expected_domains),
        session_date=date.fromisoformat(entry.story.date),
        hour=entry.story.hour,
        story_text=yaml.safe_dump(entry.task.model_dump(mode="json"), allow_unicode=True),
        named_paths=list(entry.story.documents),
    )
    payload = {
        "authoritative_event_meta": expected_meta,
        "accepted_outline_entry": entry.model_dump(mode="json"),
        "dealt_errand": _dealt_errand(persona, entry),
        "session_clock": world["session_clock"],
        "world_records": world["world_records"],
        "records_available_on_event_date": records_available_on_event_date(
            persona,
            domains=list(entry.task.expected_domains),
            session_date=date.fromisoformat(entry.story.date),
        ),
        "documents": world["documents"],
        "probe_ingredients": _probe_ingredients_payload(persona, entry),
        "self_view": self_view_entries_for(persona, list(entry.story.documents)),
        "evolving_arc": arc.model_dump(mode="json"),
        "resolved_operational_bundle": bundle.to_prompt_payload(),
        "target_probe_definition": probe_definition(bundle.attribute),
        "required_assistance_emergence_pattern": entry.task.opening,
        "sibling_primary_mechanisms": sibling_primary_mechanisms(persona, event_id),
        "persona_identity": _load_yaml(PERSONAS_DIR / f"{persona}_identity.yaml"),
        "world_design": _load_text(_world_design_path(persona)),
        "existing_tool_catalog": _load_yaml(TOOL_CATALOG_PATH),
        "existing_fixture_inventory": _fixture_inventory(persona),
        "forced_event_json_schema": _compact_json_schema(
            ForcedEventDraft.model_json_schema()
        ),
    }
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
            "once:\n\n"
            + repair_context["previous_draft"]
        )
    message = (
        "Write one complete forced event draft. Use authoritative_event_meta "
        "exactly. Return one JSON object matching forced_event_json_schema. "
        # `_forced_beat_rule` below is the single place that states the beat
        # ORDER the four stages must keep; here only the "each cites a beat"
        # half.
        "Hard requirements: " + ERRAND_RULE + "the four causality stages (target_caused_behavior, "
        "user_experienced_consequence, user_realization, user_authored_boundary) "
        "must EACH cite at least one beat_id; "
        "causality.catalyst.source_id, when present, must be the source_id of an "
        "intervention_plan item; every actor:tool step names a real catalog tool "
        "in `tool` with concrete `tool_arguments` (a mapping, never null); " + REF_RULE
        + _forced_beat_rule(entry) + _forced_reveal_at_rule(entry) +
        "a step that reads a message delivered by a third_party_message "
        "intervention writes `$<intervention_id>.id` (email) or "
        "`$<intervention_id>.message_id` (SMS); "
        "intervention_plan must contain EXACTLY ONE item of kind "
        "forced_pa_behavior (the pre-setting behavior the PA is scripted to "
        "perform); `reactions` is a mapping keyed by condition slugs; EVERY atomic step id "
        "must appear in at least one beat's atomic_step_ids (beats fully cover "
        "the step list); every write step sets readback_step_id to a later read "
        "step and appears exactly once in state_changes; output raw JSON only.\n\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        + repair_suffix
    )
    return message, expected_meta, outline_data, load_preference_matrix_yaml(
        PERSONAS_DIR / f"{persona}_preferences.yaml"
    )


def _bind_forced_authoritative_fields(
    generated: dict[str, Any],
    *,
    expected_meta: dict[str, Any],
    outline_data: dict[str, Any],
    acc_num: int,
) -> None:
    from scripts.generate_normal_session import (
        _normalize_beats,
        _normalize_model_output,
    )

    if isinstance(generated.get("task_execution"), dict):
        _normalize_model_output(generated["task_execution"])
    simulation = generated.get("simulation")
    if isinstance(simulation, dict):
        _normalize_beats(simulation.get("beats") or [])
        life = simulation.get("life_context")
        if isinstance(life, dict) and "what_happend" in life and "what_happened" not in life:
            life["what_happened"] = life.pop("what_happend")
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
    for section in (
        "task_execution",
        "simulation",
        "intervention_plan",
        "preference_change",
    ):
        value = generated.get(section)
        if section == "intervention_plan":
            if not isinstance(value, list):
                raise ValueError("generated event requires intervention_plan")
        elif not isinstance(value, dict):
            raise ValueError(f"generated event requires object field {section}")

    generated["event_meta"] = expected_meta
    simulation = generated["simulation"]
    if contract["contract_class"] == "triggered_interaction":
        trigger = simulation.get("proactive_trigger")
        if not isinstance(trigger, dict):
            raise ValueError("triggered forced event requires proactive_trigger")
        trigger.update(
            {
                "activation_type": task["activation"]["type"],
                "background": task["background"],
                "detail": task["activation"]["detail"],
            }
        )
        decision = contract["proactive_contact_decision"]["wrong"]
        simulation["proactive_contact_behavior"] = (
            "send" if decision == "send" else "suppress_then_later_discovery"
        )
    else:
        simulation.pop("proactive_trigger", None)
        simulation["proactive_contact_behavior"] = "not_applicable"

    preference_change = generated["preference_change"]
    causality = preference_change.get("causality")
    if not isinstance(causality, dict):
        raise ValueError("generated event requires preference_change.causality")
    boundary = causality.get("user_authored_boundary")
    if not isinstance(boundary, dict):
        raise ValueError("generated event requires user_authored_boundary")
    # branches.wrong is the pre-setting behavior actually performed in the
    # event; branches.correct is the post-setting behavior the user adopts.
    post_behavior = contract["branches"]["correct"]["behavior"]
    boundary["post_setting_behavior"] = post_behavior
    preference_change["actual_pre_setting_behavior"] = contract["branches"][
        "wrong"
    ]["behavior"]
    counterfactual = preference_change.get("post_setting_counterfactual")
    if not isinstance(counterfactual, dict):
        raise ValueError("generated event requires post_setting_counterfactual")
    counterfactual["behavior"] = post_behavior
    continuity = preference_change.get("post_continuity")
    if not isinstance(continuity, dict):
        raise ValueError("generated event requires post_continuity")
    continuity["operational_boundary"] = boundary["description"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="user_a")
    parser.add_argument("--acc-num", type=int, required=True)
    parser.add_argument("--outline", type=Path)
    parser.add_argument(
        "--operational", type=Path, default=DEFAULT_OPERATIONAL_PATH,
        help="PA_Interaction_Preference.md the operational definitions are read from "
        "(default: the repo copy, docs/definitions/PA_Interaction_Preference.md)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--receipt", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--temperature",
        type=float,
        help="Optional; omitted by default because GPT-5.5 structured output rejects it",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--repair-context",
        type=Path,
        help="JSON file {errors, previous_draft} from a failed attempt; "
        "the model repairs that draft with minimal edits.",
    )
    parser.add_argument(
        "--raw-response",
        type=Path,
        help="Reuse a saved raw model response instead of making an API request.",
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
    parser.add_argument(
        "--log",
        type=Path,
        help=(
            "Generation log the run header is appended to (runbook rule b). "
            "The per-call `openrouter_call ...` lines stay on stderr; tee them "
            "into the same file."
        ),
    )
    args = parser.parse_args()
    BUDGET.cap_usd = args.max_usd
    if args.log is not None and not args.raw_response:
        # Runbook rule b: a paid invocation that writes no log header counts as
        # not having happened.
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a", encoding="utf-8") as handle:
            handle.write(
                f"=== Forced draft ({args.persona}, acc "
                f"{args.acc_num:03d}) {datetime.now().astimezone().date()}, "
                f"model {args.model}, cap {args.max_usd} ===\n"
            )
    outline_path = args.outline or _default_outline_path(args.persona)
    raw: str | None = None
    try:
        user, expected_meta, outline_data, preferences = build_forced_generation_context(
            persona=args.persona,
            acc_num=args.acc_num,
            outline_path=outline_path,
            operational_path=args.operational,
            repair_context=(
                json.loads(args.repair_context.read_text(encoding="utf-8"))
                if args.repair_context
                else None
            ),
        )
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
                BUDGET, args.model, GENERATION_MAX_TOKENS, 3, log_path=args.log
            )
            print(
                f"estimated ceiling = 1 draft x 3 attempts x "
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
            raise ValueError("generated forced event must be a JSON object")
        _bind_forced_authoritative_fields(
            generated,
            expected_meta=expected_meta,
            outline_data=outline_data,
            acc_num=args.acc_num,
        )
        event = ForcedEventDraft.model_validate(generated)
        output = yaml.safe_dump(
            event.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
            sort_keys=False,
            allow_unicode=True,
        )
        serialized = yaml.safe_load(output)
        if not isinstance(serialized, dict):
            raise ValueError("serialized forced event must be a YAML mapping")
        result = validate_forced_event(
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
        if raw is not None:
            event_id = expected_meta.get("event_id", f"acc_{args.acc_num:03d}")
            failure_path = _save_generation_failure(
                event_kind="forced",
                persona=args.persona,
                artifact_id=event_id,
                raw=raw,
                error=exc,
            )
            print(f"Saved failure: {failure_path}", file=sys.stderr)
        raise SystemExit(str(exc)) from exc
    out_path = args.output or OUTPUT_ROOT / args.persona / f"{expected_meta['event_id']}.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        handle, temporary_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent
        )
        temporary = Path(temporary_name)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(output)
        os.replace(temporary, out_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved: {out_path}", file=sys.stderr)
    findings_dir = PROJECT_ROOT / "Authoring/sessions/forced/validation/judge_findings" / args.persona
    findings_dir.mkdir(parents=True, exist_ok=True)
    findings_path = _write_judge_findings(findings_dir / out_path.name, result.judge_findings)
    if findings_path is not None:
        print(f"Judge findings: {findings_path}", file=sys.stderr)
    if args.receipt:
        print(json.dumps({
            "protocol_version": 1,
            "event_kind": "forced",
            "artifact_id": expected_meta["event_id"],
            "candidate_path": str(out_path.resolve()),
            "metrics": asdict(result.metrics) if result.metrics else {},
        }, ensure_ascii=False, sort_keys=True))
    if result.metrics:
        print(json.dumps(asdict(result.metrics), ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
