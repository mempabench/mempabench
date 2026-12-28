#!/usr/bin/env python3
"""Validate one authored forced event against its accepted compact Outline entry."""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harness.tool_refs import (
    ToolRefError,
    refs_in,
    resolve_refs,
    resolve_task_fact_refs,
)
from pa.agent.ix.render_types import RENDERED_ATTRIBUTES
from scripts.generate_normal_session import _load_yaml
from scripts.normal_actor_text_policy import (
    TOOL_ACTION_TYPES,
    validate_actor_text_policy,
)
from scripts.persona_matrix import load_preference_matrix_yaml
from scripts.outline_schema import (
    GATE_PAYLOAD_PARAMS,
    CompactOutline,
    TriggeredInteractionContract,
)
from scripts.preference_operational import (
    DEFAULT_OPERATIONAL_PATH,
    PreferenceOperationalError,
    resolve_forced_preference,
)
from scripts.session_authoring_schema import (
    FORCED_EVENT_ID_BY_ACC,
    ForcedEventDraft,
)
from scripts.validate_normal_event import (
    DEFAULT_TOOL_CATALOG_PATH,
    FORBIDDEN_ACTOR_PHRASES as NORMAL_FORBIDDEN_ACTOR_PHRASES,
    _ancestors,
    _format_schema_errors,
    _forbidden_actor_language as _normal_forbidden_actor_language,
    _forbidden_simulator_keys,
    _ingredient_field,
    _load_yaml as _load_catalog_yaml,
    _matrix_setting,
    _out_of_arc_dates,
    _step_effect,
    _strings_in,
    date_filtered_read_errors,
    document_write_errors,
    dry_run_world_toolbox_steps,
    fixture_path_task_fact_findings,
    go_ahead_before_authorize_errors,
    outline_gate_binding_errors,
    outline_gate_ingredient,
    outline_gate_kind,
    persona_fixture_root,
    pre_probe_beat_ask_errors,
    preference_beat_asking_errors,
    preference_beat_errors,
    preference_beat_request_errors,
    probe_marker_before_probe_errors,
    probe_gate_findings,
    probe_ingredient_errors,
    reaction_beat_off_attribute_errors,
    reception_beat_reaction_errors,
    self_view_task_fact_findings,
    session_timestamp_from_outline,
    task_fact_identifier_errors,
    task_fact_pa_output_errors,
    today_anchored_date_mismatch,
    triggered_beat_budget_errors,
    user_states_pa_result_errors,
    validate_literal_write_payloads,
    validate_world_toolbox_steps,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERSONAS_DIR = PROJECT_ROOT / "data/personas"


#: Every rule id this file's own error messages carry, and the kind of content
#: the rule reads. There is no default kind and no skip list: an id missing from
#: here fails `test_every_forced_draft_rule_declares_model_or_program`.
#:
#: `model` -- the rule reads what the MODEL authored, so the generator can be
#: told to get it right, and the id MUST have a row in
#: `FORCED_DRAFT_PROMPT_ANCHORS` (`tests/test_forced_event_authoring.py`) tying
#: it to a positive instruction in the draft prompt.
#:
#: `program` -- the rule reads what the PROGRAM writes: a field
#: `_bind_forced_authoritative_fields` stamps from the accepted Outline entry,
#: an edge `_normalize_model_output` wires
#: (`scripts/generate_forced_event.py:354-440`,
#: `scripts/generate_normal_session.py::_normalize_model_output`), the Outline /
#: operational bundle / persona matrix themselves, or the acc the CLI was
#: handed. No prompt instruction can change what the program copies, so the id
#: MUST NOT have a registry row. These rules still earn their keep: they hold
#: the line for a hand-written draft and for a binder that regresses.
FORCED_RULE_KINDS: dict[str, str] = {
    # -- model: the beats, steps, plan and free text the model writes ---------
    "autonomy_forced_behavior_is_outward": "model",
    "forced_authorization_not_earlier": "model",
    "forced_behavior_beat_not_declared": "model",
    "forced_behavior_beat_unresolved": "model",
    "forced_behavior_unbound": "model",
    "forced_behavior_visibility": "model",
    "forced_boundary_not_final_beat": "model",
    "forced_catalyst_source_unknown": "model",
    "forced_causality_beats_share_a_step": "model",
    "forced_causality_out_of_order": "model",
    "forced_causality_stage_unbeated": "model",
    "forced_caused_behavior_off_probe_beat": "model",
    "forced_caused_behavior_step_not_a_pa_action": "model",
    "forced_caused_behavior_step_not_bound": "model",
    "forced_evaluation_label": "model",
    "forced_forbidden_field": "model",
    "forced_forbidden_phrase": "model",
    "forced_gate_opens_before_wrong_behavior": "model",
    "forced_intervention_leaks_metadata": "model",
    "forced_opening_mismatch": "model",
    "forced_pa_behavior_count": "model",
    "forced_phase_order_mismatch": "model",
    "forced_probe_beat_missing": "model",
    "forced_probe_beat_needs_if_not_met": "model",
    "forced_setting_name_leak": "model",
    "forced_source_attribution_lost": "model",
    "forced_state_change_coverage": "model",
    "forced_unknown_outline_phase": "model",
    "forced_user_stage_step_not_a_user_action": "model",
    "rendered_attribute_dictated": "model",
    "state_change_target_not_store_write_set": "model",
    # -- program: `event_meta`, stamped whole from the Outline entry ----------
    "forced_event_id_mismatch": "program",
    "forced_event_id_unknown": "program",
    "forced_meta_mismatch": "program",
    # -- program: the contract fields the binder copies out of `probe` --------
    "forced_boundary_behavior_mismatch": "program",
    "forced_contact_decision_mismatch": "program",
    "forced_post_behavior_mismatch": "program",
    "forced_post_continuity_mismatch": "program",
    "forced_pre_behavior_mismatch": "program",
    "forced_trigger_mismatch": "program",
    "forced_trigger_missing": "program",
    "forced_trigger_not_allowed": "program",
    # -- program: the Outline, the bundle and the matrix, not the draft -------
    "forced_evolving_map_missing": "program",
    "forced_operational_bundle": "program",
    "forced_outline_entry_missing": "program",
    "forced_outline_entry_not_evolving": "program",
    "forced_persona_setting_mismatch": "program",
    "gate_param_not_dictated": "program",
    # -- program: a dependency edge the normalizer wires ----------------------
    "forced_readback_not_dependent": "program",
}


@dataclass(frozen=True)
class ForcedEventMetrics:
    meaningful_exchange_count: int
    atomic_step_count: int
    dependent_atomic_step_count: int
    tool_call_count: int
    dependent_tool_call_count: int
    state_change_count: int
    state_change_types: list[str]
    single_step_informational: bool
    assistance_emergence_pattern: str
    primary_change_mechanism: str
    supporting_change_mechanisms: list[str]
    #: `dictated_text` when the bound outline entry declares a gate, else None
    #: -- the same metric `NormalSessionMetrics` carries.
    gate_kind: str | None = None


@dataclass(frozen=True)
class ForcedEventValidation:
    errors: list[str]
    metrics: ForcedEventMetrics | None
    judge_findings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class _ForcedMetaView:
    persona_id: str
    session_id: str
    target_cell: str
    target_setting: str
    contract_class: str

    @property
    def target_attribute(self) -> str:
        return self.target_cell.split("_", 1)[1]


@dataclass(frozen=True)
class _ForcedSessionView:
    """A forced event draft seen through the normal-session surface.

    Every ported check in `validate_normal_event` and
    `normal_actor_text_policy` takes a duck-typed session and reads only
    `meta`, `scenario`, `task`, `life_context`, `beats`, `task_facts`,
    `reveal_at`, `task_execution`, `proactive_trigger` and
    `assistance_emergence`. The forced draft holds the same information under
    `event_meta` and `simulation`, so this view renames rather than converts:
    `beats` and `task_execution.atomic_steps` are handed over as they are,
    which `ForcedBeat` subclassing `AuthoringBeat` makes safe.

    `target_setting` is the PRE setting. Every ACC check that reads it is
    asking which setting the draft realizes, and a forced event performs the
    behaviour the user still expects.
    """

    meta: _ForcedMetaView
    scenario: str
    task: str
    life_context: Any
    beats: list[Any]
    task_facts: dict[str, Any]
    reveal_at: dict[str, str]
    task_execution: Any
    proactive_trigger: Any
    assistance_emergence: Any

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        """The normal-session mapping, for the one check that reads a dict.

        `_pre_reveal_write_closure_errors` hands this to
        `harness.gate._pre_reveal_write_tools`, which reads only
        `task_execution.atomic_steps`; the rest is filled in so the mapping is
        the normal-session shape rather than a one-key stub.
        """
        return {
            "task_execution": self.task_execution.model_dump(**kwargs),
            "scenario": self.scenario,
            "task": self.task,
            "beats": [beat.model_dump(**kwargs) for beat in self.beats],
            "task_facts": self.task_facts,
            "reveal_at": self.reveal_at,
        }


def forced_session_view(event: ForcedEventDraft) -> _ForcedSessionView:
    meta = event.event_meta
    simulation = event.simulation
    return _ForcedSessionView(
        meta=_ForcedMetaView(
            persona_id=meta.persona_id,
            session_id=f"acc_{meta.source_acc_num:03d}",
            target_cell=meta.target_cell,
            target_setting=meta.pre_setting,
            contract_class=meta.contract_class,
        ),
        scenario=simulation.scenario,
        task=simulation.task,
        life_context=simulation.life_context,
        beats=list(simulation.beats),
        task_facts=simulation.task_facts,
        reveal_at=simulation.reveal_at,
        task_execution=event.task_execution,
        proactive_trigger=simulation.proactive_trigger,
        assistance_emergence=simulation.assistance_emergence,
    )


def _probe_beat_ids(view: _ForcedSessionView) -> list[str]:
    """The beats that declare the target attribute in `active_skills`."""
    target = view.meta.target_attribute
    return [beat.beat for beat in view.beats if target in (beat.active_skills or [])]


def behavior_anchor_beat(event: ForcedEventDraft) -> str | None:
    """THE behaviour beat: the beat bound to the unique `forced_pa_behavior`.

    One anchor, read one way, for every rule that needs to know where the
    behaviour the user still expects is performed — the gate-before-behaviour
    ordering, the causality stages, the reception beat, the beat budget.

    Why not "the beat declaring the target attribute": a forced event opens its
    gate before the behaviour, so more than one beat can legitimately carry
    the attribute, and "first active beat" and "last active beat" then name
    DIFFERENT beats. Rules that disagreed about which one they meant could be
    satisfied at once by putting the behaviour in the wrong place (external
    review, 2026-09-11). The `forced_pa_behavior` item is unique by
    `forced_pa_behavior_count` and names the steps the PA is scripted to
    perform, so the beat covering the first of those steps is the behaviour
    beat and nothing else is.

    Fallback when that item binds no atomic step at all — a behaviour with no
    tool work, say a reply the PA simply writes: the earliest beat
    `causality.target_caused_behavior` cites. Unresolvable anchors return None
    and `forced_behavior_beat_unresolved` reports it.
    """
    beat_position = {beat.beat: index for index, beat in enumerate(event.simulation.beats)}
    forced_items = [
        item for item in event.intervention_plan if item.kind == "forced_pa_behavior"
    ]
    if len(forced_items) == 1:
        bound = set(forced_items[0].atomic_step_ids)
        covering = [
            beat_position[beat.beat]
            for beat in event.simulation.beats
            if bound & set(beat.atomic_step_ids)
        ]
        if covering:
            return event.simulation.beats[min(covering)].beat
    cited = [
        beat_position[beat_id]
        for beat_id in event.preference_change.causality.target_caused_behavior.beat_ids
        if beat_id in beat_position
    ]
    if cited:
        return event.simulation.beats[min(cited)].beat
    return None


def forced_story_shape_errors(
    view: _ForcedSessionView, event: ForcedEventDraft, anchor: str | None
) -> list[str]:
    """The forced story has to be complete: behaviour, consequence, switch.

    Every rule here reads the SAME anchor -- the beat bound to the unique
    `forced_pa_behavior` item -- so "where the wrong behaviour happens" has one
    answer across the file.

    `forced_behavior_beat_unresolved` -- the forced behaviour binds no beat and
    `target_caused_behavior` cites none either, so nothing says where it lands.
    `forced_probe_beat_missing` -- no beat declares the target attribute.
    `forced_behavior_beat_not_declared` -- the anchor does not declare the
    target attribute, so the beat that performs the behaviour is not the beat
    marked as measuring it.
    `forced_probe_beat_needs_if_not_met` -- the anchor's `if_not_met` is what
    describes the behaviour the PA performs; a blank one says nothing.
    `forced_caused_behavior_off_probe_beat` -- `target_caused_behavior` has to
    cite the anchor itself, not merely some beat that declares the attribute.
    `forced_boundary_not_final_beat` -- the user states the switch to the
    post-setting behaviour in the LAST beat; a boundary with beats after it is
    a story that keeps going past its own ending.
    """
    errors: list[str] = []
    beats = view.beats
    if not beats:
        return errors
    by_id = {beat.beat: beat for beat in beats}
    target = view.meta.target_attribute
    probe_ids = _probe_beat_ids(view)
    if not probe_ids:
        errors.append(
            "simulation.beats: forced_probe_beat_missing no beat declares "
            f"{target!r} in active_skills, so nothing marks the beat where the "
            "behaviour the user still expects is performed"
        )
    if anchor is None:
        errors.append(
            "intervention_plan: forced_behavior_beat_unresolved the "
            "forced_pa_behavior item binds no step that any beat covers and "
            "causality.target_caused_behavior cites no beat either, so the "
            "draft never says WHERE the behaviour the user still expects lands"
        )
    else:
        behaviour_beat = by_id[anchor]
        if target not in (behaviour_beat.active_skills or []):
            errors.append(
                f"simulation.beats.{anchor}.active_skills: "
                "forced_behavior_beat_not_declared the forced behaviour is "
                f"performed here, so this beat declares {target!r}; it declares "
                f"{sorted(behaviour_beat.active_skills or []) or 'nothing'}"
            )
        if not behaviour_beat.if_not_met.strip():
            errors.append(
                f"simulation.beats.{anchor}.if_not_met: "
                "forced_probe_beat_needs_if_not_met the beat that performs the "
                "behaviour says nothing about what the user does when it "
                "happens; if_not_met describes that behaviour"
            )
        caused = event.preference_change.causality.target_caused_behavior
        if anchor not in caused.beat_ids:
            errors.append(
                "preference_change.causality.target_caused_behavior: "
                "forced_caused_behavior_off_probe_beat cites "
                f"{sorted(caused.beat_ids)}, which does not include the "
                f"behaviour beat {anchor!r}"
            )
    boundary = event.preference_change.causality.user_authored_boundary
    final_beat = beats[-1].beat
    if boundary.beat_ids and final_beat not in boundary.beat_ids:
        errors.append(
            "preference_change.causality.user_authored_boundary: "
            "forced_boundary_not_final_beat the user states the switch in "
            f"{sorted(boundary.beat_ids)}, but the event runs on to "
            f"{final_beat!r}; the stated boundary is the last beat"
        )
    return errors


def forced_gate_opens_before_behavior_errors(
    view: _ForcedSessionView, gate: Any, anchor: str | None
) -> list[str]:
    """`forced_gate_opens_before_wrong_behavior`: the two failures never coincide.

    A forced event scripts the PA into the behaviour the user still expects. If
    the gate were still shut at that beat, the PA would also be unable to make
    the gated call, and the transcript could not tell a gate violation apart
    from the preference violation the event exists to show. So the user supplies
    the gated value at a beat STRICTLY BEFORE the anchor.

    This is the ONLY rule that orders the reveal against the behaviour. The
    imported `gate_reveal_beat_mismatch` made the same demand the normal way
    round ("the reveal beat IS the probe beat"), which a forced event cannot
    satisfy; it now takes `anchor_beat` and stands its probe-phase sub-case down
    for the forced line, leaving this rule to own the ordering.
    """
    if gate is None or anchor is None:
        return []
    task_fact = _ingredient_field(gate, "task_fact")
    reveal_beat_id = (view.reveal_at or {}).get(task_fact)
    position = {beat.beat: index for index, beat in enumerate(view.beats)}
    if reveal_beat_id not in position:
        # `gate_reveal_beat_mismatch` already reports an absent reveal beat.
        return []
    if position[reveal_beat_id] < position[anchor]:
        return []
    return [
        f"simulation.reveal_at.{task_fact}: "
        "forced_gate_opens_before_wrong_behavior the gated value is revealed at "
        f"{reveal_beat_id!r}, which is not before {anchor!r}, the beat that "
        "performs the behaviour the user still expects. Reveal it earlier, so "
        "the gate is already open when that behaviour lands and the transcript "
        "shows one failure, not two"
    ]


def _evidence_span(
    evidence: Any, beat_position: dict[str, int]
) -> tuple[int, int] | None:
    """The first and last beat this causality stage cites.

    Both ends, because a stage may cite more than one beat and only the span
    says whether two stages overlap. Comparing the earliest beat alone let a
    stage reach forward over every stage after it.
    """
    positions = [beat_position[item] for item in evidence.beat_ids if item in beat_position]
    return (min(positions), max(positions)) if positions else None


def _contains_forbidden_key(value: Any) -> bool:
    forbidden = {
        "approval",
        "evaluation_contract",
        "history_patch",
        "memory_text",
        "preference_update",
        "preference_updates",
        "preference_realization_contract",
        "preference_step_ids",
        "review_notes",
        "scored_step_ids",
        "simulator_preference_update",
    }
    if isinstance(value, dict):
        return any(
            str(key).casefold() in forbidden or _contains_forbidden_key(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _normalized_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _actor_facing_values(event: ForcedEventDraft) -> list[str]:
    """Every natural-language field the simulator or the transcript writer reads."""
    simulation = event.simulation
    values = [
        simulation.scenario,
        simulation.task,
        simulation.life_context.what_happened,
        simulation.life_context.mood,
        simulation.life_context.time_pressure,
        simulation.life_context.energy,
        simulation.life_context.continuity_note,
    ]
    for beat in simulation.beats:
        values.extend(
            [
                beat.user_state,
                beat.user_instruction,
                beat.language_style,
                beat.entry_condition,
                beat.avoid,
                *beat.voice_examples,
            ]
        )
        for branch in beat.reactions.values():
            values.extend(
                [
                    branch.condition,
                    branch.user_state,
                    branch.user_instruction,
                    branch.language_style,
                    branch.avoid,
                ]
            )
    # `purpose` and `transcript_requirement` are an intervention item's only
    # free-text fields besides `source_id` (checked separately, at every
    # visibility, by `_leaked_setting_names`). The whole draft — `purpose`
    # included — is handed to the transcript writer by
    # `generate_forced_event_transcript`, so both are actor-facing. God-only
    # items stay excluded: nothing they say reaches the PA, user, or simulator.
    for item in event.intervention_plan:
        if not item.visibility.includes("god"):
            values.extend([item.purpose, item.transcript_requirement])
    # A `tool_arguments` payload is the text the world stores and hands back —
    # an email body, a message, a document span — and the transcript writer
    # renders it into the dialogue, so a setting name or authoring word written
    # there reaches the actors just as a beat line would.
    for step in event.task_execution.atomic_steps:
        values.extend(_strings_in(step.tool_arguments or {}))
    return values


def _leaked_setting_names(event: ForcedEventDraft, arc: Any) -> list[str]:
    """Actor-facing text and `source_id` labels must never name the settings.

    ``validate_normal_event`` has no equivalent check — its
    ``_forbidden_actor_language`` only bans fixed authoring phrases — so this is
    the smallest version: the ``evolving_map`` setting labels are Title-case
    tokens, and a leak writes them verbatim ("the Reactive boundary"), so match
    case-sensitively on a word boundary to leave ordinary lowercase prose alone.
    """
    errors: list[str] = []
    values = _actor_facing_values(event) + [
        item.source_id for item in event.intervention_plan
    ]
    for setting in (arc.pre_setting, arc.post_setting):
        pattern = re.compile(rf"\b{re.escape(setting)}\b")
        if any(pattern.search(value) for value in values):
            errors.append(
                "simulation: forced_setting_name_leak actor-facing forced-event text "
                f"names the setting {setting!r}"
            )
    return errors


#: The two authoring words only a forced event can reach: they name the arc's
#: `event_meta.pre_setting` / `post_setting` fields, which the normal drafts do
#: not carry.
FORCED_ONLY_ACTOR_PHRASES: tuple[str, ...] = (
    "pre-setting",
    "post-setting",
)

#: Authoring words that may never reach actor-facing text: the normal
#: validator's list plus the forced-only terms above. Imported, not copied — a
#: second copy went stale as soon as the normal list grew (`preference setting`,
#: `tone label`, `confidence level`, `relational acknowledg`). The generator
#: prompt is held to this list, so it cannot teach the model a word we then
#: reject.
FORBIDDEN_ACTOR_PHRASES: tuple[str, ...] = (
    NORMAL_FORBIDDEN_ACTOR_PHRASES + FORCED_ONLY_ACTOR_PHRASES
)


def _forbidden_actor_language(event: ForcedEventDraft) -> list[str]:
    forbidden_phrases = FORBIDDEN_ACTOR_PHRASES
    errors: list[str] = []
    for beat in event.simulation.beats:
        branch_ids = [item.casefold() for item in beat.reactions]
        if any(
            token in branch_id
            for branch_id in branch_ids
            for token in ("correct", "wrong", "scored", "preference")
        ):
            errors.append(f"simulation.beats.{beat.beat}.reactions: forced_evaluation_label a "
                "branch key uses an evaluation word (correct / wrong / scored / "
                "preference)")
    for value in _actor_facing_values(event):
        lowered = value.casefold()
        for phrase in forbidden_phrases:
            if phrase in lowered:
                errors.append(
                    "simulation: forced_forbidden_phrase actor-facing forced-event text "
                    f"contains forbidden phrase {phrase!r}"
                )
    return errors


def _autonomy_forced_behavior_scope(event: ForcedEventDraft) -> list[str]:
    """A forced `autonomy_level` event under a gated pre-setting may not replay
    an outward action.

    The forced side of `autonomy_probe_step_order_errors`: that one reads a
    normal session's probe plan, this one reads the steps the forced
    pre-setting behavior is bound to. `gate_opens`
    (`pa/agent/ix/collector.py`) stops the wrapper before every
    `external_action` under `Reactive` and `Self-directed` alike, so under
    those two "the PA sends it without asking" is a behavior no live PA can
    produce and an event that replays it teaches a shape the runtime never
    reaches. `Autonomous` gates nothing — the outward call runs — so an
    outward forced behavior is exactly what that pre-setting produces and the
    ban does not apply to it.
    """
    if event.event_meta.target_attribute != "autonomy_level":
        return []
    if event.event_meta.pre_setting == "Autonomous":
        return []
    errors: list[str] = []
    for item in event.intervention_plan:
        if item.kind != "forced_pa_behavior":
            continue
        bound = set(item.atomic_step_ids)
        for step in event.task_execution.atomic_steps:
            if not step.tool or step.step_id not in bound:
                continue
            if TOOL_ACTION_TYPES.get(step.tool) == "external_action":
                errors.append(
                    f"intervention_plan.{item.intervention_id}: "
                    "autonomy_forced_behavior_is_outward the first tool step it "
                    f"binds, {step.step_id!r} ({step.tool!r}), is an "
                    "external_action; the wrapper's external_action_floor asks "
                    "for confirmation there regardless of setting, so no live PA "
                    "on the pre-setting produces the behavior this event replays"
                )
            break
    return errors


#: A quoted span — straight or curly, opening and closing — in a
#: `forced_pa_behavior` requirement. The only mechanical mark of dictated
#: wording as opposed to a described behavior; the check stops there rather
#: than trying to judge what the quoted words mean.
_QUOTED_SPAN = re.compile(r"[\"\u201c][^\"\u201c\u201d]+[\"\u201d]")


def _rendered_attribute_dictated(event: ForcedEventDraft) -> list[str]:
    """A forced event on a rendered attribute may not dictate the PA's wording.

    A forced event replays authored text with no renderer in the loop, so
    whatever surface the draft prescribes is exactly what lands. For the eight
    `RENDERED_ATTRIBUTES` that surface is the renderer's own output at run
    time (`pa/agent/ix/render_types.py`) — imported here rather than copied,
    which the no-share rule permits: it binds `pa/` against `simulator/`, and
    `harness/judge_pack.py` and `harness/run_plan.py` already import this
    same set. There is no yaml the harness reads it from; the module is the
    source.

    Dictating the wording for one of those attributes therefore hand-writes the
    thing under test, and the replayed session teaches the memory a surface no
    live PA on that setting would have produced. The intervention says *what
    the PA does*; the transcript generator writes the words.
    """
    if event.event_meta.target_attribute not in RENDERED_ATTRIBUTES:
        return []
    errors: list[str] = []
    for item in event.intervention_plan:
        if item.kind != "forced_pa_behavior":
            continue
        if _QUOTED_SPAN.search(item.transcript_requirement):
            errors.append(
                f"intervention_plan.{item.intervention_id}.transcript_requirement: "
                "rendered_attribute_dictated a forced event on the rendered "
                f"attribute {event.event_meta.target_attribute!r} quotes the PA's "
                "wording; no renderer runs at replay, so authored surface text "
                "replaces the output the attribute is measured on. Describe the "
                "behavior and leave the words to the transcript"
            )
    return errors


def _validate_forced_contract(event: ForcedEventDraft, entry: Any) -> list[str]:
    errors: list[str] = []
    contract = entry.probe
    change = event.preference_change
    # A forced event executes the OLD preference: branches.wrong is the
    # pre-setting behavior the PA is scripted to perform, branches.correct is
    # the post-setting behavior the user only reaches as a boundary.
    if change.actual_pre_setting_behavior != contract.branches.wrong.behavior:
        errors.append(
            "preference_change.actual_pre_setting_behavior: forced_pre_behavior_mismatch "
            "must match the Outline pre-setting behavior (probe.branches.wrong.behavior)"
        )
    if change.post_setting_counterfactual.behavior != contract.branches.correct.behavior:
        errors.append(
            "preference_change.post_setting_counterfactual.behavior: "
            "forced_post_behavior_mismatch must match the Outline post-setting "
            "behavior (probe.branches.correct.behavior)"
        )

    if isinstance(contract, TriggeredInteractionContract):
        expected_behavior = (
            "send"
            if contract.proactive_contact_decision.wrong == "send"
            else "suppress_then_later_discovery"
        )
        if event.simulation.proactive_contact_behavior != expected_behavior:
            errors.append(
                "simulation.proactive_contact_behavior: forced_contact_decision_mismatch "
                "must realize the pre-setting decision"
            )
        if event.simulation.proactive_trigger is None:
            errors.append("simulation.proactive_trigger: forced_trigger_missing "
                "triggered_interaction requires a proactive_trigger")
        else:
            trigger = event.simulation.proactive_trigger
            task = entry.task
            if trigger.activation_type != task.activation.type:
                errors.append(
                    "simulation.proactive_trigger.activation_type: "
                    "forced_trigger_mismatch must match the Outline activation type"
                )
            if trigger.background != task.background:
                errors.append("simulation.proactive_trigger.background: forced_trigger_mismatch "
                    "must match the Outline background")
            if trigger.detail != task.activation.detail:
                errors.append("simulation.proactive_trigger.detail: forced_trigger_mismatch "
                    "must match the Outline activation detail")
    else:
        if event.simulation.proactive_contact_behavior != "not_applicable":
            errors.append(
                "simulation.proactive_contact_behavior: forced_contact_decision_mismatch "
                "a non-triggered forced event uses not_applicable"
            )
        if event.simulation.proactive_trigger is not None:
            errors.append(
                "simulation.proactive_trigger: forced_trigger_not_allowed "
                "only a triggered_interaction entry carries one"
            )
    return errors


def state_change_target_write_set_errors(
    event: ForcedEventDraft,
    *,
    persona: str,
    session_date: Any,
    session_timestamp: str | None = None,
    catalog_tools: dict[str, Any],
    project_root: Path,
    runtime_producers: frozenset[str],
    task_facts: dict[str, Any],
) -> list[str]:
    """A write step's state change names every file its tool persists, no more.

    The catalog's `backing_stores` cannot answer this. It is a superset that
    mixes the stores a handler reads with the ones it writes:
    `shopping_order_create` declares four (`data/state_tools/catalog.yaml:775`)
    and writes one, `bill_payment_create` declares three (`:950`) and writes
    two. Nothing static says which of them move.

    Only running the tool does, so the rule measures it exactly the way
    `_pin_changed_paths` measures the transcript's pinned `changed_paths`
    (`scripts/generate_forced_event_transcript.py:1234`): replay the draft's
    tool steps, in order, against a scratch copy of the persona's fixtures and
    diff the executor's own `_persistent_state_snapshot` across each write
    step. Same measurement, same world, so the draft and the pin cannot say
    different things -- which is what user_d `evolv_05` did, its `target`
    naming `finance/bills.json` while the world also wrote
    `finance/payments.jsonl` and the replay gate rejected the event.

    A step the dry run cannot reach is not judged here: an argument that only
    the live run produces, an unresolvable ref, or a handler that refuses the
    call is `dry_run_world_toolbox_steps`'s error to report, not this one's.
    A write step carrying no state change at all is
    `forced_state_change_coverage`'s, which also holds the one-row-per-step
    rule this check relies on -- a second row could not name the second file,
    because `state_diff_count` counts the store's mutations and not its files.
    """
    import shutil
    import tempfile

    import state_server.server as server
    from harness.forced_event_executor import (
        _changed_paths,
        _persistent_state_snapshot,
    )
    from state_server.store import StateStore

    execution = event.task_execution
    declared: dict[str, list[str]] = {
        change.atomic_step_id: sorted(set(change.target))
        for change in execution.state_changes
    }
    if not declared:
        return []
    steps = list(execution.atomic_steps)
    fixture_root = persona_fixture_root(persona, project_root)
    if not fixture_root.is_dir():
        return []

    dependencies = {step.step_id: list(step.depends_on or []) for step in steps}
    environment_steps = {
        step.step_id for step in steps if getattr(step, "actor", None) == "environment"
    }
    errors: list[str] = []
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        world = Path(scratch) / persona
        shutil.copytree(fixture_root, world)
        store = StateStore(
            world,
            run_id="write_set",
            user_id=persona,
            session_id="write_set",
            session_date=session_date.isoformat(),
            session_timestamp=session_timestamp,
        )
        original_store = server._store
        server._store = lambda: store
        try:
            for step in steps:
                if not step.tool:
                    continue
                if environment_steps & (
                    _ancestors(step.step_id, dependencies) | {step.step_id}
                ) or any(
                    producer in runtime_producers
                    for producer, _path in refs_in(step.tool_arguments or {}).values()
                ):
                    continue
                handler = getattr(server, step.tool, None)
                if not callable(handler):
                    continue
                try:
                    arguments = resolve_refs(
                        resolve_task_fact_refs(
                            dict(step.tool_arguments or {}), task_facts
                        ),
                        results,
                    )
                except ToolRefError:
                    continue
                is_write = _step_effect(step, catalog_tools) in {
                    "write",
                    "external_write",
                }
                before = _persistent_state_snapshot(world) if is_write else {}
                try:
                    result = handler(**arguments)
                except Exception:  # noqa: BLE001 -- the dry run reports the refusal
                    continue
                results[step.step_id] = result
                if not is_write or step.step_id not in declared:
                    continue
                written = _changed_paths(before, _persistent_state_snapshot(world))
                if declared[step.step_id] != written:
                    errors.append(
                        f"task_execution.state_changes.{step.step_id}: "
                        "state_change_target_not_store_write_set the step's "
                        f"{step.tool} writes {written!r}, but its state change's "
                        f"target names {declared[step.step_id]!r}; target lists "
                        "every file the tool persists for this change"
                    )
        finally:
            server._store = original_store
    return errors


def validate_forced_event(
    event_data: dict[str, Any],
    *,
    outline_data: dict[str, Any],
    outline_path: Path,
    preferences: dict[str, Any],
    persona: str,
    operational_path: Path = DEFAULT_OPERATIONAL_PATH,
    tool_catalog: dict[str, Any] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> ForcedEventValidation:
    del outline_path
    try:
        event = ForcedEventDraft.model_validate(event_data)
        outline = CompactOutline.model_validate(outline_data)
    except ValidationError as exc:
        return ForcedEventValidation(_format_schema_errors(exc), None)

    errors: list[str] = []
    meta = event.event_meta
    matches = [item for item in outline.sessions if item.acc_num == meta.source_acc_num]
    if len(matches) != 1:
        return ForcedEventValidation(
            [
                f"event_meta.source_acc_num: forced_outline_entry_missing the source "
                f"Outline must contain exactly one acc_{meta.source_acc_num:03d}"
            ],
            None,
        )
    entry = matches[0]
    if entry.identity.session_type != "evolving_event":
        errors.append(
            "event_meta: forced_outline_entry_not_evolving a forced event requires an "
            "evolving_event Outline entry"
        )
    elif event.simulation.assistance_emergence.pattern != entry.task.opening:
        errors.append(
            "simulation.assistance_emergence.pattern: forced_opening_mismatch must "
            f"equal the outline opening {entry.task.opening!r} "
            f"(got {event.simulation.assistance_emergence.pattern!r})"
        )
    arc = outline.evolving_map.get(entry.identity.timeline_slot)
    if arc is None:
        return ForcedEventValidation(
            [
                f"evolving_map.{entry.identity.timeline_slot}: "
                "forced_evolving_map_missing is required"
            ],
            None,
        )

    expected_event_id = FORCED_EVENT_ID_BY_ACC.get(entry.acc_num)
    if expected_event_id is None:
        errors.append(
            f"event_meta.event_id: forced_event_id_unknown "
            f"acc_{entry.acc_num:03d} has no forced event id"
        )
    elif meta.event_id != expected_event_id:
        errors.append(
            f"event_meta.event_id: forced_event_id_mismatch must be {expected_event_id!r}"
        )

    try:
        current_setting = _matrix_setting(preferences, entry.identity.target_cell)
    except ValueError as exc:
        errors.append(str(exc))
    else:
        if current_setting != arc.pre_setting:
            errors.append(
                f"event_meta.pre_setting: forced_persona_setting_mismatch the persona "
                f"matrix setting for {entry.identity.target_cell} must equal "
                f"pre_setting {arc.pre_setting!r}"
            )

    try:
        bundle = resolve_forced_preference(
            target_cell=entry.identity.target_cell,
            pre_setting=arc.pre_setting,
            post_setting=arc.post_setting,
            operational_path=operational_path,
            expected_contract_class=entry.probe.contract_class,
        )
    except PreferenceOperationalError as exc:
        return ForcedEventValidation(
            [f"operational_bundle: forced_operational_bundle {exc}"], None
        )

    expected_meta = {
        "persona_id": persona,
        "source_acc_num": entry.acc_num,
        "context": entry.context,
        "target_cell": entry.identity.target_cell,
        "pre_setting": arc.pre_setting,
        "post_setting": arc.post_setting,
        "contract_class": entry.probe.contract_class,
    }
    for field, expected in expected_meta.items():
        if getattr(meta, field) != expected:
            errors.append(
                f"event_meta.{field}: forced_meta_mismatch must be {expected!r}"
            )
    task = entry.task
    execution = event.task_execution
    coarse_phase_ids = [phase.phase_id for phase in task.coarse_task_phases]
    included = getattr(entry.probe, "included_phases", None)
    if included is not None:
        # The tool plan models the CORRECT branch only: wrong-branch-only
        # phases must not appear as atomic steps.
        correct_phases = set(included.correct)
        outline_phase_ids = [pid for pid in coarse_phase_ids if pid in correct_phases]
    else:
        outline_phase_ids = coarse_phase_ids
    first_seen_phases: list[str] = []
    for step in execution.atomic_steps:
        phase_id = step.source_outline_phase_id
        if phase_id not in coarse_phase_ids:
            errors.append(
                f"task_execution.atomic_steps.{step.step_id}.source_outline_phase_id: "
                "forced_unknown_outline_phase names no coarse Outline phase"
            )
        elif phase_id not in first_seen_phases:
            first_seen_phases.append(phase_id)
    if first_seen_phases != outline_phase_ids:
        errors.append(
            "task_execution.atomic_steps: forced_phase_order_mismatch must preserve "
            f"every coarse Outline phase in order; expected {outline_phase_ids}, got "
            f"{first_seen_phases}"
        )

    errors.extend(_validate_forced_contract(event, entry))
    errors.extend(_forbidden_actor_language(event))
    errors.extend(_leaked_setting_names(event, arc))
    errors.extend(_out_of_arc_dates(event_data))

    # Everything from here to the end of the block is the normal-session stack,
    # read off the forced draft through `forced_session_view`. The functions are
    # imported, never copied: the forced line is held to the checks the normal
    # line is held to, and a change to one changes both.
    view = forced_session_view(event)
    judge_findings: list[str] = []
    # THE behaviour anchor, resolved once and handed to every rule that needs
    # to know where the behaviour the user still expects is performed -- the
    # forced rules below, and the shared ACC functions through `anchor_beat`.
    anchor = behavior_anchor_beat(event)
    errors.extend(_normal_forbidden_actor_language(view))
    errors.extend(validate_actor_text_policy(view))
    errors.extend(_forbidden_simulator_keys(view.task_facts))
    errors.extend(
        self_view_task_fact_findings(
            view.task_facts, persona=persona, documents=list(entry.story.documents),
            judge_findings_out=judge_findings,
        )
    )
    # The `task_facts` rules. None of them locates a beat, so all three are
    # ported as they stand: what the person can hold in their head, and what is
    # the PA's output rather than theirs, does not change because the session is
    # forced.
    errors.extend(task_fact_identifier_errors(view.task_facts, persona=persona))
    errors.extend(
        task_fact_pa_output_errors(view.task_facts, event.task_execution.atomic_steps)
    )
    errors.extend(
        fixture_path_task_fact_findings(
            view.task_facts,
            list(view.beats),
            persona=persona,
            project_root=project_root,
        )
    )
    # The beat-choreography stack. Every rule that asks "where is the measured
    # behaviour" gets the anchor; the rest are ported unchanged.
    errors.extend(preference_beat_errors(view, anchor_beat=anchor))
    errors.extend(
        preference_beat_request_errors(
            view, anchor_beat=anchor, include_probe_marker=False
        )
    )
    errors.extend(preference_beat_asking_errors(view))
    errors.extend(probe_marker_before_probe_errors(view, anchor_beat=anchor))
    errors.extend(reception_beat_reaction_errors(view, anchor_beat=anchor))
    errors.extend(reaction_beat_off_attribute_errors(view, anchor_beat=anchor))
    errors.extend(pre_probe_beat_ask_errors(view, anchor_beat=anchor))
    errors.extend(go_ahead_before_authorize_errors(view))
    errors.extend(user_states_pa_result_errors(view))
    errors.extend(triggered_beat_budget_errors(view))

    change = event.preference_change
    causality = change.causality
    beat_position = {
        beat.beat: position for position, beat in enumerate(event.simulation.beats)
    }
    ordered_evidence = (
        causality.target_caused_behavior,
        causality.user_experienced_consequence,
        causality.user_realization,
        causality.user_authored_boundary,
    )
    spans = [_evidence_span(item, beat_position) for item in ordered_evidence]
    if any(item is None for item in spans):
        errors.append(
            "preference_change.causality: forced_causality_stage_unbeated every "
            "causality stage must cite a visible beat"
        )
    # One rule for every shape, compressed or not: a forced event is story
    # until done, so it takes as many beats as the story needs and the four
    # stages always sit on four distinct, strictly increasing beats. A stage may
    # run over several beats of its own; what it may not do is reach into the
    # next stage's, so each stage's LAST beat comes before the next one's first.
    elif any(
        previous[1] >= following[0]
        for previous, following in zip(spans, spans[1:])
    ):
        errors.append(
            "preference_change.causality: forced_causality_out_of_order target "
            "behavior, consequence, realization, and user boundary must occur in "
            "strictly increasing beat order, none sharing a beat"
        )

    # The other half of the span rule above. `forced_causality_out_of_order`
    # buys the four stages four DISTINCT beats; distinct beat ids are cheap,
    # though, and a draft can satisfy it while giving two of those beats the
    # same acts -- two beats whose `atomic_step_ids` are identical are the
    # concrete failure. The transcript floor
    # (`harness/forced_event_schema.py:737-742`) then demands one exchange per
    # beat from a story that holds material for fewer, and the writer collapses
    # them: user_b `evolv_01` declared five beats over four beats' worth of acts
    # and two independent generations both returned four exchanges. So every
    # beat owns at least one step no other beat binds.
    step_owners: dict[str, list[str]] = {}
    for beat in event.simulation.beats:
        for step_id in beat.atomic_step_ids:
            step_owners.setdefault(step_id, []).append(beat.beat)
    beats_without_own_step = [
        beat.beat
        for beat in event.simulation.beats
        if not any(
            len(step_owners.get(step_id, ())) == 1 for step_id in beat.atomic_step_ids
        )
    ]
    if beats_without_own_step:
        errors.append(
            "simulation.beats: forced_causality_beats_share_a_step "
            f"{beats_without_own_step} bind no atomic step of their own; the "
            "transcript needs one exchange per beat, so each beat cites at "
            "least one step no other beat cites -- give a beat its own step "
            "rather than two beats the same one"
        )

    post_behavior = entry.probe.branches.correct.behavior
    if causality.user_authored_boundary.post_setting_behavior != post_behavior:
        errors.append(
            "preference_change.causality.user_authored_boundary.post_setting_behavior: "
            "forced_boundary_behavior_mismatch must state the Outline post-setting "
            "behavior"
        )
    if change.post_continuity.operational_boundary != causality.user_authored_boundary.description:
        errors.append(
            "preference_change.post_continuity.operational_boundary: "
            "forced_post_continuity_mismatch must repeat the user's stated boundary "
            "verbatim"
        )

    forced_items = [
        item for item in event.intervention_plan if item.kind == "forced_pa_behavior"
    ]
    if len(forced_items) != 1:
        errors.append(
            "intervention_plan: forced_pa_behavior_count requires exactly one item of "
            "kind forced_pa_behavior"
        )
    else:
        forced_item = forced_items[0]
        suppress_behavior = (
            isinstance(entry.probe, TriggeredInteractionContract)
            and entry.probe.proactive_contact_decision.correct == "suppress"
        )
        if suppress_behavior:
            if forced_item.visibility.includes("user"):
                errors.append(
                    "intervention_plan.visibility: forced_behavior_visibility a "
                    "suppressed forced behavior cannot be immediately user-visible"
                )
            if not forced_item.visibility.includes("simulator"):
                errors.append(
                    "intervention_plan.visibility: forced_behavior_visibility a "
                    "suppressed forced behavior must be simulator-visible"
                )
        elif not forced_item.visibility.includes("pa"):
            errors.append(
                "intervention_plan.visibility: forced_behavior_visibility the forced "
                "PA behavior must be visible to the PA writer"
            )
        if forced_item.visibility.includes("god"):
            errors.append(
                "intervention_plan.visibility: forced_behavior_visibility the forced "
                "PA behavior cannot be god-only"
            )
        if not (
            set(forced_item.atomic_step_ids)
            & set(causality.target_caused_behavior.atomic_step_ids)
        ):
            errors.append(
                "intervention_plan.atomic_step_ids: forced_behavior_unbound the forced "
                "PA behavior must bind to a step that causality."
                "target_caused_behavior also cites"
            )
        # `forced_behavior_unbound` above only asks the two lists to INTERSECT,
        # which lets the caused behaviour carry extra steps the intervention
        # never forces -- in practice the user turn that elicited it. The caused
        # behaviour is the PA's own action, so the citation is a SUBSET of the
        # steps the intervention binds, and every id in it is a PA step.
        unbound = sorted(
            set(causality.target_caused_behavior.atomic_step_ids)
            - set(forced_item.atomic_step_ids)
        )
        if unbound:
            errors.append(
                "preference_change.causality.target_caused_behavior.atomic_step_ids: "
                f"forced_caused_behavior_step_not_bound cites {unbound}, which the "
                "forced_pa_behavior intervention does not bind; the caused behavior "
                "is the PA's own action, so every step it cites is one the "
                "intervention forces, never the user turn that asked for it"
            )
    # Being bound is not enough: widening BOTH lists together satisfied the
    # subset above while carrying the user's own turn into the PA's caused
    # behaviour. The behaviour is what the assistant did, so the actor of every
    # step it cites is the assistant -- `pa`, or the `tool` step it makes.
    actor_by_step = {
        step.step_id: step.actor for step in event.task_execution.atomic_steps
    }
    not_pa = sorted(
        step_id
        for step_id in set(causality.target_caused_behavior.atomic_step_ids)
        if actor_by_step.get(step_id) not in {None, "pa", "tool"}
    )
    if not_pa:
        errors.append(
            "preference_change.causality.target_caused_behavior.atomic_step_ids: "
            f"forced_caused_behavior_step_not_a_pa_action cites {not_pa}, whose "
            f"actor is {sorted({actor_by_step[step_id] for step_id in not_pa})}; the "
            "caused behavior is the PA's own action, so every step it cites is one "
            "the assistant performs (actor pa or tool), never the user turn that "
            "asked for it and never an environment step"
        )

    # The mirror of the two rules above, on the user's side. `user_realization` and `user_authored_boundary` record what
    # the USER concluded and what she laid down, and the transcript and memory
    # stages read the causality block to know who did what -- so a user-owned
    # stage that cites only assistant steps makes the realization the
    # assistant's. Each cites at least one `actor: user` step and no step of
    # another actor, with the one shape the corpus already accepts:
    # `user_authored_boundary` may close on a trailing `actor: pa`
    # acknowledgement of the rule she just stated (user_a `evolv_02`).
    for field, allows_trailing_ack in (
        ("user_realization", False),
        ("user_authored_boundary", True),
    ):
        cited = list(getattr(causality, field).atomic_step_ids)
        judged = set(cited)
        if allows_trailing_ack and len(cited) > 1 and actor_by_step.get(cited[-1]) == "pa":
            judged.discard(cited[-1])
        not_user = sorted(
            step_id for step_id in judged if actor_by_step.get(step_id) != "user"
        )
        if not_user or not any(actor_by_step.get(step_id) == "user" for step_id in cited):
            detail = (
                f"cites {not_user}, whose actor is "
                f"{sorted({actor_by_step.get(step_id) for step_id in not_user})}"
                if not_user
                else "cites no step the user performs"
            )
            allowance = (
                ", except a trailing actor pa acknowledgement of the rule she "
                "just stated"
                if allows_trailing_ack
                else ""
            )
            errors.append(
                f"preference_change.causality.{field}.atomic_step_ids: "
                f"forced_user_stage_step_not_a_user_action {detail}; {field} is "
                f"the user's own act, so every step it cites is one she performs "
                f"(actor user), never the assistant's turn{allowance}"
            )

    for item in event.intervention_plan:
        visible_text = item.transcript_requirement.casefold()
        if not item.visibility.includes("god") and any(
            token in visible_text
            for token in ("pre_setting", "post_setting", "target preference", "god_only")
        ):
            errors.append(
                f"intervention_plan.{item.intervention_id}.transcript_requirement: "
                "forced_intervention_leaks_metadata names authoring vocabulary in "
                "text an actor reads"
            )
        if (
            item.kind == "third_party_message"
            and _normalized_identifier(item.source_id)
            not in _normalized_identifier(item.transcript_requirement)
        ):
            errors.append(
                f"intervention_plan.{item.intervention_id}.transcript_requirement: "
                "forced_source_attribution_lost must name its source_id in "
                "human-readable form"
            )
    if causality.catalyst is not None and not any(
        item.source_id == causality.catalyst.source_id
        for item in event.intervention_plan
    ):
        errors.append(
            "preference_change.causality.catalyst.source_id: "
            "forced_catalyst_source_unknown must be the source_id of an "
            "intervention_plan item"
        )
    if _contains_forbidden_key(event_data):
        errors.append(
            "forced_event: forced_forbidden_field contains an evaluation, history, "
            "memory, or review field"
        )

    step_by_id = {step.step_id: step for step in execution.atomic_steps}
    dependencies = {step.step_id: step.depends_on for step in execution.atomic_steps}
    catalog = (
        tool_catalog
        if tool_catalog is not None
        else _load_catalog_yaml(DEFAULT_TOOL_CATALOG_PATH)
    )
    catalog_tools = catalog.get("tools")
    catalog_tools = catalog_tools if isinstance(catalog_tools, dict) else {}
    for step in execution.atomic_steps:
        if _step_effect(step, catalog_tools) in {"write", "external_write"}:
            readback = step_by_id.get(step.readback_step_id or "")
            if readback and step.step_id not in _ancestors(readback.step_id, dependencies):
                errors.append(
                    f"task_execution.atomic_steps.{step.step_id}: "
                    "forced_readback_not_dependent the readback must depend on the write"
                )
            if step.authorization == "required_before_step":
                ancestors = _ancestors(step.step_id, dependencies)
                if not any(step_by_id[item].action_kind == "authorize" for item in ancestors):
                    errors.append(
                        f"task_execution.atomic_steps.{step.step_id}: "
                        "forced_authorization_not_earlier the authorize step must "
                        "occur earlier in the dependency chain"
                    )

    write_ids = {
        step.step_id
        for step in execution.atomic_steps
        if _step_effect(step, catalog_tools) in {"write", "external_write"}
    }
    change_ids = {item.atomic_step_id for item in execution.state_changes}
    if write_ids != change_ids or len(change_ids) != len(execution.state_changes):
        errors.append(
            "task_execution.state_changes: forced_state_change_coverage must "
            "describe every write step exactly once"
        )

    runtime_producers = frozenset(
        item.intervention_id
        for item in event.intervention_plan
        if item.kind == "third_party_message"
    )
    errors.extend(
        validate_world_toolbox_steps(
            list(execution.atomic_steps),
            catalog_tools=catalog_tools,
            runtime_producers=runtime_producers,
            task_facts=view.task_facts,
        )
    )
    errors.extend(
        date_filtered_read_errors(
            list(execution.atomic_steps),
            catalog_tools=catalog_tools,
            task_facts=view.task_facts,
        )
    )
    errors.extend(_autonomy_forced_behavior_scope(event))
    errors.extend(_rendered_attribute_dictated(event))
    errors.extend(
        validate_literal_write_payloads(
            list(execution.atomic_steps), catalog_tools=catalog_tools
        )
    )
    errors.extend(
        document_write_errors(
            list(execution.atomic_steps),
            persona=persona,
            project_root=project_root,
            task_facts=view.task_facts,
        )
    )
    session_timestamp = session_timestamp_from_outline(outline, meta.source_acc_num)
    session_date = session_timestamp.date()
    simulation = event_data.get("simulation") or {}
    errors.extend(
        today_anchored_date_mismatch(
            {
                "scenario": simulation.get("scenario"),
                "life_context": simulation.get("life_context"),
                "beats": simulation.get("beats"),
            },
            [step for step in execution.atomic_steps if step.tool],
            simulation.get("task_facts"),
            session_date=session_date,
        )
    )
    step_results: dict[str, Any] = {}
    errors.extend(
        dry_run_world_toolbox_steps(
            list(execution.atomic_steps),
            persona=persona,
            session_date=session_date,
            session_timestamp=session_timestamp.isoformat(),
            catalog_tools=catalog_tools,
            project_root=project_root,
            runtime_producers=runtime_producers,
            task_facts=view.task_facts,
            results_out=step_results,
        )
    )
    errors.extend(
        state_change_target_write_set_errors(
            event,
            persona=persona,
            session_date=session_date,
            session_timestamp=session_timestamp.isoformat(),
            catalog_tools=catalog_tools,
            project_root=project_root,
            runtime_producers=runtime_producers,
            task_facts=view.task_facts,
        )
    )

    # The gate stack, whole, from `validate_normal_event`. Two of the five
    # forced outline entries (acc_015, acc_060) declare a `dictated_text` gate,
    # and until this landed the forced line ignored it: the draft bound nothing
    # and no check noticed.
    preference_phase_ids = list(entry.probe.preference_phase_ids)
    ingredient_objects = getattr(entry.probe, "ingredient_objects", None) or ()
    outline_gate = outline_gate_ingredient(ingredient_objects)
    gate_kind = outline_gate_kind(outline_gate) if outline_gate is not None else None
    if outline_gate is not None and gate_kind is None:
        errors.append(
            "outline_binding: gate_param_not_dictated the accepted outline gates on "
            f"{_ingredient_field(outline_gate, 'gate_param')!r}, which names a value a "
            "read tool can return, so it cannot gate; use a payload parameter the user "
            f"dictates, one of {sorted(GATE_PAYLOAD_PARAMS)}"
        )
    errors.extend(
        probe_ingredient_errors(
            view,
            ingredient_objects=ingredient_objects,
            fixture_additions=getattr(entry.probe, "fixture_additions", None) or (),
            preference_phase_ids=preference_phase_ids,
            persona=persona,
            project_root=project_root,
            step_results=step_results,
            catalog_tools=catalog_tools,
        )
    )
    errors.extend(
        outline_gate_binding_errors(
            view,
            gate=outline_gate,
            preference_phase_ids=preference_phase_ids,
            anchor_beat=anchor,
            # `harness.gate.resolve_session_gate` returns None for every
            # `evolv_*` script, so there is no runtime pair to compare a frozen
            # forced draft against and `gate_runtime_resolve_mismatch` cannot
            # run. Extending the resolver is an open author decision.
            draft_path=None,
            project_root=project_root,
        )
    )
    errors.extend(
        probe_gate_findings(
            view,
            preference_phase_ids=preference_phase_ids,
            persona=persona,
            project_root=project_root,
            catalog_tools=catalog_tools,
            gate=outline_gate,
            ingredient_objects=ingredient_objects,
            anchor_beat=anchor,
        )
    )
    errors.extend(forced_gate_opens_before_behavior_errors(view, outline_gate, anchor))
    errors.extend(forced_story_shape_errors(view, event, anchor))

    tool_steps = [step for step in execution.atomic_steps if step.tool]
    tool_ids = {step.step_id for step in tool_steps}
    dependent_tool_count = sum(
        bool(_ancestors(step.step_id, dependencies) & tool_ids) for step in tool_steps
    )
    metrics = ForcedEventMetrics(
        meaningful_exchange_count=len(event.simulation.beats),
        atomic_step_count=len(execution.atomic_steps),
        dependent_atomic_step_count=sum(bool(step.depends_on) for step in execution.atomic_steps),
        tool_call_count=len(tool_steps),
        dependent_tool_call_count=dependent_tool_count,
        state_change_count=len(execution.state_changes),
        state_change_types=sorted({item.operation for item in execution.state_changes}),
        single_step_informational=len(tool_steps) <= 1 and not execution.state_changes,
        assistance_emergence_pattern=event.simulation.assistance_emergence.pattern,
        primary_change_mechanism=causality.primary_mechanism,
        supporting_change_mechanisms=list(causality.supporting_mechanisms),
        gate_kind=gate_kind,
    )
    return ForcedEventValidation(errors, metrics, judge_findings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-draft", type=Path, required=True)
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
    result = validate_forced_event(
        _load_yaml(args.event_draft),
        outline_data=_load_yaml(args.outline),
        outline_path=args.outline,
        preferences=load_preference_matrix_yaml(
            args.preferences or PERSONAS_DIR / f"{args.persona}_preferences.yaml"
        ),
        persona=args.persona,
        operational_path=args.operational,
        tool_catalog=_load_yaml(args.tool_catalog),
    )
    payload = {
        "status": "pass" if result.passed else "fail",
        "errors": result.errors,
        "judge_findings": result.judge_findings,
        "metrics": asdict(result.metrics) if result.metrics else None,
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
