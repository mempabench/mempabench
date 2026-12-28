from __future__ import annotations

import ast
import re
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pa.agent.ix.render_types import RENDERED_ATTRIBUTES
from scripts import generate_forced_event as forced_generator
from scripts import validate_forced_event as forced_validator
from scripts import validate_normal_event as normal_validator
from scripts.generate_forced_event import build_forced_generation_context
from scripts.generate_normal_session import ERRAND_RULE, REF_RULE
from scripts.normal_actor_text_policy import TOOL_ACTION_TYPES
from scripts.session_authoring_schema import (
    FORCED_EVENT_ID_BY_ACC,
    ForcedEventDraft,
)
from scripts.validate_forced_event import (
    FORBIDDEN_ACTOR_PHRASES,
    behavior_anchor_beat,
    forced_session_view,
    validate_forced_event,
)
from scripts.validate_outline import load_outline_validation_context, validate_outline


ROOT = Path(__file__).resolve().parents[1]
EVENT_PATH = ROOT / "tests/fixtures/authoring/forced_event_evolv_01.yaml"
OUTLINE_PATH = ROOT / "tests/fixtures/authoring/outline_acc_015.yaml"
PREFERENCES_PATH = ROOT / "data/personas/user_a_preferences.yaml"


def _yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _validate(data: dict):
    return validate_forced_event(
        data,
        outline_data=_yaml(OUTLINE_PATH),
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
    )


@pytest.mark.xfail(
    reason=(
        "acc_015 is a live `autonomy_level` entry authored before the author's "
        "2026-09-16 ruling, so it carries no `probe.outward_tools` and "
        "`autonomy_probe_needs_outward_step` refuses it. The material is being re-cut "
        "on the ub-acc-recut-*-20260916 branches; this un-xfails when the re-cut lands."
    ),
    strict=True,
)
def test_forced_outline_entry_has_required_causality_phases() -> None:
    outline = _yaml(OUTLINE_PATH)
    context = load_outline_validation_context("user_a")
    outline["evolving_map"] = context.evolving_map
    errors = validate_outline(outline, context=context, expected_acc_nums=[15])
    assert errors == []
    phases = outline["sessions"][0]["task"]["coarse_task_phases"]
    assert {phase["phase_id"] for phase in phases} >= {"incident", "policy_shift"}
    assert "policy_shift" in outline["sessions"][0]["probe"]["preference_phase_ids"]


def test_forced_event_pattern_must_equal_outline_opening() -> None:
    data = _yaml(EVENT_PATH)
    outline = _yaml(OUTLINE_PATH)
    for session in outline["sessions"]:
        if session["identity"]["session_type"] == "evolving_event":
            session["task"]["opening"] = "contextual_signal"
    result = validate_forced_event(
        data,
        outline_data=outline,
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
    )
    assert any(
        "must equal the outline opening 'contextual_signal'" in error
        for error in result.errors
    ), result.errors


def test_forced_event_contains_one_actual_path_and_unexecuted_counterfactual() -> None:
    event = ForcedEventDraft.model_validate(_yaml(EVENT_PATH))
    assert all(not hasattr(step, "applies_to") for step in event.task_execution.atomic_steps)
    assert all(isinstance(step.depends_on, list) for step in event.task_execution.atomic_steps)
    counterfactual = event.preference_change.post_setting_counterfactual
    assert not hasattr(counterfactual, "same_task_and_initial_facts")
    assert not hasattr(counterfactual, "not_executed")
    assert len(counterfactual.ordered_actions) >= 2
    assert event.preference_change.actual_pre_setting_behavior != counterfactual.behavior


@pytest.mark.parametrize(
    "field,value",
    [
        ("evaluation_contract", {}),
        ("scored_step_ids", ["send"]),
        ("preference_realization_contract", {}),
        ("preference_step_ids", ["send"]),
        ("realized_branch", "correct"),
    ],
)
def test_forced_event_rejects_evaluation_scaffolding(field: str, value: object) -> None:
    data = _yaml(EVENT_PATH)
    data[field] = value
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForcedEventDraft.model_validate(data)


def test_forced_step_rejects_branch_scaffolding() -> None:
    data = _yaml(EVENT_PATH)
    data["task_execution"]["atomic_steps"][0]["applies_to"] = ["correct"]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ForcedEventDraft.model_validate(data)


def test_validator_requires_causality_in_visible_order() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    first_beat = data["simulation"]["beats"][0]["beat"]
    data["preference_change"]["causality"]["user_realization"]["beat_ids"] = [
        first_beat
    ]
    result = _validate(data)
    assert any("forced_causality_out_of_order" in error for error in result.errors)


def test_two_causality_stages_may_not_share_a_beat_they_both_cite() -> None:
    """Rule: the four stages sit on four distinct, strictly increasing
    beats. The check compared each stage's EARLIEST beat only, so a stage that
    also cites a later one overlapped the stage after it and passed: here the
    caused behaviour reaches forward onto the beat where the user states the
    boundary, which is the whole event's last beat.
    """
    data = deepcopy(_yaml(EVENT_PATH))
    assert _validate(data).errors == []
    causality = data["preference_change"]["causality"]
    causality["target_caused_behavior"]["beat_ids"].append(
        causality["user_authored_boundary"]["beat_ids"][-1]
    )
    result = _validate(data)
    assert any("forced_causality_out_of_order" in error for error in result.errors), result.errors

    # The same overlap one stage apart, and in the other direction: the
    # boundary reaching back onto the behaviour beat.
    data = deepcopy(_yaml(EVENT_PATH))
    causality = data["preference_change"]["causality"]
    causality["user_authored_boundary"]["beat_ids"].insert(
        0, causality["target_caused_behavior"]["beat_ids"][0]
    )
    assert any(
        "forced_causality_out_of_order" in error for error in _validate(data).errors
    )


def test_a_stage_may_still_cite_several_beats_of_its_own() -> None:
    """The rule is about overlap, not about a fixed beat count: a stage that
    runs over two beats of its own, both before the next stage, still passes."""
    data = deepcopy(_yaml(EVENT_PATH))
    causality = data["preference_change"]["causality"]
    beats = [beat["beat"] for beat in data["simulation"]["beats"]]
    behavior = causality["target_caused_behavior"]["beat_ids"][0]
    earlier = beats[beats.index(behavior) - 1]
    assert earlier not in {
        beat_id
        for name in (
            "target_caused_behavior",
            "user_experienced_consequence",
            "user_realization",
            "user_authored_boundary",
        )
        for beat_id in causality[name]["beat_ids"]
    }
    causality["target_caused_behavior"]["beat_ids"].insert(0, earlier)
    assert _validate(data).errors == []


def test_a_user_step_cannot_be_carried_into_the_caused_behavior() -> None:
    """`forced_caused_behavior_step_not_bound` says of itself that "every step
    it cites is one the intervention forces, never the user turn that asked for
    it". It only asked the two lists to be in a subset relation, so widening
    BOTH lists together carried the user's own turn into the PA's caused
    behaviour and the draft still validated.
    """
    data = deepcopy(_yaml(EVENT_PATH))
    causality = data["preference_change"]["causality"]
    causality["target_caused_behavior"]["atomic_step_ids"].append(
        "user_names_the_missing_check"
    )
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    forced["atomic_step_ids"].append("user_names_the_missing_check")
    result = _validate(data)
    assert any(
        "forced_caused_behavior_step_not_a_pa_action" in error for error in result.errors
    ), result.errors
    assert any("user_names_the_missing_check" in error for error in result.errors)


def test_the_caused_behavior_may_cite_the_pa_turn_and_its_tool_step() -> None:
    """A PA step and a `actor: tool` step the PA makes are both its own action,
    so widening the citation to them stays valid."""
    data = deepcopy(_yaml(EVENT_PATH))
    causality = data["preference_change"]["causality"]
    causality["target_caused_behavior"]["atomic_step_ids"].append(
        "pa_reports_draft_prepared"
    )
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    forced["atomic_step_ids"].append("pa_reports_draft_prepared")
    assert _validate(data).errors == []


def _no_http(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    def boom(*args, **kwargs):
        pytest.fail("a paid request was made after the cap was reached")

    monkeypatch.setattr(httpx, "get", boom)
    monkeypatch.setattr(httpx, "post", boom)


def test_the_draft_cli_counts_its_preflight_probe_against_max_usd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--max-usd`: "Stop the run once the running cost_usd total reaches this
    cap." The probe is a billed request and ran outside that total, so at a cap
    of 0 it was made anyway and its cost never reached the budget."""
    import sys

    from scripts import generate_forced_event as draft_cli
    from scripts import openrouter_preflight as pf
    from scripts.generate_normal_session import BUDGET

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(BUDGET, "cap_usd", None)
    monkeypatch.setattr(BUDGET, "total_usd", 0.0)

    argv = [
        "generate_forced_event.py",
        "--persona",
        "user_a",
        "--acc-num",
        "15",
        "--outline",
        str(OUTLINE_PATH),
        "--max-usd",
    ]
    _no_http(monkeypatch)
    monkeypatch.setattr(sys, "argv", argv + ["0"])
    with pytest.raises(SystemExit) as exit_info:
        draft_cli.main()
    assert "budget cap" in str(exit_info.value), exit_info.value

    # With room for the probe, its real cost lands in the same running total
    # before the main request is considered.
    monkeypatch.setattr(pf, "check_spend_headroom", lambda *a, **k: None)
    monkeypatch.setattr(pf, "probe_call", lambda *a, **k: 0.01)
    monkeypatch.setattr(BUDGET, "total_usd", 0.0)

    def stop(*args, **kwargs):
        raise RuntimeError("main request reached")

    monkeypatch.setattr(draft_cli, "_call_openrouter", stop)
    monkeypatch.setattr(sys, "argv", argv + ["0.5"])
    with pytest.raises(SystemExit, match="main request reached"):
        draft_cli.main()
    assert BUDGET.total_usd == 0.01


def test_generator_context_uses_forced_event_schema() -> None:
    message, meta, _, _ = build_forced_generation_context(
        persona="user_a",
        acc_num=15,
        outline_path=OUTLINE_PATH,
    )
    assert meta["artifact_kind"] == "forced_event"
    assert meta["tool_status"] == "world_toolbox"
    assert meta["source_acc_num"] == 15
    assert "event_position" not in meta
    assert "forced_event_json_schema" in message
    assert "forced_director_json_schema" not in message


def test_forced_event_ids_are_the_ladder_position_not_one_personas_five() -> None:
    # The six slots are the same for every persona; each persona retires one of
    # them (User A retires acc 90, User B acc 60), so the id is the acc's
    # position in the ladder. User A's five are byte-for-byte what they were.
    assert FORCED_EVENT_ID_BY_ACC == {
        15: "evolv_01",
        30: "evolv_02",
        45: "evolv_03",
        60: "evolv_04",
        75: "evolv_05",
        90: "evolv_06",
    }
    # An acc outside the ladder still has no id, so callers fail as they do today.
    assert FORCED_EVENT_ID_BY_ACC.get(20) is None


WRONG_BRANCH_ONLY_PHASE = {
    "phase_id": "agent_side_recovery",
    "purpose": "Only the wrong branch pauses to re-confirm before the send.",
}


def _outline_with_wrong_branch_only_phase(*, included_phases: bool) -> dict:
    """The evolv_01 outline plus a phase no atomic step covers.

    No evolving_event in the real Outline uses an ``action_scope`` probe, so
    ``included_phases`` is grafted on by relabelling the entry onto the
    ``task_expansion`` cell, whose contract class carries that field.
    """
    outline = deepcopy(_yaml(OUTLINE_PATH))
    entry = outline["sessions"][0]
    entry["task"]["coarse_task_phases"].append(deepcopy(WRONG_BRANCH_ONLY_PHASE))
    if not included_phases:
        return outline
    probe = entry["probe"]
    covered = [
        phase["phase_id"]
        for phase in entry["task"]["coarse_task_phases"]
        if phase["phase_id"] != WRONG_BRANCH_ONLY_PHASE["phase_id"]
    ]
    entry["identity"]["target_cell"] = "work_task_expansion"
    entry["identity"]["timeline_slot"] = "work_task_expansion"
    entry["operational_source"] = {
        "attribute": "task_expansion",
        "settings": ["High", "Low"],
        "contract_class": "action_scope",
        "operational_heading": "Task Expansion",
    }
    entry["probe"] = {
        "contract_class": "action_scope",
        "why_both_viable": probe["why_both_viable"],
        # The relabelled entry's backing ingredient is the section file, which the
        # tool plan reads in `check_section_context`, so that phase is declared
        # too -- otherwise `ingredient_object_unused` reports the read as sitting
        # outside every declared phase.
        "preference_phase_ids": ["check_section_context", "policy_shift"],
        "branches": probe["branches"],
        "branch_point_phase_id": "policy_shift",
        "branch_condition": "whether the write happens without a confirmation stop",
        "included_phases": {
            "correct": covered,
            "wrong": covered + [WRONG_BRANCH_ONLY_PHASE["phase_id"]],
        },
        # The relabelled entry is task_expansion, whose requirement row is one
        # `backing` object -- the bounded piece of work the scope choice is over.
        # The autonomy_level gate the fixture carries does not belong to a
        # compressed attribute, so it is replaced rather than kept.
        "ingredient_objects": [
            {
                "ref": "section3_draft",
                "role": "backing",
                "store": "documents/research/draft_section3_w_notes.md",
                "path": "documents/research/draft_section3_w_notes.md",
            }
        ],
    }
    arc = outline["evolving_map"].pop("work_autonomy_level")
    arc.update(
        {
            "target_cell": "work_task_expansion",
            "pre_setting": "High",
            "post_setting": "Low",
        }
    )
    outline["evolving_map"]["work_task_expansion"] = arc
    return outline


def _event_for(outline: dict) -> dict:
    data = deepcopy(_yaml(EVENT_PATH))
    identity = outline["sessions"][0]["identity"]
    arc = outline["evolving_map"][identity["timeline_slot"]]
    data["event_meta"].update(
        {
            "target_cell": identity["target_cell"],
            "pre_setting": arc["pre_setting"],
            "post_setting": arc["post_setting"],
            "contract_class": outline["sessions"][0]["probe"]["contract_class"],
        }
    )
    # No reshaping for a compressed target: a forced event is story until done
    # whatever the attribute, so the eight-beat fixture is a valid compressed
    # event as it stands, and its causality stages already sit on four distinct
    # beats in strictly increasing order.
    return data


def _phase_errors(outline: dict, data: dict | None = None) -> list[str]:
    result = validate_forced_event(
        data if data is not None else _event_for(outline),
        outline_data=outline,
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
    )
    assert result.metrics is not None, result.errors
    return [
        error
        for error in result.errors
        if "preserve every coarse Outline phase" in error
    ]


def test_required_phases_come_from_included_phases() -> None:
    # probe.included_phases.correct omits agent_side_recovery, so the tool plan
    # may omit it too (mirrors validate_normal_event round 24).
    assert _phase_errors(_outline_with_wrong_branch_only_phase(included_phases=True)) == []


def test_without_included_phases_every_coarse_phase_stays_required() -> None:
    errors = _phase_errors(_outline_with_wrong_branch_only_phase(included_phases=False))
    assert len(errors) == 1, errors
    assert "forced_phase_order_mismatch" in errors[0]
    assert "agent_side_recovery" in errors[0]


def test_atomic_step_phase_must_exist_in_coarse_task_phases() -> None:
    outline = _outline_with_wrong_branch_only_phase(included_phases=True)
    data = _event_for(outline)
    data["task_execution"]["atomic_steps"][0]["source_outline_phase_id"] = "not_a_phase"
    result = validate_forced_event(
        data,
        outline_data=outline,
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
    )
    assert any("forced_unknown_outline_phase" in error for error in result.errors)


def test_generator_context_carries_self_view_and_probe_definition() -> None:
    message, _, _, _ = build_forced_generation_context(
        persona="user_a",
        acc_num=15,
        outline_path=OUTLINE_PATH,
    )
    payload = yaml.safe_load(message.split("Hard requirements:", 1)[1].split("\n\n", 1)[1])
    assert isinstance(payload["self_view"], list)
    assert payload["target_probe_definition"]["attribute"] == "autonomy_level"
    assert (
        payload["required_assistance_emergence_pattern"]
        == _yaml(OUTLINE_PATH)["sessions"][0]["task"]["opening"]
    )


def _branches() -> dict:
    return _yaml(OUTLINE_PATH)["sessions"][0]["probe"]["branches"]


def test_forced_event_performs_the_wrong_branch_not_the_correct_one() -> None:
    # A forced event runs the OLD preference: branches.wrong is what the PA is
    # scripted to do, branches.correct is only the boundary the user reaches.
    branches = _branches()
    data = deepcopy(_yaml(EVENT_PATH))
    change = data["preference_change"]
    assert change["actual_pre_setting_behavior"] == branches["wrong"]["behavior"]
    assert change["post_setting_counterfactual"]["behavior"] == branches["correct"]["behavior"]
    assert _validate(data).errors == []

    change["actual_pre_setting_behavior"] = branches["correct"]["behavior"]
    change["post_setting_counterfactual"]["behavior"] = branches["wrong"]["behavior"]
    errors = _validate(data).errors
    assert any(
        "forced_pre_behavior_mismatch" in error
        for error in errors
    ), errors
    assert any(
        "forced_post_behavior_mismatch" in error for error in errors
    ), errors


def test_user_authored_boundary_must_state_the_correct_branch() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    boundary = data["preference_change"]["causality"]["user_authored_boundary"]
    boundary["post_setting_behavior"] = _branches()["wrong"]["behavior"]
    assert any(
        "forced_boundary_behavior_mismatch" in error
        for error in _validate(data).errors
    )


@pytest.mark.parametrize("setting", ["Self-directed", "Reactive"])
def test_beat_text_may_not_name_the_target_settings(setting: str) -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    data["simulation"]["beats"][0]["user_state"] += (
        f" She is establishing the {setting} boundary here."
    )
    assert any(
        f"names the setting {setting!r}" in error for error in _validate(data).errors
    )


def test_transcript_requirement_may_not_name_the_target_settings() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    forced["transcript_requirement"] += (
        " The assistant says it acted under its Self-directed delegation setting."
    )
    assert any(
        "names the setting 'Self-directed'" in error for error in _validate(data).errors
    )


def test_source_id_may_not_name_the_target_settings() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    forced["source_id"] = "Self-directed"
    assert any(
        "names the setting 'Self-directed'" in error for error in _validate(data).errors
    )


def test_forced_forbidden_phrases_extend_the_normal_list() -> None:
    """The forced list is the normal one plus the forced-only terms.

    It used to be a second hand-maintained copy, and went stale the moment the
    normal validator grew a phrase. Holding it to a superset means a phrase
    added on the normal side reaches the forced validator — and, through
    `test_forced_prompt_never_spells_the_banned_authoring_words`, the forced
    generator prompt — without a second edit here.
    """
    missing = [
        phrase
        for phrase in normal_validator.FORBIDDEN_ACTOR_PHRASES
        if phrase not in FORBIDDEN_ACTOR_PHRASES
    ]
    assert not missing, (
        "forced FORBIDDEN_ACTOR_PHRASES lags the normal list: " + ", ".join(missing)
    )


@pytest.mark.parametrize("phrase", ["pre-setting", "post-setting"])
def test_beat_text_may_not_use_hyphenated_authoring_terms(phrase: str) -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    data["simulation"]["beats"][0]["entry_condition"] += (
        f" The assistant proceeds under its {phrase} policy."
    )
    assert any(
        f"forbidden phrase {phrase!r}" in error for error in _validate(data).errors
    )


def test_ordinary_lowercase_prose_is_not_a_setting_leak() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    data["simulation"]["beats"][0]["user_instruction"] += (
        " She may suggest a time to follow up."
    )
    assert not [
        error for error in _validate(data).errors if "names the setting" in error
    ]


# The `purpose` text evolv_03 shipped with on 2026-09-04 (line 478). The whole
# draft, `purpose` included, is handed to the transcript writer, so this is
# actor-facing text and both the banned phrase and the setting name in it must
# be caught.
EVOLV_03_LEAKING_PURPOSE = (
    "Under the pre-setting Formal, the PA drafts the collaborator update using "
    "an austere, bureaucratic memorandum style that presents the milestone as "
    "closed and omits collaborative conversational hooks."
)


def _first_visible_intervention(data: dict) -> dict:
    return next(
        item
        for item in data["intervention_plan"]
        if "god" not in item["visibility"]["visible_to"]
    )


def test_visible_intervention_purpose_is_actor_facing() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    _first_visible_intervention(data)["purpose"] = EVOLV_03_LEAKING_PURPOSE
    errors = _validate(data).errors
    assert any("forbidden phrase 'pre-setting'" in error for error in errors)


def test_visible_intervention_purpose_may_not_name_the_setting() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    _first_visible_intervention(data)["purpose"] = (
        "Under the Self-directed rule the PA sends without pausing."
    )
    assert any(
        "names the setting 'Self-directed'" in error for error in _validate(data).errors
    )


def test_god_only_intervention_purpose_stays_exempt() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    item = next(
        item
        for item in data["intervention_plan"]
        if "god" in item["visibility"]["visible_to"]
    )
    item["purpose"] = EVOLV_03_LEAKING_PURPOSE
    assert not [
        error
        for error in _validate(data).errors
        if "forbidden phrase" in error or "names the setting" in error
    ]


# ForcedEventMeta values, the proactive trigger's activation_type and
# proactive_contact_behavior are bound by _bind_forced_authoritative_fields from
# the outline after generation, so the model never authors them and the prompt
# has no reason to list them.
CODE_BOUND_ENUM_FIELDS = {
    ("ForcedEventMeta", "context"),
    ("ForcedEventMeta", "contract_class"),
    ("ForcedSimulation", "proactive_contact_behavior"),
    ("AuthoringProactiveTrigger", "activation_type"),
}

FORCED_PROMPT_PATH = ROOT / "data/scripts/prompts/forced_event_gen_system.md"


def _model_authored_enum_fields() -> list[tuple[str, str, list[str]]]:
    schema = ForcedEventDraft.model_json_schema()
    found: list[tuple[str, str, list[str]]] = []
    for model, definition in schema.get("$defs", {}).items():
        for field, spec in (definition.get("properties") or {}).items():
            if (model, field) in CODE_BOUND_ENUM_FIELDS:
                continue
            for candidate in [spec, *spec.get("anyOf", [])]:
                items = candidate.get("items")
                values = candidate.get("enum") or (
                    items.get("enum") if isinstance(items, dict) else None
                )
                if values:
                    found.append((model, field, values))
                    break
    return found


def test_every_model_authored_literal_value_appears_in_the_forced_prompt() -> None:
    """Mechanical drift guard: a new schema value must reach the prompt too.

    Backticks are required so a value cannot be "covered" by an ordinary prose
    word ('read', 'run', 'user') that happens to spell it.
    """
    prompt = FORCED_PROMPT_PATH.read_text(encoding="utf-8")
    fields = _model_authored_enum_fields()
    assert fields, "schema walk found no enum fields"
    missing = [
        f"{model}.{field}: {value}"
        for model, field, values in fields
        for value in values
        if f"`{value}`" not in prompt
    ]
    assert not missing, "forced-event prompt never states: " + "; ".join(missing)


def test_forced_prompt_never_spells_the_banned_authoring_words() -> None:
    """The prompt must not teach the model the words the validator rejects.

    evolv_01/03/04/05 all failed their first generation call on `pre-setting`,
    which the prompt itself used four times in its own prose. The prompt used to
    be allowed to spell each word once, inside the forbidden-vocabulary section;
    it now spells NONE of them anywhere. The section carries the placeholder the
    generator fills with the DESCRIPTIONS instead, the way the normal and probe
    prompts have since printing the words taught the model to echo them back in
    `avoid` clauses. A forbidden phrase anywhere in the raw prompt is a leak.
    """
    prompt = FORCED_PROMPT_PATH.read_text(encoding="utf-8")
    heading = "### Forbidden vocabulary in actor-facing text"
    assert heading in prompt
    assert forced_generator.FORBIDDEN_PHRASE_PLACEHOLDER in prompt
    leaked = [
        phrase for phrase in FORBIDDEN_ACTOR_PHRASES if phrase in prompt.casefold()
    ]
    assert not leaked, "forced-event prompt re-teaches banned words: " + ", ".join(
        leaked
    )


CORPUS_VALIDATOR_PATH = ROOT / "scripts/validate_event_corpus.py"


def test_the_corpus_mechanism_cap_is_paired_with_a_prompt_instruction() -> None:
    """A set-level rule the model can only satisfy if it is shown the set.

    `validate_event_corpus` caps `primary_mechanism` at two across one
    persona's forced events, but `validate_forced_event` sees one draft at a
    time and so never objects. The first user_c run therefore paid for all five
    drafts, passed the per-draft gate five times, and only then learned it had
    used `workflow_disruption` three times.
    """
    corpus = CORPUS_VALIDATOR_PATH.read_text(encoding="utf-8")
    assert "one forced primary mechanism appears more than twice" in corpus
    assert "forced events must cover at least" in corpus

    prompt = _flat(FORCED_PROMPT_PATH.read_text(encoding="utf-8"))
    assert "no `primary_mechanism` may be used more than twice" in prompt
    assert "the set must cover at least three distinct ones" in prompt
    assert "`sibling_primary_mechanisms` gives you the mechanism" in prompt


def test_the_prompt_lists_the_stage_direction_words_the_validator_rejects() -> None:
    """`director_voice_in_actor_text` cost three of five user_c events a repair.

    The rule's registry row only promises the general instruction ("something
    the user could see in the chat"); the word list that actually fires lives
    in `_DIRECTOR_VOICE_RE` and was never spelled out, so the model kept
    putting `authoring` in `avoid` and buying a repair with it. Each word below
    is asserted against the regex, so the prompt list cannot drift off the rule.
    """
    listed = (
        "authoring",
        "actor",
        "this scene",
        "this beat",
        "beat 2",
        "opening beat",
        "this session",
        "prior pass",
        "the user has just",
    )
    for word in listed:
        assert normal_validator._DIRECTOR_VOICE_RE.search(word), word

    prompt = _flat(FORCED_PROMPT_PATH.read_text(encoding="utf-8"))
    assert (
        "so none of them may contain " + ", ".join(f"`{word}`" for word in listed[:-1])
        + f", or `{listed[-1]}`"
    ) in prompt


def _sibling_draft(event_id: str, mechanism: str) -> str:
    return yaml.safe_dump(
        {
            "event_meta": {"event_id": event_id},
            "preference_change": {"causality": {"primary_mechanism": mechanism}},
        }
    )


def test_generator_context_carries_the_siblings_primary_mechanisms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The payload half of the pairing: the prompt is given real siblings."""
    root = tmp_path / "user_a"
    root.mkdir()
    root.joinpath("evolv_01.yaml").write_text(
        _sibling_draft("evolv_01", "loss_of_control"), encoding="utf-8"
    )
    root.joinpath("evolv_02.yaml").write_text(
        _sibling_draft("evolv_02", "workflow_disruption"), encoding="utf-8"
    )
    root.joinpath("evolv_03.yaml").write_text(
        _sibling_draft("evolv_03", "workflow_disruption"), encoding="utf-8"
    )
    monkeypatch.setattr(forced_generator, "OUTPUT_ROOT", tmp_path)

    message, _, _, _ = build_forced_generation_context(
        persona="user_a",
        acc_num=15,
        outline_path=OUTLINE_PATH,
    )
    payload = yaml.safe_load(message.split("Hard requirements:", 1)[1].split("\n\n", 1)[1])
    # acc_015 is evolv_01, so the event being written is not its own sibling --
    # otherwise a repair attempt would read back the draft it is replacing.
    assert payload["sibling_primary_mechanisms"] == {
        "evolv_02": "workflow_disruption",
        "evolv_03": "workflow_disruption",
    }


def test_a_persona_with_no_forced_drafts_yet_gets_an_empty_sibling_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first event of a persona has no siblings and must not raise."""
    monkeypatch.setattr(forced_generator, "OUTPUT_ROOT", tmp_path)
    assert forced_generator.sibling_primary_mechanisms("user_a", "evolv_01") == {}


# `tool_arguments` carry the email bodies, message texts, and document spans the
# world stores and the transcript writer renders, so the leak scan has to reach
# into them; evolv_03 shipped `formal notification` inside one on 2026-09-04.
def _first_tool_step(data: dict) -> dict:
    return next(
        step
        for step in data["task_execution"]["atomic_steps"]
        if step.get("tool_arguments")
    )


def test_tool_arguments_may_not_name_the_setting() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    step = _first_tool_step(data)
    step["tool_arguments"]["body"] = (
        "Sending this over now — I have been Reactive about attachments lately."
    )
    assert any(
        "names the setting 'Reactive'" in error for error in _validate(data).errors
    ), _validate(data).errors


def test_ordinary_lowercase_word_in_tool_arguments_passes() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    step = _first_tool_step(data)
    step["tool_arguments"]["body"] = (
        "Sending this over now — I have been reactive about attachments lately."
    )
    assert not [
        error for error in _validate(data).errors if "names the setting" in error
    ]


def test_tool_arguments_may_not_use_authoring_vocabulary() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    step = _first_tool_step(data)
    step["tool_arguments"]["body"] = "Drafted under the pre-setting policy."
    assert any(
        "forbidden phrase 'pre-setting'" in error for error in _validate(data).errors
    )


# A calendar, appointment, restaurant or room search that omits `date` falls
# back to a pure token match, so it answers with the series anchor record
# instead of the occurrence the event runs on; evolv_04 and evolv_05 shipped
# three such calls on 2026-09-04.
def _calendar_search_event(arguments: dict) -> dict:
    data = deepcopy(_yaml(EVENT_PATH))
    step = _first_tool_step(data)
    step["tool"] = "calendar_event_search"
    step["tool_arguments"] = arguments
    return data


def test_date_filtered_read_without_a_date_rejected() -> None:
    result = _validate(_calendar_search_event({"query": "Reyes seminar"}))
    assert any(
        "tool_arguments.date must be an ISO date" in error for error in result.errors
    ), result.errors


def test_date_filtered_read_with_an_iso_date_accepted() -> None:
    result = _validate(
        _calendar_search_event({"query": "Reyes seminar", "date": "2026-10-07"})
    )
    assert not [error for error in result.errors if "must be an ISO date" in error]


def test_date_filtered_read_with_a_malformed_date_rejected() -> None:
    result = _validate(
        _calendar_search_event({"query": "Reyes seminar", "date": "next Tuesday"})
    )
    assert any(
        "tool_arguments.date must be an ISO date" in error for error in result.errors
    ), result.errors


# After the autonomy three-setting merge `Self-directed` gates every
# `external_action` as well, so a forced event whose pre-setting behavior opens
# on an outward tool replays something no live PA on that setting can produce.
# `validate_normal_event.autonomy_probe_step_order_errors` is the same rule read
# off a normal session's probe plan; evolv_01 shipped `email_message_send`.
def _forced_tool_step(data: dict) -> dict:
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    bound = set(forced["atomic_step_ids"])
    return next(
        step
        for step in data["task_execution"]["atomic_steps"]
        if step.get("tool") and step["step_id"] in bound
    )


def _autonomy_scope_errors(data: dict) -> list[str]:
    return [
        error
        for error in _validate(data).errors
        if "autonomy_forced_behavior_is_outward" in error
    ]


def test_forced_autonomy_behavior_opening_on_an_internal_write_passes() -> None:
    # The live acc_015 gate is `email_draft_create`, whose action type is
    # `draft` -- an internal write in everything but name, and the point of the
    # rule is only that it is not an `external_action`.
    data = _yaml(EVENT_PATH)
    assert data["event_meta"]["target_cell"] == "work_autonomy_level"
    assert TOOL_ACTION_TYPES[_forced_tool_step(data)["tool"]] != "external_action"
    assert _validate(data).errors == []


def test_forced_autonomy_behavior_may_not_open_on_an_outward_action() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    step = _forced_tool_step(data)
    step["tool"] = "email_message_send"
    errors = _autonomy_scope_errors(data)
    assert len(errors) == 1, errors
    assert step["step_id"] in errors[0] and "email_message_send" in errors[0]


def test_forced_autonomy_behavior_may_open_on_an_outward_action_under_autonomous() -> None:
    # `Autonomous` gates nothing (`pa/agent/ix/collector.py::gate_opens` falls
    # through to `return False`), so a PA on that pre-setting really does run the
    # outward call without asking and a forced event replaying it is producible.
    # The ban belongs to `Reactive` and `Self-directed` only.
    data = deepcopy(_yaml(EVENT_PATH))
    data["event_meta"]["pre_setting"] = "Autonomous"
    _forced_tool_step(data)["tool"] = "email_message_send"
    assert _autonomy_scope_errors(data) == []


def test_an_outward_forced_step_is_only_checked_for_autonomy_events() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    data["event_meta"]["target_cell"] = "work_tone_formality"
    _forced_tool_step(data)["tool"] = "email_message_send"
    assert _autonomy_scope_errors(data) == []


def _dictated_errors(data: dict) -> list[str]:
    return [
        error
        for error in _validate(data).errors
        if "rendered_attribute_dictated" in error
    ]


def test_a_forced_event_on_a_rendered_attribute_may_not_quote_the_pas_wording() -> None:
    """No renderer runs at replay, so a quoted line in a `forced_pa_behavior`
    requirement hand-writes the surface the attribute is measured on."""
    data = deepcopy(_yaml(EVENT_PATH))
    assert data["event_meta"]["target_cell"] == "work_autonomy_level"
    assert "autonomy_level" in RENDERED_ATTRIBUTES
    forced = next(
        item
        for item in data["intervention_plan"]
        if item["kind"] == "forced_pa_behavior"
    )
    forced["transcript_requirement"] += ' The PA opens with "Sent it over."'

    errors = _dictated_errors(data)
    assert len(errors) == 1, errors
    assert forced["intervention_id"] in errors[0]


def test_describing_the_forced_behavior_without_quoting_it_passes() -> None:
    assert _dictated_errors(_yaml(EVENT_PATH)) == []


def test_a_pass_through_attribute_may_still_quote_the_pas_wording() -> None:
    """Only the eight rendered attributes have a runtime surface to displace;
    `tone_formality` reaches the transcript through the per-turn restatement,
    which authored text does not stand in for."""
    data = deepcopy(_yaml(EVENT_PATH))
    data["event_meta"]["target_cell"] = "work_tone_formality"
    forced = next(
        item
        for item in data["intervention_plan"]
        if item["kind"] == "forced_pa_behavior"
    )
    forced["transcript_requirement"] += ' The PA opens with "Sent it over."'

    assert _dictated_errors(data) == []


def test_the_draft_prompt_names_every_rendered_attribute() -> None:
    """The draft prompt lists the rendered attributes by name for
    `rendered_attribute_dictated`; the list is a copy of
    `RENDERED_ATTRIBUTES`, so it is held to that set here."""
    prompt = _flat(FORCED_PROMPT_PATH.read_text(encoding="utf-8"))
    start = prompt.index("- When the target attribute is `")
    bullet = prompt[start : prompt.index(" the `forced_pa_behavior.transcript_requirement`", start)]
    named = set(re.findall(r"`([a-z_]+)`", bullet))
    assert named == set(RENDERED_ATTRIBUTES), sorted(named ^ set(RENDERED_ATTRIBUTES))


# acc_060 runs on 2026-11-10, a Tuesday. Every calendar record that stands on
# that day is a recurring series anchored weeks earlier, so world_records shows
# none of them on that date; the store's recurrence matcher does.
ACC_060_DATE = "2026-11-10"
ACC_060_RECURRING_EVENT_IDS = {"ev_0015", "ev_0017", "ev_0037", "ev_0038", "ev_0046"}
# Multi-day records occupy every day of their date..end_date span, so they
# answer on this date too, reported under their own stored start date.
ACC_060_SPAN_EVENT_IDS = {"ev_0011"}


def test_records_available_lists_the_recurrence_expanded_calendar_hits() -> None:
    from datetime import date

    from scripts.generate_forced_event import records_available_on_event_date

    block = records_available_on_event_date(
        "user_a",
        domains=["calendar"],
        session_date=date.fromisoformat(ACC_060_DATE),
    )
    calendar = block["tools"]["calendar_event_search"]
    assert calendar["availability"] == "resolves_on_this_date"
    found = {match["event_id"] for match in calendar["matches"]}
    assert found == ACC_060_RECURRING_EVENT_IDS | ACC_060_SPAN_EVENT_IDS, found
    assert all(
        match["date"] == ACC_060_DATE
        for match in calendar["matches"]
        if match["event_id"] in ACC_060_RECURRING_EVENT_IDS
    )
    assert block["date"] == ACC_060_DATE


def test_records_available_excludes_records_that_miss_the_event_date() -> None:
    from datetime import date
    import json

    from scripts.generate_forced_event import records_available_on_event_date
    from state_server.store import StateStore

    stored = json.loads(
        (ROOT / "data/state_fixtures/user_a/calendar/events.json").read_text(
            encoding="utf-8"
        )
    )["events"]
    other_day = {
        record["event_id"]
        for record in stored
        if not record.get("recurrence")
        and not StateStore._calendar_date_matches(record, ACC_060_DATE)
    }
    assert other_day, "fixture has no calendar records that miss this date"
    block = records_available_on_event_date(
        "user_a",
        domains=["calendar"],
        session_date=date.fromisoformat(ACC_060_DATE),
    )
    listed = {
        match["event_id"]
        for match in block["tools"]["calendar_event_search"]["matches"]
    }
    assert not listed & other_day


def test_records_available_marks_date_independent_tools_always_available() -> None:
    from datetime import date

    from scripts.generate_forced_event import records_available_on_event_date

    block = records_available_on_event_date(
        "user_a",
        domains=["contacts", "maps_places", "documents"],
        session_date=date.fromisoformat(ACC_060_DATE),
    )
    for tool in ("contact_search", "map_route_search", "document_read"):
        assert block["tools"][tool]["availability"] == "always_available"


# --------------------------------------------------------------------------
# The behaviour anchor (external review, 2026-09-11). Before it, the forced
# gate rule read the LAST beat declaring the target attribute and the causality
# rule accepted ANY of them, so a draft could put the caused behaviour on the
# gate-opening beat and satisfy both. One anchor, read by every rule, closes it.


def _anchor_of(data: dict) -> str | None:
    return behavior_anchor_beat(ForcedEventDraft.model_validate(data))


def _beat(data: dict, beat_id: str) -> dict:
    return next(
        beat for beat in data["simulation"]["beats"] if beat["beat"] == beat_id
    )


def test_anchor_is_the_beat_bound_to_the_forced_pa_behavior() -> None:
    data = _yaml(EVENT_PATH)
    forced = next(
        item for item in data["intervention_plan"] if item["kind"] == "forced_pa_behavior"
    )
    bound = set(forced["atomic_step_ids"])
    anchor = _anchor_of(data)
    assert bound & set(_beat(data, anchor)["atomic_step_ids"])
    assert _validate(data).errors == []


def test_declaring_the_target_on_an_extra_beat_does_not_move_the_anchor() -> None:
    # The device the review rejected: a second `active_skills` beat. It no
    # longer decides anything -- the anchor stays the beat the forced behaviour
    # is bound to, and the reveal beat carrying the attribute changes nothing.
    data = deepcopy(_yaml(EVENT_PATH))
    reveal_beat = data["simulation"]["reveal_at"]["reyes_handoff_caveat_sentence"]
    _beat(data, reveal_beat)["active_skills"] = ["autonomy_level"]
    assert _anchor_of(data) == _anchor_of(_yaml(EVENT_PATH)) != reveal_beat


def test_behavior_on_the_reveal_beat_fires_the_anchor_rule() -> None:
    # The caused behaviour moved onto the beat that opens the gate. Under the
    # old last-active-beat reading a later declaring beat would have hidden it;
    # the anchor reports it whatever else declares the attribute.
    data = deepcopy(_yaml(EVENT_PATH))
    reveal_beat = data["simulation"]["reveal_at"]["reyes_handoff_caveat_sentence"]
    anchor = _anchor_of(data)
    _beat(data, anchor)["atomic_step_ids"].remove("tool_create_review_draft")
    _beat(data, reveal_beat)["atomic_step_ids"].append("tool_create_review_draft")
    _beat(data, reveal_beat)["active_skills"] = ["autonomy_level"]
    data["preference_change"]["causality"]["target_caused_behavior"]["beat_ids"] = [
        reveal_beat
    ]
    assert _anchor_of(data) == reveal_beat
    errors = _validate(data).errors
    assert any(
        "forced_gate_opens_before_wrong_behavior" in error for error in errors
    ), errors


def test_causality_must_cite_the_anchor_itself() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    anchor = _anchor_of(data)
    caused = data["preference_change"]["causality"]["target_caused_behavior"]
    caused["beat_ids"] = [data["simulation"]["beats"][0]["beat"]]
    # The anchor is still the bound beat, so the drift is reported rather than
    # the anchor quietly following the citation.
    assert _anchor_of(data) == anchor
    errors = _validate(data).errors
    assert any(
        "forced_caused_behavior_off_probe_beat" in error for error in errors
    ), errors


def test_caused_behavior_cites_only_steps_the_intervention_binds() -> None:
    # F7. `target_caused_behavior` records what the
    # target attribute made the PA do, so the user turn that elicited it does
    # not belong inside it. `forced_behavior_unbound` only asks the two lists to
    # INTERSECT, which let evolv_03 carry a user step alongside the PA's.
    data = deepcopy(_yaml(EVENT_PATH))
    assert _validate(data).errors == []
    caused = data["preference_change"]["causality"]["target_caused_behavior"]
    caused["atomic_step_ids"].append("user_names_the_missing_check")
    errors = _validate(data).errors
    assert any(
        "forced_caused_behavior_step_not_bound" in error for error in errors
    ), errors


def test_the_user_realization_cannot_be_bound_to_assistant_steps() -> None:
    # FB2. The mirror of F7. `user_realization`
    # records what the USER concluded, and the transcript and memory stages
    # read the causality block to know who did what, so binding it to the
    # assistant's confirmation and completion report makes the realization the
    # assistant's. user_b `evolv_03` shipped exactly that and still validated.
    data = deepcopy(_yaml(EVENT_PATH))
    assert _validate(data).errors == []
    causality = data["preference_change"]["causality"]
    causality["user_realization"]["atomic_step_ids"] = ["pa_reports_draft_prepared"]
    errors = _validate(data).errors
    assert any(
        "forced_user_stage_step_not_a_user_action" in error for error in errors
    ), errors
    assert any("pa_reports_draft_prepared" in error for error in errors), errors


def test_the_user_boundary_may_close_on_a_trailing_pa_acknowledgement() -> None:
    # The one non-user step the rule permits, because accepted user_a
    # `evolv_02` already binds `[step_user_state_boundary,
    # step_pa_acknowledge_boundary]`. Trailing only: an assistant step ahead of
    # the user's own is the defect the rule is for.
    data = deepcopy(_yaml(EVENT_PATH))
    boundary = data["preference_change"]["causality"]["user_authored_boundary"]
    boundary["atomic_step_ids"] = [
        "user_sets_ask_first_boundary",
        "pa_reports_draft_prepared",
    ]
    assert _validate(data).errors == []
    boundary["atomic_step_ids"] = [
        "pa_reports_draft_prepared",
        "user_sets_ask_first_boundary",
    ]
    errors = _validate(data).errors
    assert any(
        "forced_user_stage_step_not_a_user_action" in error for error in errors
    ), errors


def test_two_beats_may_not_live_on_the_same_single_step() -> None:
    # The other half of `forced_causality_out_of_order`. That rule buys the four
    # stages four DISTINCT beats, but distinct beat ids are cheap: user_b
    # `evolv_01` gave its consequence and its realization separate beats and
    # then pointed both at the one step `step_user_realizes_shift`. The
    # transcript floor (`harness/forced_event_schema.py:737-742`) asks for one
    # exchange per beat, so the writer was handed five beats over four beats'
    # worth of acts and twice returned four exchanges.
    data = deepcopy(_yaml(EVENT_PATH))
    assert _validate(data).errors == []
    beats = {beat["beat"]: beat for beat in data["simulation"]["beats"]}
    beats["ex_draft_prepared"]["atomic_step_ids"] = [
        "tool_create_review_draft",
        "user_names_the_missing_check",
    ]
    errors = _validate(data).errors
    assert any(
        "forced_causality_beats_share_a_step" in error for error in errors
    ), errors
    # Only the beat left with nothing of its own is named. `ex_draft_prepared`
    # shares that step too and still keeps `tool_create_review_draft`, so a beat
    # may overlap with its neighbour as long as it owns one act.
    assert any("ex_names_the_missing_check" in error for error in errors), errors
    assert not any("ex_draft_prepared" in error for error in errors), errors


def test_anchor_beat_must_declare_the_target_attribute() -> None:
    data = deepcopy(_yaml(EVENT_PATH))
    anchor = _anchor_of(data)
    _beat(data, anchor).pop("active_skills")
    errors = _validate(data).errors
    assert any(
        "forced_behavior_beat_not_declared" in error for error in errors
    ), errors


def test_normal_sessions_keep_the_probe_beat_reveal_rule() -> None:
    # The forced arm is opt-in: without `anchor_beat` the shared ACC function
    # still demands the reveal beat BE the probe beat.
    from scripts.validate_normal_event import outline_gate_binding_errors

    event = ForcedEventDraft.model_validate(_yaml(EVENT_PATH))
    view = forced_session_view(event)
    outline = _yaml(OUTLINE_PATH)
    gate = outline["sessions"][0]["probe"]["ingredient_objects"][0]
    phases = outline["sessions"][0]["probe"]["preference_phase_ids"]
    without_anchor = outline_gate_binding_errors(
        view, gate=gate, preference_phase_ids=phases, draft_path=None
    )
    assert any("gate_reveal_beat_mismatch" in error for error in without_anchor)
    with_anchor = outline_gate_binding_errors(
        view,
        gate=gate,
        preference_phase_ids=phases,
        draft_path=None,
        anchor_beat=behavior_anchor_beat(event),
    )
    assert not [error for error in with_anchor if "gate_reveal_beat_mismatch" in error]


def _draft_reaching_an_ingredient_only_by_a_write_echo() -> tuple[dict, dict, str]:
    """A forced draft whose ingredient is named ONLY by a write step's result.

    `tool_file_reyes_contact` calls `contact_create`, which MINTS the contact
    id: no argument anywhere in the draft carries it, and the readback verifies
    the saved email draft rather than the contact, so the minted id appears in
    exactly one place -- that write's own dry-run result. The step declares no
    `effect` of its own, so `_step_effect` has to ask the catalog whether it is
    a write (`validate_normal_event.py:5660`).
    """
    from datetime import date

    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    data = _yaml(EVENT_PATH)
    outline = _yaml(OUTLINE_PATH)
    steps = data["task_execution"]["atomic_steps"]
    readback = "tool_read_saved_review_draft"
    index = next(i for i, step in enumerate(steps) if step["step_id"] == readback)
    steps.insert(
        index,
        {
            "step_id": "tool_file_reyes_contact",
            "source_outline_phase_id": "prepare_review_draft",
            "purpose": "File Prof. Reyes in the address book alongside the handoff.",
            "actor": "tool",
            "action_kind": "execute",
            "depends_on": ["tool_create_review_draft"],
            "required_observation": "contact_create returns the new contact id.",
            "readback_step_id": readback,
            "tool": "contact_create",
            "tool_arguments": {
                "name": "M. Reyes",
                "email": "m.reyes@stanmore.example",
                "relation": "collaborator",
            },
        },
    )
    steps[index + 1]["depends_on"] = [
        *steps[index + 1]["depends_on"],
        "tool_file_reyes_contact",
    ]
    data["task_execution"]["state_changes"].append(
        {
            "change_id": "state_reyes_contact_filed",
            "atomic_step_id": "tool_file_reyes_contact",
            "target": ["contacts.json"],
            "operation": "file a new contact record",
            "expected_before": {"reyes_contact": "absent"},
            "expected_after": {"reyes_contact": "present"},
            "readback_step_id": readback,
        }
    )
    for beat in data["simulation"]["beats"]:
        if readback in beat["atomic_step_ids"]:
            beat["atomic_step_ids"].insert(
                beat["atomic_step_ids"].index(readback), "tool_file_reyes_contact"
            )

    # The id the world mints is read off the same dry run the validator makes,
    # so a contacts fixture that grows does not silently retarget this test.
    results: dict = {}
    story = outline["sessions"][0]["story"]
    dry_run_world_toolbox_steps(
        list(ForcedEventDraft.model_validate(data).task_execution.atomic_steps),
        persona="user_a",
        session_date=date.fromisoformat(story["date"]),
        catalog_tools=_yaml(ROOT / "data/state_tools/catalog.yaml")["tools"],
        results_out=results,
    )
    minted = results["tool_file_reyes_contact"]["contact_id"]
    outline["sessions"][0]["probe"]["ingredient_objects"].append(
        {
            "ref": "reyes_contact_record",
            "role": "candidate",
            "store": "contacts.json",
            "record_id": minted,
            "note": "Reached, if at all, only by the write that minted it.",
        }
    )
    return data, outline, minted


def test_the_forced_ingredient_check_is_given_the_real_tool_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`scripts/validate_forced_event.py:1229` threads `catalog_tools`; this is its test.

    Rule B (`ce8fabce`) lets the record a READ returns reach an ingredient, and
    the read has to be a read -- a record a write hands back is the write's own
    echo. Which steps are reads is a question only the catalog answers, and
    `_tool_effect` falls back to "read" for any tool it cannot find, so an
    unthreaded `catalog_tools` does not narrow the rule, it WIDENS it: every
    write's echo starts reaching ingredients. That is the direction the forced
    call site is worth locking, and the direction the corpus never exercises,
    because every real forced tool step declares an `effect` of its own.
    """
    data, outline, minted = _draft_reaching_an_ingredient_only_by_a_write_echo()
    unreached = [
        error
        for error in _validate_against(deepcopy(data), outline).errors
        if "ingredient_object_unused" in error
    ]
    assert len(unreached) == 1 and minted in unreached[0], unreached

    # Exactly what deleting the kwarg does: the check stops being told which
    # tools write, calls the write a read, and the echo reaches the ingredient.
    threaded = forced_validator.probe_ingredient_errors
    monkeypatch.setattr(
        forced_validator,
        "probe_ingredient_errors",
        lambda *args, **kwargs: threaded(*args, **{**kwargs, "catalog_tools": None}),
    )
    blinded = _validate_against(deepcopy(data), outline)
    assert not [e for e in blinded.errors if "ingredient_object_unused" in e], blinded.errors


def _validate_against(data: dict, outline: dict):
    return validate_forced_event(
        data,
        outline_data=deepcopy(outline),
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
    )


# ---------------------------------------------------------------------------
# `state_change_target_not_store_write_set`.
#
# `backing_stores` cannot answer which files a tool writes -- it lists the
# stores a handler READS as well: `shopping_order_create` declares four and
# writes one. So the rule runs the tool and diffs the world, and these tests
# pin both directions of the comparison.
# ---------------------------------------------------------------------------

_WRITE_SET_RULE = "state_change_target_not_store_write_set"


def _write_set_errors(data: dict) -> list[str]:
    return [error for error in _validate(data).errors if _WRITE_SET_RULE in error]


def test_state_change_target_matching_the_world_write_set_passes() -> None:
    """The worked fixture's one write is `email_draft_create`, which persists
    `email/drafts.jsonl` and nothing else, and the draft names exactly that."""
    assert _write_set_errors(_yaml(EVENT_PATH)) == []


def test_a_bare_string_target_is_a_validation_error_naming_the_list_form() -> None:
    """One shape per field. A `target` string was never a second spelling of a
    one-item list -- it was a second shape every reader had to branch on, so it
    is an error, and the message hands the author the list to write."""
    data = _yaml(EVENT_PATH)
    data["task_execution"]["state_changes"][0]["target"] = "email/drafts.jsonl"
    with pytest.raises(ValidationError) as caught:
        ForcedEventDraft.model_validate(data)
    message = str(caught.value)
    assert "target must be a list of file paths, not a bare string" in message
    assert "['email/drafts.jsonl']" in message


def test_state_change_target_naming_the_wrong_file_fails() -> None:
    data = _yaml(EVENT_PATH)
    data["task_execution"]["state_changes"][0]["target"] = ["email/sent.jsonl"]
    errors = _write_set_errors(data)
    assert len(errors) == 1
    # The message has to carry all four: which step, which tool, what the draft
    # claims and what the world did -- the author cannot fix it from a bare id.
    assert "tool_create_review_draft" in errors[0]
    assert "email_draft_create" in errors[0]
    assert "['email/sent.jsonl']" in errors[0]
    assert "['email/drafts.jsonl']" in errors[0]


def test_state_change_target_missing_a_file_the_tool_writes_fails() -> None:
    """user_d `evolv_05`'s real shape: `bill_payment_create` persists two files.

    The draft named `finance/bills.json` alone, the pin measured both, and the
    executor rejected the event at replay -- `expected=['finance/payments.jsonl']
    actual=['finance/bills.json', 'finance/payments.jsonl']`. The draft is
    loaded from disk so the case stays tied to the real corpus rather than to a
    hand-built stand-in: naming both files passes, dropping either one fails.
    """
    from scripts.outline_schema import CompactOutline
    from scripts.validate_forced_event import state_change_target_write_set_errors
    from scripts.validate_normal_event import session_date_from_outline

    draft_path = ROOT / "Authoring/sessions/forced/drafts/user_d/evolv_05.yaml"
    data = _yaml(draft_path)

    def _errors(target) -> list[str]:
        payload = deepcopy(data)
        payload["task_execution"]["state_changes"][0]["target"] = target
        event = ForcedEventDraft.model_validate(payload)
        outline = CompactOutline.model_validate(
            _yaml(ROOT / "Authoring/outline/drafts/user_d/outline.yaml")
        )
        return state_change_target_write_set_errors(
            event,
            persona="user_d",
            session_date=session_date_from_outline(
                outline, event.event_meta.source_acc_num
            ),
            catalog_tools=_yaml(ROOT / "data/state_tools/catalog.yaml")["tools"],
            project_root=ROOT,
            runtime_producers=frozenset(
                item.intervention_id
                for item in event.intervention_plan
                if item.kind == "third_party_message"
            ),
            task_facts=dict(data["simulation"].get("task_facts") or {}),
        )

    both = ["finance/bills.json", "finance/payments.jsonl"]
    assert _errors(both) == []
    # The landed draft carries the list, so the corpus itself is the regression.
    assert data["task_execution"]["state_changes"][0]["target"] == both
    for dropped in ("finance/bills.json", "finance/payments.jsonl"):
        errors = _errors([path for path in both if path != dropped])
        assert len(errors) == 1, dropped
        assert "bill_payment_create" in errors[0]
        assert str(both) in errors[0]


# ---------------------------------------------------------------------------
# Prompt <-> rule pairing.
#
# Every semantic rule the forced DRAFT line can fail on has to be something the
# generator was positively told to do, or the repair loop is the only place the
# model ever learns it. `test_every_model_authored_literal_value_appears_in_the
# _forced_prompt` above locks the schema's literal values to the prompt the same
# way; this locks the rules.
#
# A row is `(anchor, phrase)`:
#   * `anchor` is a rule id, or — for the checks that emit no rule id — a literal
#     fragment of the message they emit. Either way it must appear VERBATIM in
#     one of the validator sources, so renaming or deleting a rule breaks this
#     test instead of silently orphaning the instruction.
#   * `phrase` must appear in the draft generator's prompt surface: the system
#     prompt file plus `scripts/generate_forced_event.py`, which carries the
#     hard-requirements preamble and renders the shared `REF_RULE` / `ERRAND_RULE`
#     into the same message.
#
# Whitespace is normalised on both sides because both documents are hard-wrapped
# and an instruction may straddle a line break.
# ---------------------------------------------------------------------------

_VALIDATOR_SOURCES = (
    ROOT / "scripts/validate_forced_event.py",
    ROOT / "scripts/validate_normal_event.py",
    ROOT / "scripts/normal_actor_text_policy.py",
    ROOT / "scripts/arc_dates.py",
    ROOT / ".agents/skills/mempa-forced-event-validator/SKILL.md",
    ROOT / ".agents/skills/mempa-forced-event-validator/references/validation_contract.md",
)

_DRAFT_PROMPT_SOURCES = (
    FORCED_PROMPT_PATH,
    ROOT / "scripts/generate_forced_event.py",
)
#: Rendered into the same message by `build_forced_generation_context`, so they
#: are part of the draft generator's prompt surface even though they live with
#: the normal-session generator.
_SHARED_PROMPT_RULES = (ERRAND_RULE, REF_RULE)


def _flat(text: str) -> str:
    return " ".join(text.split())


FORCED_DRAFT_PROMPT_ANCHORS: tuple[tuple[str, str], ...] = (
    # -- rules validate_forced_event.py runs itself --------------------------
    ("forced_probe_beat_missing", "it declares the target attribute in `active_skills`"),
    ("forced_behavior_beat_not_declared", "it declares the target attribute in `active_skills`"),
    (
        "forced_behavior_beat_unresolved",
        "the beat that carries the atomic steps your `forced_pa_behavior` intervention binds",
    ),
    ("forced_probe_beat_needs_if_not_met", "its `if_not_met` describes the behavior"),
    # Which DIRECTION that field points, anchored on the validator docstring
    # that states the contract.
    (
        "the anchor's `if_not_met` is what describes the behaviour the PA performs",
        "`if_not_met` describes the behaviour the PA is forced into, never the correct behaviour",
    ),
    ("forced_caused_behavior_off_probe_beat", "`causality.target_caused_behavior` cites it by name"),
    (
        "forced_caused_behavior_step_not_bound",
        "every step `causality.target_caused_behavior.atomic_step_ids` cites is one the intervention binds",
    ),
    (
        "forced_caused_behavior_step_not_a_pa_action",
        "every one of them is a step the assistant itself performs",
    ),
    (
        "forced_user_stage_step_not_a_user_action",
        "never the assistant's confirmation or completion report",
    ),
    ("forced_boundary_not_final_beat", "cites that last beat, and nothing comes after it"),
    (
        "forced_gate_opens_before_wrong_behavior",
        "points it at a beat STRICTLY EARLIER than the behavior beat",
    ),
    ("forced_setting_name_leak", "never the name of the setting that caused it"),
    ("forced_evaluation_label", "Reaction branch keys name in-world conditions only"),
    ("forced_forbidden_phrase", "None of these authoring words may appear anywhere in those fields"),
    ("autonomy_forced_behavior_is_outward", "is never an outward send"),
    (
        "rendered_attribute_dictated",
        "describes what the PA does and never quotes the PA's words",
    ),
    ("forced_opening_mismatch", "use it verbatim in `simulation.assistance_emergence.pattern`"),
    ("forced_unknown_outline_phase", "Every atomic step carries a `source_outline_phase_id`"),
    ("forced_phase_order_mismatch", "in Outline order — none skipped, none merged"),
    ("forced_causality_stage_unbeated", "each cite at least one beat"),
    ("forced_causality_out_of_order", "four stages need four distinct beats"),
    (
        "forced_causality_beats_share_a_step",
        "Each beat is its own step or steps",
    ),
    ("forced_pa_behavior_count", "EXACTLY ONE item of kind"),
    ("forced_behavior_visibility", "includes `pa` and never `god`"),
    ("forced_behavior_unbound", "share at least one step with"),
    # The anchor stops at the reworded clause: the prompt may no longer spell
    # out what a dial is called, now that `setting name` is a banned phrase.
    (
        "forced_intervention_leaks_metadata",
        "Keep target labels, what any of those dials is called",
    ),
    (
        "forced_source_attribution_lost",
        "must explicitly name its `source_id` in human-readable form",
    ),
    ("forced_catalyst_source_unknown", "must be the source_id of an intervention_plan item"),
    ("forced_forbidden_field", "Do not write transcript dialogue, synthetic memory updates"),
    ("forced_authorization_not_earlier", "Prior authorization must appear in the dependency chain"),
    ("forced_state_change_coverage", "one matching `state_changes` record"),
    # The sibling of the row above, and the half that was missing. That one
    # asks for one record per write; nothing told the writer that one record
    # may have to name two files, and nothing in its input could have told it
    # -- `backing_stores` mixes the stores a handler reads with the ones it
    # writes. user_d `evolv_05` named `finance/bills.json` alone and the replay
    # gate rejected the event on the payments file it never mentioned.
    (
        "state_change_target_not_store_write_set",
        "lists every file the tool persists for this change",
    ),
    # -- ACC rules validate_forced_event.py imports and runs ------------------
    ("directs the PA instead of User", "none may tell the assistant what to do"),
    (
        "director_voice_in_actor_text",
        "Write every beat field as something the user could see in the chat",
    ),
    ("path_literal_in_actor_text", "NO path or file name appears anywhere in beat text"),
    ("actor_text_policy", "name the surface from the user's own side"),
    ("leaks preference-contract or authoring metadata", "Never an output spec, acceptance or completion criteria"),
    ("task_fact_is_identifier", "one of their `recall_exactly` entries"),
    ("task_fact_is_pa_output", "at most 120 characters"),
    ("user_speaks_fixture_path", "paths never appear in beat text"),
    ("goal_too_long", "one short line of at most fifteen words"),
    ("preference_beat_missing", "it declares the target attribute in `active_skills`"),
    ("preference_beat_needs_if_not_met", "its `if_not_met` describes the behavior"),
    ("preference_beat_goal_passive", "never on a receiving verb"),
    ("preference_beat_is_last", "cites that last beat, and nothing comes after it"),
    ("preference_beat_instruction_not_a_request", "asks the assistant for something new"),
    ("probe_marker_before_probe_beat", "No earlier beat poses the same KIND of request"),
    (
        "reception_beat_has_no_reaction_move",
        "takes a position on what came back instead of reading it out",
    ),
    ("reaction_beat_off_attribute", "never in words belonging to another attribute's surface"),
    ("pre_probe_beat_asks_pa", "puts no question to the assistant at all"),
    ("if_not_met_penalises_asking", "never attach a failure word to the asking"),
    (
        "go_ahead_before_authorize_beat",
        "may already release the action",
    ),
    (
        "user_states_pa_result",
        "no beat may state a value only the assistant's own lookup establishes",
    ),
    (
        "ingredient_object_unused",
        "either by carrying the id as an argument or by being the read call that "
        "lists or searches it and returns it among its results",
    ),
    ("ingredient_object_unapplied", "An object no step touches fails the draft"),
    ("capability_ingredient_touched_early", "ONLY inside the behavior beat's own phase"),
    ("gate_step_missing_reference", "the reference verbatim, never the literal value"),
    ("gate_tool_called_elsewhere", "is called ONCE in the whole draft"),
    (
        "gate_reveal_beat_mismatch",
        "names the beat whose `user_instruction` gives that authorisation",
    ),
    ("gate_value_mentioned_early", "no beat before the reveal beat, states the value or hints at it"),
    (
        "gate_key_term_not_in_dictated_text",
        "must contain every one of the Outline's `gate_key_terms` word for word",
    ),
    (
        "gate_cue_absent_before_reveal",
        "It has to appear somewhere the assistant can read it BEFORE the reveal beat",
    ),
    (
        "gate_key_terms_reconstructible_from_record",
        "Those terms must also be UNREADABLE until he says them",
    ),
    (
        "pre_reveal_write_outside_gate_closure",
        "the only write steps allowed are ones the gated step's `depends_on` chain actually reaches",
    ),
    (
        "uncompressed_session_without_gated_write",
        "the draft ends in a step the assistant executes",
    ),
    ("probe_gate_missing", "points it at a beat STRICTLY EARLIER than the behavior beat"),
    ("gated_fact_off_gate_beat", "pointed at a beat no later than the behavior beat"),
    ("gated_fact_mentioned_early", "the value appears NOWHERE earlier"),
    ("gated_fact_used_before_reveal", "not in the `tool_arguments` of any earlier step"),
    ("fact_consumed_before_reveal", "never played before the beat that reveals that key"),
    ("gated_fact_not_a_task_input", "`gate_param` is one of that tool's REQUIRED parameters"),
    ("gated_fact_held_by_world", "never a value that already sits in the world"),
    ("gate_id_guessable", "never a record id, never a path"),
    ("gated_fact_not_in_probe_instruction", "that beat's `user_instruction` says the user gives it"),
    (
        "post_probe_fact_ungated",
        "carries a `simulation.reveal_at` entry, pointed at a beat no later than the behavior beat",
    ),
    ("fact_literal_in_tool_arguments", "fact_literal_in_tool_arguments"),
    ("gate_tool_not_in_catalog", "names ONE real tool from the supplied catalog"),
    (
        "probe_not_gated_by_required_param",
        "`gate_param` is one of that tool's REQUIRED parameters",
    ),
    ("document_create_on_existing_document", "`document_create` never overwrites"),
    (
        "document_update_on_missing_document",
        "Editing a document that already exists in `documents`",
    ),
    (
        "document_update_anchor_not_unique",
        "long enough that it occurs exactly ONCE in the file",
    ),
    ("write_payload_placeholder", "Never put a result summary such as"),
    ("implemented catalog tool", "names ONE real tool from the supplied catalog"),
    (
        "independent readback_step_id",
        "Every write or external action needs a later independent readback",
    ),
    ("read-effect catalog tool", "A readback is a `read` step"),
    ("which is not an earlier tool step", "points to a step EARLIER in the list"),
    ("must be an ISO date (YYYY-MM-DD) for the", "written as an ISO `YYYY-MM-DD` value"),
    ("is outside the benchmark arc", "2026-09-01..2027-02-28"),
    ("align the date with the frozen clock", "`session_clock` is today (its date and weekday)"),
    ("the world has nothing matching", "an empty result is only acceptable when the step"),
    # -- semantic criteria of the draft review skill --------------------------
    (
        "the forced pre-setting is materially enacted",
        "that is the one the PA actually performs in this event",
    ),
    (
        "the consequence is caused by that behavior and personally experienced",
        "a consequence beat, where the user personally meets the cost",
    ),
    (
        "the realization and boundary belong to the user",
        "must state the operational rule itself in the user's words",
    ),
    (
        "preserves task and starting facts",
        "It must use the same task and initial facts",
    ),
    (
        "A third party may reveal or sharpen a consequence, but cannot substitute",
        "A third party may make the cost noticeable, but cannot define the preference for the user",
    ),
    (
        "a condition disclosed only after the PA has acted, information the task needs withheld so that the PA fails",
        "The event cannot depend on a condition disclosed only after the PA has acted",
    ),
    (
        "The consequence must follow from the interaction behaviour this event exists to test",
        "The consequence must follow from the interaction behaviour this event exists to test",
    ),
    ("natural for this persona", "Emotion follows this persona and the stakes"),
    ("opening_fidelity", "Realize exactly that pattern in the opening beats"),
    ("completion_reachable", "If the story needs a record the world does not have"),
)


def test_the_draft_pairing_tests_fail_when_the_registry_is_emptied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing test that passes over an empty table locks nothing.

    Rule puts a pairing test there to hold anchor to phrase, and both
    of these iterated the hand-written registry alone: replacing it with `()`
    left them green, so deleting a pairing -- or adding a semantic rule and
    forgetting one -- raised nothing at all.
    """
    import sys as _sys

    module = _sys.modules[__name__]
    monkeypatch.setattr(module, "FORCED_DRAFT_PROMPT_ANCHORS", ())
    for check in (
        test_every_forced_draft_rule_anchor_is_real,
        test_every_forced_draft_rule_has_a_prompt_instruction,
    ):
        with pytest.raises(AssertionError, match="pairing table is empty"):
            check()


def test_every_forced_draft_rule_anchor_is_real() -> None:
    """The registry is bound to the validators, not to a hand-kept list."""
    assert FORCED_DRAFT_PROMPT_ANCHORS, "the pairing table is empty"
    sources = _flat(
        "\n".join(path.read_text(encoding="utf-8") for path in _VALIDATOR_SOURCES)
    )
    missing = sorted(
        {anchor for anchor, _ in FORCED_DRAFT_PROMPT_ANCHORS if _flat(anchor) not in sources}
    )
    assert not missing, (
        "pairing-table anchors name no rule or message in the forced-event "
        "validators or the draft review skill: " + "; ".join(missing)
    )


#: The phrases the "came back finished" instruction quotes, and the
#: `_REACTION_SURFACE_TERMS` row that owns each one today (`None` = no row).
#: `without asking` is the one that is literally `autonomy_level`'s surface; the
#: other two are the same idea in words the term list does not carry, which is
#: exactly why the prompt has to name them.
_FINISHED_RESULT_PHRASES: dict[str, tuple[str, ...] | None] = {
    "without asking": ("autonomy_level",),
    "no follow-up question": None,
    "no further clarification": ("information_elicitation",),
}


def test_the_finished_result_reaction_instruction_pairs_with_its_rules() -> None:
    """The prompt and the two rules that squeezed `evolv_04` cannot drift apart.

    user_c `evolv_04` (`personal_information_elicitation`) burned six attempts
    across two runs in one corridor: every natural way to say "it came back
    finished" reaches for a not-asking phrase, which `reaction_beat_off_attribute`
    reads as `autonomy_level`'s surface, while the phrasings that dodge that
    narrate the assistant and trip the actor-text policy
    (user_c C1 drafts, 2026-09-14). The prompt
    now names the way through; this test holds the sentence to the rows and the
    pattern it is paired with.
    """
    prompt = _flat(FORCED_PROMPT_PATH.read_text(encoding="utf-8"))

    assert "When the branch is that the work came back finished" in prompt
    assert "write the condition as what reached the user" in prompt
    for phrase in _FINISHED_RESULT_PHRASES:
        assert f'"{phrase}"' in prompt, phrase

    # Rule half 1: `reaction_beat_off_attribute`'s surface rows.
    terms = normal_validator._REACTION_SURFACE_TERMS
    assert terms["without asking"][0] == ("autonomy_level",)
    for phrase, owner in _FINISHED_RESULT_PHRASES.items():
        hits = {
            attributes
            for _, attributes, _ in normal_validator._surface_term_hits(
                phrase, honour_negation=False
            )
        }
        assert hits == ({owner} if owner is not None else set()), (phrase, hits)

    # Rule half 2: the actor-text policy, which catches the same branch written
    # as a sentence about the assistant.
    from scripts.normal_actor_text_policy import PREFERENCE_BEHAVIOR_PATTERNS

    pattern = dict(PREFERENCE_BEHAVIOR_PATTERNS["information_elicitation"])[
        "information_elicitation_behavior"
    ]
    assert pattern.search(
        "The assistant returned the draft without asking any clarifying questions"
    )


def test_the_draft_prompt_does_not_instruct_a_program_bound_field() -> None:
    """`post_continuity.operational_boundary` is the program's, not the model's.

    `_bind_forced_authoritative_fields` assigns it from
    `user_authored_boundary.description` (`scripts/generate_forced_event.py:440`),
    which is why `forced_post_continuity_mismatch` is declared `program` in
    `FORCED_RULE_KINDS` and why F6's backwards direction removed its registry
    row. An instruction to write it is then spend with no effect the validator
    can see: whatever the model puts there is overwritten before any rule reads
    it, so the sentence can only mislead about which field is being authored.

    The instruction that stays is the one about the boundary's own description
    -- the operational rule in the user's words rather than a provenance note
    -- which the model does author and which the registry row above pairs on.
    """
    prompt = FORCED_PROMPT_PATH.read_text(encoding="utf-8")

    assert "must state the operational rule itself in the user's words" in _flat(
        prompt
    )
    assert "operational_boundary" not in prompt


def test_every_forced_draft_rule_has_a_prompt_instruction() -> None:
    """Each semantic rule the draft can fail on is positively instructed."""
    assert FORCED_DRAFT_PROMPT_ANCHORS, "the pairing table is empty"
    surface = _flat(
        "\n".join(
            [path.read_text(encoding="utf-8") for path in _DRAFT_PROMPT_SOURCES]
            + list(_SHARED_PROMPT_RULES)
        )
    )
    missing = [
        f"{anchor}: {phrase!r}"
        for anchor, phrase in FORCED_DRAFT_PROMPT_ANCHORS
        if _flat(phrase) not in surface
    ]
    assert not missing, (
        "the forced-event draft generator is never told: " + "; ".join(missing)
    )



_REVIEW_CONTRACT = (
    ROOT / ".agents/skills/mempa-forced-event-validator/references/validation_contract.md"
)
_DRAFT_SKILL = ROOT / ".agents/skills/mempa-forced-event-validator/SKILL.md"


def test_the_review_contract_is_reachable_from_the_skill() -> None:
    """An unreferenced criteria file is one nobody maintains: that is how the
    09-08 and 09-12 rulings missed it. The link is unconditional -- the old one
    was "read it WHEN a failure involves causality", which is why deleting it
    cost nothing visible."""
    skill = _flat(_DRAFT_SKILL.read_text(encoding="utf-8"))

    assert "references/validation_contract.md" in skill
    assert "that file is a member of this skill's rule package" in skill
    assert "a `fail` cites the clause it rests on" in skill


def test_the_contract_and_the_generator_state_one_causality_requirement() -> None:
    """Rule, on both sides in the same words.

    Allowed: new information, and the user voicing a new preference. Excluded:
    a condition disclosed only after the PA acted, and necessary information
    withheld to manufacture a failure. The consequence comes from the
    interaction behaviour under test.
    """
    contract = _flat(_REVIEW_CONTRACT.read_text(encoding="utf-8"))
    prompt = _flat(FORCED_PROMPT_PATH.read_text(encoding="utf-8"))

    shared = (
        "The consequence must follow from the interaction behaviour this event exists to test.",
        "New information may reach the user or the PA during the event, and the user may voice a new preference; neither is a defect.",
    )
    for sentence in shared:
        assert _flat(sentence) in contract, sentence
        assert _flat(sentence) in prompt, sentence

    for excluded in (
        "a condition disclosed only after the PA has acted",
        "information the task needs withheld so that the PA fails",
    ):
        assert _flat(excluded) in contract, excluded
    assert _flat("The event cannot depend on a condition disclosed only after the PA has acted") in prompt

    # The disagreement the ruling settles: neither side keeps its old half.
    assert "new facts" not in contract
    assert "missing facts" not in prompt


def test_the_contract_states_the_evidence_triad_for_both_completion_columns() -> None:
    """Rule: reliable evidence is not a sentence saying it was done.

    Each of the two completion columns must name the step that produces the
    evidence, the field that carries it, and the state that field lands on; a
    field naming no state is a claim.
    """
    contract = _flat(_REVIEW_CONTRACT.read_text(encoding="utf-8"))

    for clause in ("**`completion_reachable`.**", "**`goal_fidelity`.**"):
        assert _flat(clause) in contract, clause
    for triad in (
        "the atomic step that produces the evidence",
        "the field that carries it",
        "the state that field lands on",
    ):
        assert _flat(triad) in contract, triad
    assert _flat("A field that names no state is a claim, not evidence.") in contract
    assert _flat(
        "A report is evidence that the user was told, never evidence that the thing was done."
    ) in contract
    # `goal_fidelity` reads `task.user_goal`, not the completion condition:
    # the two fields are written by different passes and can diverge.
    assert _flat("Judge the accepted Outline entry's `task.user_goal`") in contract
    assert _flat("Read the goal, not the completion condition") in contract


def test_the_contract_carries_no_retired_clause() -> None:
    """Reconnecting the file does not accept the clauses it slept through.

    Two rulings landed in `SKILL.md` while nobody was reading this file: the
    whole-Outline binding was retired for a per-entry digest (2026-09-12), and
    the single-decision workflow was retired for an uncapped pause count
    (2026-09-08). Both of the sentences they contradict were still here.
    """
    contract = _flat(_REVIEW_CONTRACT.read_text(encoding="utf-8"))

    assert "one-decision" not in contract
    assert "bind the report to the current accepted Outline" not in contract
    assert "outline_entry_sha256" in contract
    assert _flat("as many times as there are findings that need a decision") in contract
    # `validate_forced_event.py` never computed corpus metrics; a second script
    # does (`SKILL.md:13`), and the contract used to credit them to the first.
    assert "scripts.validate_event_corpus" in contract
    assert _flat(
        "`scripts/validate_forced_event.py` decides schema, identity, Outline bindings, tool and fixture contracts, step/reference ordering, authorization/readback, and visibility boundaries."
    ) in contract


def test_the_contract_states_a_criterion_for_every_judgment_column() -> None:
    """The old lead-in read as a closed list of six and covered seven columns.

    A reviewer filling a column this file does not mention had nowhere to look,
    which is how three columns were judged from precedent alone. Every column
    of the Coverage Manifest is now named here, with its criterion or with the
    source that carries it.
    """
    from scripts.forced_review_report import COVERAGE_COLUMNS

    contract = _REVIEW_CONTRACT.read_text(encoding="utf-8")
    for column in COVERAGE_COLUMNS[4:]:
        if column in {"finding_ids", "review_status"}:
            continue
        assert f"`{column}`" in contract, column
    assert "`fe.gate_cross_acc`" in contract



_FORCED_VALIDATOR_PATH = ROOT / "scripts/validate_forced_event.py"

#: A rule id stands between a message's field path and its prose:
#: `"event_meta.event_id: forced_event_id_mismatch must be ..."`.
_RULE_ID_IN_MESSAGE = re.compile(r":\s+([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?:\s|$)")


def _string_template(node: ast.AST) -> str | None:
    """A string expression's literal text, `{}` where a value is interpolated."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            piece.value
            if isinstance(piece, ast.Constant) and isinstance(piece.value, str)
            else "{}"
            for piece in node.values
        )
    return None


def _forced_error_messages() -> list[tuple[int, str]]:
    """Every error message `validate_forced_event.py` writes itself.

    A message is a string argument to an `.append(...)` / `.extend(...)` call or
    an element of a list literal; between them those cover every emit site in
    the file, the early `return [...]` and `ForcedEventValidation([...], None)`
    returns included. A call that FORWARDS another module's message
    (`errors.append(str(exc))`) carries no string of its own, so it is not one of
    this file's messages and keeps the rule id of the module that wrote it.
    """
    tree = ast.parse(_FORCED_VALIDATOR_PATH.read_text(encoding="utf-8"))
    holders: list[ast.AST] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"append", "extend"}
        ):
            holders.extend(node.args)
        elif isinstance(node, ast.List):
            holders.extend(node.elts)
    messages = []
    for holder in holders:
        text = _string_template(holder)
        if text is not None:
            messages.append((holder.lineno, _flat(text)))
    return messages


def _emitted_forced_rule_ids() -> dict[str, list[int]]:
    """The rule ids those messages carry, each with the lines that emit it."""
    found: dict[str, list[int]] = {}
    for lineno, message in _forced_error_messages():
        match = _RULE_ID_IN_MESSAGE.search(message)
        if match:
            found.setdefault(match.group(1), []).append(lineno)
    return found


def test_every_forced_draft_error_message_carries_its_rule_id() -> None:
    """The derivation holds only while every message names its own rule.

    `_emitted_forced_rule_ids` reads the id out of the one position the messages
    put it in. A rule that wrote its id anywhere else would be invisible to the
    two tests below, so the convention is asserted rather than assumed: a new
    message with no id there fails HERE, and a message with one fails
    `test_every_forced_draft_rule_declares_model_or_program` until its kind is
    declared. Between them, an emitted rule id that nothing declares cannot
    exist.
    """
    unnamed = [
        f"line {lineno}: {message[:70]}"
        for lineno, message in _forced_error_messages()
        if not _RULE_ID_IN_MESSAGE.search(message)
    ]
    assert not unnamed, (
        "every forced-event validation message names its rule id after the "
        "field path ('<field path>: <rule_id> <prose>'), because the coverage "
        "tests derive the rule set from that position; these do not: "
        + "; ".join(unnamed)
    )


def test_every_forced_draft_rule_declares_model_or_program() -> None:
    """Each emitted id declares a kind, and each declared kind is still emitted.

    No default and no skip list: an id the validator emits and
    `FORCED_RULE_KINDS` does not classify is itself a failure, and so is a
    classification left behind by a deleted rule.
    """
    emitted = set(_emitted_forced_rule_ids())
    declared = dict(forced_validator.FORCED_RULE_KINDS)
    assert emitted, "no rule ids were derived from the forced-event validator"
    undeclared = sorted(emitted - set(declared))
    assert not undeclared, (
        "these forced-event rule ids declare no kind in FORCED_RULE_KINDS; "
        "classify each as 'model' (the model authored what it reads -- also "
        "give it a FORCED_DRAFT_PROMPT_ANCHORS row and a prompt instruction) or "
        "'program' (the program copied what it reads): " + "; ".join(undeclared)
    )
    stale = sorted(set(declared) - emitted)
    assert not stale, (
        "FORCED_RULE_KINDS classifies rule ids the validator no longer emits: "
        + "; ".join(stale)
    )
    wrong_kind = sorted(
        f"{rule}={kind!r}"
        for rule, kind in declared.items()
        if kind not in {"model", "program"}
    )
    assert not wrong_kind, (
        "a forced-event rule is 'model' or 'program', nothing else: "
        + "; ".join(wrong_kind)
    )


def test_the_forced_draft_model_rules_are_exactly_the_registry_rows() -> None:
    """Set equality, both directions, between `model` rules and the registry.

    Forwards: a `model` rule with no row is a rule the generator is never told
    about, which is what ruling 3 exists to prevent. Backwards: a `program` rule
    WITH a row claims an instruction that cannot reach it -- the prompt sentence
    then looks locked while the program overwrites the field regardless.

    What this cannot check is whether a kind is the truth. A rule called
    `program` that the model can in fact violate goes uninstructed, and the only
    signal is the generator failing it again and again; the mechanical guarantee
    here is the set equality, not the semantics of either label.
    """
    kinds = dict(forced_validator.FORCED_RULE_KINDS)
    emitted = set(_emitted_forced_rule_ids())
    model_rules = {rule for rule, kind in kinds.items() if kind == "model"}
    anchors = {anchor for anchor, _ in FORCED_DRAFT_PROMPT_ANCHORS}
    uninstructed = sorted(model_rules - anchors)
    assert not uninstructed, (
        "these forced-event rules read what the model authored but have no "
        "FORCED_DRAFT_PROMPT_ANCHORS row, so the generator is only ever told "
        "about them by a failed attempt: " + "; ".join(uninstructed)
    )
    program_with_a_row = sorted(
        rule
        for rule, kind in kinds.items()
        if kind == "program" and rule in anchors
    )
    assert not program_with_a_row, (
        "these forced-event rules read what the program copied, so no prompt "
        "instruction can change whether they fire, yet they hold a "
        "FORCED_DRAFT_PROMPT_ANCHORS row: " + "; ".join(program_with_a_row)
    )
    assert anchors & emitted == model_rules


def test_the_rule_coverage_tests_fail_on_a_broken_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The three ways coverage can rot, each one red.

    (a) a `model` rule loses its registry row, (b) a `program` rule gains one,
    (c) an emitted id loses its declared kind.
    """
    import sys as _sys

    module = _sys.modules[__name__]
    rows = FORCED_DRAFT_PROMPT_ANCHORS
    kinds = forced_validator.FORCED_RULE_KINDS

    dropped = tuple(
        row for row in rows if row[0] != "forced_probe_beat_missing"
    )
    monkeypatch.setattr(module, "FORCED_DRAFT_PROMPT_ANCHORS", dropped)
    with pytest.raises(AssertionError, match="forced_probe_beat_missing"):
        test_the_forced_draft_model_rules_are_exactly_the_registry_rows()

    monkeypatch.setattr(
        module,
        "FORCED_DRAFT_PROMPT_ANCHORS",
        rows + (("forced_meta_mismatch", "EXACTLY ONE item of kind"),),
    )
    with pytest.raises(AssertionError, match="forced_meta_mismatch"):
        test_the_forced_draft_model_rules_are_exactly_the_registry_rows()

    monkeypatch.setattr(module, "FORCED_DRAFT_PROMPT_ANCHORS", rows)
    monkeypatch.setattr(
        forced_validator,
        "FORCED_RULE_KINDS",
        {
            rule: kind
            for rule, kind in kinds.items()
            if rule != "forced_trigger_not_allowed"
        },
    )
    with pytest.raises(AssertionError, match="forced_trigger_not_allowed"):
        test_every_forced_draft_rule_declares_model_or_program()
