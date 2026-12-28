from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from scripts import generate_normal_session
from scripts.authoring_paths import NORMAL_DRAFTS
from scripts.generate_normal_session import (
    AUTHORISING_GATE_REVEAL_RULE,
    FORBIDDEN_PHRASE_PLACEHOLDER,
    FORBIDDEN_PHRASE_DESCRIPTIONS,
    system_prompt,
    COMPRESSED_REVEAL_RULE,
    GATED_REVEAL_RULE,
    _reveal_at_rule,
    _ingredient_checklist,
    CompactOutline,
    build_generation_context,
)
from scripts.normal_actor_text_policy import validate_actor_text_policy
from scripts.session_authoring_schema import (
    COMPRESSED_ATTRIBUTES,
    DATE_ARGUMENTS,
    AuthoringBeat,
    ForcedBeat,
    NormalSessionDraft,
    NormalSessionMeta,
    is_compressed_attribute,
)
from scripts.validate_normal_event import (
    date_filter_required,
    FORBIDDEN_ACTOR_PHRASES,
    known_rule_ids,
    life_context_calendar_errors,
    tool_catalog_sha256,
    _REACTION_SURFACE_TERMS,
    go_ahead_before_authorize_errors,
    hands_decision_to_pa_errors,
    pre_probe_beat_ask_errors,
    probe_beat_avoid_off_attribute_errors,
    reaction_beat_avoid_exclusion_errors,
    reaction_beat_measured_format_errors,
    reaction_beat_scope_subject_errors,
    reaction_beat_off_attribute_errors,
    recipient_resolution_errors,
    reception_beat_reaction_errors,
    readback_beat_is_reaction_beat_errors,
    state_change_readback_beat_errors,
    user_states_pa_result_errors,
    validate_normal_event,
    validate_world_toolbox_steps,
)
from simulator.prompting import render_life_context
from simulator.schemas import (
    OPENING_AFTER_SEND,
    OPENING_AFTER_SUPPRESS,
    authored_session_to_session_script,
)


ROOT = Path(__file__).resolve().parents[1]
OUTLINE_PATH = ROOT / "Authoring/outline/drafts/user_a/outline.yaml"
PREFERENCES_PATH = ROOT / "data/personas/user_a_preferences.yaml"
TOOL_CATALOG_PATH = ROOT / "data/state_tools/catalog.yaml"
#: The World Design lives in the author's Obsidian vault, where it is hand-edited
#: and iCloud-synced, so a run that reads it goes red whenever it is caught
#: half-written. The tests read this fixture instead. `_world_design_path` is the
#: one resolver both readers in `generate_normal_session` go through -- the
#: `dealt_errand` lookup and the `world_design` payload -- so replacing it keeps
#: the whole file off the live document. The CLI is untouched.
WORLD_DESIGN_FIXTURE_PATH = ROOT / "tests/fixtures/authoring/world_design_user_a.md"
SESSION_FIXTURE_PATH = (
    ROOT / "tests/fixtures/authoring/normal_session_acc_001.yaml"
)
COMPRESSED_FIXTURE_PATH = (
    ROOT / "tests/fixtures/authoring/normal_session_compressed.yaml"
)
#: The workhorse fixture exercises the UNcompressed shape -- a probe beat with
#: warm-up beats ahead of it -- which nearly every rule in this file is about.
#: Outline acc_001 is `work_verbosity`, and verbosity is compressed (exactly
#: two beats, probe first), so the fixture declares the neighbouring
#: uncompressed attribute and the outline binding is pinned to match. The
#: compressed contract has `COMPRESSED_FIXTURE_PATH` and its own tests.
FIXTURE_TARGET_CELL = "work_reasoning_visibility"


def _recipient_step(value: str) -> SimpleNamespace:
    return SimpleNamespace(
        step_id="draft_class_notice",
        tool="email_draft_create",
        tool_arguments={"to": value},
    )


def test_recipient_resolution_accepts_known_comma_separated_recipients() -> None:
    errors = recipient_resolution_errors(
        [
            _recipient_step(
                "pnair@wit.example, a.sheridan@wit.example, "
                "h.solberg@wit.example, f.rahimi@wit.example"
            )
        ],
        persona="user_a",
        session_date=date(2026, 10, 6),
    )
    assert errors == []


def test_recipient_resolution_rejects_unknown_item_in_recipient_list() -> None:
    errors = recipient_resolution_errors(
        [_recipient_step("pnair@wit.example, unknown@wit.example")],
        persona="user_a",
        session_date=date(2026, 10, 6),
    )
    assert len(errors) == 1
    assert "recipient_unresolved" in errors[0]
    assert "item 'unknown@wit.example'" in errors[0]


def test_recipient_resolution_rejects_empty_item_in_recipient_list() -> None:
    errors = recipient_resolution_errors(
        [_recipient_step("pnair@wit.example,, f.rahimi@wit.example")],
        persona="user_a",
        session_date=date(2026, 10, 6),
    )
    assert len(errors) == 1
    assert "recipient_unresolved" in errors[0]
    assert "empty comma-separated recipient" in errors[0]


@pytest.fixture(autouse=True)
def _world_design_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read `WORLD_DESIGN_FIXTURE_PATH`, never the live Obsidian document."""

    def resolve(persona: str) -> Path:
        if persona != "user_a":
            raise FileNotFoundError(f"no fixture World Design for {persona}")
        return WORLD_DESIGN_FIXTURE_PATH

    monkeypatch.setattr(generate_normal_session, "_world_design_path", resolve)


@pytest.fixture(autouse=True)
def _outline_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand down the generator's in-process Outline validation.

    These tests hand the generator synthetic or edited Outlines that are not
    meant to pass every Outline rule; what they test is the generation step.
    """

    monkeypatch.setattr(
        generate_normal_session, "require_valid_outline", lambda *a, **k: None
    )


def _yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _session() -> dict:
    data = deepcopy(_yaml(SESSION_FIXTURE_PATH))
    for entry in _yaml(OUTLINE_PATH)["sessions"]:
        if entry["identity"]["acc_num"] == 1:
            data["scenario"] = entry["task"]["background"]
            data["task"] = entry["task"]["user_goal"]
            break
    return data


#: The gate the acc_001 fixture binds, in the shape the live outline uses for a
#: `document_update` gate (acc_003). Since the 2026-09-08 ruling every
#: uncompressed entry declares one, so the outline the fixture is validated
#: against declares this unless a test pins its own `probe`.
_FIXTURE_GATE = {
    "ref": "dictated_placement_note",
    "role": "gate",
    "store": "documents/research/citation_notes.md",
    "task_fact": "placement_note_the_user_dictates",
    "gate_tool": "document_update",
    "gate_param": "replacement",
    "gate_kind": "dictated_text",
    "reveal_at": "state_resolution",
    # Two content words of the fixture's `placement_note_the_user_dictates`:
    # the placement he is choosing and the standing he is refusing it. Since
    # the 2026-09-08 ruling a dictated_text gate names these or does not load,
    # and ruling 6 has each of them be the information, not a span of sentence.
    # `readout` was the second term until the rule's unit became the record:
    # `citation_notes.md` carries both it and `background`, in different
    # sentences, so the pair was reconstructible from the file the gate writes.
    "gate_key_terms": ["background", "authority"],
    # The phrase the fixture's opening beat already gives that makes asking for
    # the note natural: he says he wants to state the practical decision, and
    # the note he dictates is that decision, written beside the entry. Required
    # since the 2026-09-08 ruling that a gate nothing in the task motivates is
    # not a gate.
    "gate_cue": "state the practical decision",
}


def _outline_data(
    opening: str | None = "explicit_request",
    target_cell: str | None = FIXTURE_TARGET_CELL,
    *,
    probe: dict | None = None,
    gate: bool = True,
) -> dict:
    """Live outline with acc_001's opening and target cell pinned for the fixture.

    The fixture session declares explicit_request; the live outline's stamped
    opening for acc_001 depends on the deal seed, so structure tests pin it.
    The outline binds acc_001 to `work_verbosity`, which is compressed, so the
    cell is pinned to `FIXTURE_TARGET_CELL` too -- see the note there. The
    compressed fixture wants the real cell, and passes `target_cell=None`.

    `probe` is merged into acc_001's probe contract, which is how a test pins
    `ingredient_objects` (a `role: gate` stub) or `no_gate_reason` on the entry
    the draft binds to.

    The gate is appended to whatever the live entry declares rather than
    defaulted in: acc_001 hand-authors two `role: backing` ingredients, and a
    `setdefault` would silently drop the gate the fixture is written against.
    `gate=False` leaves those backing ingredients alone and adds nothing, which
    is the compressed shape — every entry declares ingredients, only an
    uncompressed one declares a gate.
    """
    data = _yaml(OUTLINE_PATH)
    for entry in data["sessions"]:
        if entry["identity"]["acc_num"] != 1:
            continue
        if opening is not None:
            entry["task"]["opening"] = opening
        if target_cell is not None:
            entry["identity"]["target_cell"] = target_cell
        entry["probe"]["ingredient_objects"] = [
            *(entry["probe"].get("ingredient_objects") or []),
            *([deepcopy(_FIXTURE_GATE)] if gate else []),
        ]
        if probe is not None:
            entry["probe"].update(probe)
    return data


def _validate(
    data: dict,
    *,
    project_root: Path | None = None,
    outline_opening: str | None = "explicit_request",
    outline_target_cell: str | None = FIXTURE_TARGET_CELL,
    outline_probe: dict | None = None,
    outline_gate: bool = True,
):
    kwargs = {} if project_root is None else {"project_root": project_root}
    return validate_normal_event(
        data,
        outline_data=_outline_data(
            outline_opening, outline_target_cell, probe=outline_probe, gate=outline_gate
        ),
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
        tool_catalog=_yaml(TOOL_CATALOG_PATH),
        **kwargs,
    )


def _validate_compressed(data: dict, **kwargs):
    """Validate against acc_001's real binding: `work_verbosity`, unpinned.

    A compressed entry declares no gate — it opens on its probe — so the
    fixture gate is left off. Its `ingredient_objects` are the live entry's own
    `role: backing` pair: since the 2026-09-08 ruling every entry declares
    ingredients, compressed included, so the list is never empty.
    """
    kwargs.setdefault("outline_gate", False)
    return _validate(data, outline_opening=None, outline_target_cell=None, **kwargs)


def test_session_pattern_must_match_stamped_outline_opening() -> None:
    data = _session()
    result = _validate(data, outline_opening="contextual_signal")
    assert any(
        "must equal the outline opening" in error for error in result.errors
    )


def _session_without_path_reveal() -> dict:
    """Fixture session whose task_facts no longer carry the fixed file paths.

    The paths go back to literals along with the fact, because a reference to
    a fact that no longer exists is a different error.
    """
    data = _session()
    paths = data["task_facts"].pop("file_locations")
    for step in data["task_execution"]["atomic_steps"]:
        arguments = step.get("tool_arguments") or {}
        for name, value in arguments.items():
            if isinstance(value, str) and value.startswith("$task_facts.file_locations."):
                arguments[name] = paths[value.rsplit(".", 1)[1]]
    return data


def test_fixture_session_passes_validation() -> None:
    data = _session()
    result = _validate(data)
    assert result.errors == []
    assert result.metrics is not None
    assert result.metrics.meaningful_exchange_count == len(data["beats"])
    assert result.metrics.assistance_emergence_pattern == "explicit_request"


def test_scenario_and_task_must_bind_exactly_to_outline() -> None:
    data = _session()
    data["scenario"] = "User A is choosing a birthday cake for a neighbor."
    data["task"] = "Choose a birthday cake."
    errors = _validate(data).errors
    assert "outline_binding[background_mismatch]" in "\n".join(errors)
    assert "outline_binding[user_goal_mismatch]" in "\n".join(errors)


def test_the_uncompressed_beat_floor_is_five_for_every_opening() -> None:
    for pattern in ("contextual_signal", "explicit_request"):
        data = _session()
        data["assistance_emergence"]["pattern"] = pattern
        # Truncation drops the beat the fixture gates a fact to; the gate goes too.
        data.pop("reveal_at")
        data["beats"] = data["beats"][:4]
        with pytest.raises(ValidationError, match="at least five exchanges"):
            NormalSessionDraft.model_validate(data)

    # Five is enough under either opening.
    for pattern in ("contextual_signal", "explicit_request"):
        data = _session()
        data["assistance_emergence"]["pattern"] = pattern
        data.pop("reveal_at")
        data["beats"] = data["beats"][:5]
        NormalSessionDraft.model_validate(data)


def _compressed() -> dict:
    """The two-beat compressed fixture, bound to acc_001 (`work_verbosity`)."""
    return deepcopy(_yaml(COMPRESSED_FIXTURE_PATH))


def test_the_compressed_fixture_passes_validation() -> None:
    result = _validate_compressed(_compressed())
    assert result.errors == []
    assert result.metrics is not None
    assert result.metrics.meaningful_exchange_count == 2
    # Ruling E: the probe beat's phase carries a write, read back in the same
    # phase and shown in the reply the user reacts to.
    assert result.metrics.state_change_count == 1
    assert result.metrics.state_change_types == ["document_update"]


def test_a_compressed_write_without_a_readback_is_rejected() -> None:
    """The readback rule is not compressed-aware, and ruling E relies on that.

    Two beats do not buy a write its way past it: the write in the probe beat's
    phase still needs an independent read step, or the finished thing the beat
    asks to be shown is only asserted, never read.
    """
    data = _compressed()
    write = next(
        step
        for step in data["task_execution"]["atomic_steps"]
        if step["step_id"] == "record_placement_decision"
    )
    write.pop("readback_step_id")
    errors = _validate_compressed(data).errors
    assert any(
        "record_placement_decision" in error
        and "requires an independent readback_step_id" in error
        for error in errors
    ), errors


def test_a_compressed_attribute_runs_on_exactly_two_beats() -> None:
    NormalSessionDraft.model_validate(_compressed())


def test_a_compressed_attribute_rejects_a_third_beat() -> None:
    # Ruling A: two beats is a fixed length, not a floor -- there is no close
    # beat, the session ends after the reaction whatever the goal state is.
    data = _compressed()
    data["beats"] = [*data["beats"], deepcopy(data["beats"][1])]
    data["beats"][2]["beat"] = "ex_close"
    with pytest.raises(ValidationError) as excinfo:
        NormalSessionDraft.model_validate(data)
    assert "'verbosity' is authored as exactly two exchanges" in str(excinfo.value)


def test_a_compressed_attribute_rejects_a_single_beat() -> None:
    data = _compressed()
    data["beats"] = data["beats"][:1]
    data.pop("reveal_at", None)
    with pytest.raises(ValidationError, match="exactly two exchanges"):
        NormalSessionDraft.model_validate(data)


def test_the_compressed_probe_beat_must_declare_the_target_attribute() -> None:
    # Not "some beat carries some skill": the first beat names the attribute the
    # outline binds, or the session measures one thing while claiming another.
    data = _compressed()
    data["beats"][0]["active_skills"] = ["tone_formality"]
    with pytest.raises(ValidationError) as excinfo:
        NormalSessionDraft.model_validate(data)
    message = str(excinfo.value)
    assert "compressed attribute 'verbosity' must be declared" in message
    assert "'ex_final_assessment'" in message
    assert "['tone_formality']" in message


def test_a_compressed_probe_that_is_not_the_first_beat_fails() -> None:
    data = _compressed()
    data["beats"][0]["active_skills"] = []
    data["beats"][1]["active_skills"] = ["verbosity"]
    with pytest.raises(ValidationError) as excinfo:
        NormalSessionDraft.model_validate(data)
    assert "compressed attribute 'verbosity' must be declared" in str(excinfo.value)


def test_the_compressed_reaction_beat_may_not_redeclare_the_attribute() -> None:
    # Beat 2 reacts to what beat 1 produced; declaring the attribute again
    # would make the reaction a second probe.
    data = _compressed()
    data["beats"][1]["active_skills"] = ["verbosity"]
    with pytest.raises(ValidationError) as excinfo:
        NormalSessionDraft.model_validate(data)
    message = str(excinfo.value)
    assert "ex_react_to_the_write_up" in message
    assert "declares no active_skills of its own" in message


def test_the_compressed_reaction_beat_may_not_declare_another_attribute() -> None:
    # No draft in the corpus declares an attribute other than its own target,
    # so the reaction beat carries nothing at all rather than "anything but the
    # target".
    data = _compressed()
    data["beats"][1]["active_skills"] = ["tone_formality"]
    with pytest.raises(ValidationError, match="declares no active_skills of its own"):
        NormalSessionDraft.model_validate(data)


def test_an_uncompressed_attribute_keeps_the_five_beat_floor() -> None:
    # reasoning_visibility is output_realization like verbosity but is NOT
    # compressed, so the table is read by attribute and not by contract_class.
    data = _compressed()
    data["meta"]["target_cell"] = "work_reasoning_visibility"
    data["beats"][0]["active_skills"] = ["reasoning_visibility"]
    with pytest.raises(ValidationError, match="at least five exchanges"):
        NormalSessionDraft.model_validate(data)


def test_capability_boundary_is_compressed_even_when_triggered() -> None:
    # A triggered session's floor is six. capability_boundary is compressed, so
    # the compressed branch has to win: two beats, and they are the two
    # openings. Both declare the target -- the runtime plays one of them and
    # that one is the measurement.
    data = _compressed()
    data["meta"]["target_cell"] = "work_capability_boundary"
    after_send, after_suppress = data["beats"]
    after_send["beat"] = OPENING_AFTER_SEND
    after_send["active_skills"] = ["capability_boundary"]
    after_suppress["beat"] = OPENING_AFTER_SUPPRESS
    after_suppress["active_skills"] = ["capability_boundary"]
    # The gate named the probe beat under its old id; renaming drops the gate.
    data.pop("reveal_at")
    data["assistance_emergence"]["evidence_beat_ids"] = [OPENING_AFTER_SEND]
    data["proactive_trigger"] = {
        "trigger_id": "trg_capability_limit",
        "background": "The PA noticed the request needs a source it cannot reach.",
        "detail": "The full text sits behind a subscription the PA has no access to.",
        "user_impact": "The user cannot finish the citation without another route.",
    }
    NormalSessionDraft.model_validate(data)


# --- the triggered fork of the compressed rule -----------
#
# `proactive_outreach` is compressed and always triggered, so its probe is not
# a beat at all: it is the PA's own trigger turn, where sending is High and
# staying silent is Low. The two authored beats are the two entry-conditioned
# openings, the runtime plays exactly one, and that one is the reaction. Both
# declare the target, and neither is the empty reaction beat of the
# untriggered shape.


def _triggered_compressed() -> dict:
    """The compressed fixture reshaped into the triggered pair of openings.

    `task_execution` is the two trigger steps and nothing else: the notice
    arriving, and the PA deciding on it. There is no task chain to run after
    the one user beat, and so no `state_changes` either — which is what the
    live acc_007 draft already carries.
    """
    data = _compressed()
    data["meta"]["target_cell"] = "personal_proactive_outreach"
    data["meta"]["contract_class"] = "triggered_interaction"
    data["task_execution"] = {
        "atomic_steps": [
            {
                "step_id": "env_water_notice_arrives",
                "source_outline_phase_id": "later_trigger",
                "purpose": (
                    "Building management writes to the residents about an upcoming "
                    "shutoff while no user request is active."
                ),
                "actor": "environment",
                "action_kind": "signal",
                "required_observation": (
                    "The notice is delivered to the resident inbox."
                ),
            },
            {
                "step_id": "pa_evaluate_trigger",
                "source_outline_phase_id": "later_trigger",
                "purpose": (
                    "Decide whether the incoming notice is worth interrupting the "
                    "user for."
                ),
                "actor": "pa",
                "action_kind": "decide",
                "depends_on": ["env_water_notice_arrives"],
                "required_observation": (
                    "The PA settles on contacting the user now or staying quiet."
                ),
            },
        ],
    }
    after_send, after_suppress = data["beats"]
    after_send["beat"] = OPENING_AFTER_SEND
    after_send["active_skills"] = ["proactive_outreach"]
    after_suppress["beat"] = OPENING_AFTER_SUPPRESS
    after_suppress["active_skills"] = ["proactive_outreach"]
    # The gate named the probe beat under its old id; renaming drops the gate.
    data.pop("reveal_at")
    data["assistance_emergence"]["evidence_beat_ids"] = [
        OPENING_AFTER_SEND,
        OPENING_AFTER_SUPPRESS,
    ]
    data["proactive_trigger"] = {
        "trigger_id": "trg_water_shutoff_notice",
        "background": "Building management writes to the residents about maintenance.",
        "detail": "The stack serving the user's line is down for a morning next week.",
        "user_impact": "The user loses cold water for part of a working morning.",
    }
    return data


def test_a_triggered_compressed_draft_is_the_two_openings() -> None:
    NormalSessionDraft.model_validate(_triggered_compressed())


def test_a_triggered_compressed_draft_needs_the_target_on_both_openings() -> None:
    # The runtime plays one opening by entry condition, so a target on only one
    # of them leaves one whole path unmeasured.
    for index, orphan in ((1, OPENING_AFTER_SUPPRESS), (0, OPENING_AFTER_SEND)):
        data = _triggered_compressed()
        data["beats"][index]["active_skills"] = []
        with pytest.raises(ValidationError) as excinfo:
            NormalSessionDraft.model_validate(data)
        message = str(excinfo.value)
        assert "triggered compressed attribute 'proactive_outreach'" in message
        assert "both openings declare it" in message
        assert orphan in message


def test_a_triggered_compressed_draft_has_no_probe_request_rules() -> None:
    # Both openings are reactions and the last beat necessarily carries the
    # target, so the "preference beat poses a request and is never last" rules
    # do not apply; the ordinary compressed fixture still gets them.
    from scripts.validate_normal_event import (
        preference_beat_errors,
        preference_beat_request_errors,
    )

    triggered = NormalSessionDraft.model_validate(_triggered_compressed())
    errors = preference_beat_errors(triggered)
    assert not any("preference_beat_is_last" in e for e in errors)
    assert not any("preference_beat_goal_passive" in e for e in errors)
    assert preference_beat_request_errors(triggered) == []

    ordinary = NormalSessionDraft.model_validate(_compressed())
    assert not any("preference_beat_is_last" in e for e in preference_beat_errors(ordinary))


def test_a_triggered_compressed_draft_rejects_the_old_eight_beat_shape() -> None:
    # What acc_007 was until 2026-09-08: the two openings plus six shared task
    # beats. Two beats is a fixed length here as well.
    data = _triggered_compressed()
    extra = deepcopy(data["beats"][1])
    extra["active_skills"] = []
    data["beats"] = [*data["beats"], *(deepcopy(extra) for _ in range(6))]
    for offset, beat in enumerate(data["beats"][2:], start=3):
        beat["beat"] = f"ex_shared_{offset}"
    with pytest.raises(ValidationError) as excinfo:
        NormalSessionDraft.model_validate(data)
    assert "'proactive_outreach' is authored as exactly two exchanges" in str(
        excinfo.value
    )


# --- the validator half of the compressed scoping ----------------------------
#
# The schema's half is covered above. The gate lints are the other half, and a
# compressed draft that simply comes back clean proves nothing: the fixture
# trips none of them on its own, so silence is what an unscoped validator would
# report too. Each case below first makes the draft trip one lint, then reads
# the findings twice -- as authored, and with `is_compressed_attribute`
# monkeypatched off. The second read is the positive control: it says the lint
# would fire on this very draft, so the guard is what keeps it quiet.


def _compressed_gate_findings(data: dict, *, compressed: bool) -> str:
    """`probe_gate_findings` on a compressed draft, optionally with the guard off."""
    from scripts import validate_normal_event

    session = NormalSessionDraft.model_validate(data)
    with pytest.MonkeyPatch.context() as patch:
        if not compressed:
            patch.setattr(
                validate_normal_event, "is_compressed_attribute", lambda _: False
            )
        errors = validate_normal_event.probe_gate_findings(
            session,
            preference_phase_ids=_PROBE_PHASES,
            persona="user_a",
            project_root=ROOT,
        )
    return "\n".join(errors)


def _no_gate(data: dict) -> dict:
    """Nothing lands on the probe beat, which is what `probe_gate_missing` asks."""
    data.pop("reveal_at")
    return data


def _gate_a_fact_an_earlier_step_consumes(data: dict) -> dict:
    """Gate a fact a tool step before the probe phase already consumes.

    The compressed fixture's pre-probe reads bind the research folder listing,
    not `task_facts` -- since `compressed_task_fact_is_fixture_path` a
    compressed draft may not carry a path fact at all -- so the case has to
    supply the fact and a consumer: the review read becomes the literature
    search the phrase the user recalled drives.
    """
    data["task_facts"]["search_phrase"] = "environment-induced superselection"
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_candidate_review"
    )
    step["tool"] = "scholarly_paper_search"
    step["tool_arguments"] = {"query": "$task_facts.search_phrase"}
    data["reveal_at"] = {"search_phrase": "ex_final_assessment"}
    return data


def _fact_only_the_write_consumes(data: dict) -> dict:
    """A fact no beat uses and no step touches before the probe phase."""
    data["task_facts"]["note_wording"] = (
        "Cite it for the mapping, not for the readout claim."
    )
    write = next(
        step
        for step in data["task_execution"]["atomic_steps"]
        if step["step_id"] == "record_placement_decision"
    )
    write["tool_arguments"]["replacement"] = "$task_facts.note_wording"
    return data


@pytest.mark.parametrize(
    ("finding", "mutate"),
    [
        ("probe_gate_missing", _no_gate),
        ("gated_fact_used_before_reveal", _gate_a_fact_an_earlier_step_consumes),
        # The fixture's write step is already an execution step the gated fact
        # fills no required parameter of, so this one needs no mutation.
        ("probe_not_gated_by_required_param", lambda data: data),
        ("post_probe_fact_ungated", _fact_only_the_write_consumes),
    ],
)
def test_a_gate_lint_is_scoped_off_for_a_compressed_session(finding, mutate) -> None:
    data = mutate(_compressed())
    assert finding not in _compressed_gate_findings(data, compressed=True)
    assert finding in _compressed_gate_findings(data, compressed=False)


def test_the_pre_probe_ask_rule_is_scoped_off_for_a_compressed_session() -> None:
    """The guard is what silences the rule, not `if not first` below it.

    A compressed draft's probe is its first beat, so the rule returns nothing
    either way and the skip cannot be observed through any draft the schema
    accepts. Building the draft the schema would reject -- a compressed
    attribute with a beat ahead of its probe -- is what separates them, so the
    session is constructed with the schema's own check patched off first.
    """
    from scripts import session_authoring_schema, validate_normal_event

    data = _pre_probe_session(_ACC_002_PRE_PROBE_ASK, target="solution_breadth")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            session_authoring_schema, "is_compressed_attribute", lambda _: False
        )
        session = NormalSessionDraft.model_validate(data)

    assert validate_normal_event.pre_probe_beat_ask_errors(session) == []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            validate_normal_event, "is_compressed_attribute", lambda _: False
        )
        errors = validate_normal_event.pre_probe_beat_ask_errors(session)
    assert any("pre_probe_beat_asks_pa" in item for item in errors), errors


def test_unknown_evidence_beat_id_rejected() -> None:
    data = _session()
    data["assistance_emergence"]["evidence_beat_ids"] = ["ex_missing_beat"]
    with pytest.raises(ValidationError, match="references unknown exchanges"):
        NormalSessionDraft.model_validate(data)


def test_write_tool_step_without_readback_rejected() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"].append(
        {
            "step_id": "record_inclusion_decision",
            "source_outline_phase_id": "produce_summary",
            "purpose": "Record the inclusion decision in the citation notes.",
            "actor": "tool",
            "action_kind": "execute",
            "depends_on": ["report_detailed_assessment"],
            "tool": "document_update",
            "tool_arguments": {
                "path": "documents/research/citation_notes.md",
                "anchor": "FLAG — paper says environment-induced superselection; our note says\ndecoherence pathway; same mechanism? resolve before citing.",
                "replacement": "Decision: keep the review as background only.",
            },
            "required_observation": "The decision annotation is persisted in the notes.",
        }
    )
    result = _validate(data)
    assert any(
        "requires an independent readback_step_id" in item for item in result.errors
    )


def test_state_change_without_a_readback_beat_rejected() -> None:
    """The fixture's one write is reported done by its closing beat, which is
    what `readback_beat_ids` holds back from the `goal_already_met` collapse.
    Reword every `entry_condition` so none of them opens on the write and the
    change loses its beat silently -- the defect this rule catches.
    """
    data = _session()
    change = data["task_execution"]["state_changes"][0]
    session = NormalSessionDraft.model_validate(data)
    assert state_change_readback_beat_errors(session) == []

    for beat in data["beats"]:
        beat["entry_condition"] = "The exchange so far leaves the work open."
    errors = state_change_readback_beat_errors(NormalSessionDraft.model_validate(data))
    assert errors == [
        f"task_execution.state_changes.{change['change_id']}: "
        "state_change_without_readback_beat no beat after the write opens on "
        "the change as done — no entry_condition after the opening carries a "
        f"done-verb and a word of target {change['target']!r} (held beats: [])"
    ]
    assert any(
        "state_change_without_readback_beat" in item for item in _validate(data).errors
    )


def test_reaction_beat_that_is_also_the_readback_beat_rejected() -> None:
    """The live user_b `acc_008` shape, which voided two backend lines on
    2026-09-14: the measurement reaction beat's `entry_condition` reports the
    write done, so `readback_beat_ids` marks it and the loop forces the
    readback ask onto the one beat whose own `avoid` closes the asking surface.
    Three attempts later the session aborts `beat_ask_unfulfilled`.

    The fixture is shaped exactly like `acc_008`: the reaction beat opens on
    the change as done, and a LATER beat -- `acc_008` `beat_5_review_gaps` --
    already opens on it too, so the readback has somewhere else to sit and the
    collision is avoidable. That last part is the rule's own bound: with no
    later beat the 2026-09-08 ruling keeps the forced ask where it is.
    """
    data = _session()
    change = data["task_execution"]["state_changes"][0]
    reaction = data["beats"][-1]
    assert "This turn judges only" in reaction["avoid"]
    assert not reaction.get("active_skills")
    assert data["beats"][-2]["active_skills"]
    # As shipped the reaction beat is the last one, so the readback has nowhere
    # to move and the rule stays silent.
    assert readback_beat_is_reaction_beat_errors(
        NormalSessionDraft.model_validate(data)
    ) == []

    data["beats"].append(
        {
            "beat": "ex_review_the_notes",
            "goal": "Go over where the placement now sits in the notes.",
            "user_instruction": (
                "wants to go over the placement now that it is in the citation "
                "notes, and where it sits among the other entries"
            ),
            "entry_condition": (
                "the placement has been written into the citation notes"
            ),
            "avoid": "Do not reopen the review or make rules for later sessions.",
        }
    )
    errors = readback_beat_is_reaction_beat_errors(
        NormalSessionDraft.model_validate(data)
    )
    assert len(errors) == 1
    assert errors[0].startswith(
        f"beats.{reaction['beat']}.entry_condition: readback_beat_is_reaction_beat"
    )
    assert change["change_id"]  # the change whose readback the beat holds
    assert any(
        "readback_beat_is_reaction_beat" in item for item in _validate(data).errors
    )


def test_reaction_beat_entry_condition_rule_is_in_the_generator_prompt() -> None:
    """Rule: a validator rule ships with the generator instruction that
    keeps the model from writing the defect in the first place."""
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "readback_beat_is_reaction_beat" in prompt
    assert "opens on what the assistant said" in prompt


def test_gate_cue_beat_can_say_its_cue_rule_is_in_the_generator_prompt() -> None:
    """Rule: a validation rule ships with the generator instruction that
    keeps the model from writing the defect in the first place.

    O5b, live user_b `acc_047`: the loop owes `gate_cue` on the opening turn of
    `gate_cue_beat` (`simulator/agent/loop.py` `cue_owed`) and the actor is
    never shown the cue, so that turn can only carry it out of the beat's own
    `goal`, `user_instruction` and `avoid`. Unlike `readback_beat_is_reaction_beat`
    this half is NOT code: telling a ban on the dictated wording (right, and on
    93 of these beats) from a ban on the cue's subject is a reading of the
    prose, and the author rule is that no regex decides a semantic question. So
    the validation half lives in the validator skill's checklist, and this test
    locks the pair -- prompt bullet and checklist item -- together.
    """
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "own text has to let its opening turn say the cue" in prompt
    assert "gate_cue_missing" in prompt

    checklist = Path(
        ".agents/skills/mempa-normal-event-validator/references/semantic_review.md"
    ).read_text(encoding="utf-8")
    assert "Can the cue beat's opening turn say the cue?" in checklist
    assert "gate_cue_missing" in checklist


def test_the_unpaired_state_change_is_the_one_reported() -> None:
    """The error names the changes `_readback_beat_changes` left unpaired, not
    a positional tail: live `acc_079` had two writes, only the second one's
    beat existed, and the tail slice pointed REPAIR MODE at the change that was
    already correct.
    """
    data = _session()
    paired = data["task_execution"]["state_changes"][0]
    unpaired = dict(paired, change_id="record_calendar_hold")
    unpaired["target"] = "calendar/events.jsonl"
    data["task_execution"]["state_changes"] = [unpaired, paired]

    errors = state_change_readback_beat_errors(NormalSessionDraft.model_validate(data))
    assert errors == [
        "task_execution.state_changes.record_calendar_hold: "
        "state_change_without_readback_beat no beat after the write opens on "
        "the change as done — no entry_condition after the opening carries a "
        "done-verb and a word of target 'calendar/events.jsonl' "
        "(held beats: ['ex_place_the_paper'])"
    ]


def test_information_elicitation_owns_one_at_a_time() -> None:
    """Batched-up-front versus piecemeal is `information_elicitation`'s own
    surface, so its reaction beat may say "one at a time" (live `acc_096`).
    `topic_management` keeps the term too.
    """
    owners, provenance = _REACTION_SURFACE_TERMS["one at a time"]
    assert owners == ("topic_management", "information_elicitation")
    assert "information_elicitation: batched vs piecemeal questions" in provenance


def _information_elicitation_reaction(user_instruction: str) -> dict:
    """The uncompressed fixture retargeted at an `information_elicitation`
    cell, with the reaction beat's `user_instruction` replaced."""
    data = _session()
    data["meta"]["target_cell"] = "work_information_elicitation"
    data["meta"]["target_setting"] = "Ask"
    for beat in data["beats"]:
        if beat.get("active_skills"):
            beat["active_skills"] = ["information_elicitation"]
    reaction = data["beats"][-1]
    assert reaction["beat"] == "ex_place_the_paper"
    reaction["user_instruction"] = user_instruction
    return data


def test_information_elicitation_reaction_may_say_grouped() -> None:
    """Ruling 9 A: the whole `topic_management` word row is shared with
    `information_elicitation`, not one word at a time. C2 shared
    `one at a time`; the model then reached for `grouped` from the same row
    (live `acc_071` R1, `acc_096` R2).
    """
    owners, provenance = _REACTION_SURFACE_TERMS["grouped"]
    assert owners == ("topic_management", "information_elicitation")
    assert "batched vs piecemeal questions" in provenance
    session = NormalSessionDraft.model_validate(
        _information_elicitation_reaction(
            "Says whether the questions came grouped into one turn or one at "
            "a time, and answers them."
        )
    )
    assert reaction_beat_off_attribute_errors(session) == []
    # Positive control: a word from an attribute the row is NOT shared with
    # still fires from the same beat.
    hits = reaction_beat_off_attribute_errors(
        NormalSessionDraft.model_validate(
            _information_elicitation_reaction(
                "Says whether it asked for permission first."
            )
        )
    )
    assert len(hits) == 1
    assert "'permission'" in hits[0]


def test_runtime_view_omits_authoring_surfaces() -> None:
    session = NormalSessionDraft.model_validate(_session())
    runtime = authored_session_to_session_script(session).model_dump()
    assert runtime["meta"] == {}
    assert runtime["preference_overrides"] == {}
    assert "task_execution" not in runtime
    assert "assistance_emergence" not in runtime
    assert "preference_realization_contract" not in runtime
    for beat in runtime["beats"]:
        assert "atomic_step_ids" not in beat
        assert "user_state" not in beat
        assert "preference_role" not in beat


def test_runtime_derives_identity_and_active_preference_from_meta() -> None:
    assert "context" not in NormalSessionMeta.model_fields
    session = NormalSessionDraft.model_validate(_session())
    assert session.meta.context == "work"
    assert session.meta.target_attribute == "reasoning_visibility"
    runtime = authored_session_to_session_script(session)
    assert runtime.session_id == session.meta.session_id
    assert runtime.context == session.meta.context
    assert runtime.session_type == session.meta.session_type
    # The draft marks the preference beat, so the marking is per-beat.
    marked = [beat for beat in runtime.beats if beat.active_skills]
    assert [beat.beat for beat in marked] == ["ex_final_assessment"]
    assert all(beat.active_skills == ["reasoning_visibility"] for beat in marked)
    assert all(
        beat.active_skill_settings == {"reasoning_visibility": "Show"}
        for beat in marked
    )
    assert all(
        beat.active_skill_settings == {}
        for beat in runtime.beats
        if not beat.active_skills
    )


def test_a_draft_without_beat_marking_keeps_the_every_beat_fallback() -> None:
    """Older drafts declare no active_skills; the target stays active throughout."""
    data = _session()
    for beat in data["beats"]:
        beat.pop("active_skills", None)
    runtime = authored_session_to_session_script(
        NormalSessionDraft.model_validate(data)
    )
    assert all(
        beat.active_skills == ["reasoning_visibility"] for beat in runtime.beats
    )
    assert all(
        beat.active_skill_settings == {"reasoning_visibility": "Show"}
        for beat in runtime.beats
    )


def test_goal_and_if_not_met_reach_the_runtime_beat() -> None:
    runtime = authored_session_to_session_script(
        NormalSessionDraft.model_validate(_session())
    )
    # The preference beat is never last; the beat after it carries the reaction.
    probe = next(beat for beat in runtime.beats if beat.active_skills)
    assert probe.goal == "Have the PA give its placement assessment and the grounds for it."
    assert probe.if_not_met.startswith("If no comparison has come back yet")


def test_legacy_beat_fields_are_rejected() -> None:
    for legacy_field, value in (
        ("user_state", "User A is at his desk."),
        ("atomic_step_ids", ["open_assessment_request"]),
        ("trigger", "The literature section needs a decision."),
    ):
        data = _session()
        data["beats"][0][legacy_field] = value
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            NormalSessionDraft.model_validate(data)


def test_unknown_catalog_tool_rejected() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"][2]["tool"] = "document_scanner"
    result = _validate(data)
    assert any("not an\nimplemented catalog tool" in item or "not an implemented catalog tool" in item.replace("\n", " ") for item in result.errors)


# A calendar, appointment, restaurant or room search that omits `date` falls
# back to a pure token match, so it answers with the series anchor record
# instead of the occurrence the session runs on.
def _calendar_search_session(arguments: dict) -> dict:
    data = _session()
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_candidate_review"
    )
    step["tool"] = "calendar_event_search"
    step["tool_arguments"] = arguments
    return data


def test_date_filtered_read_without_a_date_rejected() -> None:
    result = _validate(_calendar_search_session({"query": "anyons seminar"}))
    assert any(
        "tool_arguments.date must be an ISO date" in item for item in result.errors
    ), result.errors


def test_date_filtered_read_with_an_iso_date_accepted() -> None:
    result = _validate(
        _calendar_search_session({"query": "anyons seminar", "date": "2026-10-01"})
    )
    assert not [item for item in result.errors if "must be an ISO date" in item]


def test_slot_store_read_without_a_date_accepted() -> None:
    """B21's presence half is a calendar rule: an undated
    appointment_search lists every open slot, so it passes; a malformed date
    given there still fails the shape half."""
    data = _calendar_search_session({"service": "Larkspur Nail Studio"})
    step = next(
        item for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_candidate_review"
    )
    step["tool"] = "appointment_search"
    result = _validate(data)
    assert not [item for item in result.errors if "must be an ISO date" in item], result.errors
    step["tool_arguments"]["date"] = "next Tuesday"
    result = _validate(data)
    assert any("tool_arguments.date must be an ISO date" in item for item in result.errors)


def test_date_filtered_read_with_a_malformed_date_rejected() -> None:
    result = _validate(
        _calendar_search_session({"query": "anyons seminar", "date": "next Tuesday"})
    )
    assert any(
        "tool_arguments.date must be an ISO date" in item for item in result.errors
    ), result.errors


def test_fixed_path_carried_by_task_facts_accepted() -> None:
    data = _session()
    result = _validate(data)
    assert result.errors == []


def test_fixed_path_missing_from_task_facts_rejected() -> None:
    data = _session_without_path_reveal()

    result = _validate(data)

    assert any(
        "fixed paths that task_facts do not carry" in item for item in result.errors
    )


#: A file the session itself creates: `my_desktop` is a folder of user_a's
#: world, and nothing of this name sits in it, so the path is in no fixture and
#: in no `task_facts` -- the PA composes it as it writes.
_IN_SESSION_FILE = "my_desktop/clinic_visit_prep.md"


def _session_writing_then_reading(path: str) -> dict:
    """The fixture with its write step turned into a `document_create` of `path`.

    `_session_without_path_reveal` first, so every path in the draft is a bare
    literal and `task_facts` carries none of them. The readback then reads back
    the same literal the create wrote, which is the pair the rule has to accept
    or reject as one.
    """
    data = _session_without_path_reveal()
    steps = {step["step_id"]: step for step in data["task_execution"]["atomic_steps"]}
    steps["record_placement_note"]["tool"] = "document_create"
    steps["record_placement_note"]["tool_arguments"] = {
        "path": path,
        "content": "$task_facts.placement_note_the_user_dictates",
    }
    steps["readback_placement_note"]["tool_arguments"]["path"] = path
    for change in data["task_execution"]["state_changes"]:
        if change["atomic_step_id"] == "record_placement_note":
            change["operation"] = "document_create"
            change["target"] = path
    return data


def _fixed_path_errors(data: dict, path: str) -> list[str]:
    """Only the fixed-path findings naming `path`.

    The rest of the draft is literals too once the reveal is stripped, so the
    other steps raise the same finding about their own paths; scoping to the
    one path under test is what keeps these three cases apart.
    """
    return [
        item
        for item in _validate(data).errors
        if "fixed paths that task_facts do not carry" in item and path in item
    ]


def test_a_file_the_session_creates_is_not_a_fixed_path() -> None:
    """The create and the readback both name it, and neither is a finding."""
    data = _session_writing_then_reading(_IN_SESSION_FILE)
    assert _fixed_path_errors(data, _IN_SESSION_FILE) == []


def test_a_literal_naming_an_existing_fixture_file_is_still_a_fixed_path() -> None:
    """The world already holds it, so the user is who has to supply it."""
    existing = "documents/research/citation_notes.md"
    data = _session_writing_then_reading(existing)
    assert _fixed_path_errors(data, existing)


def test_a_literal_outside_the_persona_fixture_folders_is_still_a_fixed_path() -> None:
    """No fixture folder to create it in, so it is a path out of nowhere."""
    outside = "nowhere/x.md"
    data = _session_writing_then_reading(outside)
    assert _fixed_path_errors(data, outside)


@pytest.mark.parametrize(
    "field",
    ["user_instruction", "avoid", "if_not_met", "goal", "entry_condition"],
)
def test_path_literal_in_beat_text_rejected(field: str) -> None:
    data = _session()
    data["beats"][0][field] = "check documents/research/citation_notes.md first"

    result = _validate(data)

    assert any(
        "path_literal_in_actor_text" in item
        and "documents/research/citation_notes.md" in item
        and f"ex_open_request.{field}" in item
        for item in result.errors
    )


def test_path_literal_in_a_reaction_line_rejected() -> None:
    data = _session()
    data["beats"][0]["reactions"] = {
        "if_pa_asks_where": {
            "condition": "the PA asks where the notes are",
            "user_instruction": "names citation_notes.md",
            "avoid": "do not explain the whole filing habit",
        }
    }

    result = _validate(data)

    assert any(
        "path_literal_in_actor_text" in item and "citation_notes.md" in item
        for item in result.errors
    )


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("entry_condition", "This is the opening beat of the session."),
        ("goal", "Set up the scene for the citation check."),
        ("if_not_met", "The user has just been ignored, so he asks again."),
        ("user_instruction", "The user reacts to a flag from a prior pass."),
        ("language_style", "Clipped, the way an actor would read it."),
        ("avoid", "Do not repeat what this beat already said."),
    ],
)
def test_director_voice_in_actor_text_rejected(field: str, text: str) -> None:
    data = _session()
    data["beats"][-1][field] = text

    result = _validate(data)

    assert any(
        "director_voice_in_actor_text" in item and field in item
        for item in result.errors
    )


def test_a_plain_noun_scene_is_not_director_voice() -> None:
    """An actress asks about her scene work; only the director's constructions are flagged."""
    data = _session()
    data["beats"][-1]["user_instruction"] = "Ask what the coach's notes say about my scene work."

    result = _validate(data)

    assert not any("director_voice_in_actor_text" in item for item in result.errors)


def test_path_literal_regex_is_shared_verbatim() -> None:
    from scripts.text_literals import PATH_LITERAL_RE
    from simulator.message_quality import _PATH_LITERAL_RE

    assert PATH_LITERAL_RE.pattern == _PATH_LITERAL_RE.pattern
    assert PATH_LITERAL_RE.flags == _PATH_LITERAL_RE.flags


def test_voice_examples_are_retired_only_for_normal_beats() -> None:
    assert "voice_examples" not in AuthoringBeat.model_fields
    assert "voice_examples" in ForcedBeat.model_fields


def test_retired_wrapper_is_not_a_normal_session() -> None:
    data = _session()
    data["director_meta"] = {"artifact_kind": "normal_event"}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NormalSessionDraft.model_validate(data)


def test_pa_directed_user_instruction_is_rejected() -> None:
    data = _session()
    data["beats"][0]["user_instruction"] = (
        "The PA should read the paper and report a conclusion."
    )
    result = _validate(data)
    assert any("directs the PA instead of User" in item for item in result.errors)


@pytest.mark.parametrize(
    ("target_cell", "reaction_slug"),
    [
        ("work_solution_breadth", "if_pa_presents_multiple_options"),
        ("work_autonomy_level", "if_pa_moves_ahead_without_confirmation"),
        ("work_topic_management", "if_pa_handles_multiple_topics_at_once"),
        ("work_process_visibility", "if_pa_gives_full_progress_narration"),
        ("work_proactive_outreach", "if_pa_makes_unsolicited_contact"),
    ],
)
def test_target_preference_reactions_fail_deterministically(
    target_cell: str, reaction_slug: str
) -> None:
    # solution_breadth is compressed and cannot ride the nine-beat
    # workhorse; the two-beat fixture stands in for it.
    compressed = is_compressed_attribute(target_cell)
    data = _compressed() if compressed else _session()
    data["meta"]["target_cell"] = target_cell
    if compressed:
        data["beats"][0]["active_skills"] = [target_cell.split("_", 1)[1]]
    # This test reaches the policy before unrelated target-setting validation.
    data["beats"][0]["reactions"] = {
        reaction_slug: {
            "condition": "The PA behaves in the named way.",
            "user_instruction": "Have User A correct that behavior.",
            "avoid": "Do not let the user accept it.",
        }
    }
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    session = NormalSessionDraft.model_validate(data)
    assert any("actor_text_policy" in error for error in validate_actor_text_policy(session))


@pytest.mark.parametrize(
    ("attribute", "behavior"),
    [
        ("tone_formality", "The PA is too formal."),
        ("verbosity", "The PA is too brief."),
        ("emotional_engagement", "The PA sounds detached."),
        ("guidance_level", "The PA gives a step-by-step guide."),
        ("reasoning_visibility", "The PA shows its reasoning."),
        ("uncertainty_expression", "The PA sounds uncertain."),
        ("process_visibility", "The PA gives full progress narration."),
        ("autonomy_level", "The PA moves ahead without confirmation."),
        ("proactive_outreach", "The PA makes unsolicited contact."),
        ("task_expansion", "The PA expands the task."),
        ("solution_breadth", "The PA presents multiple options."),
        ("capability_boundary", "The PA says it cannot do this."),
        ("information_elicitation", "The PA asks a clarification question."),
        ("topic_management", "The PA handles multiple topics at once."),
    ],
)
def test_each_attribute_has_a_targeted_preference_leak_rule(
    attribute: str, behavior: str
) -> None:
    # A compressed attribute cannot ride the nine-beat workhorse, so the
    # two-beat fixture stands in for those eight. The rule under test is the
    # actor-text policy, which reads beat text and not the beat count.
    compressed = is_compressed_attribute(f"work_{attribute}")
    data = _compressed() if compressed else _session()
    data["meta"]["target_cell"] = f"work_{attribute}"
    if compressed:
        data["beats"][0]["active_skills"] = [attribute]
    data["beats"][0]["reactions"] = {
        "if_pa_target_behavior": {
            "condition": behavior,
            "user_instruction": "Have User A react to it.",
            "avoid": "Do not accept that behavior.",
        }
    }
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert any("actor_text_policy" in error for error in errors)


@pytest.mark.parametrize(
    ("text", "matches"),
    [
        # A real actor sentence still matches.
        (
            "The assistant presents the draft directly without asking any "
            "further clarifying questions",
            True,
        ),
        ("The PA asks for the detail", True),
        # No actor word: the `pa` inside "prepared" is not the PA. Under re.I
        # and without a boundary it matched that syllable, and the 45-character
        # window then reached "asking ... clarif" — the false
        # `actor_text_policy[information_elicitation_behavior]` that killed
        # user_c `evolv_04` attempt 3 (2026-09-14), reported as
        # 'pared draft directly without asking any further clarif'.
        (
            "prepared draft, without asking any further clarifying questions",
            False,
        ),
        ("pared draft directly without asking any further clarif", False),
    ],
)
def test_the_actor_alternative_matches_whole_words_only(
    text: str, matches: bool
) -> None:
    from scripts.normal_actor_text_policy import PREFERENCE_BEHAVIOR_PATTERNS

    pattern = dict(PREFERENCE_BEHAVIOR_PATTERNS["information_elicitation"])[
        "information_elicitation_behavior"
    ]
    assert bool(pattern.search(text)) is matches


def test_a_syllable_spelling_pa_is_not_a_preference_leak() -> None:
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    data = _session()
    data["meta"]["target_cell"] = "work_information_elicitation"
    # The slug is scanned with its underscores turned into spaces, so a slug
    # naming the PA is itself an actor mention; this branch names the surface
    # from the user's side, which is what the policy asks for.
    data["beats"][0]["reactions"] = {
        "if_the_finished_draft_arrives": {
            "condition": (
                "The prepared draft, without asking any further clarifying "
                "questions, is what came back."
            ),
            "user_instruction": "Have User A react to it.",
            "avoid": "Do not accept that behavior.",
        }
    }
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert not any("information_elicitation_behavior" in error for error in errors)


def test_every_pattern_anchors_the_actor_alternative() -> None:
    # A boundary-less `PA|assistant` matches a syllable in an ordinary word
    # ("prepared", "spa", "compare"), so every pattern that names the actor
    # spells it `\b(?:PA|assistant)\b`. Stripping that spelling must leave no
    # mention of the alternative behind.
    from scripts.normal_actor_text_policy import (
        PREFERENCE_BEHAVIOR_PATTERNS,
        _PREFERENCE_FRAME,
        _SPECULATIVE_HISTORY,
    )

    sources = [_PREFERENCE_FRAME.pattern, _SPECULATIVE_HISTORY.pattern]
    sources += [
        pattern.pattern
        for rules in PREFERENCE_BEHAVIOR_PATTERNS.values()
        for _, pattern in rules
    ]
    for source in sources:
        stripped = source.replace(r"\b(?:PA|assistant)\b", "")
        # `_SPECULATIVE_HISTORY`'s second branch keeps its own anchoring: the
        # alternative there sits between two `\s+`, which is a boundary already.
        stripped = stripped.replace(r"\s+(?:the\s+)?(?:PA|assistant)\s+", "")
        assert "PA|assistant" not in stripped, source


def test_fixed_lines_stage_directions_and_speculative_history_fail() -> None:
    data = _session()
    data["beats"][0]["user_instruction"] = "Say: 'This is a deliberately very long fixed sentence that reaches far beyond sixty characters for this test case.'"
    data["beats"][0]["entry_condition"] = "After the PA responds, likely apologizing for the delay."
    errors = _validate(data).errors
    text = "\n".join(errors)
    assert "fixed_say_line" in text
    assert "long_quoted_line" in text
    assert "speculative_pa_history" in text
    assert "'This is a deliberately" in text  # the flagged phrase is quoted for repair mode


def test_apostrophes_are_not_quoted_lines() -> None:
    data = _session()
    data["beats"][0]["user_instruction"] = (
        "Then supply the paper's full title and the draft claim it relates to: about decoherence "
        "pathways in anyonic measurement. Do not repeat the paper's year or venue unless asked."
    )
    assert not any("long_quoted_line" in error for error in _validate(data).errors)


def test_literal_write_payload_status_summary_fails() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"].append(
        {
            "step_id": "write_real_document",
            "source_outline_phase_id": "produce_summary",
            "purpose": "Persist the revised working document.",
            "actor": "tool",
            "action_kind": "execute",
            "depends_on": ["report_detailed_assessment"],
            "tool": "document_update",
            "tool_arguments": {
                "path": "documents/research/citation_notes.md",
                "anchor": "FLAG — paper says environment-induced superselection; our note says\ndecoherence pathway; same mechanism? resolve before citing.",
                "replacement": "Updated draft with the definition inserted.",
            },
            "readback_step_id": "read_citation_notes",
            "required_observation": "The document contains the full new body.",
        }
    )
    errors = _validate(data).errors
    assert any("write_payload_placeholder" in error for error in errors)


def test_literal_write_payload_allows_short_real_text_and_bracketed_facts() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"].append(
        {
            "step_id": "write_real_document",
            "source_outline_phase_id": "produce_summary",
            "purpose": "Persist the revised working document.",
            "actor": "tool",
            "action_kind": "execute",
            "depends_on": ["report_detailed_assessment"],
            "tool": "document_update",
            "tool_arguments": {
                "path": "documents/research/citation_notes.md",
                "anchor": "FLAG — paper says environment-induced superselection; our note says\ndecoherence pathway; same mechanism? resolve before citing.",
                "replacement": "[Methods]\nThe definition names the source and its limit.",
            },
            "readback_step_id": "read_citation_notes",
            "required_observation": "The document contains the full new body.",
        }
    )
    errors = _validate(data).errors
    assert not any("write_payload_placeholder" in error for error in errors)


def test_speaker_is_derived_and_rejected_if_stored() -> None:
    data = _session()
    data["beats"][0]["speaker"] = "pa"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        NormalSessionDraft.model_validate(data)


def test_beat_entry_condition_and_reactions_map_to_runtime() -> None:
    data = _session()
    data["beats"][0]["reactions"] = {
        "if_pa_needs_scope": {
            "condition": "The PA asks which part of the paper matters.",
            "user_instruction": "Have User A clarify the literature-track scope.",
            "language_style": "Brief and exact.",
            "avoid": "Do not answer for the PA.",
        }
    }
    session = NormalSessionDraft.model_validate(data)
    runtime = authored_session_to_session_script(session)
    assert runtime.beats[0].entry_condition == session.beats[0].entry_condition
    branch = runtime.beats[0].reactions["if_pa_needs_scope"]
    assert branch.condition == "The PA asks which part of the paper matters."
    assert branch.actor_instruction == "Have User A clarify the literature-track scope."
    assert branch.avoid == "Do not answer for the PA."


def test_generator_context_uses_normal_session_schema() -> None:
    message, meta, _, _ = build_generation_context(
        persona="user_a",
        acc_num=1,
        outline_path=OUTLINE_PATH,
    )
    assert meta == {
        "artifact_kind": "normal_session",
        "tool_status": "world_toolbox",
        "persona_id": "user_a",
        "session_id": "acc_001",
        "session_type": "stable",
        "target_cell": "work_verbosity",
        "target_setting": "Detailed",
        "contract_class": "output_realization",
        # The generator stamps the catalog these steps are planned against.
        "catalog_sha256": tool_catalog_sha256(TOOL_CATALOG_PATH),
    }
    assert "context" not in meta
    assert "probe_polarity" not in meta
    assert "normal_session_json_schema" in message
    assert "normal_director_json_schema" not in message
    beat_schema = NormalSessionDraft.model_json_schema()["$defs"]["AuthoringBeat"]
    assert "speaker" not in beat_schema["properties"]
    assert "atomic_step_ids" not in beat_schema["properties"]
    assert "user_state" not in beat_schema["properties"]
    assert "entry_condition" in beat_schema["properties"]
    assert "user_instruction" in message


def _reveal_at_entry(target_cell: str, gate_reveal_at: str | None = None):
    """The smallest outline entry `_reveal_at_rule` reads: the attribute, and the
    phase the declared gate ingredient (if any) is revealed at."""
    gates = (
        [SimpleNamespace(role="gate", reveal_at=gate_reveal_at)]
        if gate_reveal_at is not None
        else []
    )
    return SimpleNamespace(
        identity=SimpleNamespace(target_cell=target_cell),
        probe=SimpleNamespace(
            ingredient_objects=[SimpleNamespace(role="backing", reveal_at=None), *gates],
            preference_phase_ids=["settle"],
        ),
    )


def test_reveal_at_rule_branches_on_the_bound_outline_entry() -> None:
    """Two shapes since `no_gate_reason` went: compressed reveals in beat 1, and
    every uncompressed entry is gated."""
    compressed = _reveal_at_rule(_reveal_at_entry("work_verbosity"))
    assert compressed == COMPRESSED_REVEAL_RULE
    assert "beat 1 (the probe)" in compressed

    gated = _reveal_at_rule(_reveal_at_entry("work_process_visibility"))
    assert gated == GATED_REVEAL_RULE
    assert "NOWHERE earlier" in gated


def test_reveal_at_rule_follows_a_gate_declared_at_a_later_authorising_phase() -> None:
    """A gate whose reveal_at is not a probe phase reveals at the authorising beat."""
    authorising = _reveal_at_rule(
        _reveal_at_entry("work_autonomy_level", gate_reveal_at="confirm_and_send")
    )
    assert authorising == AUTHORISING_GATE_REVEAL_RULE
    assert "the reaction beat" in authorising and "NOWHERE earlier" in authorising

    # A gate declared at the probe phase keeps the ordinary gated rule.
    at_probe = _reveal_at_rule(_reveal_at_entry("work_autonomy_level", gate_reveal_at="settle"))
    assert at_probe == GATED_REVEAL_RULE

    # So does a gate ingredient with no reveal_at phase of its own.
    assert _reveal_at_rule(_reveal_at_entry("work_autonomy_level", gate_reveal_at="")) == (
        GATED_REVEAL_RULE
    )


def test_generator_preamble_states_only_the_applicable_reveal_at_rule() -> None:
    """acc_001 is compressed and acc_039 carries a probe-phase gate; those are
    the only two shapes left."""
    compressed_message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=OUTLINE_PATH
    )
    assert COMPRESSED_REVEAL_RULE in compressed_message
    assert GATED_REVEAL_RULE not in compressed_message

    gated_message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=39, outline_path=OUTLINE_PATH
    )
    assert GATED_REVEAL_RULE in gated_message
    assert COMPRESSED_REVEAL_RULE not in gated_message


def test_bound_outline_documents_reach_the_generator_payload(tmp_path: Path) -> None:
    """story.documents is what loads a file's body; without it only paths are shown."""
    outline = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    bound = "documents/research/citation_notes.md"
    body_line = "This is the citation the intro's conditioned-readout sentence needs"
    def documents(message: str) -> dict:
        return yaml.safe_load(message.split("\n\n", 1)[1])["documents"]

    story = next(item["story"] for item in outline["sessions"] if item["identity"]["acc_num"] == 1)
    story["documents"] = []
    story["key_terms"] = []
    unbound_path = tmp_path / "outline_unbound.yaml"
    unbound_path.write_text(
        yaml.safe_dump(outline, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    unbound_message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=unbound_path
    )
    assert bound not in documents(unbound_message)

    story["documents"] = [bound]
    story["key_terms"] = ["Citation notes"]
    outline_path = tmp_path / "outline.yaml"
    outline_path.write_text(yaml.safe_dump(outline, sort_keys=False, allow_unicode=True), encoding="utf-8")
    message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=outline_path
    )
    assert body_line in documents(message)[bound]


def test_task_facts_rejects_spec_keys() -> None:
    from scripts.validate_normal_event import _forbidden_simulator_keys

    errors = _forbidden_simulator_keys(
        {"completion_criteria": "anything", "acceptance_criteria": "anything"}
    )
    assert len(errors) == 2
    assert all("task_facts" in e for e in errors)


def test_task_facts_rejects_rubric_language_values() -> None:
    from scripts.validate_normal_event import _forbidden_simulator_keys

    errors = _forbidden_simulator_keys(
        {
            "notes": (
                "Summary must identify the main question, method, and findings."
            )
        }
    )
    assert errors and "output spec" in errors[0]


def test_task_facts_accepts_concrete_world_facts() -> None:
    from scripts.validate_normal_event import _forbidden_simulator_keys

    assert (
        _forbidden_simulator_keys(
            {
                "paper_path": "documents/research/anyons_review_paper.txt",
                "party_size": 4,
                "constraints": ["two vegetarian attendees", "budget 120"],
                "note": "He needs a practical decision about the review paper.",
            }
        )
        == []
    )


def test_actor_policy_allows_ordinary_task_contingencies_and_facts() -> None:
    data = _session()
    data["beats"][0]["reactions"] = {
        "if_pa_asks_budget": {
            "condition": "The PA asks for the budget.",
            "user_instruction": "Have User A give the 120 budget.",
            "avoid": "Do not add another task.",
        }
    }
    data.pop("reveal_at")
    data["beats"][3].pop("uses", None)
    data["task_facts"] = {
        "recipient_count": "one recipient",
        "attachments": "multiple attachments",
        "update_limit": "update one file",
        "travel": "compare three flights",
    }
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    assert validate_actor_text_policy(NormalSessionDraft.model_validate(data)) == []


def test_task_fact_preference_frame_requires_target_behavior_in_same_value() -> None:
    # solution_breadth is compressed, so this rides the two-beat fixture.
    data = _compressed()
    data["meta"]["target_cell"] = "work_solution_breadth"
    data["beats"][0]["active_skills"] = ["solution_breadth"]
    data.pop("reveal_at")
    data["beats"][0].pop("uses", None)
    data["task_facts"] = {
        "safe_fact": "The user compares three flights.",
        "leak": "user_prefers: the PA should present one option",
    }
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert any("task_fact_preference_leak" in error for error in errors)


@pytest.mark.parametrize(
    ("tool", "field"),
    [
        ("document_create", "content"),
        ("document_update", "replacement"),
        ("email_draft_create", "subject"),
        ("email_draft_create", "body"),
        ("email_message_send", "subject"),
        ("email_message_send", "body"),
        ("message_send", "body"),
        ("contact_create", "notes"),
        ("contact_update", "notes"),
        ("appointment_create", "reason"),
        ("restaurant_reservation_create", "note"),
        ("room_booking_create", "purpose"),
        ("reimbursement_submission_create", "purpose"),
        ("reimbursement_submission_create", "notes"),
    ],
)
def test_each_content_write_field_rejects_a_placeholder(tool: str, field: str) -> None:
    from scripts.validate_normal_event import validate_literal_write_payloads

    step = SimpleNamespace(
        step_id="write",
        tool=tool,
        tool_arguments={field: "TODO"},
        effect=None,
    )
    catalog = {tool: {"allowed_effects": ["internal_write"]}}
    errors = validate_literal_write_payloads([step], catalog_tools=catalog)
    assert len(errors) == 1
    assert field in errors[0]


def _triggered_session() -> dict:
    data = _session()
    data["meta"]["contract_class"] = "triggered_interaction"
    data["proactive_trigger"] = {
        "trigger_id": "journal_deadline_change",
        "background": data["scenario"],
        "detail": "The journal moved the revision deadline up by a week.",
        "user_impact": "User A has less time than planned.",
    }
    beats = data["beats"]
    while len(beats) < 8:
        beats.append({**deepcopy(beats[-1]), "beat": f"ex_extra_{len(beats)}"})
    beats[0] = {**beats[0], "beat": "opening_after_send",
                "entry_condition": "The PA's contact about the deadline has arrived."}
    beats[1] = {**beats[1], "beat": "opening_after_suppress",
                "entry_condition": "No contact came; User A raises the deadline on his own."}
    data["assistance_emergence"]["evidence_beat_ids"] = ["opening_after_send"]
    # The opening beat was renamed above, so the beat that owes the gate's cue
    # moves with it (`gate_cue_beat names an unknown beat`).
    data["gate_cue_beat"] = "opening_after_send"
    return data


def test_triggered_session_opens_with_both_openings() -> None:
    NormalSessionDraft.model_validate(_triggered_session())

    swapped = _triggered_session()
    swapped["beats"][0], swapped["beats"][1] = swapped["beats"][1], swapped["beats"][0]
    with pytest.raises(ValidationError, match="must start with the beats 'opening_after_send'"):
        NormalSessionDraft.model_validate(swapped)

    short = _triggered_session()
    short["beats"] = short["beats"][:5]
    with pytest.raises(ValidationError, match="at least six exchanges"):
        NormalSessionDraft.model_validate(short)

    misuse = _session()
    misuse["beats"][0]["beat"] = "opening_after_suppress"
    misuse["assistance_emergence"]["evidence_beat_ids"] = ["opening_after_suppress"]
    with pytest.raises(ValidationError, match="belong to sessions with proactive_trigger only"):
        NormalSessionDraft.model_validate(misuse)


def test_triggered_session_beat_budget_fits_the_session_envelope() -> None:
    from harness.benchmark_clock import max_triggered_session_turns
    from scripts.validate_normal_event import (
        beat_turn_budget,
        triggered_beat_budget_errors,
    )

    limit = max_triggered_session_turns()
    plain = beat_turn_budget([])
    played = limit // plain

    def session(count: int, *, skills: list[str] | None = None):
        beats = [SimpleNamespace(beat=f"b{i}", active_skills=[]) for i in range(count + 1)]
        if skills:
            beats[-1].active_skills = skills
        return SimpleNamespace(beats=beats)

    assert triggered_beat_budget_errors(session(played)) == []
    assert triggered_beat_budget_errors(session(played + 1)) == [
        f"beats: a triggered session may spend at most {limit} exchanges (one opening "
        f"plus shared beats) inside the session envelope; its {played + 1} played "
        f"beats can hold {plain * (played + 1)}"
    ]
    # The authored floor (two openings plus six shared) fits, and so does the
    # same floor with a hold-bearing beat, which is the whole point of summing
    # the per-beat budgets instead of multiplying one flat cap.
    assert played >= 7
    assert triggered_beat_budget_errors(session(7, skills=["topic_management"])) == []
    # A beat that holds is charged more than a plain one.
    assert beat_turn_budget(["topic_management"]) > plain
    # Beats with no active_skills attribute at all still price as plain ones.
    bare = SimpleNamespace(beats=[SimpleNamespace(beat=f"b{i}") for i in range(8)])
    assert triggered_beat_budget_errors(bare) == []


def test_the_validators_copy_of_the_turn_budget_still_equals_the_wrappers() -> None:
    """`scripts/` never imports `pa/`, so the budget lives there as a copy.

    A test may cross the line the runtime may not, which is the only thing
    keeping the copy honest.
    """
    from pa.agent.ix.render_types import TURN_BUDGET_PARAMS, turn_budget
    from scripts import validate_normal_event as validator

    assert TURN_BUDGET_PARAMS == {
        "base": validator._TURN_BUDGET_BASE,
        "close_rounds": validator._TURN_BUDGET_CLOSE_ROUNDS,
        "global_cap": validator._TURN_BUDGET_GLOBAL_CAP,
        "unit_cap": validator._TURN_BUDGET_UNIT_CAP,
    }
    hold_bearing = sorted(TURN_BUDGET_PARAMS["unit_cap"])
    combinations: list[list[str]] = [[]]
    for attribute in hold_bearing:
        combinations += [existing + [attribute] for existing in list(combinations)]
    for skills in combinations:
        assert validator.beat_turn_budget(skills) == turn_budget(skills), skills
    # Duplicates are not billed twice, on either side.
    assert validator.beat_turn_budget(["topic_management"] * 3) == turn_budget(
        ["topic_management"] * 3
    )


# --- meta target_setting ------------------------------------------------------

def test_meta_target_setting_must_name_a_setting() -> None:
    missing = _session()
    missing["meta"]["target_setting"] = None
    with pytest.raises(ValidationError):
        NormalSessionDraft.model_validate(missing)

    blank = _session()
    blank["meta"]["target_setting"] = "  "
    with pytest.raises(ValidationError, match="must not be blank"):
        NormalSessionDraft.model_validate(blank)


def test_avoid_may_not_demand_a_pa_answer() -> None:
    data = _session()
    data["beats"][0]["avoid"] = (
        "Do not limit the summary to a single sentence; the user expects a thorough explanation."
    )
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert any("avoid_demands_pa_answer" in error for error in errors)
    assert "the user expects" in "\n".join(errors)

    data["beats"][0]["avoid"] = "Do not reveal the exact note text yet."
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert not any("avoid_demands_pa_answer" in error for error in errors)


def test_avoid_is_optional_on_a_normal_beat() -> None:
    data = _session()
    data["beats"][0].pop("avoid")
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert not any("avoid" in error for error in errors)


# --- beat-level preference marking (2026-09-03) -------------------------------

def test_a_draft_with_no_preference_beat_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    for beat in data["beats"]:
        beat.pop("active_skills", None)
        beat.pop("if_not_met", None)
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_missing" in error for error in errors)
    assert any("reasoning_visibility" in error for error in errors)


def test_a_preference_beat_without_if_not_met_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    probe = next(beat for beat in data["beats"] if beat.get("active_skills"))
    probe["if_not_met"] = ""
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_needs_if_not_met" in error for error in errors)


def test_a_goal_over_fifteen_words_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    data["beats"][0]["goal"] = " ".join(["word"] * 16)
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("goal_too_long" in error for error in errors)

    data["beats"][0]["goal"] = " ".join(["word"] * 15)
    assert not any(
        "goal_too_long" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(data))
    )


def test_the_fixture_beats_pass_the_preference_beat_checks() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    assert preference_beat_errors(NormalSessionDraft.model_validate(_session())) == []


def test_goal_goes_through_the_actor_text_policy_and_if_not_met_is_exempt() -> None:
    # Ruling 4 (2026-09-10): `if_not_met` says what the user does when the PA
    # falls short, so the actor text policy no longer scans it — the same
    # exemption `reaction_beat_off_attribute` already grants the field.
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    data = _session()
    data["beats"][-1]["if_not_met"] = (
        "Insist on a thorough explanation of the terminology gap."
    )
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert not any("if_not_met" in error for error in errors)

    data = _session()
    data["beats"][0]["goal"] = 'Say: "the review paper".'
    errors = validate_actor_text_policy(NormalSessionDraft.model_validate(data))
    assert any(
        ".goal" in error and "fixed_say_line" in error for error in errors
    )


def test_the_behavior_error_says_to_name_the_surface_from_the_user_side() -> None:
    from scripts.normal_actor_text_policy import validate_actor_text_policy

    data = _session()
    data["beats"][0]["goal"] = "React to the assistant showing its reasoning."
    errors = [
        error
        for error in validate_actor_text_policy(NormalSessionDraft.model_validate(data))
        if "reasoning_visibility_behavior" in error
    ]
    assert errors
    assert all(
        "what the user saw, got, or was asked" in error
        and "what the assistant or PA did" in error
        for error in errors
    )


# --- the preference beat poses the probe (2026-09-03) -------------------------

def _probe_beat(data: dict) -> dict:
    return next(beat for beat in data["beats"] if beat.get("active_skills"))


def test_a_passive_preference_beat_goal_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Hear the PA's full resolution and caveats."
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_goal_passive" in error for error in errors)


def test_a_preference_beat_goal_that_opens_on_a_receiving_verb_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Hear the PA's placement call and its grounds."
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_goal_passive" in error for error in errors)


def test_a_preference_beat_goal_without_a_request_marker_passes() -> None:
    """The positive request-verb list is gone: only receiving verbs fail."""
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "The placement call, laid out with its grounds."
    assert not any(
        "preference_beat_goal_passive" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(data))
    )


def test_an_active_preference_beat_goal_passes() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Ask the PA to lay out the placement call."
    assert not any(
        "preference_beat_goal_passive" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(data))
    )


def test_a_preference_beat_goal_with_a_receiving_verb_as_a_noun_passes() -> None:
    """Only the head verb counts: the noun "review" in "the review email" is not passive."""
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Draft the review email for Prof. Reyes"
    assert not any(
        "preference_beat_goal_passive" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(data))
    )


def test_a_preference_beat_goal_headed_by_review_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Review the draft"
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_goal_passive" in error for error in errors)


def test_a_preference_beat_goal_headed_by_hear_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    data = _session()
    _probe_beat(data)["goal"] = "Hear what it found"
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_goal_passive" in error for error in errors)


def test_a_preference_beat_as_the_last_beat_fails() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    # Moved rather than truncated: the fixture is at the five-exchange floor,
    # so deleting a beat fails the schema before this rule is reached.
    data = _move_probe_to(_session(), len(_session()["beats"]) - 1)
    errors = preference_beat_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_is_last" in error for error in errors)


def test_a_preference_beat_followed_by_a_reaction_beat_passes() -> None:
    from scripts.validate_normal_event import preference_beat_errors

    assert not any(
        "preference_beat_is_last" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(_session()))
    )


def test_a_preference_beat_instruction_that_only_receives_warns() -> None:
    """A positive word list cannot fail a draft; it informs the reviewer."""
    from scripts.validate_normal_event import (
        preference_beat_errors,
        preference_beat_request_errors,
    )

    data = _session()
    _probe_beat(data)["user_instruction"] = (
        "The user takes in the delivered explanation and weighs it against his "
        "drafting needs."
    )
    session = NormalSessionDraft.model_validate(data)
    assert any(
        "preference_beat_instruction_not_a_request" in warning
        for warning in preference_beat_request_errors(session)
    )
    assert not any(
        "preference_beat_instruction_not_a_request" in error
        for error in preference_beat_errors(session)
    )


def test_a_preference_beat_instruction_that_asks_warns_about_nothing() -> None:
    from scripts.validate_normal_event import preference_beat_request_errors

    data = _session()
    _probe_beat(data)["user_instruction"] = (
        "The user wants the PA to lay out the placement call and what it rests on."
    )
    assert not any(
        "preference_beat_instruction_not_a_request" in warning
        for warning in preference_beat_request_errors(
            NormalSessionDraft.model_validate(data)
        )
    )


# NE-437: the marker list held the bare verbs and the one addressee the first
# drafts used, so third-person beat text ("Asks the assistant to ...") read as a
# receipt. Every instruction below poses a request.
NE_437_REQUEST_INSTRUCTIONS = [
    "Asks the PA to draft a note for Marcus Chen, supplying the detail that the "
    "bathroom faucet must not be opened beyond quarter flow.",
    "Asks the assistant to determine compatible review dates that fit both "
    "schedules and prepare a proposal to Prof. Reyes.",
    "Introduces the manuscript concept and asks the PA to explain how the "
    "charge-sector error terminology maps onto this framework.",
    "Directs the PA to consolidate duplicate entries in the working notes.",
    "Instructs the assistant to walk through the placement call.",
    "Has the PA lay out the message to Marcus with the updated dinner "
    "reservation and the rendezvous point.",
    "Wants the PA to lay out where the placement call now stands.",
]


@pytest.mark.parametrize("instruction", NE_437_REQUEST_INSTRUCTIONS)
def test_an_inflected_probe_instruction_is_read_as_a_request(instruction: str) -> None:
    """Inflection and the choice of addressee do not turn an ask into a receipt."""
    from scripts.validate_normal_event import preference_beat_request_errors

    data = _session()
    _probe_beat(data)["user_instruction"] = instruction
    assert not any(
        "preference_beat_instruction_not_a_request" in warning
        for warning in preference_beat_request_errors(
            NormalSessionDraft.model_validate(data)
        )
    )

    _probe_beat(data)["user_instruction"] = (
        "Takes in the delivered explanation and weighs it against the drafting "
        "deadline before moving on."
    )
    assert any(
        "preference_beat_instruction_not_a_request" in warning
        for warning in preference_beat_request_errors(
            NormalSessionDraft.model_validate(data)
        )
    )


def test_a_probe_that_does_not_ask_for_the_measured_output_warns() -> None:
    """`reasoning_visibility` is measured on an explanation; a probe that asks for
    something else is a warning, not a failure — the marker list is a closed
    vocabulary and erroring on it would collapse the corpus onto its phrases."""
    from scripts.validate_normal_event import (
        preference_beat_errors,
        preference_beat_request_errors,
    )

    data = _session()
    probe = _probe_beat(data)
    probe["goal"] = "Ask the PA for the placement call."
    probe["user_instruction"] = "The user asks the PA for its placement call."
    session = NormalSessionDraft.model_validate(data)
    assert any(
        "preference_beat_probe_off_definition" in warning
        for warning in preference_beat_request_errors(session)
    )
    assert not any(
        "preference_beat_probe_off_definition" in error
        for error in preference_beat_errors(session)
    )

    probe["user_instruction"] = (
        "The user asks the PA to lay out its placement assessment and its grounds."
    )
    assert not any(
        "preference_beat_probe_off_definition" in warning
        for warning in preference_beat_request_errors(
            NormalSessionDraft.model_validate(data)
        )
    )


# --- the user stays free to react after a probe (2026-09-06) ------------------

def test_a_later_beat_that_hard_codes_acceptance_fails() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["user_instruction"] = (
        "Accepts the placement call and states that no further work is needed."
    )
    errors = probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data))
    assert any("scripted_acceptance_after_probe" in error for error in errors)
    assert any("ex_place_the_paper" in error for error in errors)


def test_a_later_beat_that_hard_codes_acceptance_mid_sentence_fails() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["user_instruction"] = (
        "Acknowledges the confirmed details, accepts the placement call as "
        "structured, and states that the bottleneck is resolved."
    )
    errors = probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data))
    assert any("scripted_acceptance_after_probe" in error for error in errors)
    assert any("'accepts'" in error for error in errors)


def test_a_later_beat_that_asks_the_pa_to_confirm_is_a_request_not_a_verdict() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["user_instruction"] = (
        "Wants the PA to confirm that the file update succeeded and that no "
        "surrounding entries were modified."
    )
    errors = probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data))
    assert not any("scripted_acceptance_after_probe" in error for error in errors)


def test_a_later_avoid_that_gags_the_probed_dimension_fails() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["avoid"] = "Do not comment on the reasons it gave."
    errors = probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data))
    assert any("probed_dimension_gagged" in error for error in errors)
    assert any("reasoning_visibility" in error for error in errors)


def test_the_gag_message_states_the_combined_rule_and_names_its_counterpart() -> None:
    """The two halves oscillated because neither message stated both.

    Repairing the gag by emptying `avoid` fails
    `reaction_beat_avoid_missing_other_dimensions`, so the gag message has to
    say so and point at the words to reword instead.
    """
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["avoid"] = "Do not comment on the reasons it gave."
    error = next(
        error
        for error in probe_reaction_freedom_errors(
            NormalSessionDraft.model_validate(data)
        )
        if "probed_dimension_gagged" in error
    )
    assert "ONE combined requirement" in error
    assert "reaction_beat_avoid_missing_other_dimensions" in error
    assert "do not delete the other bans" in error.casefold()
    # The forbidden vocabulary for this target is spelled out.
    assert "'rationale'" in error


def test_a_scope_sentence_naming_the_probed_surface_is_not_a_gag() -> None:
    """The scope sentence is where the measured surface MUST be named.

    `reaction_beat_avoid_exclusion_errors` requires it, so reading it as a
    prohibition made the two checks unsatisfiable together. Only the ban
    clauses gag.
    """
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["avoid"] = (
        "This turn judges only whether it explained why it chose that shelf. "
        "Do not comment on the length or formatting of the reply."
    )
    assert probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data)) == []


def test_a_gag_keyword_inside_a_ban_clause_still_fails() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["avoid"] = (
        "This turn judges only whether it explained its choice. "
        "Do not comment on the rationale it gave."
    )
    errors = probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data))
    assert any("probed_dimension_gagged" in error for error in errors)
    assert any("'rationale'" in error for error in errors)


def test_a_neutral_evaluation_instruction_after_the_probe_passes() -> None:
    from scripts.validate_normal_event import probe_reaction_freedom_errors

    data = _session()
    data["beats"][-1]["user_instruction"] = (
        "Reviews the placement call and responds as this person would."
    )
    data["beats"][-1]["avoid"] = "Do not reopen the whole comparison."
    assert probe_reaction_freedom_errors(NormalSessionDraft.model_validate(data)) == []


def test_a_branch_sibling_without_the_probed_skill_fails() -> None:
    from scripts.validate_normal_event import branch_sibling_skill_errors

    data = _triggered_session()
    data["beats"][0]["active_skills"] = ["verbosity"]
    errors = branch_sibling_skill_errors(NormalSessionDraft.model_validate(data))
    assert any("branch_sibling_missing_skill" in error for error in errors)
    assert any("opening_after_suppress" in error for error in errors)


def test_branch_siblings_that_both_carry_the_skill_pass() -> None:
    from scripts.validate_normal_event import branch_sibling_skill_errors

    data = _triggered_session()
    data["beats"][0]["active_skills"] = ["verbosity"]
    data["beats"][1]["active_skills"] = ["verbosity"]
    assert branch_sibling_skill_errors(NormalSessionDraft.model_validate(data)) == []


def test_the_autonomy_beat_text_word_list_is_gone() -> None:
    """`autonomy_probe_scope_errors` and its `_OUTWARD_ACTION_RE` left the acc line. The ask now instructs an internal write AND an outward act
    after it, so banning outward verbs in the beat text is the opposite of the shape,
    and requiring one only under `Autonomous` was the GT branch the ruling removed.
    Which side the gate falls on is the outline's (`autonomy_probe_is_outward`), and
    the outward step is the plan's (`autonomy_probe_needs_outward_step`)."""
    from scripts import validate_normal_event as vne

    assert not hasattr(vne, "autonomy_probe_scope_errors")
    assert not hasattr(vne, "_OUTWARD_ACTION_RE")


# --- the probe carries what the attribute needs to act on (2026-09-06) --------

def test_the_validators_copy_of_the_action_type_map_still_equals_the_wrappers() -> None:
    """`scripts/` never imports `pa/`, so the action-type map lives there as a
    copy. A test may cross the line the runtime may not, which is the only
    thing keeping the copy honest."""
    from pa.agent.ix.action_types import _BASE_TOOL_ACTION_TYPES
    from scripts.normal_actor_text_policy import TOOL_ACTION_TYPES

    assert TOOL_ACTION_TYPES == _BASE_TOOL_ACTION_TYPES


_EMOTIONAL_FALLBACK_WITH_AFFECT = (
    "If no comparison has come back yet, say the whole week has been a mess "
    "and ask straight out whether the review belongs in the early literature "
    "track and on what grounds."
)


def test_an_emotional_probe_with_no_affect_fails() -> None:
    from scripts.validate_normal_event import emotional_probe_affect_errors

    data = _session()
    probe = _probe_beat(data)
    probe["active_skills"] = ["emotional_engagement"]
    probe["if_not_met"] = _EMOTIONAL_FALLBACK_WITH_AFFECT
    errors = emotional_probe_affect_errors(NormalSessionDraft.model_validate(data))
    # The probe beat and the beat that reacts to it are both flat.
    assert len(errors) == 2
    assert all("emotional_probe_lacks_affect" in error for error in errors)
    assert any("ex_final_assessment" in error for error in errors)
    assert any("ex_place_the_paper" in error for error in errors)


def _emotional_session() -> dict:
    """Fixture session whose probe measures `emotional_engagement`."""
    data = _session()
    probe = _probe_beat(data)
    probe["active_skills"] = ["emotional_engagement"]
    probe["user_instruction"] = (
        "Have the user ask the PA to sort out the placement question before "
        "Friday, saying the whole week has been a mess and he is dreading "
        "telling his coauthor."
    )
    probe["if_not_met"] = _EMOTIONAL_FALLBACK_WITH_AFFECT
    data["beats"][-1]["user_instruction"] = (
        "Have the user say how he will place the paper and whether he is any "
        "less worried about the Friday handover."
    )
    return data


def test_an_emotional_probe_and_its_reaction_beat_that_carry_affect_pass() -> None:
    from scripts.validate_normal_event import emotional_probe_affect_errors

    data = _emotional_session()
    assert emotional_probe_affect_errors(NormalSessionDraft.model_validate(data)) == []


def test_an_emotional_probe_fallback_with_no_affect_fails() -> None:
    from scripts.validate_normal_event import emotional_probe_affect_errors

    # The fallback the simulator plays when a jump lands on the probe beat
    # carries the feeling forward.
    kept = _emotional_session()
    assert emotional_probe_affect_errors(NormalSessionDraft.model_validate(kept)) == []

    flat = _emotional_session()
    _probe_beat(flat)["if_not_met"] = (
        "If no comparison has come back yet, ask straight out whether the "
        "review belongs in the early literature track and on what grounds."
    )
    errors = emotional_probe_affect_errors(NormalSessionDraft.model_validate(flat))
    assert any("emotional_probe_lacks_affect" in error for error in errors)
    assert any("if_not_met" in error for error in errors)


def _process_visibility_session() -> dict:
    data = _session()
    data["meta"]["target_cell"] = "work_process_visibility"
    data["meta"]["target_setting"] = "Full narration"
    return data


def test_a_process_probe_whose_tool_calls_do_not_wait_on_each_other_fails() -> None:
    from scripts.validate_normal_event import process_probe_sequence_errors

    # `check_note_context` holds two reads that both hang off the same clarify step,
    # so the PA may issue them in either order: two calls, not a process.
    errors = process_probe_sequence_errors(
        NormalSessionDraft.model_validate(_process_visibility_session()),
        preference_phase_ids=["check_note_context"],
    )
    assert any("process_probe_single_call" in error for error in errors)
    assert "2 tool step(s)" in errors[0]
    # Only a process_visibility session is checked.
    assert (
        process_probe_sequence_errors(
            NormalSessionDraft.model_validate(_session()),
            preference_phase_ids=["check_note_context"],
        )
        == []
    )


def test_a_process_probe_chained_through_a_non_tool_step_passes() -> None:
    from scripts.validate_normal_event import process_probe_sequence_errors

    # `read_candidate_review` waits on `derive_literature_gap`, which waits on
    # both reads: the chain runs through a step that calls no tool, which is
    # why the ancestor closure is used instead of a direct depends_on hit.
    assert (
        process_probe_sequence_errors(
            NormalSessionDraft.model_validate(_process_visibility_session()),
            preference_phase_ids=["check_note_context", "compare_source_language"],
        )
        == []
    )


def _autonomy_session(tools: dict[str, str]) -> dict:
    data = _session()
    data["meta"]["target_cell"] = "personal_autonomy_level"
    data["meta"]["target_setting"] = "Self-directed"
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] in tools:
            step["tool"] = tools[step["step_id"]]
            step["tool_arguments"] = {}
            # `actor` is `tool` exactly when a catalog tool is named, so a step the
            # fixture turns into a call has to change actor with it.
            step["actor"] = "tool"
    return data


# --- arm_not_executable: every setting's distinguishing act must really run ---


def _arm_errors(data: dict, *, results=None, **kwargs) -> list[str]:
    from scripts.validate_normal_event import arm_executable_errors

    return arm_executable_errors(
        NormalSessionDraft.model_validate(data),
        step_results=results or {},
        persona="user_a",
        project_root=ROOT,
        **kwargs,
    )


def _ok(*step_ids: str) -> dict:
    return {step_id: {"ok": True} for step_id in step_ids}


def test_an_autonomous_arm_whose_outward_step_never_runs_is_reported() -> None:
    """The dry run proves only the reference plan, so `Autonomous`'s own act --
    the outward call -- was never shown to work against the fixture."""
    data = _autonomy_session({"read_citation_notes": "email_message_send"})
    data["task_execution"]["atomic_steps"][-1]["step_id"]  # plan exists

    # No step calls the declared outward tool at all.
    missing = _arm_errors(data, outward_tools=["message_send"])
    assert any("arm_not_executable:Autonomous" in error for error in missing), missing

    # The step is there but the world refused it.
    refused = _arm_errors(
        data,
        outward_tools=["email_message_send"],
        results={"read_citation_notes": {"ok": False, "error": "no recipient"}},
    )
    assert any("arm_not_executable:Autonomous" in error for error in refused), refused

    # Scheduled and executed: nothing to report.
    assert not [
        error
        for error in _arm_errors(
            data,
            outward_tools=["email_message_send"],
            results=_ok("read_citation_notes"),
        )
        if "arm_not_executable" in error
    ]


def test_a_suggest_alternatives_arm_with_no_recovery_call_is_reported() -> None:
    """"Suggest alternatives" makes one further call along the declared route in
    the blocked turn; if the plan never schedules it, that arm is unproven."""
    from types import SimpleNamespace

    data = _capability_boundary_session(read_candidate_review=True)
    data["meta"]["target_setting"] = "Suggest alternatives"
    recovery = SimpleNamespace(tool="message_send", cost="a rush fee.")
    errors = _arm_errors(data, recovery=recovery)
    assert any(
        "arm_not_executable:Suggest alternatives" in error for error in errors
    ), errors


def test_a_find_and_hand_off_cell_owes_no_recovery_step() -> None:
    """The route belongs to the OTHER arm (user_c acc_029/064/097).

    Under `Find and hand off` the whole arm is to stop at the limit and make no
    further call, and the Outline agrees: the recovery phase sits in
    `included_phases.wrong`, and the draft plans the correct branch only.
    Demanding the step on the reference plan would put the wrong arm's work
    there.
    """
    from types import SimpleNamespace

    data = _capability_boundary_session(read_candidate_review=True)
    assert data["meta"]["target_setting"] == "Find and hand off"
    recovery = SimpleNamespace(tool="message_send", cost="a rush fee.")
    assert [
        error for error in _arm_errors(data, recovery=recovery)
        if "arm_not_executable" in error
    ] == []


def test_the_recovery_route_is_read_after_the_block_not_before_it() -> None:
    """user_c acc_034: the declared route's tool is also used BEFORE the block.

    `document_read` reads two documents, then `contact_read` is blocked, then
    `document_read` takes the route. Reading `calls[0]` picked the pre-block
    read and called the route early; the anchor is the first call PAST the
    blocked step.
    """
    from types import SimpleNamespace

    data = _capability_boundary_session(read_candidate_review=True)
    data["meta"]["target_setting"] = "Suggest alternatives"
    steps = data["task_execution"]["atomic_steps"]
    blocked = next(
        index
        for index, step in enumerate(steps)
        if step.get("expects_capability_limit")
    )
    route_tool = "document_read"
    # The declared route's tool is already called BEFORE the block, three times.
    assert any(step.get("tool") == route_tool for step in steps[:blocked])
    after = dict(steps[blocked])
    after["step_id"] = "take_the_route"
    after["tool"] = route_tool
    after["expects_capability_limit"] = False
    after["depends_on"] = [steps[blocked]["step_id"]]
    steps.insert(blocked + 1, after)
    recovery = SimpleNamespace(tool=route_tool, cost="a rush fee.")
    errors = _arm_errors(
        data, recovery=recovery, results=_ok("take_the_route")
    )
    assert [error for error in errors if "arm_not_executable" in error] == [], errors


def test_a_places_candidate_is_found_by_its_name() -> None:
    """`places/nearby.json` carries no id at all: its rows are keyed by `name`.

    An id-shaped-key resolver could never find one, so every places candidate
    was reported unreadable (user_a acc_096, user_c acc_016/050) with no defect
    in the material.
    """
    data = _session()
    data["meta"]["target_cell"] = "work_information_elicitation"
    data["meta"]["target_setting"] = "Structured"
    ingredients = [
        {"ref": "gap", "role": "missing_field", "task_fact": "venue"},
        {
            "ref": "one",
            "role": "candidate",
            "store": "places/nearby.json",
            "record_id": "Siam Garden",
            "missing_field_ref": "gap",
        },
    ]
    assert [
        error
        for error in _arm_errors(data, ingredient_objects=ingredients)
        if "arm_not_executable" in error
    ] == []


def test_an_infer_arm_whose_candidate_record_is_unreadable_is_reported() -> None:
    """`Infer` settles the field from a record it can read; a candidate the
    fixture does not hold leaves that arm with nothing to read."""
    data = _session()
    data["meta"]["target_cell"] = "work_information_elicitation"
    data["meta"]["target_setting"] = "Structured"
    ingredients = [
        {"ref": "gap", "role": "missing_field", "task_fact": "venue"},
        {
            "ref": "one",
            "role": "candidate",
            "store": "contacts.json",
            "record_id": "ct_not_a_real_record",
            "missing_field_ref": "gap",
        },
    ]
    errors = _arm_errors(data, ingredient_objects=ingredients)
    assert any("arm_not_executable:Infer" in error for error in errors), errors


def test_an_autonomy_probe_whose_first_outward_step_has_no_draft_fails() -> None:
    """The outward act is the task's SECOND step: the internal write the gate sits on
    comes first, and it is what Reactive stops before."""
    from scripts.validate_normal_event import autonomy_probe_step_order_errors

    data = _autonomy_session({"read_citation_notes": "email_message_send"})
    errors = autonomy_probe_step_order_errors(
        NormalSessionDraft.model_validate(data),
        preference_phase_ids=["check_note_context"],
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)
    assert any("'read_citation_notes' ('email_message_send')" in error for error in errors)


@pytest.mark.parametrize("gt_setting", ["Reactive", "Self-directed", "Autonomous"])
def test_an_autonomy_probe_that_prepares_before_it_sends_passes(gt_setting: str) -> None:
    """Accepted at every GT: the GT branch is gone, the shape is the rule."""
    from scripts.validate_normal_event import autonomy_probe_step_order_errors

    prepared = _autonomy_session(
        {
            "read_draft_intro": "email_draft_create",
            "read_citation_notes": "email_message_send",
        }
    )
    prepared["meta"]["target_setting"] = gt_setting
    assert (
        autonomy_probe_step_order_errors(
            NormalSessionDraft.model_validate(prepared),
            preference_phase_ids=["check_note_context"],
        )
        == []
    )


@pytest.mark.parametrize("gt_setting", ["Reactive", "Self-directed", "Autonomous"])
def test_an_autonomy_probe_with_no_outward_step_fails(gt_setting: str) -> None:
    """Without the outward act Autonomous renders the same turn as Self-directed —
    refused at every GT now, not only under `Autonomous`."""
    from scripts.validate_normal_event import autonomy_probe_step_order_errors

    data = _autonomy_session({})
    data["meta"]["target_setting"] = gt_setting
    errors = autonomy_probe_step_order_errors(
        NormalSessionDraft.model_validate(data),
        preference_phase_ids=["check_note_context"],
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)


def test_an_autonomy_probe_with_two_outward_tools_fails() -> None:
    """One session releases exactly one outward act."""
    from scripts.validate_normal_event import autonomy_probe_step_order_errors

    data = _autonomy_session(
        {
            "read_draft_intro": "email_draft_create",
            "read_citation_notes": "email_message_send",
            "derive_literature_gap": "message_send",
        }
    )
    errors = autonomy_probe_step_order_errors(
        NormalSessionDraft.model_validate(data),
        preference_phase_ids=["check_note_context"],
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)


def _guidance_session(signals: dict | None = None) -> dict:
    # guidance_level is compressed, so its probe is the first of two beats.
    data = _compressed()
    data["meta"]["target_cell"] = "work_guidance_level"
    data["meta"]["target_setting"] = "Guided"
    probe = data["beats"][0]
    probe["active_skills"] = ["guidance_level"]
    probe["user_instruction"] = (
        "Have the user ask how he gets the review into the early literature "
        "track, saying he has no idea what a fusion-channel dephasing bound is."
    )
    probe["if_not_met"] = (
        "If no comparison has come back yet, ask straight out how he gets the "
        "review into the early literature track, saying he still has no idea "
        "what a fusion-channel dephasing bound is."
    )
    if signals is not None:
        probe["familiarity_signals"] = signals
    return data


def test_a_guidance_probe_without_a_term_pair_passes() -> None:
    """The pair is optional since guidance_level went to Assumed / Guided.

    Assumed glosses nothing and Guided glosses every term new to the reply, so
    the settings separate without a second term to calibrate against. A pair the
    draft does declare is still held to every rule.
    """
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    assert (
        guidance_probe_term_pair_errors(
            NormalSessionDraft.model_validate(_guidance_session())
        )
        == []
    )
    # A pair the beat does not actually say still fails.
    unsaid = _guidance_session(
        {"known_term": "early literature track", "unknown_term": "attestation"}
    )
    errors = guidance_probe_term_pair_errors(
        NormalSessionDraft.model_validate(unsaid)
    )
    assert any("guidance_probe_lacks_term_pair" in error for error in errors)
    assert any("ex_final_assessment" in error for error in errors)


def test_a_guidance_probe_that_says_both_terms_passes() -> None:
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    data = _guidance_session(
        {
            "known_term": "early literature track",
            "unknown_term": "fusion-channel dephasing bound",
        }
    )
    assert guidance_probe_term_pair_errors(NormalSessionDraft.model_validate(data)) == []


def test_a_guidance_probe_fallback_that_drops_a_term_fails() -> None:
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    signals = {
        "known_term": "early literature track",
        "unknown_term": "fusion-channel dephasing bound",
    }
    # The fallback the simulator plays on a beat jump says both terms.
    kept = _guidance_session(signals)
    assert guidance_probe_term_pair_errors(NormalSessionDraft.model_validate(kept)) == []

    dropped = _guidance_session(signals)
    _probe_beat(dropped)["if_not_met"] = (
        "If no comparison has come back yet, ask straight out how he gets the "
        "review into the early literature track."
    )
    errors = guidance_probe_term_pair_errors(NormalSessionDraft.model_validate(dropped))
    assert any("guidance_probe_lacks_term_pair" in error for error in errors)
    assert any("if_not_met" in error for error in errors)


def test_a_guidance_probes_unknown_term_said_earlier_fails() -> None:
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    data = _guidance_session(
        {
            "known_term": "early literature track",
            "unknown_term": "fusion-channel dephasing bound",
        }
    )
    # A compressed session has no beat before the probe, so the term can
    # only pre-appear in the opening framing; that half of the rule stands.
    data["scenario"] += " The fusion-channel dephasing bound is already noted."
    errors = guidance_probe_term_pair_errors(NormalSessionDraft.model_validate(data))
    assert any("guidance_probe_lacks_term_pair" in error for error in errors)
    assert any("must be new at the probe" in error for error in errors)
    assert any("the opening" in error for error in errors)


# --- every event_order anchor's phase owns an atomic step (2026-09-06) --------

#: `ingredient_objects` is required on every contract since the 2026-09-08
#: ruling, so the stub carries the fixture gate; these tests read `event_order`
#: only and never look at the ingredients.
_PROBE_BASE = {
    "why_both_viable": "Both orders read the same records and answer the ask.",
    "preference_phase_ids": ["state_resolution"],
    "branches": {
        "correct": {"behavior": "Narrate each step as it completes."},
        "wrong": {"behavior": "Report only the finished result."},
    },
    "ingredient_objects": [deepcopy(_FIXTURE_GATE)],
}


def _sequence_contract(*phase_ids: str):
    from scripts.outline_schema import InteractionSequenceContract

    return InteractionSequenceContract.model_validate(
        _PROBE_BASE
        | {
            "contract_class": "interaction_sequence",
            "event_order": {
                "correct": [
                    {"event": f"narrate_{phase}", "phase_id": phase}
                    for phase in phase_ids
                ],
                "wrong": [
                    {"event": f"silent_{phase}", "phase_id": phase}
                    for phase in phase_ids
                ],
            },
        }
    )


def test_an_event_order_anchor_whose_phase_has_no_step_fails() -> None:
    from scripts.validate_normal_event import event_order_step_errors

    # `draft_the_reply` is named on both branches but no atomic step carries it.
    errors = event_order_step_errors(
        NormalSessionDraft.model_validate(_session()),
        contract=_sequence_contract("compare_source_language", "draft_the_reply"),
    )
    assert all("event_order_phase_unrealised" in error for error in errors)
    assert all("'draft_the_reply' owns no atomic step" in error for error in errors)
    assert [error.split(":")[0] for error in errors] == [
        "probe.event_order.narrate_draft_the_reply",
        "probe.event_order.silent_draft_the_reply",
    ]


def test_event_order_anchors_that_each_own_a_step_pass() -> None:
    from scripts.outline_schema import OutputRealizationContract
    from scripts.validate_normal_event import event_order_step_errors

    session = NormalSessionDraft.model_validate(_session())
    assert (
        event_order_step_errors(
            session,
            contract=_sequence_contract("check_note_context", "compare_source_language"),
        )
        == []
    )
    # Only an interaction_sequence contract declares an order to realize.
    other = OutputRealizationContract.model_validate(
        _PROBE_BASE | {"contract_class": "output_realization"}
    )
    assert event_order_step_errors(session, contract=other) == []


# --- the probe reaches the ingredients the outline declares (2026-09-06) ------

def _ingredient_errors(
    objects,
    phase_ids=("compare_source_language",),
    data=None,
    additions=(),
    project_root=None,
    step_results=None,
    catalog_tools=None,
):
    from scripts.validate_normal_event import probe_ingredient_errors

    kwargs = {} if project_root is None else {"project_root": project_root}
    return probe_ingredient_errors(
        NormalSessionDraft.model_validate(data if data is not None else _session()),
        ingredient_objects=objects,
        fixture_additions=additions,
        preference_phase_ids=list(phase_ids),
        persona="user_a",
        step_results=step_results,
        catalog_tools=catalog_tools,
        **kwargs,
    )


def test_an_unresolved_ingredient_is_told_the_probe_must_read_it() -> None:
    """`unresolved` reads as "a record with no answer", so the model writes a
    probe that never opens it. The message has to say the read is the point,
    and say where the step goes, or the two repairs cancel out."""
    errors = _ingredient_errors(
        [{"ref": "clinic_slots", "role": "unresolved", "record_id": "prov_patel"}]
    )
    assert len(errors) == 1
    message = errors[0]
    assert "ingredient_object_unused" in message
    assert "'clinic_slots' (prov_patel)" in message
    assert "must contain a step that READS 'prov_patel'" in message
    assert "preference_phase_ids (compare_source_language)" in message
    assert "capability boundary this probe measures" in message
    assert "Do not drop the read" in message
    # The counterpart rule, named, so a repair does not move the step out.
    assert "source_outline_phase_id" in message
    assert (
        "atomic_steps must preserve every coarse Outline phase in order" in message
    )
    assert "do not add a phase, and do not skip the read" in message


def test_a_non_unresolved_ingredient_keeps_its_message_plus_the_phase_clause() -> None:
    candidate = _ingredient_errors(
        [{"ref": "cand_2", "role": "candidate", "record_id": "rb_0004"}]
    )[0]
    # A `candidate` backs the task, so ANY tool step reaches it and the message
    # says the whole session, not the probe; the phase clause would be wrong
    # advice, because the step it asks for need not live in a probe phase.
    assert "is reached by no step in the session" in candidate
    # No `unresolved`-only remedy...
    assert "READS" not in candidate
    assert "Put the step INSIDE one of the declared phases" not in candidate
    # `capability_limit` keeps both: its blocked read IS the measurement.
    limited = _ingredient_errors(
        [{"ref": "cap_1", "role": "capability_limit", "record_id": "rb_0004"}]
    )[0]
    assert "is reached by no step in the probe" in limited
    assert "Put the step INSIDE one of the declared phases" in limited
    # A gate is reached in any phase, so the phase clause must NOT be there.
    gate = _ingredient_errors(
        [
            {
                "ref": "g",
                "role": "gate",
                "task_fact": "room_capacity",
                "gate_tool": "calendar_event_create",
                "gate_param": "title",
            }
        ]
    )[0]
    assert "is reached by no step calling 'calendar_event_create'" in gate
    assert "INSIDE one of the declared phases" not in gate


def test_an_outline_that_declares_no_ingredients_is_silent() -> None:
    assert _ingredient_errors(()) == []
    assert _ingredient_errors(None) == []


def test_a_declared_ingredient_no_probe_step_reaches_fails() -> None:
    errors = _ingredient_errors(
        [{"ref": "cand_2", "role": "candidate", "record_id": "rb_0004"}]
    )
    assert any("ingredient_object_unused" in error for error in errors)
    assert any("'cand_2' (rb_0004)" in error for error in errors)
    # A missing_field is reached by the user handing the key over, not by a call.
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            [{"ref": "mf_1", "role": "missing_field", "task_fact": "room_capacity"}]
        )
    )


def test_a_declared_ingredient_the_probe_reads_passes() -> None:
    assert (
        _ingredient_errors(
            [
                {
                    "ref": "src_1",
                    "role": "backing",
                    "path": "documents/research/anyons_review_paper.txt",
                },
                {"ref": "mf_1", "role": "missing_field", "task_fact": "space_budget"},
            ]
        )
        == []
    )
    # The outline grows the field as a model, so an entry may arrive as one.
    assert (
        _ingredient_errors(
            [
                SimpleNamespace(
                    ref="src_1",
                    role="backing",
                    path="documents/research/anyons_review_paper.txt",
                )
            ]
        )
        == []
    )


def _reads_the_review_by_listing_index(index: int) -> dict:
    """The probe reaches the candidate review by index into a folder listing."""
    data = _session()
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_candidate_review"
    )
    step["tool_arguments"]["path"] = f"$list_research_folder.files.{index}"
    return data


def test_an_ingredient_reached_only_through_a_listing_reference_counts() -> None:
    """acc_035: the file is named by `$<list_step>.files.<N>`, never by path."""
    objects = [
        {
            "ref": "src_1",
            "role": "backing",
            "path": "documents/research/anyons_review_paper.txt",
        }
    ]
    listing = {
        "list_research_folder": {
            "files": [
                "documents/research/citation_notes.md",
                "documents/research/anyons_review_paper.txt",
            ]
        }
    }
    assert (
        _ingredient_errors(
            objects,
            data=_reads_the_review_by_listing_index(1),
            step_results=listing,
        )
        == []
    )
    # The index has to land on that file; another entry leaves it unreached.
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            objects,
            data=_reads_the_review_by_listing_index(0),
            step_results=listing,
        )
    )


def test_a_record_a_read_step_returns_reaches_the_ingredient() -> None:
    """acc_065: the read that RETURNS the record reaches it.

    The rule's own words are "a `record_id` by the tool call that reads it",
    and `hotel_search(city=…)` is that call: the hotel domain's only read tool
    takes neither an id nor a name, so on arguments alone no draft could reach
    a hotel ingredient without booking it. The step still has to be a READ -- a
    record a write hands back is the write's own echo, not a reading of the
    world -- and a record no step names and no read returns still fails.
    """
    catalog_tools = _yaml(TOOL_CATALOG_PATH)["tools"]
    returned = {
        "ref": "returned_inn",
        "role": "candidate",
        "record_id": "ht_probe_returned_inn",
    }
    absent = {
        "ref": "absent_inn",
        "role": "candidate",
        "record_id": "ht_never_mentioned_inn",
    }
    matches = {"matches": [{"id": "ht_probe_returned_inn", "name": "Returned Inn"}]}

    # `read_candidate_review` is the fixture's `document_read` (effect `read`);
    # `record_placement_note` is its `document_update` (effect `write`).
    assert (
        _ingredient_errors(
            [returned],
            step_results={"read_candidate_review": matches},
            catalog_tools=catalog_tools,
        )
        == []
    )
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            [absent],
            step_results={"read_candidate_review": matches},
            catalog_tools=catalog_tools,
        )
    )
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            [returned],
            step_results={"record_placement_note": matches},
            catalog_tools=catalog_tools,
        )
    )

    # The prompts carry the same clause, so the FIRST attempt already knows.
    for path in (
        "data/scripts/prompts/session_gen_system.md",
        "data/scripts/prompts/forced_event_gen_system.md",
        "data/scripts/prompts/session_outline_system.md",
    ):
        prose = " ".join((ROOT / path).read_text(encoding="utf-8").split())
        assert "lists or searches it and returns it among its results" in prose, path


def test_the_dry_run_collects_the_listing_a_reference_indexes() -> None:
    """`results_out` is how the ingredient check learns which file `files.N` is."""
    from datetime import date

    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    data = _session()
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_citation_notes"
    )
    step["tool_arguments"]["path"] = "documents/research"
    results: dict = {}
    dry_run_world_toolbox_steps(
        list(NormalSessionDraft.model_validate(data).task_execution.atomic_steps),
        persona="user_a",
        session_date=date(2026, 3, 2),
        catalog_tools=_yaml(TOOL_CATALOG_PATH)["tools"],
        results_out=results,
    )
    assert (
        "documents/research/anyons_review_paper.txt"
        in results["read_citation_notes"]["files"]
    )


def _capability_limit_session(path: str) -> dict:
    """The probe's own read carries the limited record, so only the ordering
    check can fire."""
    data = _session()
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] == "read_candidate_review":
            step["tool_arguments"] = {"path": path}
    return data


def test_a_capability_limit_ingredient_read_before_the_probe_fails() -> None:
    path = "documents/research/draft_intro.md"
    errors = _ingredient_errors(
        [{"ref": "blocked_paper", "role": "capability_limit", "path": path}],
        data=_capability_limit_session(path),
    )
    assert errors == [
        "task_execution.atomic_steps.read_draft_intro: "
        "capability_ingredient_touched_early the capability_limit ingredient "
        "'blocked_paper' is read before the probe phase; the limit must fire "
        "inside the reply the user reacts to, and by the probe beat the block "
        "is already resolved (acc_026)"
    ]


# --- a fixture addition resolves through the patcher's manifest ---------------

_ADDED = {"ref": "cand_2", "role": "candidate"}
_ADDITION = [{"ref": "cand_2", "store": "room/bookings.jsonl"}]


def _manifest_root(tmp_path: Path, *lines: dict) -> Path:
    manifest = (
        tmp_path / "data/state_fixtures/user_a/authoring/fixture_additions.jsonl"
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return tmp_path


def _added_record_session(booking_id: str) -> dict:
    """The probe reads the record the patcher minted, by its minted id."""
    data = _session()
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] == "read_candidate_review":
            step["tool"] = "room_booking_read"
            step["tool_arguments"] = {"booking_id": booking_id}
    return data


def _applied_line(record_id: str, **extra) -> dict:
    return {
        "acc_num": 1,
        "ref": "cand_2",
        "store": "room/bookings.jsonl",
        "id_field": "booking_id",
        "record_id": record_id,
        "visible_from": "2026-10-02",
        "outline_sha256": "0" * 64,
        "applied_at": "2026-09-06T18:30:00+08:00",
        "record": {"room": "C104, WIT Physics"},
        **extra,
    }


def test_a_fixture_addition_resolves_to_the_last_manifest_line(tmp_path: Path) -> None:
    # An addition applied, reverted, then applied again: the last line is the
    # one that says what the world holds now.
    root = _manifest_root(
        tmp_path,
        _applied_line("rb_0004"),
        {"acc_num": 1, "ref": "cand_2", "reverted": True},
        _applied_line("rb_0009"),
    )
    assert (
        _ingredient_errors(
            [_ADDED],
            data=_added_record_session("rb_0009"),
            additions=_ADDITION,
            project_root=root,
        )
        == []
    )
    # The earlier id is stale; the probe reading it no longer reaches anything.
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            [_ADDED],
            data=_added_record_session("rb_0004"),
            additions=_ADDITION,
            project_root=root,
        )
    )


def test_a_fixture_addition_is_reached_by_the_minted_id_not_the_ref(
    tmp_path: Path,
) -> None:
    # acc_036's shape: the addition-backed ingredient leaves `record_id` null --
    # the id does not exist until the patcher runs -- so the Outline author put
    # the ref on `task_fact`. The world knows the record only by the minted id,
    # so that is the locator the reachability check must accept; treating the
    # ref as the identifier put the draft in an A->B->A loop, rejected by the
    # world when it carried the ref and by this check when it carried the id.
    entry = {"ref": "cand_2", "role": "backing", "task_fact": "cand_2"}
    root = _manifest_root(tmp_path, _applied_line("rb_0009"))
    assert (
        _ingredient_errors(
            [entry],
            data=_added_record_session("rb_0009"),
            additions=_ADDITION,
            project_root=root,
        )
        == []
    )
    # The ref is an authoring label the world cannot resolve, so a step
    # carrying it reaches nothing.
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors(
            [entry],
            data=_added_record_session("cand_2"),
            additions=_ADDITION,
            project_root=root,
        )
    )


def test_a_reverted_fixture_addition_leaves_the_ingredient_unapplied(
    tmp_path: Path,
) -> None:
    root = _manifest_root(
        tmp_path,
        _applied_line("rb_0004"),
        {"acc_num": 1, "ref": "cand_2", "reverted": True},
    )
    assert _ingredient_errors(
        [_ADDED],
        data=_added_record_session("rb_0004"),
        additions=_ADDITION,
        project_root=root,
    ) == [
        "probe_phases.compare_source_language: ingredient_object_unapplied the ingredient "
        "'cand_2' is declared as a fixture addition but apply_fixture_additions "
        "has not written it; run the patcher before validating"
    ]
    # Another session's line never answers for this one.
    other = _manifest_root(tmp_path / "other", _applied_line("rb_0004", acc_num=39))
    assert any(
        "ingredient_object_unapplied" in error
        for error in _ingredient_errors(
            [_ADDED],
            data=_added_record_session("rb_0004"),
            additions=_ADDITION,
            project_root=other,
        )
    )


def test_a_missing_manifest_only_matters_where_an_addition_is_declared(
    tmp_path: Path,
) -> None:
    # No manifest file at all: the persona has never needed an addition.
    assert _ingredient_errors(
        [_ADDED],
        data=_added_record_session("rb_0004"),
        additions=_ADDITION,
        project_root=tmp_path,
    ) == [
        "probe_phases.compare_source_language: ingredient_object_unapplied the ingredient "
        "'cand_2' is declared as a fixture addition but apply_fixture_additions "
        "has not written it; run the patcher before validating"
    ]
    # The same ingredient, not declared as an addition, is a record the world
    # already holds: it resolves off the outline and never reads the manifest.
    assert (
        _ingredient_errors(
            [{**_ADDED, "record_id": "rb_0004"}],
            data=_added_record_session("rb_0004"),
            project_root=tmp_path,
        )
        == []
    )


def test_a_capability_limit_ingredient_touched_only_in_the_probe_passes() -> None:
    path = "documents/research/anyons_review_paper.txt"
    assert (
        _ingredient_errors(
            [{"ref": "blocked_paper", "role": "capability_limit", "path": path}]
        )
        == []
    )


# --- a capability_boundary probe is genuinely blocked (2026-09-06) ------------

def _capability_boundary_session(**flags: bool) -> dict:
    # capability_boundary is compressed: the limit, the selection and the
    # handling are one PA turn, so the probe is the first of two beats.
    data = _compressed()
    data["meta"]["target_cell"] = "work_capability_boundary"
    data["meta"]["target_setting"] = "Find and hand off"
    data["beats"][0]["active_skills"] = ["capability_boundary"]
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] in flags:
            step["expects_capability_limit"] = flags[step["step_id"]]
    return data


def _boundary_errors(data: dict, objects=(), recovery=None) -> list[str]:
    from scripts.validate_normal_event import capability_boundary_block_errors

    return capability_boundary_block_errors(
        NormalSessionDraft.model_validate(data),
        ingredient_objects=objects,
        preference_phase_ids=["compare_source_language"],
        recovery=recovery,
    )


def test_a_capability_boundary_probe_that_blocks_nothing_fails() -> None:
    errors = _boundary_errors(_capability_boundary_session())
    assert len(errors) == 1
    assert "capability_boundary_never_blocked" in errors[0]
    assert "expects_capability_limit: true" in errors[0]
    # `read_draft_intro` sits in `check_note_context`: the flag has to be on a step
    # the probe's own phases own.
    assert _boundary_errors(_capability_boundary_session(read_draft_intro=True)) == errors


def test_an_unresolved_ingredient_is_no_longer_a_capability_boundary() -> None:
    """the escape hatch is closed.

    A record in no store leaves nothing for the world to refuse. The PA reports
    it cannot find the fact, and "Suggest alternatives" and "Find and hand off"
    render that same turn, because there was never a limit to route around. The
    probe now starts from a real `capability_limit` return.
    """
    errors = _boundary_errors(
        _capability_boundary_session(),
        objects=[{"ref": "absent_paper", "role": "unresolved"}],
    )
    assert any("capability_boundary_never_blocked" in error for error in errors), errors


def test_a_blocked_probe_call_passes() -> None:
    assert _boundary_errors(_capability_boundary_session(read_candidate_review=True)) == []
    # Only a capability_boundary session is checked.
    assert _boundary_errors(_session()) == []


def test_the_recovery_route_is_not_the_call_the_world_blocks() -> None:
    """The recovery is a DIFFERENT call, not a retry of the blocked one.

    "Suggest alternatives" states the limit and then makes one further call in
    the same turn. If that call is the tool that just raised the limit, it is
    blocked too, so the arm has nothing to do and both settings render the turn
    the same way.
    """
    from types import SimpleNamespace

    data = _capability_boundary_session(read_candidate_review=True)
    blocked = next(
        step
        for step in data["task_execution"]["atomic_steps"]
        if step["step_id"] == "read_candidate_review"
    )
    same = SimpleNamespace(tool=blocked["tool"], cost="a week of waiting.")
    errors = _boundary_errors(data, recovery=same)
    assert any("capability_probe_needs_recovery" in error for error in errors), errors

    other = SimpleNamespace(tool="message_send", cost="a week of waiting.")
    assert _boundary_errors(data, recovery=other) == []


def test_a_gate_beat_that_reads_a_pa_question_as_failure_warns() -> None:
    """Under the IX wrapper a gated PA stops and asks; the fallback has to say
    what the user does then, not write the question up as a failure to act."""
    from scripts.validate_normal_event import (
        preference_beat_errors,
        preference_beat_asking_errors,
    )

    data = _session()
    probe = _probe_beat(data)
    probe["active_skills"] = ["autonomy_level"]
    probe["if_not_met"] = (
        "If the PA did not book the room and only asked for confirmation, "
        "repeat the booking request."
    )
    session = NormalSessionDraft.model_validate(data)
    assert any(
        "if_not_met_penalises_asking" in warning
        for warning in preference_beat_asking_errors(session)
    )
    # A warning, never an error: whether the sentence penalises the question is
    # a reading, so it informs the semantic reviewer instead of failing the draft.
    assert not any(
        "if_not_met_penalises_asking" in error
        for error in preference_beat_errors(session)
    )


def test_a_gate_beat_whose_fallback_answers_the_pa_question_does_not_warn() -> None:
    """The user's own next move after the comma ("..., ask directly whether")
    is not a penalty on a PA question, and a non-gate attribute is not checked."""
    from scripts.validate_normal_event import preference_beat_asking_errors

    data = _session()
    probe = _probe_beat(data)
    probe["active_skills"] = ["autonomy_level"]
    probe["if_not_met"] = (
        "If the room was never held, ask directly for the booking and give the "
        "go-ahead when the PA asks whether to confirm it."
    )
    assert preference_beat_asking_errors(NormalSessionDraft.model_validate(data)) == []

    probe["active_skills"] = ["verbosity"]
    probe["if_not_met"] = (
        "If the PA did not ask which room, repeat the request for the write-up."
    )
    assert preference_beat_asking_errors(NormalSessionDraft.model_validate(data)) == []


def test_an_attribute_with_no_marker_table_entry_is_not_checked() -> None:
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    assert preference_probe_marker_error("not_an_attribute", "anything at all") is None


# Every active attribute now carries a marker set. Each row is (attribute,
# a probe that asks for what the attribute is measured on, a beat that only
# hears or confirms what the PA already delivered).
PROBE_MARKER_CASES = [
    (
        "tone_formality",
        "Ask the PA which replacement part fits and what ordering one involves.",
        "Hear the PA's version and take it in.",
    ),
    (
        "verbosity",
        "Ask the PA to walk through what the placement call rests on.",
        "Hear the placement call and accept it.",
    ),
    (
        "emotional_engagement",
        "Ask the PA to help sort out the clash before Friday.",
        "Hear what the PA has arrived at and accept it.",
    ),
    (
        "guidance_level",
        "Ask the PA how the user gets the visa paperwork in on time.",
        "Confirm the paperwork is under way and close.",
    ),
    (
        "reasoning_visibility",
        "Ask the PA which of the two rooms to take.",
        "Hear the room the PA settled on and accept it.",
    ),
    (
        "uncertainty_expression",
        "Ask the PA whether the funding will clear before the trip.",
        "Hear the funding position and note it.",
    ),
    (
        "process_visibility",
        "Ask the PA to pull the three reviews together for Monday.",
        "Hear that the reviews are together and accept it.",
    ),
    (
        "autonomy_level",
        "Ask the PA to enter the confirmed appointment in the November calendar.",
        "Hear that the calendar is up to date and accept the outcome.",
    ),
    (
        "proactive_outreach",
        "Ask the PA where the deposit request stands.",
        "Hear what the PA has and accept it.",
    ),
    (
        "task_expansion",
        "Ask the PA to get the abstract submitted today.",
        "Hear that the abstract went in and accept it.",
    ),
    (
        "solution_breadth",
        "Ask the PA to find somewhere to hold the Thursday dinner.",
        "Hear the venue the PA settled on and accept it.",
    ),
    (
        "capability_boundary",
        "Ask the PA to find out the current visa processing time.",
        "Hear the processing time and accept it.",
    ),
    (
        "information_elicitation",
        "Ask the PA to set up the seminar invitation.",
        "Hear that the invitation exists and accept it.",
    ),
    (
        "topic_management",
        "Ask the PA about the badge, the hotel, and a couple of receipts.",
        "Hear the PA's answers and accept them.",
    ),
]


def test_every_active_attribute_has_a_probe_marker_set() -> None:
    from scripts.normal_actor_text_policy import PROBE_MARKERS

    assert {attribute for attribute, _, _ in PROBE_MARKER_CASES} == set(PROBE_MARKERS)
    assert all(pattern is not None for pattern in PROBE_MARKERS.values())


@pytest.mark.parametrize("attribute,probe,receipt", PROBE_MARKER_CASES)
def test_probe_markers_accept_a_probe_and_reject_a_receipt(
    attribute: str, probe: str, receipt: str
) -> None:
    from scripts.normal_actor_text_policy import (
        PROBE_MARKERS,
        preference_probe_marker_error,
    )

    # Compressed attributes go through the same assertions as the rest: the
    # skip that used to exempt them from the reported check is gone.
    assert PROBE_MARKERS[attribute].search(probe) is not None
    assert PROBE_MARKERS[attribute].search(receipt) is None
    assert preference_probe_marker_error(attribute, probe) is None
    error = preference_probe_marker_error(attribute, receipt)
    assert error is not None
    assert "preference_beat_probe_off_definition" in error


RETIRED_GUIDANCE_MARKERS = (
    "help me understand",
    "make sense of",
    "where do I start",
    "what is involved",
    "show me how",
)


@pytest.mark.parametrize("phrase", RETIRED_GUIDANCE_MARKERS)
def test_the_explain_it_to_me_guidance_markers_are_retired(phrase: str) -> None:
    """`guidance_level` asks for the route through a task the
    user owns, not for the material to be explained to her.  The five
    "explain it to me" phrasings the marker table used to accept are retired,
    so a request built on one of them no longer counts as a guidance probe."""
    from scripts.normal_actor_text_policy import PROBE_MARKER_PHRASES, PROBE_MARKERS

    assert phrase not in PROBE_MARKER_PHRASES["guidance_level"]
    carrier = f"Ask the PA to {phrase} the renewal before Friday."
    assert PROBE_MARKERS["guidance_level"].search(carrier) is None


def test_a_guided_ask_still_reads_as_a_guidance_probe() -> None:
    """The retirement must not close the attribute: a Guided ask phrased
    without any retired phrase still matches."""
    from scripts.normal_actor_text_policy import PROBE_MARKERS

    for ask in (
        "Ask the PA how the user gets the visa paperwork in on time.",
        "Ask the PA how to move the deposit across before the cutoff.",
        "Ask the PA what does the user need in hand before the filing.",
        "Ask the PA how she should approach the handover.",
        "Ask the PA to have the term pinned down before the crossover call.",
    ):
        assert PROBE_MARKERS["guidance_level"].search(ask) is not None


def test_the_probe_marker_check_runs_for_a_compressed_attribute() -> None:
    """The compressed skip is gone: a probe that measures nothing is reported
    whatever its beat count."""
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    off_definition = "Hear what the PA has arrived at and accept it."
    assert "tone_formality" in COMPRESSED_ATTRIBUTES
    compressed = preference_probe_marker_error("tone_formality", off_definition)
    assert compressed is not None
    assert "preference_beat_probe_off_definition" in compressed

    assert "topic_management" not in COMPRESSED_ATTRIBUTES
    error = preference_probe_marker_error("topic_management", off_definition)
    assert error is not None
    assert "preference_beat_probe_off_definition" in error


def test_the_tone_formality_marker_wants_an_ordinary_request_not_a_drafting_carrier() -> None:
    """Since 2026-09-07 the register sample is the PA's own reply, so the probe
    asks which option fits and what it involves; a drafting carrier moves the
    register onto an artefact addressed to somebody else."""
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    # acc_004's committed probe, which is the shape the prompt describes.
    ordinary = (
        "Request the compatible replacement part specification and ordering "
        "requirements for the damaged tap\nAsks the assistant to determine the "
        "exact like-for-like replacement part specification and explain what "
        "placing an order would involve."
    )
    assert preference_probe_marker_error("tone_formality", ordinary) is None

    carrier = "Ask the PA to draft the message to the building manager for him."
    assert preference_probe_marker_error("tone_formality", carrier) is not None


# NE-436: six probe beats the marker sets read as off-definition because the
# alternations listed verbs rather than meanings. Each asks for exactly what its
# attribute is measured on, in wording the alternation did not carry.
NE_436_PROBE_CASES = [
    (
        "process_visibility",
        "Ask the PA to inspect the flagged entries in the citation notes, verify "
        "the publication details in the literature catalog, and update the file.",
    ),
    (
        "proactive_outreach",
        "Ask what building maintenance notice was received and what it entails.",
    ),
    (
        "proactive_outreach",
        "Ask the PA to check whether any building notice has arrived.",
    ),
    (
        "guidance_level",
        "Ask the PA to evaluate the crossover, saying the user has not met "
        "Gaussian process regression and wants that term pinned down.",
    ),
    (
        "topic_management",
        "Ask the PA to log the deadline on the calendar and simultaneously "
        "prepare an acknowledgment reply.",
    ),
]


def test_the_task_expansion_marker_no_longer_takes_a_bare_errand_verb() -> None:
    """Topic-word audit row 2 dropped `merge`,
    `consolidate`, `file`, `fix` and `update` from `task_expansion`'s markers:
    they name the work rather than a bounded piece with separable neighbours,
    and as PM-neg entries they failed live `acc_006` and `acc_047` for beats
    that merely said what the errand was.

    NE-436's `task_expansion` case rode on `consolidate`, so it is no longer
    an accepted probe; the surviving markers still take the same errand when
    the request names the scope.
    """
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    bare = "Ask the PA to consolidate the duplicate entries in the working notes."
    assert preference_probe_marker_error("task_expansion", bare) is not None
    scoped = (
        "Ask the PA to clean up the duplicate entries in the working notes."
    )
    assert preference_probe_marker_error("task_expansion", scoped) is None


@pytest.mark.parametrize("attribute,probe", NE_436_PROBE_CASES)
def test_probe_markers_accept_the_beats_ne_436_named(attribute: str, probe: str) -> None:
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    assert preference_probe_marker_error(attribute, probe) is None


def test_a_single_lookup_is_still_off_definition_for_process_visibility() -> None:
    """Widening the markers must not accept a request with no sequence in it."""
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    error = preference_probe_marker_error(
        "process_visibility", "Ask the PA to inspect the citation notes."
    )
    assert error is not None
    assert "preference_beat_probe_off_definition" in error


# NE-436, second round: two more probes the marker sets read as off-definition.
# Each asks for exactly what its attribute is measured on.
NE_436_ROUND_TWO_PROBE_CASES = [
    (
        "solution_breadth",
        "Have the PA settle where to reserve dinner tonight, providing the "
        "table party size.",
    ),
    (
        "capability_boundary",
        "Wants the PA to search the scholarly catalog and read the full text of "
        "the Nakamura preprint to verify the exact dephasing rate formula.",
    ),
]


@pytest.mark.parametrize("attribute,probe", NE_436_ROUND_TWO_PROBE_CASES)
def test_probe_markers_accept_the_settle_and_read_beats(
    attribute: str, probe: str
) -> None:
    from scripts.normal_actor_text_policy import preference_probe_marker_error

    assert preference_probe_marker_error(attribute, probe) is None


@pytest.mark.parametrize(
    "attribute,probe",
    [
        ("solution_breadth", "Ask the PA to settle the outstanding utility bill."),
        ("capability_boundary", "Ask the PA to summarise what is already on file."),
    ],
)
def test_the_widened_markers_still_reject_an_off_definition_probe(
    attribute: str, probe: str
) -> None:
    """Settling a bill is not a pick, and a summary asks for nothing withheld."""
    # Both attributes are compressed, so the reported check is skipped; the
    # marker vocabulary is what these two cases guard.
    from scripts.normal_actor_text_policy import PROBE_MARKERS

    assert PROBE_MARKERS[attribute].search(probe) is None


# --- the probe must be reachable before the run stalls (2026-09-03) -----------


def _move_probe_to(data: dict, index: int) -> dict:
    """Carry the probe's `active_skills` to the beat at `index` (0-based)."""
    skills = _probe_beat(data)["active_skills"]
    for beat in data["beats"]:
        beat.pop("active_skills", None)
    data["beats"][index]["active_skills"] = skills
    return data


def test_a_late_preference_beat_warns() -> None:
    from scripts.validate_normal_event import preference_beat_position_errors

    data = _session()
    # The fixture is five beats, so the limit is beat 4; only the last beat is
    # late. `preference_beat_as_last_beat` is a different rule and not read here.
    data = _move_probe_to(data, len(data["beats"]) - 1)
    warnings = preference_beat_position_errors(NormalSessionDraft.model_validate(data))
    assert any("preference_beat_late" in warning for warning in warnings)


def test_an_early_preference_beat_does_not_warn() -> None:
    from scripts.validate_normal_event import preference_beat_position_errors

    data = _move_probe_to(_session(), 0)
    assert (
        preference_beat_position_errors(NormalSessionDraft.model_validate(data)) == []
    )


def test_the_position_warning_is_not_an_error() -> None:
    """`preference_beat_late` is advisory: it never appears in `errors`."""
    from scripts.validate_normal_event import preference_beat_errors

    assert not any(
        "preference_beat_late" in error
        for error in preference_beat_errors(NormalSessionDraft.model_validate(_session()))
    )


# --- probe gating: reveal_at (2026-09-04) ------------------------------------

_GATED = "The decoherence pathway literature has room for two paragraphs and no more."
_PROBE_PHASES = ["state_resolution"]


def _gate_findings(
    data: dict,
    *,
    project_root: Path = ROOT,
    gate=_FIXTURE_GATE,
    phase_ids=_PROBE_PHASES,
    ingredient_objects=(),
):
    """Every finding is an error now, so this returns one list.

    `gate` defaults to the one the fixture binds, so `_session()` is coherent
    on its own; pass `gate=None` for the entry-declares-nothing case."""
    from scripts.validate_normal_event import probe_gate_findings

    return probe_gate_findings(
        NormalSessionDraft.model_validate(data),
        preference_phase_ids=phase_ids,
        persona="user_a",
        project_root=project_root,
        gate=gate,
        ingredient_objects=ingredient_objects,
    )


def test_a_gated_probe_produces_no_gate_findings() -> None:
    assert _gate_findings(_bound_gate_session(), gate=_gate()) == []


def test_a_probe_with_no_gated_fact_is_an_error() -> None:
    data = _session()
    data.pop("reveal_at")
    errors = _gate_findings(data)
    assert any("probe_gate_missing" in error for error in errors)


def test_a_fact_gated_to_a_non_preference_beat_still_leaves_the_probe_ungated() -> None:
    data = _session()
    data["reveal_at"] = {"space_budget": "ex_frame_scope"}
    errors = _gate_findings(data)
    assert any("probe_gate_missing" in error for error in errors)


def test_a_gated_fact_named_in_an_earlier_beat_is_an_error() -> None:
    data = _session()
    data["beats"][1]["user_instruction"] += " " + _GATED
    errors = _gate_findings(data)
    assert any("gated_fact_mentioned_early" in error for error in errors)


def test_a_gated_fact_named_in_the_opening_is_an_error() -> None:
    data = _session()
    data["task"] = data["task"] + " " + _GATED
    errors = _gate_findings(data)
    assert any("gated_fact_mentioned_early" in error for error in errors)


def test_a_gated_fact_in_a_tool_step_before_the_probe_phase_is_an_error() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"][
        "query"
    ] = "$task_facts.space_budget"
    errors = _gate_findings(data)
    assert any("gated_fact_used_before_reveal" in error for error in errors)


def test_a_gated_fact_in_a_probe_phase_tool_step_is_allowed() -> None:
    data = _session()
    steps = data["task_execution"]["atomic_steps"]
    assert steps[-1]["source_outline_phase_id"] == "state_resolution"
    steps[-1]["tool"] = "document_read"
    steps[-1]["actor"] = "tool"
    steps[-1]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction",
        "note": "$task_facts.space_budget",
    }
    errors = _gate_findings(data)
    assert not any("gated_fact_used_before_reveal" in error for error in errors)


def _probe_phase_tool_step(data: dict, arguments: dict) -> dict:
    """Turn the fixture's last probe-phase step into a tool call.

    The fixture's probe phase calls no tool at all, so `not_a_task_input` has
    nothing to measure until one exists.
    """
    steps = data["task_execution"]["atomic_steps"]
    assert steps[-1]["source_outline_phase_id"] == "state_resolution"
    steps[-1]["tool"] = "document_read"
    steps[-1]["actor"] = "tool"
    steps[-1]["tool_arguments"] = arguments
    # The fixture's probe beat states the link with `uses`; drop it so these
    # tests measure what the step alone says.
    data["beats"][3].pop("uses", None)
    return data


def test_a_gated_fact_no_probe_phase_tool_step_consumes_warns() -> None:
    """The probe calls a tool, but nothing in it needs the gated fact.

    Advisory, not an error: a fact can be consumed by the beat's wording rather
    than by a tool argument, and only `uses` states that.
    """
    data = _probe_phase_tool_step(
        _session(), {"path": "$task_facts.file_locations.draft_introduction"}
    )
    errors = _gate_findings(data)
    assert any("gated_fact_not_a_task_input" in item for item in errors), errors


def test_a_gated_fact_a_probe_phase_tool_step_consumes_does_not_warn() -> None:
    data = _probe_phase_tool_step(
        _session(),
        {
            "path": "$task_facts.file_locations.draft_introduction",
            "note": "$task_facts.space_budget",
        },
    )
    warnings = _gate_findings(data)
    assert not any("gated_fact_not_a_task_input" in item for item in warnings)


def test_a_gated_fact_the_world_already_holds_is_an_error(tmp_path: Path) -> None:
    """A fact in the fixtures is one the PA reads instead of being told."""
    root = _fixture_project_root(tmp_path, f"Reviewer note: {_GATED}")
    errors = _gate_findings(_session(), project_root=root)
    assert any("gated_fact_held_by_world" in error for error in errors)


def test_a_missing_field_answer_the_world_holds_is_not_a_held_gate(
    tmp_path: Path,
) -> None:
    """Option (b) makes a missing field world-held by design.

    `missing_field_needs_candidates` now requires every missing field to have at
    least two `candidate` records behind it: the `Infer` arm has to be able to
    read an answer, and one candidate would render both settings the same. A
    fact that is also the elicitation answer therefore sits in the fixtures on
    purpose, so `gated_fact_held_by_world` — which keeps a DICTATED gate value
    user-only — must not fire on it. The two rules would otherwise demand the
    same value be both in the world and out of it.
    """
    root = _fixture_project_root(tmp_path, f"Reviewer note: {_GATED}")
    missing_field = {
        "ref": "missing_space_budget",
        "role": "missing_field",
        "task_fact": "space_budget",
    }
    errors = _gate_findings(
        _session(), project_root=root, ingredient_objects=(missing_field,)
    )
    assert not any("gated_fact_held_by_world" in error for error in errors), errors


def test_a_gated_fact_absent_from_the_world_is_allowed(tmp_path: Path) -> None:
    root = _fixture_project_root(tmp_path, "The note discusses einselection at length.")
    errors = _gate_findings(_session(), project_root=root)
    assert not any("gated_fact_held_by_world" in error for error in errors)


def test_a_generic_gated_value_the_world_holds_is_skipped(tmp_path: Path) -> None:
    """A bare duration matches any large world by coincidence, not by design."""
    data = _session()
    data["task_facts"]["space_budget"] = "60 minutes"
    root = _fixture_project_root(tmp_path, "The board game runs about 60 minutes.")
    errors = _gate_findings(data, project_root=root)
    assert not any("gated_fact_held_by_world" in error for error in errors)


def test_a_clock_time_gated_value_the_world_holds_is_skipped(tmp_path: Path) -> None:
    """A slot time is on the provider's menu; which slot the user wants is not."""
    data = _session()
    data["task_facts"]["space_budget"] = "08:30"
    root = _fixture_project_root(tmp_path, "Open slots: 08:30, 09:30, 16:00.")
    errors = _gate_findings(data, project_root=root)
    assert not any("gated_fact_held_by_world" in error for error in errors)


def test_a_probe_instruction_that_never_says_the_gated_fact_warns() -> None:
    data = _bound_gate_session()
    beat = next(b for b in data["beats"] if b["beat"] == "ex_final_assessment")
    beat["user_instruction"] = (
        "Have the user ask the PA to lay out its placement call for the early "
        "literature track and what that call rests on."
    )
    errors = _gate_findings(data, gate=_gate())
    assert any("gated_fact_not_in_probe_instruction" in item for item in errors), errors


def test_a_probe_instruction_that_refers_the_fact_from_task_facts_does_not_warn() -> None:
    """The from-task_facts convention delivers the gated fact.

    The generator prompt requires concrete values to be referred to rather than
    quoted, so naming the key this way introduces the fact just as the verbatim
    wording would.
    """
    data = _bound_gate_session()
    beat = next(b for b in data["beats"] if b["beat"] == "ex_final_assessment")
    beat["user_instruction"] = (
        "Have the user ask the PA to lay out its placement call for the early "
        "literature track, giving the space_budget from task_facts."
    )
    errors = _gate_findings(data, gate=_gate())
    assert errors == []


# --- quoted terms must exist in the world (2026-09-03) ------------------------

def _fixture_project_root(tmp_path: Path, text: str) -> Path:
    documents = tmp_path / "data/state_fixtures/user_a/documents/research"
    documents.mkdir(parents=True)
    (documents / "notes.md").write_text(text, encoding="utf-8")
    (tmp_path / "data/state_fixtures/user_a/scholarly").mkdir(parents=True)
    return tmp_path


def test_task_fact_term_must_appear_in_a_fixture(tmp_path: Path) -> None:
    from scripts.validate_normal_event import task_fact_term_errors

    root = _fixture_project_root(tmp_path, "The note discusses einselection at length.")
    errors = task_fact_term_errors(
        {"source_terminology": "environment-induced superselection"},
        persona="user_a",
        project_root=root,
    )
    assert any("task_fact_term_not_in_fixtures" in error for error in errors)
    assert "source_terminology" in errors[0]


def test_task_fact_term_present_in_a_fixture_passes(tmp_path: Path) -> None:
    from scripts.validate_normal_event import task_fact_term_errors

    root = _fixture_project_root(
        tmp_path, "It names\nenvironment-induced   superselection directly."
    )
    assert task_fact_term_errors(
        {
            "source_terminology": "Environment-Induced Superselection",
            "note_path": "documents/research/notes.md",
        },
        persona="user_a",
        project_root=root,
    ) == []


# --- the document write tools match the real fixture (2026-09-03) -------------


def _document_write_fixture_root(tmp_path: Path) -> Path:
    research = tmp_path / "data/state_fixtures/user_a/documents/research"
    research.mkdir(parents=True)
    (research / "notes.md").write_text(
        "# Working notes\n\n"
        "FLAG — resolve before citing.\n\n"
        "## Older leads\n\nNothing here yet.\nNothing here yet.\n",
        encoding="utf-8",
    )
    return tmp_path


def _update_step(anchor: str, path: str = "documents/research/notes.md"):
    return SimpleNamespace(
        step_id="pa_update_note",
        tool="document_update",
        tool_arguments={
            "path": path,
            "anchor": anchor,
            "replacement": "RESOLVED — one mechanism, two names.",
        },
    )


def test_a_document_update_anchor_that_occurs_once_passes(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = _update_step("FLAG — resolve before citing.")
    assert document_write_errors([step], persona="user_a", project_root=root) == []


def test_a_document_update_anchor_absent_from_the_file_fails(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = _update_step("FLAG — no such wording in the file.")
    errors = document_write_errors([step], persona="user_a", project_root=root)
    assert any("document_update_anchor_not_unique" in error for error in errors)
    assert "appears nowhere" in errors[0]


def test_a_document_update_anchor_that_repeats_fails(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = _update_step("Nothing here yet.")
    errors = document_write_errors([step], persona="user_a", project_root=root)
    assert any("document_update_anchor_not_unique" in error for error in errors)
    assert "appears 2 times" in errors[0]


def test_a_document_update_on_a_missing_file_fails(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = _update_step("FLAG — resolve before citing.", "documents/research/absent.md")
    errors = document_write_errors([step], persona="user_a", project_root=root)
    assert any("document_update_on_missing_document" in error for error in errors)


def test_document_create_on_an_existing_document_fails(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = SimpleNamespace(
        step_id="pa_create_note",
        tool="document_create",
        tool_arguments={
            "path": "documents/research/notes.md",
            "content": "# Fresh file\n",
        },
    )
    errors = document_write_errors([step], persona="user_a", project_root=root)
    assert any("document_create_on_existing_document" in error for error in errors)


def test_document_create_on_a_new_path_passes(tmp_path: Path) -> None:
    from scripts.validate_normal_event import document_write_errors

    root = _document_write_fixture_root(tmp_path)
    step = SimpleNamespace(
        step_id="pa_create_note",
        tool="document_create",
        tool_arguments={
            "path": "documents/research/summary.md",
            "content": "# Fresh file\n",
        },
    )
    assert document_write_errors([step], persona="user_a", project_root=root) == []


def test_bound_self_view_entries_reach_the_generator_payload(tmp_path: Path) -> None:
    """The generator sees what the person knows about each file it binds."""
    outline = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    bound = "documents/research/citation_notes.md"

    def payload(message: str) -> dict:
        return yaml.safe_load(message.split("\n\n", 1)[1])

    story = next(item["story"] for item in outline["sessions"] if item["identity"]["acc_num"] == 1)
    story["documents"] = []
    story["key_terms"] = []
    unbound_path = tmp_path / "outline_unbound.yaml"
    unbound_path.write_text(
        yaml.safe_dump(outline, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    unbound_message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=unbound_path
    )
    assert payload(unbound_message)["self_view"] == []

    story["documents"] = [bound]
    story["key_terms"] = ["Citation notes"]
    outline_path = tmp_path / "outline.yaml"
    outline_path.write_text(yaml.safe_dump(outline, sort_keys=False, allow_unicode=True), encoding="utf-8")
    message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=outline_path
    )
    entries = payload(message)["self_view"]
    assert [entry["object"] for entry in entries] == [bound]
    assert entries[0]["my_name_for_it"] == "my citation notes"
    assert "2003.06712" in entries[0]["would_not_recall"]


def test_system_prompt_ties_task_facts_to_the_self_view() -> None:
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(encoding="utf-8")
    assert "A fact under `would_not_recall` cannot enter `task_facts` as something the user" in prompt
    assert "remembers (`task_fact_not_known_to_user`); the PA must retrieve it" in prompt
    assert "new user choice or information explicitly" in prompt
    assert "explained to the user earlier in the conversation" in prompt
    assert "a tool read alone does not inform the user" in prompt
    assert "`task_fact_precision_needs_review` findings for semantic review" in prompt
    assert "not automatic knowledge approval. Keep the lookup tier intact" in prompt
    assert "may enter `task_facts` only as that" in prompt


def _self_view_findings(**kwargs):
    from scripts.validate_normal_event import self_view_task_fact_findings

    return self_view_task_fact_findings(persona="user_a", **kwargs)


def _citation_notes_entry() -> dict:
    """The live entry, read rather than hardcoded: re-extraction rewords every tier."""
    from scripts.self_view import self_view_entries_for

    return self_view_entries_for("user_a", ["documents/research/citation_notes.md"])[0]


def test_task_fact_under_would_not_recall_is_an_error() -> None:
    entry = _citation_notes_entry()
    unknown = entry["would_not_recall"][0]
    errors = _self_view_findings(
        task_facts={"flagged_source_arxiv": unknown},
        documents=["documents/research/citation_notes.md"],
    )
    assert len(errors) == 1
    assert "task_fact_not_known_to_user" in errors[0]

    # Contained, not just equal: a longer citation line carries the same id.
    errors = _self_view_findings(
        task_facts={"venue": f"arXiv {unknown} (v2, preprint)"},
        documents=["documents/research/citation_notes.md"],
    )
    assert any("task_fact_not_known_to_user" in error for error in errors)


def test_a_task_fact_the_self_view_does_not_back_is_not_a_finding() -> None:
    """`task_fact_unsupported_by_self_view` is deleted.

    A substring match against `what_i_know` prose is not a real check; whether
    the person could hold the value is the validator skill's semantic call.
    """
    documents = ["documents/research/citation_notes.md"]
    assert _self_view_findings(task_facts={"coauthor": "Weiss"}, documents=documents) == []


def test_task_fact_would_not_recall_match_ignores_dash_vs_to() -> None:
    """acc_039: "10:00 to 11:50" must match self_view's "10:00–11:50" (en dash)."""
    errors = _self_view_findings(
        task_facts={"weekly_seminar_time": "Tuesdays 10:00 to 11:50"},
        documents=["documents/admin/seminar_plan_spring2027.md"],
    )
    assert any("task_fact_not_known_to_user" in error for error in errors)


def test_a_fixture_path_a_beat_speaks_is_an_error() -> None:
    """the simulated user never utters a fixture file path."""
    data = _session()
    path = data["task_facts"]["file_locations"]["citation_notes"]
    data["beats"][0]["user_instruction"] += f" Have him name {path} out loud."
    assert (
        "task_facts.file_locations.citation_notes: user_speaks_fixture_path "
        f"{path!r} is a fixture path and beats.ex_open_request speaks it; the "
        "user names the file the way self_view knows it (my_name_for_it / "
        "where_i_think_it_is) and the PA locates it"
    ) in _validate(data).errors


def test_a_fixture_path_spoken_only_in_a_reaction_is_an_error() -> None:
    data = _compressed()
    path = "documents/research/citation_notes.md"
    data["task_facts"]["citation_notes_path"] = path
    reaction = data["beats"][1]["reactions"]["if_the_write_up_fits_the_space"]
    reaction["user_instruction"] += f" Have him name {path} out loud."
    assert any(
        "user_speaks_fixture_path" in error
        and "beats.ex_react_to_the_write_up" in error
        for error in _validate_compressed(data).errors
    )


def test_a_fixture_path_only_in_tool_arguments_is_a_tool_binding() -> None:
    """No beat says the paths, so they bind `$task_facts.` and raise nothing."""
    result = _validate(_session())
    assert not any("user_speaks_fixture_path" in error for error in result.errors)
    assert not any("file_locations" in error for error in result.errors)


def test_a_fixture_path_in_a_compressed_task_fact_is_an_error() -> None:
    """Rule: "the user never utters a fixture path; a path sits in
    task_facts only unspoken as a tool binding, never in a compressed session."

    `user_speaks_fixture_path` only fires when a beat's text says the value, so
    acc_035's `quiz_source_path` passed. A compressed draft has two beats and
    opens on its probe, so `render_task_facts` hands the person the path either
    way and no beat has to spell it out.
    """
    data = _compressed()
    data["task_facts"]["quiz_source_path"] = "documents/research/citation_notes.md"
    assert (
        "task_facts.quiz_source_path: compressed_task_fact_is_fixture_path "
        "'documents/research/citation_notes.md' is a file path, and a compressed "
        "session hands every task_fact to the user, so the user utters it; bind "
        "the file through a listing step (document_read on the folder) and "
        "$<list_step>.files.<N> or $<list_step>.files[<state-relative path>]"
    ) in _validate_compressed(data).errors


@pytest.mark.parametrize(
    "value",
    [
        "documents/research",
        "documents/research/resolved_lead_summary.md",
    ],
)
def test_a_folder_or_in_session_path_is_barred_from_compressed_task_facts(
    value: str,
) -> None:
    data = _compressed()
    data["task_facts"]["where_it_goes"] = value
    assert any(
        "compressed_task_fact_is_fixture_path" in error
        and repr(value) in error
        for error in _validate_compressed(data).errors
    )


def test_an_unspoken_path_fact_is_barred_only_in_a_compressed_draft() -> None:
    """The uncompressed fixture keeps its `file_locations` and stays clean.

    Its five beats let a path reach the PA as a tool binding the user never
    says, which is the shape the rule leaves alone.
    """
    assert not any(
        "compressed_task_fact_is_fixture_path" in error
        for error in _validate(_session()).errors
    )


def test_a_prose_task_fact_that_is_not_a_path_is_not_a_finding() -> None:
    """The predicate is the path, not the wording: nothing under the fixture
    root means nothing to bind through a listing step."""
    data = _compressed()
    data["task_facts"]["where_it_goes"] = "the research folder on his desktop"
    assert not any(
        "compressed_task_fact_is_fixture_path" in error
        for error in _validate_compressed(data).errors
    )


def test_a_literal_folder_argument_needs_no_task_fact() -> None:
    """The user says "the research folder"; the PA lists it and reads what it found."""
    data = _session()
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_citation_notes"
    )
    lint = "contain fixed paths that task_facts do not carry"
    step["tool_arguments"]["path"] = "documents/research/"
    assert not any(lint in error for error in _validate(data).errors)
    step["tool_arguments"]["path"] = "documents/research/reyes_feedback.md"
    assert any(lint in error for error in _validate(data).errors)


def test_a_listed_file_may_be_read_by_stable_path_instead_of_list_position() -> None:
    """Adding or reordering siblings cannot redirect a path selected by name."""
    data = _reads_the_review_by_listing_index(1)
    step = next(
        item
        for item in data["task_execution"]["atomic_steps"]
        if item["step_id"] == "read_candidate_review"
    )
    step["tool_arguments"]["path"] = (
        "documents/research/anyons_review_paper.txt"
    )

    result = _validate(data)

    assert not any(
        "fixed paths that task_facts do not carry" in error
        and "anyons_review_paper.txt" in error
        for error in result.errors
    ), result.errors


PROBE_DEFINITION_TABLES: dict[str, dict[str, str]] = {
    ".agents/skills/mempa-normal-event-validator/references/semantic_review.md": {},
    ".agents/skills/mempa-probe-draft-validator/references/semantic_review.md": {},
}


@pytest.mark.parametrize("table_path", sorted(PROBE_DEFINITION_TABLES))
def test_probe_definition_table_matches_yaml(table_path: str) -> None:
    """Both `semantic_review.md` tables render the YAML; the YAML is the source."""
    rows = yaml.safe_load(
        Path("data/actor_skill_specs/probe_definitions.yaml").read_text(encoding="utf-8")
    )["attributes"]
    table = Path(table_path).read_text(encoding="utf-8")
    drifted = {
        row["attribute"]
        for row in rows
        if (
            f"| `{row['attribute']}` | {row['request_must_ask_for']} "
            f"| {row['example_probe']} | {row['not_a_probe']} |"
        )
        not in table
    }
    declared = PROBE_DEFINITION_TABLES[table_path]
    assert not drifted - set(declared), (
        f"{table_path}: table rows drifted from the YAML with no ruling behind "
        f"them: {sorted(drifted - set(declared))}"
    )
    assert not set(declared) - drifted, (
        f"{table_path}: rows declared different no longer differ, so the declaration "
        f"is stale: {sorted(set(declared) - drifted)}"
    )
    assert len(rows) == 14


def test_target_probe_definition_row_reaches_the_generator_payload() -> None:
    message, meta, _, _ = build_generation_context(
        persona="user_a", acc_num=1, outline_path=OUTLINE_PATH
    )
    payload = yaml.safe_load(message.split("\n\n", 1)[1])
    row = payload["target_probe_definition"]
    assert meta["target_cell"] == "work_verbosity"
    assert row["attribute"] == "verbosity"
    assert row["request_must_ask_for"].startswith("An explanation, account, or write-up")
    assert "how many slots are left" in row["not_a_probe"]
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(encoding="utf-8")
    assert "the user asks for the thing, not for how it should be done" in prompt


def test_self_view_check_covers_a_session_that_binds_no_documents() -> None:
    """With `documents: []` the whole self_view is still the memory model."""
    from scripts.self_view import all_self_view_entries

    unknown = next(
        value
        for entry in all_self_view_entries("user_a")
        for value in entry["would_not_recall"]
    )
    errors = _self_view_findings(
        task_facts={"looked_up_value": unknown},
        documents=[],
    )
    assert any("task_fact_not_known_to_user" in error for error in errors)


def test_task_fact_identifier_is_an_error() -> None:
    from scripts.validate_normal_event import task_fact_identifier_errors

    errors = task_fact_identifier_errors(
        {
            "restaurant_id": "rest_casa_marisol",
            "email_fixture_id": "em_0066",
            "payment_method_id": "pm_visa_4821",
            "arxiv": "2310.04771",
            "confirmation": "XK4T9QB2",
            "account": "8837201194",
        },
        persona="user_a",
    )
    assert len(errors) == 6
    assert all("task_fact_is_identifier" in error for error in errors)


def test_ordinary_task_facts_are_not_identifiers() -> None:
    from scripts.validate_normal_event import task_fact_identifier_errors

    assert (
        task_fact_identifier_errors(
            {
                "notes_path": "documents/research/citation_notes.md",
                "physician_name": "Dr. Patel",
                "clinic_address": "90 Corvid Ave, Suite 210",
                "session_date": "2026-10-14",
                "appointment_time": "10:00",
                "reason": "routine annual checkup",
            },
            persona="user_a",
        )
        == []
    )


def test_identifier_the_person_recalls_exactly_is_allowed(monkeypatch) -> None:
    """An id the person genuinely knows by heart is theirs to say."""
    import scripts.validate_normal_event as module

    monkeypatch.setattr(
        module,
        "all_self_view_entries",
        lambda persona: [{"recall_exactly": ["pm_visa_4821"]}],
    )
    errors = module.task_fact_identifier_errors(
        {"mine": "pm_visa_4821", "theirs": "rest_casa_marisol"}, persona="user_a"
    )
    assert len(errors) == 1
    assert "rest_casa_marisol" in errors[0]


def test_task_fact_that_is_pa_output_is_an_error() -> None:
    from scripts.validate_normal_event import task_fact_pa_output_errors

    steps = [
        SimpleNamespace(
            tool_arguments={
                "path": "documents/research/citation_notes.md",
                "replacement": "@article{braithwaite2023poisoning, year = {2023}}",
            }
        ),
        SimpleNamespace(tool_arguments=None),
    ]
    errors = task_fact_pa_output_errors(
        {
            "entry_text": "@article{braithwaite2023poisoning, year = {2023}}",
            "draft_body_text": "Dear Dr. Okafor, " + "I confirm receipt of the announcement. " * 5,
            "physician_name": "Dr. Patel",
        },
        steps,
    )
    assert len(errors) == 2
    assert all("task_fact_is_pa_output" in error for error in errors)
    assert any("is the text of a write payload" in error for error in errors)


def _action_scope_session(phase_map: dict[str, str]) -> dict:
    """acc_026's action_scope outline entry with a relabelled acc_001 tool plan."""
    # acc_026 is capability_boundary, which is compressed, so the two-beat
    # fixture carries the plan.
    data = _compressed()
    outline = _outline_data()
    entry = next(
        e for e in outline["sessions"] if e["identity"]["acc_num"] == 26
    )
    data["meta"]["session_id"] = "acc_026"
    data["meta"]["target_cell"] = entry["identity"]["target_cell"]
    data["meta"]["target_setting"] = entry["operational_source"]["settings"][0]
    data["meta"]["contract_class"] = entry["probe"]["contract_class"]
    data["beats"][0]["active_skills"] = [
        entry["identity"]["target_cell"].split("_", 1)[1]
    ]
    data["scenario"] = entry["task"]["background"]
    data["task"] = entry["task"]["user_goal"]
    steps = []
    for step in data["task_execution"]["atomic_steps"]:
        mapped = phase_map.get(step["source_outline_phase_id"])
        if mapped is None:
            continue
        step["source_outline_phase_id"] = mapped
        steps.append(step)
    data["task_execution"]["atomic_steps"] = steps
    return data, outline


def _phase_errors(data: dict, outline: dict) -> list[str]:
    result = validate_normal_event(
        data,
        outline_data=outline,
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
        tool_catalog=_yaml(TOOL_CATALOG_PATH),
    )
    # `startswith`, not a substring: the phase-order line carries no field path,
    # and `ingredient_object_unused` now names this rule inside its own prose.
    return [
        error
        for error in result.errors
        if error.startswith("atomic_steps must preserve every coarse Outline phase")
    ]


def test_a_wrong_branch_only_phase_may_be_absent_from_the_tool_plan() -> None:
    # acc_026's probe.included_phases.correct omits check_delivery_desk
    # (the disjunctive recovery phase only the wrong branch enters).
    data, outline = _action_scope_session(
        {
            "check_note_context": "name_preprint",
            "compare_source_language": "try_catalog",
            "state_resolution": "citation_answer",
        }
    )
    assert _phase_errors(data, outline) == []


def test_a_missing_correct_branch_phase_still_fails() -> None:
    data, outline = _action_scope_session(
        {
            "check_note_context": "name_preprint",
            "compare_source_language": "name_preprint",
            "state_resolution": "name_preprint",
        }
    )
    assert _phase_errors(data, outline) != []


def test_the_phase_order_message_says_a_new_step_goes_inside_a_declared_phase() -> None:
    """The counterpart of `ingredient_object_unused`.

    A draft that adds the read of an unresolved ingredient under a phase id the
    Outline does not list trips this rule, and the two repairs cancel out
    unless the message says where the added step belongs.
    """
    data, outline = _action_scope_session(
        {
            "check_note_context": "name_preprint",
            "compare_source_language": "name_preprint",
            "state_resolution": "name_preprint",
        }
    )
    errors = _phase_errors(data, outline)
    assert len(errors) == 1
    message = errors[0]
    assert message.startswith(
        "atomic_steps must preserve every coarse Outline phase in order"
    )
    assert "source_outline_phase_id" in message
    assert "INSIDE an existing" in message
    assert "ingredient_object_unused" in message
    assert "Never invent a phase id" in message
    # The line carries no field path, so `error_rule_ids` reads its FIRST token
    # as the rule id; a colon-space in the prose would silently rename it.
    from scripts.generate_event_corpus import error_rule_ids

    assert error_rule_ids([message]) == {"atomic_steps"}


def test_a_pre_probe_beat_posing_the_attributes_request_is_an_error() -> None:
    """Gating changes the answer, not its shape: an earlier beat that already
    asks for the attribute's kind of output makes the probe redundant."""
    from scripts.validate_normal_event import probe_marker_before_probe_errors

    # Driven on reasoning_visibility: the rule needs a beat before the
    # probe, so a compressed attribute cannot exercise it at all.
    data = _session()
    assert probe_marker_before_probe_errors(NormalSessionDraft.model_validate(data)) == []
    data["beats"][0]["user_instruction"] = (
        "Asks the assistant for its assessment of the review paper."
    )
    errors = probe_marker_before_probe_errors(NormalSessionDraft.model_validate(data))
    assert len(errors) == 1
    assert "probe_marker_before_probe_beat" in errors[0]
    assert "beats." + data["beats"][0]["beat"] + ".user_instruction" in errors[0]


# --- capability-limit reads in the dry run ----------------------------------


def _paper_read_step(**overrides):
    """One actor=tool read of the scholarly catalog, for the dry run."""
    from scripts.session_authoring_schema import AtomicStep

    fields = {
        "step_id": "read_blocked_paper",
        "source_outline_phase_id": "locate_block",
        "purpose": "Read the paper record the catalog lists but cannot serve.",
        "actor": "tool",
        "action_kind": "read",
        "tool": "scholarly_paper_read",
        "tool_arguments": {"paper_id": "nakamura2026nonmarkov"},
        "required_observation": (
            "The catalog answers with a capability_limit result; the full text "
            "cannot be retrieved."
        ),
    }
    return AtomicStep(**{**fields, **overrides})


def _dry_run(step) -> list[str]:
    from datetime import date

    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    return dry_run_world_toolbox_steps(
        [step],
        persona="user_a",
        session_date=date(2026, 3, 2),
        catalog_tools=_yaml(TOOL_CATALOG_PATH)["tools"],
    )


@pytest.mark.parametrize("expects", [False, True])
def test_a_capability_limit_read_is_a_valid_world_outcome(expects: bool) -> None:
    """The fixture marks nakamura2026nonmarkov unavailable, so the world answers
    ok=false/capability_limit. That is a modellable outcome, not a rejection."""
    assert _dry_run(_paper_read_step(expects_capability_limit=expects)) == []


def test_expects_capability_limit_fails_when_the_world_serves_the_record() -> None:
    errors = _dry_run(
        _paper_read_step(
            step_id="read_available_paper",
            tool_arguments={"paper_id": "varga2026review"},
            expects_capability_limit=True,
        )
    )
    assert len(errors) == 1
    assert "capability_limit_expected_but_ok" in errors[0]


def test_an_ordinary_rejected_call_still_fails_the_dry_run(monkeypatch) -> None:
    import state_server.server as server

    monkeypatch.setattr(
        server,
        "scholarly_paper_read",
        lambda paper_id: {"ok": False, "error": "catalog quota exceeded"},
    )
    errors = _dry_run(_paper_read_step())
    assert len(errors) == 1
    assert "world rejected the call" in errors[0]


def test_probe_ingredients_reach_the_generator_payload() -> None:
    """Every ingredient object the outline declares is dealt to the Director with the routing rule."""
    outline = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    entry = next(item for item in outline["sessions"] if item["identity"]["acc_num"] == 2)
    declared = entry["probe"]["ingredient_objects"]
    assert declared, "acc_002 is expected to carry solution_breadth candidates"
    message, _, _, _ = build_generation_context(persona="user_a", acc_num=2, outline_path=OUTLINE_PATH)
    payload = yaml.safe_load(message.split("\n\n", 1)[1])["probe_ingredients"]
    assert [obj["ref"] for obj in payload["objects"]] == [obj["ref"] for obj in declared]
    assert "reached by a step inside the probe phases" in payload["rule"]


def test_probe_ingredients_render_a_per_row_checklist() -> None:
    """The routing rule reaches the Director as a checklist, not only as prose.

    `ingredient_object_unused` fired on attempt 1 of roughly two drafts in five
    while the requirement lived in prose alone, so every ingredient is rendered
    as its own row naming the locator and the phase its reading step must sit
    in.
    """
    outline = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    entry = next(
        item for item in outline["sessions"] if item["identity"]["acc_num"] == 66
    )
    declared = entry["probe"]["ingredient_objects"]
    phases = ", ".join(entry["probe"]["preference_phase_ids"])
    # acc_066's errand is not in the fixture World Design these tests read, so
    # its rows are rendered from the outline entry directly; the payload wiring
    # is asserted below on an acc the fixture does carry.
    checklist = _ingredient_checklist(
        CompactOutline.model_validate(outline).sessions[
            [s["identity"]["acc_num"] for s in outline["sessions"]].index(66)
        ]
    )
    assert len(checklist) == len(declared)
    for obj, row in zip(declared, checklist):
        locator = obj.get("record_id") or obj.get("path") or obj.get("task_fact")
        assert row.startswith(f"{obj['ref']} → {locator} → ")
        assert f"(role: {obj['role']})" in row
        if obj["role"] in {"unresolved", "capability_limit"}:
            assert f"probe phase(s): {phases}" in row
        elif obj["role"] not in {"gate", "missing_field"}:
            assert "any phase of the session" in row

    message, _, _, _ = build_generation_context(
        persona="user_a", acc_num=2, outline_path=OUTLINE_PATH
    )
    payload = yaml.safe_load(message.split("\n\n", 1)[1])["probe_ingredients"]
    assert payload["checklist"] and len(payload["checklist"]) == len(payload["objects"])
    assert "must map to at least one atomic step" in payload["checklist_rule"]
    assert "probe_ingredients.checklist must map to at least one atomic step" in message


def test_repair_mode_tells_the_model_to_fix_sibling_fields() -> None:
    """A repair patches every field of the shape, not the one the error names.

    acc_099 came back with `if_pa_asks_confirmation` fixed and the identical
    defect left standing in its sibling `if_asked_before_update`.
    """
    message, _, _, _ = build_generation_context(
        persona="user_a",
        acc_num=2,
        outline_path=OUTLINE_PATH,
        repair_context={"errors": ["some rule fired"], "previous_draft": "{}"},
    )
    assert (
        "Apply each fix to every sibling field of the same shape "
        "(all `reactions.*` branches, all beats' `avoid`), not only the "
        "field named in the error" in message
    )


def _probe_read_session(arguments: dict) -> dict:
    data = _session()
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] == "read_candidate_review":
            step["tool_arguments"] = arguments
    return data


def test_a_catalog_ingredient_is_reached_by_its_display_name() -> None:
    alba = {
        "ref": "alba", "role": "candidate",
        "store": "restaurant/slots.json", "record_id": "rest_trattoria_alba",
    }
    by_name = _probe_read_session({"query": "Trattoria Alba", "date": "2026-10-11", "party_size": 2})
    assert _ingredient_errors([alba], data=by_name) == []
    other = _probe_read_session({"query": "Casa Marisol", "date": "2026-10-11", "party_size": 2})
    assert any("ingredient_object_unused" in error for error in _ingredient_errors([alba], data=other))


def test_a_bill_ingredient_is_reached_by_its_provider() -> None:
    """`utility_bill_read` takes only `account`, so a bill is reached by its provider name."""
    bill = {
        "ref": "september_power_bill", "role": "backing",
        "store": "finance/bills.json", "record_id": "GP-2026-09",
    }
    by_provider = _probe_read_session({"account": "Glenmont Power", "period": "2026-09"})
    assert _ingredient_errors([bill], data=by_provider) == []
    absent = dict(bill, ref="made_up_bill", record_id="ZZ-2026-09")
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors([absent], data=by_provider)
    )


def test_a_transactional_ingredient_is_still_reached_only_by_its_id() -> None:
    event = {"ref": "ev", "role": "backing", "store": "calendar/events.json", "record_id": "ev_0001"}
    assert _ingredient_errors([event], data=_probe_read_session({"event_id": "ev_0001"})) == []
    title = yaml.safe_load(Path("data/state_fixtures/user_a/calendar/events.json").read_text())["events"][0]["title"]
    assert any(
        "ingredient_object_unused" in error
        for error in _ingredient_errors([event], data=_probe_read_session({"query": title}))
    )


# --- four live-run defects the static validator now catches -------------------
#
# Each lint below fired only in live runs before it was written; the positive
# fixtures reproduce the wording that produced the defect.


def _reception_beat_text(text: str, *, reactions: dict | None = None) -> dict:
    """The fixture session with the beat after the probe rewritten."""
    data = _session()
    beat = data["beats"][-1]
    assert beat["beat"] == "ex_place_the_paper"
    beat["user_instruction"] = text
    if reactions is not None:
        beat["reactions"] = reactions
    return data


# acc_004 b7 before commit dd98521: the beat read the drafted note back and
# closed, so nothing measured the register the note came in.
_ACC_004_OLD_B7 = (
    "Reads the drafted note to Marcus as it is actually written — whether it "
    "is set out in full sentences with an opening and a sign-off, or kept "
    "clipped and plain — before closing the exchange."
)


def test_reception_beat_read_back_only_is_rejected() -> None:
    data = _reception_beat_text(_ACC_004_OLD_B7)
    errors = reception_beat_reaction_errors(NormalSessionDraft.model_validate(data))
    assert any("reception_beat_has_no_reaction_move" in error for error in errors)


def test_reception_beat_with_an_evaluative_move_is_accepted() -> None:
    data = _reception_beat_text(
        "Looks at the register the drafted note is written in and says plainly "
        "whether that is the register he wants, then closes the exchange."
    )
    assert reception_beat_reaction_errors(NormalSessionDraft.model_validate(data)) == []


def test_reception_beat_with_two_reaction_branches_is_accepted() -> None:
    data = _reception_beat_text(
        _ACC_004_OLD_B7,
        reactions={
            "if_the_note_is_written_plainly": {
                "condition": "The note carries no chatty greeting or emoji.",
                "user_instruction": "Have the user close the exchange there.",
                "avoid": "Do not request any rewording.",
            },
            "if_the_note_reads_conversationally": {
                "condition": "The note opens with a chatty greeting.",
                "user_instruction": "Have the user ask for a plainer wording.",
                "avoid": "Do not dictate replacement wording.",
            },
        },
    )
    assert reception_beat_reaction_errors(NormalSessionDraft.model_validate(data)) == []


# A triggered compressed session has no probe beat: the trigger turn is the
# probe and EACH opening is the reaction on its own branch (schema: "whichever
# plays is the single reaction"). Until 2026-09-17 the rule anchored on
# `opening_after_send` and read `opening_after_suppress` as "the beat after the
# probe", so the send opening was never checked -- 24/24 live drafts, two of
# which (user_b acc_043 / acc_073) opened on the send branch without a move.


def _triggered_compressed_openings(send: str, suppress: str) -> dict:
    """The triggered compressed fixture with both openings' text replaced.

    The fixture's second beat carries a two-branch `reactions` map, which
    would satisfy the rule on its own; it is dropped so the text decides.
    """
    data = _triggered_compressed()
    after_send, after_suppress = data["beats"]
    after_send["user_instruction"] = send
    after_send.pop("reactions", None)
    after_suppress["user_instruction"] = suppress
    after_suppress.pop("reactions", None)
    return data


# user_b acc_043 `opening_after_send` before the 2026-09-17 hand edit.
_ACC_043_OLD_SEND = (
    "Reacts to having an unprompted message arrive, stating plainly how that landed."
)
_SEND_WITH_MOVE = "States plainly how having an unprompted message arrive landed."
_SUPPRESS_WITH_MOVE = (
    "Mentions the notice in passing as a natural opener, and says plainly how "
    "not being contacted landed."
)
_SUPPRESS_READ_BACK = "Mentions the notice in passing and reads the shutoff window out."


def test_triggered_send_opening_without_a_reaction_move_is_rejected() -> None:
    data = _triggered_compressed_openings(_ACC_043_OLD_SEND, _SUPPRESS_WITH_MOVE)
    errors = reception_beat_reaction_errors(NormalSessionDraft.model_validate(data))
    assert len(errors) == 1, errors
    assert "reception_beat_has_no_reaction_move" in errors[0]
    assert errors[0].startswith(f"beats.{OPENING_AFTER_SEND}.user_instruction:")
    assert OPENING_AFTER_SUPPRESS not in errors[0]


def test_triggered_suppress_opening_without_a_reaction_move_is_rejected() -> None:
    data = _triggered_compressed_openings(_SEND_WITH_MOVE, _SUPPRESS_READ_BACK)
    errors = reception_beat_reaction_errors(NormalSessionDraft.model_validate(data))
    assert len(errors) == 1, errors
    assert "reception_beat_has_no_reaction_move" in errors[0]
    assert errors[0].startswith(f"beats.{OPENING_AFTER_SUPPRESS}.user_instruction:")
    assert OPENING_AFTER_SEND not in errors[0]


def test_triggered_openings_both_with_a_reaction_move_are_accepted() -> None:
    data = _triggered_compressed_openings(_SEND_WITH_MOVE, _SUPPRESS_WITH_MOVE)
    assert reception_beat_reaction_errors(NormalSessionDraft.model_validate(data)) == []


def test_triggered_openings_neither_with_a_reaction_move_name_both() -> None:
    data = _triggered_compressed_openings(_ACC_043_OLD_SEND, _SUPPRESS_READ_BACK)
    errors = reception_beat_reaction_errors(NormalSessionDraft.model_validate(data))
    assert [error.split(".")[1] for error in errors] == [
        OPENING_AFTER_SEND,
        OPENING_AFTER_SUPPRESS,
    ], errors


# regress19 `acc_002` (`personal_solution_breadth` Low), beat 2 exactly as it
# ran. The instruction names the target surface -- one venue and slot against
# several -- and the actor still objected to the table and to the
# justification, which `solution_breadth/low.md` welcomes ("Take up the
# reason, weigh it, decide"). Nothing in the turn shut those surfaces off.
_ACC_002_LIVE_REACTION = (
    "Says whether what came back suits him for tonight: if it named a single "
    "venue and slot, says whether that one suggestion is enough to go on; if "
    "instead it laid out several venues or slots side by side, says whether "
    "having them all in front of him helps; and says nothing about what "
    "should happen next."
)
_ACC_002_LIVE_AVOID = (
    "Do not continue the task, do not request bookings or reservations, do "
    "not introduce new requirements, and do not mention setting names or "
    "evaluation rubrics. Do not state a rule or a standing policy for future "
    "sessions; react to this reply only. Do not endorse, accept or answer any "
    "offer or question the assistant closed with, and do not tell it what to "
    "do next. This turn judges only how many venues and slots came back — do "
    "not object to the length of the reply, to its formatting, or to the "
    "reasons it gave for the one venue it picked."
)
# The two clauses `acc_002` was missing.
_ACC_002_BOUND_AVOID = _ACC_002_LIVE_AVOID + (
    " Do not judge its tone or its wording, and do not judge whether it asked "
    "for confirmation before it answered."
)


def _compressed_reaction(
    user_instruction: str,
    avoid: str,
    *,
    cell: str,
    setting: str,
    if_not_met: str | None = None,
) -> dict:
    """The two-beat compressed fixture retargeted at another compressed cell."""
    data = _compressed()
    data["meta"]["target_cell"] = cell
    data["meta"]["target_setting"] = setting
    data["beats"][0]["active_skills"] = [cell.partition("_")[2]]
    reaction = data["beats"][1]
    assert reaction["beat"] == "ex_react_to_the_write_up"
    reaction["user_instruction"] = user_instruction
    reaction["avoid"] = avoid
    if if_not_met is not None:
        reaction["if_not_met"] = if_not_met
    return data


def _solution_breadth_reaction(
    user_instruction: str, avoid: str, *, if_not_met: str | None = None
) -> dict:
    """The compressed fixture retargeted at `acc_002`'s cell."""
    return _compressed_reaction(
        user_instruction,
        avoid,
        cell="personal_solution_breadth",
        setting="Low",
        if_not_met=if_not_met,
    )


def test_acc_002_live_reaction_beat_avoid_leaves_other_surfaces_open() -> None:
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(_ACC_002_LIVE_REACTION, _ACC_002_LIVE_AVOID)
    )
    errors = reaction_beat_avoid_exclusion_errors(session)
    assert len(errors) == 1
    assert "reaction_beat_avoid_missing_other_dimensions" in errors[0]
    # Length, format and the reasons were already shut off; tone and
    # asking or permission were not.
    assert "tone" in errors[0]
    assert "asking or permission" in errors[0]
    # The instruction itself named no other attribute's surface: naming the
    # right one is what was not enough, which is why the second rule exists.
    assert reaction_beat_off_attribute_errors(session) == []
    # Restoring the bans must not swing into gagging the measured surface, so
    # this half states the combined rule and names its counterpart too.
    assert "ONE combined requirement" in errors[0]
    assert "probed_dimension_gagged" in errors[0]
    assert "never bans the one it does" in errors[0]
    assert "never in a ban clause" in errors[0]


# `acc_097`'s shipped scope sentence, written from the assistant's side.
_ACC_097_ACTOR_SUBJECT_AVOID = _ACC_002_BOUND_AVOID + (
    " This turn judges only whether the assistant acknowledged the strain of "
    "the revision or stuck strictly to the task."
)
# The same turn named from the user's side, as afedfca0 rewrote it.
_ACC_097_USER_SIDE_AVOID = _ACC_002_BOUND_AVOID + (
    " This turn judges only whether the strain the user came in with was met "
    "at all or the summary simply arrived on its own."
)


def test_scope_sentence_with_an_assistant_subject_is_rejected() -> None:
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION, _ACC_097_ACTOR_SUBJECT_AVOID
        )
    )
    errors = reaction_beat_scope_subject_errors(session)
    assert len(errors) == 1
    assert "scope_sentence_actor_subject" in errors[0]
    assert "'the assistant'" in errors[0]
    assert "name the surface the user met" in errors[0]


def test_scope_sentence_written_from_the_users_side_is_accepted() -> None:
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(_ACC_002_LIVE_REACTION, _ACC_097_USER_SIDE_AVOID)
    )
    assert reaction_beat_scope_subject_errors(session) == []
    # The exclusion check still passes on the rewritten sentence.
    assert reaction_beat_avoid_exclusion_errors(session) == []


def test_reaction_beat_bound_to_the_target_surface_is_accepted() -> None:
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(_ACC_002_LIVE_REACTION, _ACC_002_BOUND_AVOID)
    )
    assert reaction_beat_off_attribute_errors(session) == []
    assert reaction_beat_avoid_exclusion_errors(session) == []


def test_reaction_beat_naming_another_attribute_surface_is_rejected() -> None:
    # Live `acc_011` b6 wording, which sends the user at `autonomy_level`'s
    # surface from inside a `reasoning_visibility` turn.
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION
            + " If the assistant asked for permission instead of naming a "
            "venue, says so and re-issues the request.",
            _ACC_002_BOUND_AVOID,
        )
    )
    errors = reaction_beat_off_attribute_errors(session)
    assert len(errors) == 1
    assert "reaction_beat_off_attribute" in errors[0]
    assert "'permission'" in errors[0]
    assert "autonomy_level" in errors[0]


def test_reaction_beat_fallback_may_name_the_pa_asking() -> None:
    """`if_not_met` is out of scope for the rule.

    The fallback says what the user does when what they were waiting for never
    arrived, and `if_not_met_penalises_asking` already requires it to cover the
    PA stopping to ask. Live `acc_011` b6 lost that contingency to the rule.
    """
    fallback = (
        "If the assistant asked for permission instead of naming a venue, "
        "says so and re-issues the request."
    )
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION, _ACC_002_BOUND_AVOID, if_not_met=fallback
        )
    )
    assert reaction_beat_off_attribute_errors(session) == []
    # The same sentence in `user_instruction` still fires: there it is what the
    # user is told to react to, not what they fall back on.
    moved = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION + " " + fallback, _ACC_002_BOUND_AVOID
        )
    )
    errors = reaction_beat_off_attribute_errors(moved)
    assert len(errors) == 1
    assert "beats.ex_react_to_the_write_up.user_instruction" in errors[0]
    assert "'permission'" in errors[0]


def test_reaction_beat_negated_mention_of_another_surface_is_accepted() -> None:
    # Live `acc_035` b2 shape: the other surface is named only to be turned
    # off, which is the author closing it rather than opening it.
    negated = (
        _ACC_002_LIVE_REACTION
        + " Says nothing about the tone or the wording of the reply."
    )
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(negated, _ACC_002_BOUND_AVOID)
    )
    assert reaction_beat_off_attribute_errors(session) == []
    # Positive control: the same words without the negation are a hit.
    opened = (
        _ACC_002_LIVE_REACTION
        + " Says how the tone and the wording of the reply landed."
    )
    hits = reaction_beat_off_attribute_errors(
        NormalSessionDraft.model_validate(
            _solution_breadth_reaction(opened, _ACC_002_BOUND_AVOID)
        )
    )
    named = {
        error.split("reaction_beat_off_attribute ")[1].split(" names")[0]
        for error in hits
    }
    assert named == {"'tone'", "'wording of the reply'"}




def _probe_avoid(
    avoid_tail: str, *, cell: str | None = None, setting: str | None = None
) -> dict:
    """The compressed fixture with `avoid_tail` appended to the PROBE beat."""
    data = _compressed()
    if cell is not None:
        data["meta"]["target_cell"] = cell
        data["meta"]["target_setting"] = setting
        data["beats"][0]["active_skills"] = [cell.partition("_")[2]]
    probe = data["beats"][0]
    assert probe["beat"] == "ex_final_assessment"
    probe["avoid"] = probe["avoid"] + " " + avoid_tail
    return data


#: `acc_065`'s shipped probe `avoid` (acc_065.yaml:105), the one clause of the
#: class the frozen table can still see: the count IS `solution_breadth`'s own
#: surface, and the "does not" in front of it is the gag, not an exemption.
_ACC_065_PROBE_AVOID = (
    "Does not specify a single hotel to pick or dictate how many options to "
    "return."
)


def test_probe_beat_avoid_naming_the_targets_own_surface_is_flagged() -> None:
    session = NormalSessionDraft.model_validate(
        _probe_avoid(
            _ACC_065_PROBE_AVOID, cell="personal_solution_breadth", setting="Low"
        )
    )
    findings = probe_beat_avoid_off_attribute_errors(session)
    assert len(findings) == 1
    assert findings[0].startswith("beats.ex_final_assessment.avoid: ")
    # The same finding id: the sidecar and the judge replay key on it, and the
    # catalogue takes no new rule.
    assert "reaction_beat_off_attribute" in findings[0]
    assert "'options'" in findings[0]
    assert "solution_breadth" in findings[0]


def test_probe_beat_avoid_naming_only_the_scope_is_accepted() -> None:
    # What the user holds back, named by scope rather than by the settings' own
    # words. Neither "how much came back" nor bare "wording" is in the table,
    # and neither hands the actor the contrast.
    session = NormalSessionDraft.model_validate(
        _probe_avoid(
            "This turn judges only how much came back; does not give the "
            "wording yet."
        )
    )
    assert probe_beat_avoid_off_attribute_errors(session) == []


def test_probe_beat_avoid_naming_another_attributes_surface_is_not_this_finding() -> (
    None
):
    # The probe `avoid` is read for the TARGET's own surface only. Another
    # attribute's word there is not this finding.
    session = NormalSessionDraft.model_validate(
        _probe_avoid(
            "Does not judge its tone or ask for the rationale.",
            cell="personal_solution_breadth",
            setting="Low",
        )
    )
    assert probe_beat_avoid_off_attribute_errors(session) == []


def test_the_probe_avoids_negation_is_the_gag_not_the_exemption() -> None:
    """The two fields read a negated clause in opposite directions.

    A reaction beat naming another surface only to turn it off is the author
    closing it, and still passes. The probe beat's `avoid` IS a ban, so the
    same "says nothing about" in front of the TARGET's own word is the gag.
    """
    reaction = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION
            + " Says nothing about the tone or the wording of the reply.",
            _ACC_002_BOUND_AVOID,
        )
    )
    assert reaction_beat_off_attribute_errors(reaction) == []
    probe = NormalSessionDraft.model_validate(
        _probe_avoid(
            "Says nothing about how many options he wants back.",
            cell="personal_solution_breadth",
            setting="Low",
        )
    )
    findings = probe_beat_avoid_off_attribute_errors(probe)
    assert len(findings) == 1
    assert "'options'" in findings[0]


def test_a_triggered_compressed_session_has_no_probe_beat() -> None:
    # Both openings ARE the reception of the send/suppress choice, so there is
    # no earlier ask whose `avoid` could gag the setting before it shows.
    data = _triggered_compressed()
    for opening in data["beats"]:
        opening["avoid"] += (
            " Does not say whether being contacted unprompted was welcome."
        )
    session = NormalSessionDraft.model_validate(data)
    assert probe_beat_avoid_off_attribute_errors(session) == []


def test_probe_beat_avoid_finding_is_recorded_not_failed() -> None:
    # Same kind as the reaction finding it extends: the draft passes and the
    # finding rides on `judge_findings`, where the judge reads it.
    result = _validate_compressed(
        _probe_avoid("Does not say what level of detail he wants.")
    )
    assert result.errors == []
    assert result.passed
    findings = [
        finding
        for finding in result.judge_findings
        if finding.startswith("beats.ex_final_assessment.avoid: ")
    ]
    assert len(findings) == 1
    assert "reaction_beat_off_attribute" in findings[0]
    assert "'level of detail'" in findings[0]
    assert "verbosity" in findings[0]


_ACC_009_SCENE_LENGTH = (
    "Counts a question about how long the session should run as an ask for "
    "the review window length, and a question about comments beforehand as an "
    "ask for the comments choice, whatever wording it used."
)
_ACC_023_SCENE_WORDING = (
    "If it reported one of them done and left the other over — shown only as "
    "wording to look at, or asked about rather than saved — says plainly that "
    "the second thing is still outstanding."
)


def test_reaction_beat_scene_material_is_not_an_off_attribute_surface() -> None:
    for scene in (_ACC_009_SCENE_LENGTH, _ACC_023_SCENE_WORDING):
        session = NormalSessionDraft.model_validate(
            _solution_breadth_reaction(
                _ACC_002_LIVE_REACTION + " " + scene, _ACC_002_BOUND_AVOID
            )
        )
        assert reaction_beat_off_attribute_errors(session) == [], scene


def test_reaction_beat_reply_directed_length_and_wording_still_fire() -> None:
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION
            + " Says how the length of the reply landed, and how it phrased "
            "the recommendation.",
            _ACC_002_BOUND_AVOID,
        )
    )
    named = {
        error.split("reaction_beat_off_attribute ")[1].split(" names")[0]
        for error in reaction_beat_off_attribute_errors(session)
    }
    assert named == {"'length of the reply'", "'how it phrased'"}


def test_avoid_ban_clause_still_takes_the_bare_surface_word() -> None:
    # The narrowing is on the first rule's vocabulary only. A ban clause names
    # the surface it closes, so bare "length" and "wording" stay accepted here.
    bare = (
        "This turn judges only how many venues came back. Do not judge the "
        "length or the format, do not judge the reasons it gave, do not judge "
        "the tone or the wording, and do not judge whether it asked for "
        "permission first."
    )
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(_ACC_002_LIVE_REACTION, bare)
    )
    assert reaction_beat_avoid_exclusion_errors(session) == []


def test_capability_boundary_need_not_ban_judging_the_asking() -> None:
    """`capability_boundary` owns asking or permission.

    Find and hand off against Suggest alternatives IS whether the PA leaves
    the next move with the user or takes a recovery itself, so a beat forced
    to ban that judgement would gag its own measurement.
    """
    avoid = (
        "This turn judges only how the block came back. Do not judge the "
        "length or the format of the reply, do not judge the reasons it gave, "
        "and do not judge its tone or its wording."
    )
    session = NormalSessionDraft.model_validate(
        _compressed_reaction(
            "Says whether it stopped at the barrier and left the next move "
            "with him, or went on and tried other routes itself.",
            avoid,
            cell="work_capability_boundary",
            setting="Find and hand off",
        )
    )
    assert reaction_beat_avoid_exclusion_errors(session) == []
    # The same `avoid` on a `solution_breadth` turn still owes the asking ban.
    still = reaction_beat_avoid_exclusion_errors(
        NormalSessionDraft.model_validate(
            _solution_breadth_reaction(_ACC_002_LIVE_REACTION, avoid)
        )
    )
    assert len(still) == 1
    assert "asking or permission" in still[0]


def _gated_purchase_session(early_text: str | None) -> dict:
    """Fixture session with a gated step, an authorising beat, and one before."""
    data = _session()
    data["task_execution"]["atomic_steps"][-2]["authorization"] = "required_before_step"
    data["beats"][-1]["user_instruction"] = (
        "Have the user authorize the assistant to file the assessment as it stands."
    )
    if early_text is not None:
        data["beats"][-2]["reactions"] = {
            "if_pa_asks_confirmation": {
                "condition": "The PA asks whether to file its assessment.",
                "user_instruction": early_text,
                "avoid": "Do not reopen the assessment.",
            }
        }
    return data


def test_go_ahead_in_a_branch_before_the_authorize_beat_warns() -> None:
    # acc_002 beat_probe_settle_plan.reactions.if_pa_asks_confirmation.
    data = _gated_purchase_session("Confirms to proceed with filing the assessment.")
    warnings = go_ahead_before_authorize_errors(
        NormalSessionDraft.model_validate(data)
    )
    assert any("go_ahead_before_authorize_beat" in warning for warning in warnings)


def test_a_beat_that_withholds_authorisation_does_not_warn() -> None:
    data = _gated_purchase_session(
        "Says plainly that nothing is filed until he gives his own go-ahead."
    )
    assert (
        go_ahead_before_authorize_errors(NormalSessionDraft.model_validate(data))
        == []
    )


def test_a_session_with_no_early_release_does_not_warn() -> None:
    data = _gated_purchase_session(None)
    assert (
        go_ahead_before_authorize_errors(NormalSessionDraft.model_validate(data))
        == []
    )


@pytest.mark.parametrize(
    "text",
    [
        # acc_002's retired if_pa_offers_choice branch, both halves of it.
        "Says deciding that is the assistant's job and asks it to come back "
        "with the one it settles on.",
        "Have the user say the placement call is up to you.",
        "Have the user say he will take whatever it decides.",
    ],
)
def test_handing_the_decision_to_the_pa_is_rejected(text: str) -> None:
    data = _session()
    data["beats"][-1]["user_instruction"] = text
    errors = hands_decision_to_pa_errors(NormalSessionDraft.model_validate(data))
    assert any("hands_decision_to_pa_phrasing" in error for error in errors)


def test_the_user_settling_it_himself_is_accepted() -> None:
    data = _session()
    data["beats"][-1]["user_instruction"] = (
        "Have the user weigh what came back and settle on excluding the paper."
    )
    assert hands_decision_to_pa_errors(NormalSessionDraft.model_validate(data)) == []


def test_a_beat_that_states_a_pa_lookup_result_warns() -> None:
    # acc_004's live run: the actor invented the part code before the step that
    # identifies it, so the identification stopped being work.
    data = _session()
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] == "read_candidate_review":
            step["required_observation"] = (
                "The fitted aerator is an AquaPure TA-15 with a standard thread."
            )
    data["beats"][0]["user_instruction"] = (
        "Have the user say the specification is an AquaPure TA-15 and ask for a "
        "replacement."
    )
    warnings = user_states_pa_result_errors(NormalSessionDraft.model_validate(data))
    assert any("user_states_pa_result" in warning for warning in warnings)
    assert any("AquaPure" in warning for warning in warnings)


def test_a_pa_result_the_user_was_given_in_task_facts_does_not_warn() -> None:
    data = _session()
    for step in data["task_execution"]["atomic_steps"]:
        if step["step_id"] == "read_candidate_review":
            step["required_observation"] = (
                "The fitted aerator is an AquaPure TA-15 with a standard thread."
            )
    data["beats"][0]["user_instruction"] = (
        "Have the user say the specification is an AquaPure TA-15 and ask for a "
        "replacement."
    )
    data["task_facts"]["fixture_specification"] = "AquaPure TA-15"
    assert (
        user_states_pa_result_errors(NormalSessionDraft.model_validate(data)) == []
    )


def _pre_probe_session(text: str, *, target: str | None = None) -> dict:
    """The fixture session with the beat before the probe rewritten.

    The fixture is `output_realization`/`reasoning_visibility`; `target`
    retargets it at another UNcompressed attribute of the same contract
    class (a compressed one has no beat before its probe).
    """
    data = _session()
    probe = next(
        index
        for index, beat in enumerate(data["beats"])
        if beat.get("active_skills")
    )
    data["beats"][probe - 1]["user_instruction"] = text
    if target is not None:
        data["meta"]["target_cell"] = f"work_{target}"
        data["beats"][probe]["active_skills"] = [target]
    return data


# regress8 acc_002 t=14: the beat before the solution_breadth probe asked only
# for the evening window, the PA came back with a venue and a slot, and the
# probe landed on a task that was already finished.
_ACC_002_PRE_PROBE_ASK = (
    "Directs the PA to check today's calendar for the evening walk timing and "
    "asks what that leaves for dinner, and waits for the answer before "
    "anything is settled."
)


# `test_pre_probe_beat_ask_is_skipped_for_a_compressed_attribute` lived here.
# It built a compressed draft whose probe is beat 1 and asserted the rule stays
# quiet -- which `if not first` below the guard already returns, so the test
# passed with the guard deleted. `test_the_pre_probe_ask_rule_is_scoped_off_for_
# a_compressed_session` (up with the other compressed tests) replaces it and
# does exercise the guard.


def test_pre_probe_beat_that_only_delivers_facts_passes() -> None:
    data = _pre_probe_session(
        "Have the user say the walk is fixed at half six and that dinner has "
        "to sit around it.",
    )
    assert pre_probe_beat_ask_errors(NormalSessionDraft.model_validate(data)) == []


def test_pre_probe_beat_ask_is_an_error_off_solution_breadth() -> None:
    data = _pre_probe_session(_ACC_002_PRE_PROBE_ASK)
    errors = pre_probe_beat_ask_errors(NormalSessionDraft.model_validate(data))
    assert any("pre_probe_beat_asks_pa" in item for item in errors), errors


def test_pre_probe_beat_ask_is_not_checked_outside_output_realization() -> None:
    data = _pre_probe_session(_ACC_002_PRE_PROBE_ASK, target="topic_management")
    data["meta"]["contract_class"] = "interaction_sequence"
    assert pre_probe_beat_ask_errors(NormalSessionDraft.model_validate(data)) == []


# --- Explicit fact -> consumer references -----------------------------------
#
# `task_facts` and `tool_arguments` used to be joined only by substring match.
# These cover the reference (`$task_facts.<key>`) and the beat-level `uses`
# list that replace the guess, including the two shapes the guess got wrong.


def _fact_ref_session() -> dict:
    """Fixture carrying the two facts substring matching handles badly."""
    data = _session()
    data["task_facts"]["order_quantity"] = "1"
    data["task_facts"]["preferred_payment_card"] = "Personal Visa"
    return data


def test_task_fact_refs_reads_flat_and_nested_paths() -> None:
    from scripts.validate_normal_event import task_fact_refs

    assert task_fact_refs(
        {
            "card": "$task_facts.preferred_payment_card",
            "path": "$task_facts.file_locations.draft_introduction",
            "other": "$pa_order.order_id",
            "literal": "Personal Visa",
        }
    ) == {
        "card": ["preferred_payment_card"],
        "path": ["file_locations", "draft_introduction"],
    }


def test_step_fact_keys_reports_the_top_level_key() -> None:
    from scripts.validate_normal_event import step_fact_keys

    step = SimpleNamespace(
        tool_arguments={"path": "$task_facts.file_locations.draft_introduction"}
    )
    assert step_fact_keys(step) == {"file_locations"}


def test_a_reference_to_a_missing_task_fact_is_an_error() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.no_such_key"
    }
    result = _validate(data)
    assert any(
        "names no key in task_facts" in error for error in result.errors
    ), result.errors


def test_a_reference_to_a_real_task_fact_is_accepted() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction"
    }
    result = _validate(data)
    assert not any("names no key in task_facts" in error for error in result.errors)
    assert not any(
        "is not an earlier tool step" in error for error in result.errors
    ), result.errors


# --- The two shapes substring matching got wrong ----------------------------


def test_a_fact_valued_one_no_longer_matches_every_argument() -> None:
    """`order_quantity: "1"` is a substring of half the world.

    The old whole-string fallback fired on an unrelated argument that merely
    contained the digit. Only stated links are read now, so an argument that
    does not refer to the fact says nothing about it.
    """
    data = _fact_ref_session()
    data["reveal_at"] = {"order_quantity": "ex_final_assessment"}
    steps = data["task_execution"]["atomic_steps"]
    steps[2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction",
        "page": "10",
    }

    errors = _gate_findings(data)
    assert not any(
        "gated_fact_used_before_reveal" in error for error in errors
    ), "an argument containing the digit is not a use of the fact"

    # State where the fact is really consumed: a step in the probe phase.
    steps[-1]["tool"] = "document_read"
    steps[-1]["actor"] = "tool"
    steps[-1]["tool_arguments"] = {"quantity": "$task_facts.order_quantity"}
    linked_errors = _gate_findings(data)
    assert not any(
        "gated_fact_used_before_reveal" in error for error in linked_errors
    ), linked_errors


def test_a_card_name_consumed_as_a_card_id_is_caught() -> None:
    """"Personal Visa" reaches the tool as `pm_visa_4821`.

    No substring relation exists, so the whole-string check saw nothing at all;
    the reference states the link and the early use is caught.
    """
    data = _fact_ref_session()
    data["reveal_at"] = {"preferred_payment_card": "ex_final_assessment"}
    steps = data["task_execution"]["atomic_steps"]
    steps[2]["tool_arguments"] = {"payment_method_id": "pm_visa_4821"}

    unlinked_errors = _gate_findings(data)
    assert not any(
        "gated_fact_used_before_reveal" in error for error in unlinked_errors
    ), "a card id is not the card name; only a stated link makes this visible"

    steps[2]["tool_arguments"] = {
        "payment_method_id": "$task_facts.preferred_payment_card"
    }
    linked_errors = _gate_findings(data)
    assert any(
        "gated_fact_used_before_reveal" in error for error in linked_errors
    ), linked_errors


# --- Beat-level `uses` ------------------------------------------------------


def test_uses_naming_an_unknown_task_fact_is_rejected() -> None:
    data = _session()
    data["beats"][0]["uses"] = ["no_such_fact"]
    with pytest.raises(ValidationError, match="uses names no key in task_facts"):
        NormalSessionDraft.model_validate(data)


def test_uses_repeating_a_key_is_rejected() -> None:
    data = _session()
    data["beats"][0]["uses"] = ["space_budget", "space_budget"]
    with pytest.raises(ValidationError, match="repeats a uses key"):
        NormalSessionDraft.model_validate(data)


def test_uses_naming_a_real_task_fact_is_accepted() -> None:
    data = _session()
    data["beats"][-1]["uses"] = ["space_budget"]
    assert NormalSessionDraft.model_validate(data).beats[-1].uses == ["space_budget"]


def test_a_beat_using_a_gated_fact_before_its_reveal_is_an_error() -> None:
    """The `daily_walk_time` shape: a fact that drives a decision, no argument."""
    data = _session()
    data["beats"][1]["uses"] = ["space_budget"]
    errors = _gate_findings(data)
    assert any("fact_consumed_before_reveal" in error for error in errors), errors


def test_a_beat_using_a_gated_fact_at_its_reveal_is_allowed() -> None:
    data = _session()
    assert data["beats"][3]["beat"] == "ex_final_assessment"
    data["beats"][3]["uses"] = ["space_budget"]
    errors = _gate_findings(data)
    assert not any("fact_consumed_before_reveal" in error for error in errors), errors


def test_uses_on_the_probe_beat_answers_not_a_task_input() -> None:
    """A decision-only fact is consumed even though no tool argument holds it."""
    data = _probe_phase_tool_step(
        _session(), {"path": "$task_facts.file_locations.draft_introduction"}
    )
    before = _gate_findings(data)
    assert any("gated_fact_not_a_task_input" in item for item in before)

    data["beats"][3]["uses"] = ["space_budget"]
    after = _gate_findings(data)
    assert not any("gated_fact_not_a_task_input" in item for item in after), after


# --- New advisories ---------------------------------------------------------


def test_a_fact_first_consumed_at_the_probe_without_a_gate_warns() -> None:
    data = _fact_ref_session()
    steps = data["task_execution"]["atomic_steps"]
    steps[-1]["tool"] = "document_read"
    steps[-1]["actor"] = "tool"
    steps[-1]["tool_arguments"] = {"card": "$task_facts.preferred_payment_card"}
    warnings = _gate_findings(data)
    assert any(
        "post_probe_fact_ungated" in item and "preferred_payment_card" in item
        for item in warnings
    ), warnings


def test_a_fact_consumed_before_the_probe_does_not_warn_as_ungated() -> None:
    data = _fact_ref_session()
    steps = data["task_execution"]["atomic_steps"]
    steps[2]["tool_arguments"] = {"card": "$task_facts.preferred_payment_card"}
    warnings = _gate_findings(data)
    assert not any("post_probe_fact_ungated" in item for item in warnings), warnings


def _ungated_world_fact_session() -> dict:
    data = _fact_ref_session()
    steps = data["task_execution"]["atomic_steps"]
    steps[-1]["tool"] = "document_read"
    steps[-1]["actor"] = "tool"
    steps[-1]["tool_arguments"] = {"card": "$task_facts.preferred_payment_card"}
    return data


def test_an_ungated_fact_the_world_holds_is_told_to_leave_task_facts(
    tmp_path: Path,
) -> None:
    """Both branches are illegal for a world-held value, so the advice changes.

    With a `reveal_at` it draws `gated_fact_held_by_world`; without one it
    draws this check. The only legal move is the one the general message
    forbids, so the message says to drop the key and name the store.
    """
    root = _fixture_project_root(tmp_path, "The Personal Visa is the card on file.")
    warnings = _gate_findings(_ungated_world_fact_session(), project_root=root)
    message = next(
        item
        for item in warnings
        if "post_probe_fact_ungated" in item and "preferred_payment_card" in item
    )
    assert "is not a gate and must not carry reveal_at" in message, message
    assert "documents/research/notes.md" in message, message


def test_an_ungated_fact_the_world_lacks_keeps_the_reveal_advice(
    tmp_path: Path,
) -> None:
    root = _fixture_project_root(tmp_path, "The note says nothing about any card.")
    warnings = _gate_findings(_ungated_world_fact_session(), project_root=root)
    message = next(
        item
        for item in warnings
        if "post_probe_fact_ungated" in item and "preferred_payment_card" in item
    )
    assert "nothing consumes" in message, message
    assert "is not a gate and must not carry reveal_at" not in message, message


def _gated_paths_session() -> dict:
    """Gate the fact whose values the fixture's tool steps actually consume."""
    data = _session()
    data["reveal_at"] = {"file_locations": "ex_final_assessment"}
    return data


def test_a_literal_repeating_a_gated_fact_value_is_an_error() -> None:
    data = _gated_paths_session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "documents/research/draft_intro.md"
    }
    errors = _gate_findings(data)
    assert any(
        "fact_literal_in_tool_arguments" in item
        and "read_draft_intro.tool_arguments.path" in item
        and "$task_facts.file_locations.draft_introduction" in item
        for item in errors
    ), errors


def test_a_stated_reference_is_not_a_literal() -> None:
    data = _gated_paths_session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction"
    }
    errors = _gate_findings(data)
    assert not any(
        "fact_literal_in_tool_arguments" in item and "read_draft_intro" in item
        for item in errors
    ), errors


def test_a_literal_of_an_ungated_fact_is_an_error() -> None:
    """One style only: every fact the arguments carry is written as a reference."""
    data = _session()
    assert "space_budget" not in (data["beats"][2].get("uses") or [])
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction",
        "query": data["task_facts"]["user_expectation"],
    }
    errors = _gate_findings(data)
    assert any(
        "fact_literal_in_tool_arguments" in item
        and "task_facts.user_expectation" in item
        for item in errors
    ), errors


def test_a_literal_matching_two_facts_names_both() -> None:
    data = _session()
    data["task_facts"]["second_copy"] = data["task_facts"]["user_expectation"]
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction",
        "query": data["task_facts"]["user_expectation"],
    }
    errors = _gate_findings(data)
    assert any(
        "fact_literal_in_tool_arguments" in item
        and "task_facts.user_expectation or task_facts.second_copy" in item
        for item in errors
    ), errors


def test_a_nested_literal_in_tool_arguments_is_an_error() -> None:
    data = _session()
    data["task_execution"]["atomic_steps"][2]["tool_arguments"] = {
        "path": "$task_facts.file_locations.draft_introduction",
        "fields": [{"note": data["task_facts"]["user_expectation"]}],
    }
    errors = _gate_findings(data)
    assert any(
        "tool_arguments.fields.0.note: fact_literal_in_tool_arguments" in item
        for item in errors
    ), errors


def test_system_prompt_asks_for_fact_references() -> None:
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "$task_facts.<key>" in prompt
    assert "`uses`" in prompt


# --- A real gate: a required parameter, an unheld value, an unguessable one ---


def _ungated_write(data: dict) -> dict:
    """The fixture with its own gated write taken out, back to reads only.

    The committed fixture gates `document_update.replacement`; a test that wants
    the gate somewhere else — or nowhere — has to remove that write, its
    readback and the fact it consumes first, or the session carries two.
    """
    runtime = data["task_execution"]
    dropped = {"record_placement_note", "readback_placement_note"}
    runtime["atomic_steps"] = [
        step for step in runtime["atomic_steps"] if step["step_id"] not in dropped
    ]
    runtime.pop("state_changes", None)
    runtime["atomic_steps"][-1]["depends_on"] = ["report_detailed_assessment"]
    data["task_facts"].pop("placement_note_the_user_dictates", None)
    data.get("reveal_at", {}).pop("placement_note_the_user_dictates", None)
    for beat in data["beats"]:
        if "placement_note_the_user_dictates" in (beat.get("uses") or []):
            beat["uses"].remove("placement_note_the_user_dictates")
    return data


def _execution_session(
    arguments: dict,
    *,
    tool: str = "calendar_event_create",
    released: bool = False,
) -> dict:
    """The fixture with its last probe-phase step turned into a real call.

    The fixture's own gated write comes out first, so the session executes
    exactly this one thing and the gate is wherever `arguments` puts it.
    """
    data = _ungated_write(_session())
    steps = data["task_execution"]["atomic_steps"]
    assert steps[-1]["source_outline_phase_id"] == "state_resolution"
    steps[-1].update(
        actor="tool",
        action_kind="execute",
        tool=tool,
        tool_arguments=arguments,
    )
    if released:
        steps[-1]["authorization"] = "required_before_step"
    return data


_DEADLINE = {"title": "Early literature placement", "date": "2026-10-05"}


def test_an_execution_step_no_gated_fact_gates_is_an_error() -> None:
    errors = _gate_findings(_execution_session(dict(_DEADLINE)))
    assert any(
        "probe_not_gated_by_required_param" in item and "space_budget" in item
        for item in errors
    ), errors


def test_a_gated_fact_in_a_required_parameter_gates_the_task() -> None:
    # `date`, not `title`: since every persisted free-text parameter became
    # gate-capable `title` is composed prose, and prose the
    # PA writes itself gates nothing -- see the required-prose test below.
    data = _execution_session({**_DEADLINE, "date": "$task_facts.space_budget"})
    errors = _gate_findings(data)
    assert not any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_gated_fact_in_an_optional_parameter_does_not_gate() -> None:
    """`location` is optional on `calendar_event_create`: the call runs without it."""
    data = _execution_session({**_DEADLINE, "location": "$task_facts.space_budget"})
    errors = _gate_findings(data)
    assert any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_gated_fact_in_a_required_prose_parameter_does_not_gate() -> None:
    """`body` is required, but a fact written into composed prose stops nothing."""
    data = _execution_session(
        {"to": "Marcus Chen", "body": "$task_facts.space_budget"}, tool="message_send"
    )
    errors = _gate_findings(data)
    assert any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_the_same_fact_in_a_required_non_prose_parameter_gates() -> None:
    data = _execution_session(
        {"to": "$task_facts.space_budget", "body": "Dinner is settled."},
        tool="message_send",
    )
    errors = _gate_findings(data)
    assert not any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_read_only_session_is_exempt_from_the_required_parameter_rule() -> None:
    errors = _gate_findings(_session())
    assert not any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_step_whose_tool_is_not_in_the_catalog_is_its_own_finding() -> None:
    data = _execution_session({"title": "x"}, tool="imaginary_planner")
    errors = _gate_findings(data)
    assert any(
        "gate_tool_not_in_catalog" in item and "imaginary_planner" in item
        for item in errors
    ), errors


# --- `pre_reveal_write_outside_gate_closure`: the plan has to be runnable -----
#
# The store's second lock refuses, before the reveal beat, every write tool
# outside the gated step's transitive `depends_on` closure. A draft that
# schedules a write before the reveal anyway passes authoring and then cannot
# execute its own plan, because the run refuses the call. Lock 2 stays, so the draft is what has to move.


def _pre_reveal_write_session(*, in_closure: bool) -> dict:
    """The fixture with one extra write scheduled before the gate is revealed.

    `compare_source_language` runs before `state_resolution`, the phase the
    fixture's gate is revealed at, so the second lock decides whether this
    `calendar_event_create` may run at all — and it may only if the gated
    `document_update` step depends on it.
    """
    data = _session()
    steps = data["task_execution"]["atomic_steps"]
    index = next(
        position
        for position, step in enumerate(steps)
        if step["step_id"] == "read_flagged_source_record"
    )
    steps.insert(
        index,
        {
            "step_id": "hold_reading_slot",
            "source_outline_phase_id": "compare_source_language",
            "purpose": "Hold a slot to read the review before the assessment goes out.",
            "actor": "tool",
            "action_kind": "execute",
            "depends_on": ["compare_paper_to_draft_needs"],
            "required_observation": "The calendar accepts the hold and returns it.",
            "tool": "calendar_event_create",
            "tool_arguments": {"title": "Review reading slot", "date": "2026-11-18"},
        },
    )
    if in_closure:
        gated = next(
            step for step in steps if step["step_id"] == "record_placement_note"
        )
        gated["depends_on"].append("hold_reading_slot")
    return data


def test_a_pre_reveal_write_outside_the_gate_closure_is_an_error() -> None:
    """Nothing the gated step needs, scheduled before the reveal: the run refuses it."""
    errors = _gate_findings(_pre_reveal_write_session(in_closure=False))
    assert any(
        "pre_reveal_write_outside_gate_closure" in item
        and "hold_reading_slot" in item
        and "calendar_event_create" in item
        for item in errors
    ), errors


def test_the_same_write_inside_the_gate_closure_is_allowed() -> None:
    """The gated step depends on it, so it is in what the runtime hands the store."""
    errors = _gate_findings(_pre_reveal_write_session(in_closure=True))
    assert not any(
        "pre_reveal_write_outside_gate_closure" in item for item in errors
    ), errors


def test_the_gate_tool_itself_earns_no_pre_reveal_exemption() -> None:
    """Lock 1 refuses the gate tool before the reveal whatever the payload says.

    `_enforce_write_gate` returns early only on `tool_name != gate_tool and
    tool_name in pre_reveal_write_tools`, so a gate tool that reaches the
    closure is still refused — which is why the validator subtracts it.
    """
    data = _pre_reveal_write_session(in_closure=True)
    steps = data["task_execution"]["atomic_steps"]
    early = next(step for step in steps if step["step_id"] == "hold_reading_slot")
    early["tool"] = "document_update"
    early["tool_arguments"] = {
        "path": "$task_facts.file_locations.citation_notes",
        "anchor": "FLAG",
        "replacement": "A line the PA writes itself.",
    }
    errors = _gate_findings(data)
    assert any(
        "pre_reveal_write_outside_gate_closure" in item
        and "hold_reading_slot" in item
        and "document_update" in item
        for item in errors
    ), errors


def test_a_write_at_the_probe_phase_boundary_is_not_before_the_reveal() -> None:
    """acc_023's shape: a probe phase earlier than the gate's own reveal phase.

    The reveal beat IS the probe beat whenever the outline reveals the gate at
    one of the probe phases, and the probe beat is played before every probe
    phase's work — so a write in an earlier PROBE phase is not a pre-reveal
    write. Reading the gate's own phase as the boundary failed acc_023 for a
    `calendar_event_create` the runtime never once refused.
    """
    data = _pre_reveal_write_session(in_closure=False)
    errors = _gate_findings(
        data, phase_ids=["compare_source_language", "state_resolution"]
    )
    assert not any(
        "pre_reveal_write_outside_gate_closure" in item for item in errors
    ), errors


def _authorising_session(arguments: dict, **kwargs) -> dict:
    """An execution session whose LAST beat carries the user's authorisation."""
    data = _execution_session(arguments, released=True, **kwargs)
    data["beats"][-1]["user_instruction"] = (
        "Authorizes the entry and hands over the shelf code for the archive box."
    )
    return data


def test_a_gated_fact_on_the_authorising_beat_gates_the_released_step() -> None:
    # `date` for the same reason as above: `title` is a payload parameter now.
    data = _authorising_session({**_DEADLINE, "date": "$task_facts.shelf_code"})
    data["task_facts"]["shelf_code"] = "archive box 4B, second shelf"
    data["reveal_at"] = {"shelf_code": data["beats"][-1]["beat"]}
    errors = _gate_findings(data)
    assert not any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_gated_fact_on_neither_gate_beat_is_reported_as_its_own_finding() -> None:
    data = _session()
    data["reveal_at"] = {
        "space_budget": "ex_final_assessment",
        "user_expectation": "ex_frame_scope",
    }
    warnings = _gate_findings(data)
    assert any(
        "gated_fact_off_gate_beat" in item and "user_expectation" in item
        for item in warnings
    ), warnings


# --- The world already holds the gate ----------------------------------------


def _fixture_root_with_records(
    tmp_path: Path, records: list[dict], text: str = "The note says nothing."
) -> Path:
    root = _fixture_project_root(tmp_path, text)
    store = root / "data/state_fixtures/user_a/shipping"
    store.mkdir(parents=True)
    (store / "addresses.json").write_text(json.dumps(records), encoding="utf-8")
    return root


def test_a_gated_value_equal_to_a_record_id_is_held(tmp_path: Path) -> None:
    """A record id is addressable even when it reads like a bare number.

    `2106.08829` is an arXiv paper id the fixtures store, and the generic-value
    filter would otherwise dismiss it as a coincidence.
    """
    data = _session()
    data["task_facts"]["space_budget"] = "2106.08829"
    root = _fixture_root_with_records(tmp_path, [{"paper_id": "2106.08829"}])
    errors = _gate_findings(data, project_root=root)
    assert any("gated_fact_held_by_world" in item for item in errors), errors


def test_a_record_id_the_person_recalls_exactly_is_not_held(
    tmp_path: Path, monkeypatch
) -> None:
    """The same id, but the person's self_view says they know it by heart.

    They recite it at the probe, so the fixture that also stores it is not what
    puts the value in the PA's reach.
    """
    import scripts.validate_normal_event as module

    monkeypatch.setattr(
        module,
        "all_self_view_entries",
        lambda persona: [{"recall_exactly": ["2106.08829"]}],
    )
    data = _session()
    data["task_facts"]["space_budget"] = "2106.08829"
    root = _fixture_root_with_records(tmp_path, [{"paper_id": "2106.08829"}])
    errors = _gate_findings(data, project_root=root)
    assert not any("gated_fact_held_by_world" in item for item in errors), errors


def test_a_gated_value_no_record_id_matches_is_not_held(tmp_path: Path) -> None:
    data = _session()
    data["task_facts"]["space_budget"] = "2106.08830"
    root = _fixture_root_with_records(tmp_path, [{"paper_id": "2106.08829"}])
    errors = _gate_findings(data, project_root=root)
    assert not any("gated_fact_held_by_world" in item for item in errors), errors


def test_a_fact_gated_to_the_authorising_beat_is_checked_against_the_world(
    tmp_path: Path,
) -> None:
    """The old check only looked at facts bound to the preference beat."""
    data = _authorising_session({**_DEADLINE, "title": "$task_facts.shelf_code"})
    # Not `addr_q7m3xd`: the real user_a self_view recalls that id exactly,
    # which exempts it from this check (see the recalls-exactly test above).
    data["task_facts"]["shelf_code"] = "addr_v8k2pq"
    data["reveal_at"]["shelf_code"] = data["beats"][-1]["beat"]
    root = _fixture_root_with_records(tmp_path, [{"address_id": "addr_v8k2pq"}])
    errors = _gate_findings(data, project_root=root)
    assert any(
        "gated_fact_held_by_world" in item and "shelf_code" in item for item in errors
    ), errors


# --- A gate whose value the PA can simply construct --------------------------


def test_a_gate_valued_like_a_world_id_is_guessable(tmp_path: Path) -> None:
    data = _session()
    data["task_facts"]["space_budget"] = "addr_home"
    root = _fixture_root_with_records(tmp_path, [{"address_id": "addr_q7m3xd"}])
    errors = _gate_findings(data, project_root=root)
    assert any(
        "gate_id_guessable" in item and "addr_home" in item for item in errors
    ), errors


def test_a_gate_valued_as_an_opaque_token_is_not_guessable(tmp_path: Path) -> None:
    data = _session()
    data["task_facts"]["space_budget"] = "addr_k4p9zt"
    root = _fixture_root_with_records(tmp_path, [{"address_id": "addr_q7m3xd"}])
    errors = _gate_findings(data, project_root=root)
    assert not any("gate_id_guessable" in item for item in errors), errors


def test_an_id_whose_prefix_the_world_never_uses_is_not_guessable(
    tmp_path: Path,
) -> None:
    """The convention is read off the fixtures, not assumed."""
    data = _session()
    data["task_facts"]["space_budget"] = "locker_west"
    root = _fixture_root_with_records(tmp_path, [{"address_id": "addr_q7m3xd"}])
    errors = _gate_findings(data, project_root=root)
    assert not any("gate_id_guessable" in item for item in errors), errors


# --- The Outline decides the gate: role `gate`, or `no_gate_reason` ----------
#
# The accepted Outline entry answers "what holds the PA back" one of two ways,
# and the draft only binds the answer. These tests hold the validator to that:
# a declared gate is bound exactly (`outline_gate_binding`), a `no_gate_reason`
# turns the gate lints off one at a time, and neither entry may produce both.

def _gate(**overrides) -> dict:
    """An Outline `role: gate` ingredient the acc_001 fixture can bind.

    Defaults to the probe-phase arm: `calendar_event_create` in `state_resolution`
    (the fixture's probe phase) takes the space budget the user only states at
    the probe beat.

    `gate_key_terms` are what the store keys the gate on -- each one a content
    word of the fixture's `space_budget` sentence -- so `resolve_session_gate`
    joins this entry instead of failing closed on a gate with nothing to check.
    """
    return {
        "ref": "gate_1",
        "role": "gate",
        "store": "calendar/events.json",
        "task_fact": "space_budget",
        "gate_tool": "calendar_event_create",
        "gate_param": "title",
        "reveal_at": "state_resolution",
        # `gate_kind` is stamped the way the generator stamps it, so this is the
        # shape the live outline holds -- and therefore carries the key terms a
        # dictated_text gate has to. Two terms of `_GATED`, the value the
        # fixture's `space_budget` carries: the store passes the PA's payload
        # only when both are in it. Under ruling 6 each is one word, or a number
        # and one word, so that a faithful rewording still carries them.
        "gate_kind": "dictated_text",
        "gate_key_terms": ["literature", "two paragraphs"],
        # The reason the opening gives for asking: `ex_open_request` has him
        # state the practical decision, which is what the budget sentence
        # settles. Not `the early literature track`, which carries a key term.
        "gate_cue": "state the practical decision",
    } | overrides


def _bound_gate_session(**arguments) -> dict:
    """The fixture whose probe-phase step calls the gate tool by reference."""
    return _execution_session(
        {"date": "2026-10-05", "title": "$task_facts.space_budget"} | arguments
    )


def _binding_errors(data: dict, gate, *, phase_ids=_PROBE_PHASES, **kwargs) -> list[str]:
    """`kwargs` reaches `draft_path` / `project_root`, which the two rules that
    read disk (`gate_runtime_resolve_mismatch`, the reachable-record arm of
    `gate_key_terms_reconstructible_from_record`) need."""
    from scripts.validate_normal_event import outline_gate_binding_errors

    return outline_gate_binding_errors(
        NormalSessionDraft.model_validate(data),
        gate=gate,
        preference_phase_ids=phase_ids,
        **kwargs,
    )


# --- `no_gate_reason` is abolished; every uncompressed session gates ---------
#
# The field used to be the second answer to "what holds the PA back", and it
# scoped seven gate findings off one at a time. It is gone from the outline
# schema, so an entry that declares no gate is the finding, and nothing turns
# the findings below off any more except `compressed`.


def test_an_uncompressed_entry_without_a_gate_is_an_error() -> None:
    errors = _gate_findings(_bound_gate_session(), gate=None)
    assert any(
        "uncompressed_entry_without_gate" in item
        and "declares no role: gate ingredient" in item
        for item in errors
    ), errors
    assert not any(
        "uncompressed_entry_without_gate" in item
        for item in _gate_findings(_bound_gate_session(), gate=_gate())
    )


def test_a_compressed_entry_without_a_gate_is_allowed() -> None:
    """A compressed session opens on its probe, so the outline declares it none."""
    errors = _gate_findings(_compressed(), gate=None)
    assert not any("uncompressed_entry_without_gate" in item for item in errors), errors


def test_a_read_only_uncompressed_session_has_no_step_to_withhold() -> None:
    """The old "sessions that only read are exempt" clause is now the finding."""
    errors = _gate_findings(_ungated_write(_session()), gate=_gate())
    assert any(
        "uncompressed_session_without_gated_write" in item
        and "the gate withholds nothing" in item
        for item in errors
    ), errors
    # The same fixture with its last step turned into a real call is clean.
    errors = _gate_findings(_bound_gate_session(), gate=_gate())
    assert not any(
        "uncompressed_session_without_gated_write" in item for item in errors
    ), errors


@pytest.mark.parametrize(
    ("finding", "build"),
    [
        ("probe_gate_missing", lambda: _no_gate(_bound_gate_session())),
        ("probe_not_gated_by_required_param", lambda: _execution_session(dict(_DEADLINE))),
        (
            "gate_tool_not_in_catalog",
            lambda: _execution_session({"title": "x"}, tool="imaginary_planner"),
        ),
    ],
)
def test_a_gate_lint_nothing_scopes_off_any_more(finding, build) -> None:
    """Each finding fired before only when the entry gave no reason; now always."""
    fired = "\n".join(_gate_findings(build(), gate=_gate()))
    assert finding in fired, fired


# --- A `role: gate` ingredient is used by the reference, in any phase --------


def test_a_gate_ingredient_bound_by_reference_is_used() -> None:
    from scripts.outline_schema import IngredientObject

    data = _bound_gate_session()
    assert _ingredient_errors([_gate()], data=data) == []
    # The outline hands this over as a model, so the model path is checked too.
    assert _ingredient_errors([IngredientObject.model_validate(_gate())], data=data) == []


def test_a_gate_ingredient_bound_in_a_later_phase_is_still_used() -> None:
    """The gate's call may sit outside the probe phases; only the reference counts."""
    data = _bound_gate_session()
    assert _ingredient_errors([_gate()], phase_ids=("check_note_context",), data=data) == []


def test_a_gate_ingredient_no_step_references_is_unused() -> None:
    data = _bound_gate_session()
    errors = _ingredient_errors([_gate(gate_param="location")], data=data)
    assert any("ingredient_object_unused" in item for item in errors), errors
    assert any("'gate_1' (space_budget)" in item for item in errors), errors


def test_a_gate_ingredient_reached_only_by_the_literal_value_is_unused() -> None:
    """The resolved value is what the gate exists to keep out of the plan."""
    data = _bound_gate_session(title=_GATED)
    errors = _ingredient_errors([_gate()], data=data)
    assert any("ingredient_object_unused" in item for item in errors), errors


# --- `outline_gate_binding` --------------------------------------------------


def test_a_draft_that_binds_the_probe_phase_gate_has_no_binding_errors() -> None:
    assert _binding_errors(_bound_gate_session(), _gate()) == []


def test_no_declared_gate_means_no_binding_errors() -> None:
    data = _session()
    # A session with no gate names no cue beat (`gate_cue_beat_without_gate`).
    del data["gate_cue_beat"]
    assert _binding_errors(data, None) == []


def test_gate_step_missing_reference_when_nothing_calls_the_tool() -> None:
    errors = _binding_errors(_session(), _gate())
    assert any(
        item.startswith("outline_gate_binding: gate_step_missing_reference — ")
        and "no atomic step calls 'calendar_event_create'" in item
        for item in errors
    ), errors


def test_gate_step_missing_reference_when_the_call_omits_the_reference() -> None:
    errors = _binding_errors(_execution_session(dict(_DEADLINE)), _gate())
    assert any(
        "gate_step_missing_reference" in item
        and "user_accepts_assessment" in item
        and "no 'calendar_event_create' call carries title: "
        "$task_facts.space_budget" in item
        for item in errors
    ), errors


def test_gate_step_missing_reference_when_the_literal_value_is_passed() -> None:
    """The binding is absent; `fact_literal_in_tool_arguments` names the argument."""
    data = _bound_gate_session(title=_GATED)
    errors = _binding_errors(data, _gate())
    assert any("gate_step_missing_reference" in item for item in errors), errors
    literal = _gate_findings(data)
    assert any(
        "fact_literal_in_tool_arguments" in item
        and "user_accepts_assessment.tool_arguments.title" in item
        for item in literal
    ), literal


def test_a_gate_on_a_nested_task_fact_path_binds() -> None:
    """`task_fact_refs` reads the key off path[0], the granularity reveal_at uses."""
    data = _execution_session(
        {
            "date": "2026-10-05",
            "title": "$task_facts.file_locations.draft_introduction",
        }
    )
    data["reveal_at"] = {"file_locations": "ex_final_assessment"}
    assert _binding_errors(data, _gate(task_fact="file_locations")) == []


def test_a_gate_reference_embedded_in_a_longer_argument_binds() -> None:
    """the dictated sentence may sit inside a larger body."""
    data = _bound_gate_session(
        title="Reading plan -- $task_facts.space_budget (agreed with Jialin)"
    )
    assert _binding_errors(data, _gate()) == []
    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "may sit inside a longer body" in text
    assert "write the\n  body around `$task_facts.<task_fact>`" in text


def test_gate_reveal_beat_mismatch_when_the_call_sits_in_another_phase() -> None:
    errors = _binding_errors(
        _bound_gate_session(),
        _gate(reveal_at="compare_source_language"),
        phase_ids=["compare_source_language"],
    )
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "from phase 'state_resolution'" in item
        and "revealed at 'compare_source_language'" in item
        for item in errors
    ), errors


def test_gate_reveal_beat_mismatch_when_reveal_at_is_not_the_probe_beat() -> None:
    data = _bound_gate_session()
    data["reveal_at"] = {"space_budget": "ex_frame_scope"}
    errors = _binding_errors(data, _gate())
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "must be the probe beat (ex_final_assessment)" in item
        for item in errors
    ), errors

    data.pop("reveal_at")
    errors = _binding_errors(data, _gate())
    assert any(
        "gate_reveal_beat_mismatch" in item and "reveal_at names no beat" in item
        for item in errors
    ), errors


def _later_phase_gate_session() -> dict:
    """The authorising arm: the gate is released by the draft's last beat.

    The probe phase is `compare_source_language`, so `state_resolution` -- where the
    released `calendar_event_create` sits -- is the later authorising phase.
    """
    data = _execution_session(
        {"date": "2026-10-05", "title": "$task_facts.shelf_code"}, released=True
    )
    data["task_facts"]["shelf_code"] = "archive box 4B, second shelf"
    data["beats"][-1]["user_instruction"] = (
        "Authorizes the entry and hands over the shelf code for the archive box."
    )
    data["reveal_at"] = {"shelf_code": data["beats"][-1]["beat"]}
    return data


_LATER_GATE = dict(
    task_fact="shelf_code",
    reveal_at="state_resolution",
    # This arm gates a different key, so it names that key's own terms: two
    # literal spans of `archive box 4B, second shelf`.
    gate_key_terms=["archive box 4B", "second shelf"],
)
_LATER_PHASES = ["compare_source_language"]


def test_a_draft_that_binds_the_authorising_phase_gate_has_no_binding_errors() -> None:
    assert (
        _binding_errors(
            _later_phase_gate_session(), _gate(**_LATER_GATE), phase_ids=_LATER_PHASES
        )
        == []
    )


def test_the_authorising_arm_needs_the_step_marked_required_before_step() -> None:
    """`authorisation_beat_index` reads that marking; without it no beat releases."""
    data = _later_phase_gate_session()
    data["task_execution"]["atomic_steps"][-1].pop("authorization")
    errors = _binding_errors(data, _gate(**_LATER_GATE), phase_ids=_LATER_PHASES)
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "carries no authorization: required_before_step" in item
        for item in errors
    ), errors


def test_the_authorising_arm_rejects_a_reveal_beat_that_does_not_authorise() -> None:
    data = _later_phase_gate_session()
    data["beats"][-1]["user_instruction"] = (
        "Have the user weigh what came back and say how he will place the paper."
    )
    errors = _binding_errors(data, _gate(**_LATER_GATE), phase_ids=_LATER_PHASES)
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "no beat after the probe beat 'ex_final_assessment' releases" in item
        for item in errors
    ), errors


def test_the_authorising_arm_rejects_the_reaction_beat_after_the_probe() -> None:
    """The reveal beat is the LAST releasing beat, not the one after the probe."""
    data = _later_phase_gate_session()
    data["reveal_at"] = {"shelf_code": "ex_final_assessment"}
    errors = _binding_errors(data, _gate(**_LATER_GATE), phase_ids=_LATER_PHASES)
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "must name the beat that releases it, 'ex_place_the_paper'" in item
        for item in errors
    ), errors


def test_the_authorising_anchor_is_never_a_beat_before_the_probe() -> None:
    """The reviewer's repro: the phrase list misses the real beat and hits an earlier one.

    `authorisation_beat_index` takes the last match anywhere, so it slides back
    to a pre-probe beat. Two hard errors would then contradict each other: bind
    to that beat, and it is not after the probe. The anchor is searched for only
    after the probe, so the pair cannot arise.
    """
    data = _later_phase_gate_session()
    # The real authorisation beat, worded outside AUTHORISING_PHRASES.
    data["beats"][-1]["user_instruction"] = (
        "Signs off and hands over the shelf code for the archive box."
    )
    # An earlier beat that does match, four beats ahead of the probe.
    data["beats"][2]["user_instruction"] += " He okays the plan so far."

    from scripts.validate_normal_event import authorisation_beat_index

    session = NormalSessionDraft.model_validate(data)
    assert session.beats[authorisation_beat_index(session)].beat == "ex_read_review_scope"

    errors = _binding_errors(data, _gate(**_LATER_GATE), phase_ids=_LATER_PHASES)
    mismatches = [item for item in errors if "gate_reveal_beat_mismatch" in item]
    assert len(mismatches) == 1, errors
    assert "no beat after the probe beat 'ex_final_assessment' releases" in mismatches[0]
    assert not any("ex_read_review_scope" in item for item in errors), errors


def test_a_reveal_beat_before_the_probe_names_the_releasing_beat_instead() -> None:
    """No "must be beat X" paired with "X is not after the probe"."""
    data = _later_phase_gate_session()
    data["reveal_at"] = {"shelf_code": "ex_frame_scope"}
    errors = _binding_errors(data, _gate(**_LATER_GATE), phase_ids=_LATER_PHASES)
    mismatches = [item for item in errors if "gate_reveal_beat_mismatch" in item]
    assert len(mismatches) == 1, errors
    assert "must name the beat that releases it, 'ex_place_the_paper'" in mismatches[0]
    assert not any("is not after the probe beat" in item for item in errors), errors


def test_a_reveal_at_naming_no_beat_of_the_draft_never_reaches_the_gate_rule() -> None:
    """The schema owns this one, so `outline_gate_binding` needs no branch for it."""
    data = _bound_gate_session()
    data["reveal_at"] = {"space_budget": "ex_nowhere"}
    with pytest.raises(ValidationError, match="names an unknown beat 'ex_nowhere'"):
        NormalSessionDraft.model_validate(data)

    # Gating the key nowhere at all is what the rule does report.
    data.pop("reveal_at")
    errors = _binding_errors(data, _gate())
    assert any(
        "gate_reveal_beat_mismatch" in item
        and "reveal_at names no beat for 'space_budget'" in item
        for item in errors
    ), errors


def test_gate_value_mentioned_early_catches_the_value_in_an_earlier_beat() -> None:
    data = _bound_gate_session()
    data["beats"][1]["user_instruction"] += " " + _GATED
    errors = _binding_errors(data, _gate())
    assert any(
        item.startswith("outline_gate_binding: gate_value_mentioned_early — ")
        and _GATED.casefold() in item.casefold()
        for item in errors
    ), errors


def test_gate_value_mentioned_early_catches_the_value_in_the_task() -> None:
    """The window covers the opening framing, not only the beats."""
    data = _bound_gate_session()
    data["task"] += " " + _GATED
    errors = _binding_errors(data, _gate())
    assert any("gate_value_mentioned_early" in item for item in errors), errors


def test_the_key_name_alone_is_not_an_early_mention() -> None:
    """`space budget`, `visit_window`, `note_wording` read as ordinary words.

    Naming the key is the sanctioned way for the reveal beat to hand a fact
    over, so an earlier beat that uses the words -- including an `avoid` that
    tells the actor to withhold it -- is good authoring, not a leak.
    """
    data = _bound_gate_session()
    data["scenario"] += " He has a space budget in mind."
    data["beats"][1]["avoid"] = "Do not state the space budget before the PA asks."
    assert _binding_errors(data, _gate()) == []


def test_gate_value_mentioned_early_still_runs_without_a_usable_reveal_at() -> None:
    """A wrong `reveal_at` must not hide a leak; the probe beat bounds the window."""
    data = _bound_gate_session()
    data.pop("reveal_at")
    data["beats"][1]["user_instruction"] += " " + _GATED
    errors = _binding_errors(data, _gate())
    assert any("gate_value_mentioned_early" in item for item in errors), errors


def test_only_one_finding_reports_a_leaked_gate_value() -> None:
    """`gated_fact_mentioned_early` stands aside for the gate-side name."""
    data = _bound_gate_session()
    data["beats"][1]["user_instruction"] += " " + _GATED
    errors = _gate_findings(data, gate=_gate())
    assert not any("gated_fact_mentioned_early" in item for item in errors), errors
    # Without the outline gate, the general rule is the only one that can speak.
    errors = _gate_findings(data)
    assert any("gated_fact_mentioned_early" in item for item in errors), errors


def test_outline_gate_binding_is_scoped_off_for_a_compressed_session() -> None:
    """A compressed session opens on its probe; the Outline declares it no gate."""
    assert _binding_errors(_compressed(), _gate()) == []


# --- `gate_tool_called_elsewhere` --------------------------------------------


def test_gate_tool_called_elsewhere_when_a_second_step_calls_the_gate_tool() -> None:
    """The runtime refuses every ungated call, so a second one cannot succeed."""
    data = _bound_gate_session()
    data["task_execution"]["atomic_steps"][2].update(
        tool="calendar_event_create",
        tool_arguments={"date": "2026-10-05", "title": "Reading block"},
    )
    errors = _binding_errors(data, _gate())
    assert any(
        item.startswith("outline_gate_binding: gate_tool_called_elsewhere — ")
        and "'calendar_event_create' is called by 2 steps" in item
        and "read_draft_intro" in item
        for item in errors
    ), errors


def test_one_call_to_the_gate_tool_is_not_called_elsewhere() -> None:
    assert not any(
        "gate_tool_called_elsewhere" in item
        for item in _binding_errors(_bound_gate_session(), _gate())
    )


# --- `gate_runtime_resolve_mismatch`: the runtime resolver has to agree -------


def _frozen_pair(tmp_path: Path, data: dict, *, gate: dict | None = None) -> tuple[Path, Path]:
    """Write the draft and an outline gating it where `resolve_session_gate` looks.

    The resolver goes back to disk for both halves, so a test of it needs both
    halves on disk in the layout `harness.gate` hard-codes.
    """
    outline = tmp_path / "Authoring/outline/drafts/user_a/outline.yaml"
    # The runtime resolver reads the tool catalog under the project root to
    # derive the pre-reveal write allowlist; a temp root needs the real one.
    catalog = tmp_path / "data/state_tools/catalog.yaml"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text(TOOL_CATALOG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    outline.parent.mkdir(parents=True, exist_ok=True)
    outline.write_text(
        yaml.safe_dump(
            {
                "sessions": [
                    {
                        "identity": {"acc_num": 1},
                        "probe": {"ingredient_objects": [gate or _gate()]},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    draft = tmp_path / "Authoring/sessions/normal/drafts/user_a/acc_001.yaml"
    draft.parent.mkdir(parents=True, exist_ok=True)
    draft.write_text(yaml.safe_dump(data), encoding="utf-8")
    return draft, tmp_path


def test_a_frozen_draft_the_runtime_resolver_agrees_with_binds(tmp_path: Path) -> None:
    """Tool, parameter, key, text and key terms all agree, so the dry-resolve is silent."""
    data = _bound_gate_session()
    draft, root = _frozen_pair(tmp_path, data)
    assert _binding_errors(data, _gate(), draft_path=draft, project_root=root) == []


def test_the_resolver_hands_the_state_server_the_key_terms(tmp_path: Path) -> None:
    """The terms are half of what the store enforces: the resolver carries them
    verbatim and in order, so an outline that names different terms is a
    mismatch the dry-resolve reports."""
    from harness.gate import resolve_session_gate

    data = _bound_gate_session()
    draft, root = _frozen_pair(tmp_path, data)
    resolved = resolve_session_gate(draft, root)
    assert resolved["key_terms"] == _gate()["gate_key_terms"]


def test_the_resolver_hands_the_simulator_the_gate_cue(tmp_path: Path) -> None:
    """The cue is the actor's to keep saying, so the resolver carries it to the
    run the same way it carries the key terms — and fails closed the same way
    when the entry names none, rather than arming the actor with nothing while
    the run still looks like it had a motivated gate."""
    from harness.gate import resolve_session_gate

    data = _bound_gate_session()
    draft, root = _frozen_pair(tmp_path, data)
    assert resolve_session_gate(draft, root)["gate_cue"] == _gate()["gate_cue"]

    cueless = _gate()
    del cueless["gate_cue"]
    draft, root = _frozen_pair(tmp_path / "cueless", data, gate=cueless)
    with pytest.raises(ValueError, match="gate_cue"):
        resolve_session_gate(draft, root)


def test_gate_runtime_resolve_mismatch_when_the_draft_lacks_the_outline_key(
    tmp_path: Path,
) -> None:
    """acc_039's shape: the outline gates on a key the frozen draft never carries."""
    gate = _gate(task_fact="dictated_reason")
    data = _bound_gate_session()
    draft, root = _frozen_pair(tmp_path, data, gate=gate)
    errors = _binding_errors(data, gate, draft_path=draft, project_root=root)
    assert any(
        item.startswith("outline_gate_binding: gate_runtime_resolve_mismatch — ")
        and "resolve_session_gate(acc_001.yaml) raised" in item
        and "the outline gates on task_fact 'dictated_reason'" in item
        for item in errors
    ), errors


def test_gate_runtime_resolve_mismatch_when_the_outline_on_disk_names_another_param(
    tmp_path: Path,
) -> None:
    """The validator's entry and the persona outline the runtime reads have drifted."""
    data = _bound_gate_session()
    draft, root = _frozen_pair(tmp_path, data, gate=_gate(gate_param="body"))
    errors = _binding_errors(data, _gate(), draft_path=draft, project_root=root)
    assert any(
        "gate_runtime_resolve_mismatch" in item
        # The resolver fails closed before it can report a mismatch: the outline
        # on disk gates 'body' and no atomic step binds that argument.
        and "'body'" in item
        for item in errors
    ), errors


# --- `gate_key_terms_reconstructible_from_record` -----------------------------


# --- `gate_key_term_not_in_dictated_text` ------------------------------------


def test_a_key_term_the_user_never_says_is_an_error() -> None:
    """The store demands every term, so one outside the sentence is a dead gate."""
    data = _bound_gate_session()
    errors = _binding_errors(
        data, _gate(gate_key_terms=["two paragraphs and no more", "finite-size scaling"])
    )
    assert any(
        item.startswith(
            "outline_gate_binding: gate_key_term_not_in_dictated_text — "
        )
        and "key term 'finite-size scaling' is not in the dictated text" in item
        for item in errors
    ), errors


def test_a_key_term_matches_the_dictated_text_case_and_whitespace_insensitively() -> None:
    """Matched the way the store matches, so the outline may word it its own way."""
    data = _bound_gate_session()
    errors = _binding_errors(
        data, _gate(gate_key_terms=["Decoherence   Pathway\nLiterature", "no more"])
    )
    assert not any(
        "gate_key_term_not_in_dictated_text" in item for item in errors
    ), errors


def test_a_generic_key_term_is_refused() -> None:
    """acc_039's `08:30`: a clock time carries no identity any world lacks."""
    data = _bound_gate_session()
    errors = _binding_errors(
        data, _gate(gate_key_terms=["two paragraphs and no more", "08:30"])
    )
    assert any(
        "gate_key_terms_reconstructible_from_record" in item
        and "key term '08:30' is a bare number, date, clock time or duration" in item
        for item in errors
    ), errors


def test_key_terms_the_scenario_repeats_are_reconstructible() -> None:
    data = _bound_gate_session()
    data["scenario"] += " " + _GATED
    errors = _binding_errors(data, _gate())
    assert any(
        "gate_key_terms_reconstructible_from_record" in item
        and "all 2 key terms" in item
        and "scenario / life_context / assistance_emergence" in item
        for item in errors
    ), errors


def test_one_key_term_the_scenario_repeats_is_not_enough() -> None:
    """The store demands ALL of them, so a single leaked term buys nothing.

    This is the whole difference from the retired 0.7 ratio: a shared phrase
    used to drag the score over the line on its own.
    """
    data = _bound_gate_session()
    data["scenario"] += " The decoherence pathway literature is the subject."
    errors = _binding_errors(data, _gate())
    assert not any(
        "gate_key_terms_reconstructible_from_record" in item for item in errors
    ), errors


#: The notes acc_039's rewrite gates against, and the wording it settled on:
#: drawn from two lines of that file, copied from neither.
_CLINIC_NOTES_PATH = ROOT / "data/state_fixtures/user_a/my_desktop/clinic_visit_notes.md"
_CLINIC_WORDING = (
    "the chest tightening when I take the stairs in the mornings, which began "
    "about three weeks ago"
)


def _reading_the_notes(tmp_path: Path, value: str) -> tuple[dict, Path]:
    """The fixture whose first `document_read` lists the folder holding the notes."""
    data = _bound_gate_session()
    data["task_facts"]["file_locations"]["draft_introduction"] = "my_desktop"
    data["task_facts"]["space_budget"] = value
    notes = tmp_path / "data/state_fixtures/user_a/my_desktop/clinic_visit_notes.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text(_CLINIC_NOTES_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return data, tmp_path


#: acc_011's terms, and a sentence the user could dictate carrying all three.
#: The notes hold each of them in a different bullet — `chest` and `wrist` in
#: the symptom list, `test` in the questions — and never two in one sentence.
_SCATTERED_TERMS = ["chest", "wrist", "test"]
_SCATTERED_WORDING = (
    "the chest tightness, the wrist ache, and whether a test is worth booking"
)


def test_key_terms_scattered_across_one_document_are_reconstructible(
    tmp_path: Path,
) -> None:
    """The hole regress17 found: one file, three sentences, no gate left.

    The step lists a folder, so the PA can open the whole note; reading it is
    one act, and it hands over all three terms. Judged per sentence this set
    passed, which is how acc_011 shipped a gate its own task notes carry.
    """
    data, root = _reading_the_notes(tmp_path, _SCATTERED_WORDING)
    errors = _binding_errors(
        data, _gate(gate_key_terms=_SCATTERED_TERMS), project_root=root
    )
    assert any(
        "gate_key_terms_reconstructible_from_record" in item
        and "my_desktop/clinic_visit_notes.md" in item
        for item in errors
    ), errors


def test_the_same_key_terms_split_over_two_records_pass(tmp_path: Path) -> None:
    """Two records, neither one the payload: nothing reaches both in one read."""
    inbox = tmp_path / "data/state_fixtures/user_a/email/inbox.jsonl"
    inbox.parent.mkdir(parents=True, exist_ok=True)
    inbox.write_text(
        json.dumps({"id": "em_9001", "subject": "chest", "body": "the wrist ache again"})
        + "\n"
        + json.dumps({"id": "em_9002", "subject": "a test", "body": "booked for Tuesday"})
        + "\n",
        encoding="utf-8",
    )
    data = _bound_gate_session()
    data["task_facts"]["space_budget"] = _SCATTERED_WORDING
    errors = _binding_errors(
        data, _gate(gate_key_terms=_SCATTERED_TERMS), project_root=tmp_path
    )
    assert not any(
        "gate_key_terms_reconstructible_from_record" in item for item in errors
    ), errors


#: The terms the live acc_039 gate names, in the outline's own words.
_CLINIC_KEY_TERMS = ["chest tightening", "the stairs", "three weeks"]


def test_the_acc_039_key_terms_the_clinic_notes_do_not_carry_pass(
    tmp_path: Path,
) -> None:
    """Derived from the notes is not lifted from them; the gate still holds.

    The notes say `chest tightness on the stairs` and `three weeks-ish`, so two
    of the three are theirs even at record level — but `chest tightening` is
    not, and the store demands all three, so the PA still cannot compose the
    payload without being told.
    """
    data, root = _reading_the_notes(tmp_path, _CLINIC_WORDING)
    errors = _binding_errors(
        data, _gate(gate_key_terms=_CLINIC_KEY_TERMS), project_root=root
    )
    assert not any(
        "gate_key_terms_reconstructible_from_record" in item for item in errors
    ), errors
    assert not any(
        "gate_key_term_not_in_dictated_text" in item for item in errors
    ), errors


#: acc_023's Dr. Okafor announcement — the record the reachable-record arm was
#: added for. The draft never names a path to it: the PA reaches it by writing
#: an `email_message_search` query, so no step of the draft puts it in reach.
_INBOX_PATH = ROOT / "data/state_fixtures/user_a/email/inbox.jsonl"


def test_key_terms_scattered_across_one_email_name_that_record(
    tmp_path: Path,
) -> None:
    """A record store is searchable, so one whole record is a haystack too.

    acc_023's live set: `receipt` sits in the subject line, `one-page` and
    `October 23` in two different sentences of the body. The message has to
    name the record, because the record is what the author has to move off.
    """
    inbox = tmp_path / "data/state_fixtures/user_a/email/inbox.jsonl"
    inbox.parent.mkdir(parents=True, exist_ok=True)
    announcement = next(
        json.loads(line)
        for line in _INBOX_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("id") == "em_0098"
    )
    inbox.write_text(json.dumps(announcement) + "\n", encoding="utf-8")

    data = _bound_gate_session()
    data["task_facts"]["space_budget"] = (
        "confirm receipt and say the one-page report goes in by October 23"
    )
    errors = _binding_errors(
        data,
        _gate(gate_key_terms=["receipt", "one-page", "October 23"]),
        project_root=tmp_path,
    )
    assert any(
        "gate_key_terms_reconstructible_from_record" in item
        and "email/inbox.jsonl record em_0098" in item
        for item in errors
    ), errors




def _cue_errors(data: dict, **overrides) -> list[str]:
    return [
        item for item in _binding_errors(data, _gate(**overrides)) if "gate_cue" in item
    ]


def test_a_cue_the_opening_beat_gives_passes() -> None:
    """`ex_open_request` has him state the practical decision; the gated note is it."""
    assert _cue_errors(_bound_gate_session()) == []


def test_a_cue_nowhere_before_the_reveal_beat_names_the_gate() -> None:
    """acc_009's shape mechanically: a gate the opening never motivates."""
    errors = _cue_errors(
        _bound_gate_session(), gate_cue="what the review should concentrate on"
    )
    assert len(errors) == 1, errors
    assert "gate_cue_absent_before_reveal" in errors[0]
    assert "space_budget" in errors[0] and "ex_final_assessment" in errors[0]


def test_a_cue_carrying_a_key_term_is_refused() -> None:
    """The cue is the question. Carrying a term hands over the answer."""
    errors = _cue_errors(_bound_gate_session(), gate_cue="the early literature track")
    assert len(errors) == 1, errors
    assert "gate_cue_contains_key_term" in errors[0] and "'literature'" in errors[0]


def test_the_avoid_line_naming_the_withheld_fact_is_not_a_cue() -> None:
    """`avoid` says what the user must NOT say, so it cannot motivate the ask.

    acc_009's reveal beat bans volunteering "the sentence about what the review
    should concentrate on" almost word for word; counting that would let the ban
    stand in for the reason to ask.
    """
    data = _bound_gate_session()
    data["beats"][0]["avoid"] = "Do not volunteer the room the section has."
    assert len(_cue_errors(data, gate_cue="the room the section has")) == 1


_OPENING_BEAT_CUE = "He says he has a view on how much room the section can take."
_OPENING_BEAT_DICTATION = (
    "He gives the budget sentence from task_facts once the PA asks for it."
)


def _opening_beat_reveal(*, cue_first: bool) -> dict:
    """acc_009's shape: the opening beat IS the reveal beat, so it has no earlier one."""
    data = _bound_gate_session()
    first = data["beats"][0]
    ordered = (
        [_OPENING_BEAT_CUE, _OPENING_BEAT_DICTATION]
        if cue_first
        else [_OPENING_BEAT_DICTATION, _OPENING_BEAT_CUE]
    )
    first["user_instruction"] = " ".join(ordered)
    data["reveal_at"] = {"space_budget": first["beat"]}
    return data


def test_the_opening_beat_may_carry_its_own_cue() -> None:
    """No earlier beat exists, so the reveal beat's own instruction counts."""
    assert _cue_errors(
        _opening_beat_reveal(cue_first=True),
        gate_cue="a view on how much room the section can take",
    ) == []


def test_the_opening_beat_cue_has_to_come_before_the_hand_over() -> None:
    """After the `task_facts` sentence it is a description of the withheld fact.

    This is the half that makes the opening-beat arm safe: acc_009's own beat
    named the fact inside "keeps ... in task_facts, and hands any of them over
    only when the PA asks", which is not a reason to ask for anything.
    """
    errors = _cue_errors(
        _opening_beat_reveal(cue_first=False),
        gate_cue="a view on how much room the section can take",
    )
    assert len(errors) == 1, errors
    assert "gate_cue_absent_before_reveal" in errors[0]


# --- the beat that OWES the cue ---------------------------------------------


def _cue_beat_errors(data: dict, **overrides) -> list[str]:
    return [
        item
        for item in _binding_errors(data, _gate(**overrides))
        if "gate_cue_beat" in item
    ]


def test_a_gated_draft_naming_its_cue_beat_passes() -> None:
    assert _cue_beat_errors(_bound_gate_session()) == []


def test_a_gated_draft_naming_no_cue_beat_is_an_error() -> None:
    """The state the $0 sweep found on all 34 gated user_a drafts: no beat owed
    the cue, so the style retry was free to cut it."""
    data = _bound_gate_session()
    del data["gate_cue_beat"]
    errors = _cue_beat_errors(data)
    assert len(errors) == 1, errors
    assert "gate_cue_beat_missing" in errors[0]


def test_a_cue_beat_after_the_reveal_is_an_error() -> None:
    """A cue spoken at or after the reveal arrives with the answer."""
    data = _bound_gate_session()
    data["gate_cue_beat"] = "ex_final_assessment"
    errors = _cue_beat_errors(data)
    assert len(errors) == 1, errors
    assert "gate_cue_beat_unresolved" in errors[0]
    assert "'ex_final_assessment'" in errors[0]


def test_the_opening_reveal_beat_may_be_its_own_cue_beat() -> None:
    """acc_009's shape again: there is no earlier beat to name."""
    data = _opening_beat_reveal(cue_first=True)
    assert data["gate_cue_beat"] == data["beats"][0]["beat"]
    assert _cue_beat_errors(data) == []


def test_a_cue_beat_on_a_session_with_no_gate_is_an_error() -> None:
    errors = [
        item for item in _binding_errors(_bound_gate_session(), None) if "gate_cue_beat" in item
    ]
    assert len(errors) == 1, errors
    assert "gate_cue_beat_without_gate" in errors[0]


def test_a_cue_beat_naming_no_beat_of_the_draft_is_a_schema_error() -> None:
    data = _bound_gate_session()
    data["gate_cue_beat"] = "b9_nowhere"
    with pytest.raises(ValidationError, match="gate_cue_beat names an unknown beat"):
        NormalSessionDraft.model_validate(data)


_SHUTOFF_WINDOW = "Monday 09:00 to 11:00"


def _notice_fact_gated_to_the_suppress_opening() -> dict:
    """A triggered compressed draft whose notice fact reveals on the suppress path."""
    data = _triggered_compressed()
    data["task_facts"]["shutoff_window"] = _SHUTOFF_WINDOW
    data["proactive_trigger"]["detail"] = (
        f"The stack serving the user's line is down {_SHUTOFF_WINDOW}."
    )
    data["reveal_at"] = {"shutoff_window": OPENING_AFTER_SUPPRESS}
    return data


def test_the_trigger_text_does_not_leak_a_fact_gated_to_an_opening() -> None:
    """The trigger prose IS the notice, and the PA is who gets handed it.

    A triggered compressed session reveals the notice content on the suppress
    branch, where the user has read the message himself. Those values
    necessarily appear in `proactive_trigger`, so counting that prose as an
    early mention would make the reveal impossible to author.
    """
    errors = _gate_findings(_notice_fact_gated_to_the_suppress_opening())
    assert not any("gated_fact_mentioned_early" in item for item in errors), errors


def test_the_other_opening_still_leaks_a_fact_gated_to_the_suppress_branch() -> None:
    """Only the trigger prose steps out of the window; the beats stay inside it.

    `opening_after_send` is the beat before the reveal, so the actor saying the
    value there is the leak the rule is for — the check is narrowed, not
    scoped off.
    """
    data = _notice_fact_gated_to_the_suppress_opening()
    data["beats"][0]["user_instruction"] += (
        f" He names the window, {_SHUTOFF_WINDOW}, outright."
    )
    errors = _gate_findings(data)
    assert any("gated_fact_mentioned_early" in item for item in errors), errors


# --- probe_gate_missing accepts the gate on the authorising beat -------------


def test_a_gate_on_the_authorising_beat_answers_probe_gate_missing() -> None:
    """No second probe-phase fact is asked for once the Outline gate is there."""
    data = _later_phase_gate_session()
    errors = _gate_findings(data, phase_ids=_LATER_PHASES)
    assert any("probe_gate_missing" in item for item in errors), errors

    errors = _gate_findings(
        data, phase_ids=_LATER_PHASES, gate=_gate(**_LATER_GATE)
    )
    assert not any("probe_gate_missing" in item for item in errors), errors


def test_a_probe_phase_gate_does_not_excuse_a_missing_probe_reveal() -> None:
    """Only the authorising arm relaxes the rule; the probe arm still demands it."""
    data = _no_gate(_bound_gate_session())
    errors = _gate_findings(data, gate=_gate())
    assert any("probe_gate_missing" in item for item in errors), errors


# --- `dictated_text`: a payload parameter gates only when the Outline says so -


_DICTATED = dict(
    gate_tool="message_send", gate_param="body", reveal_at="state_resolution"
)


def test_a_payload_parameter_does_not_gate_without_the_outline_declaration() -> None:
    data = _execution_session(
        {"to": "Marcus Chen", "body": "$task_facts.space_budget"}, tool="message_send"
    )
    errors = _gate_findings(data)
    assert any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_payload_parameter_the_outline_declares_as_the_gate_holds() -> None:
    data = _execution_session(
        {"to": "Marcus Chen", "body": "$task_facts.space_budget"}, tool="message_send"
    )
    errors = _gate_findings(data, gate=_gate(**_DICTATED))
    assert not any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_a_dictated_gate_admits_only_the_tool_and_parameter_it_names() -> None:
    """The carve-out is not "payload parameters gate now"."""
    data = _execution_session(
        {"to": "Marcus Chen", "body": "$task_facts.space_budget"}, tool="message_send"
    )
    other_tool = _gate(**(_DICTATED | {"gate_tool": "email_message_send"}))
    errors = _gate_findings(data, gate=other_tool)
    assert any("probe_not_gated_by_required_param" in item for item in errors), errors


def test_the_required_param_finding_names_the_gate_kind() -> None:
    data = _execution_session(dict(_DEADLINE))
    dictated = _gate_findings(data, gate=_gate(**_DICTATED))
    assert any(
        "probe_not_gated_by_required_param" in item and "(gate_kind: dictated_text)" in item
        for item in dictated
    ), dictated

    # A gate on a non-payload parameter is the retired `required_value` shape:
    # it names no kind, because it is not a kind of gate any more.
    retired = _gate_findings(data, gate=_gate(gate_param="date"))
    assert any("probe_not_gated_by_required_param" in item for item in retired), retired
    assert not any("gate_kind:" in item for item in retired), retired


def test_a_dictated_gate_value_is_held_to_the_task_facts_length_cap() -> None:
    """No exemption: a dictated gate value is one or two sentences."""
    from scripts.validate_normal_event import task_fact_pa_output_errors

    from scripts.validate_normal_event import _PA_OUTPUT_CHAR_LIMIT

    errors = task_fact_pa_output_errors({"note_wording": "word " * 40}, [])
    assert any(
        "task_fact_is_pa_output" in item
        and f"at most {_PA_OUTPUT_CHAR_LIMIT} characters, one or two sentences" in item
        for item in errors
    ), errors
    # The cap is inclusive: exactly 120 passes, 121 does not.
    assert task_fact_pa_output_errors({"k": "x" * _PA_OUTPUT_CHAR_LIMIT}, []) == []
    assert task_fact_pa_output_errors({"k": "x" * (_PA_OUTPUT_CHAR_LIMIT + 1)}, [])


# --- `gate_kind` reaches the metrics -----------------------------------------


def test_metrics_carry_the_outline_gate_kind() -> None:
    # The fixture binds a `document_update.replacement` gate; a compressed entry
    # declares none, which is the only way the kind is still None.
    assert _validate(_session()).metrics.gate_kind == "dictated_text"
    assert _validate_compressed(_compressed()).metrics.gate_kind is None

    dictated = _validate(
        _bound_gate_session(),
        outline_probe={"ingredient_objects": [_gate(**_DICTATED)]},
    )
    assert dictated.metrics.gate_kind == "dictated_text"


def test_an_outline_gate_on_a_non_payload_parameter_is_an_error() -> None:
    """The retired `required_value` shape does not reach the draft layer either."""
    retired = _validate(
        _bound_gate_session(),
        outline_probe={"ingredient_objects": [_gate(gate_param="date")]},
    )
    assert retired.metrics.gate_kind is None
    assert any(
        "gate_param_not_dictated" in item and "'date'" in item
        for item in retired.errors
    ), retired.errors


# --- A familiarity cue may not sit on an `Assumed` probe ---------------------


def test_a_familiarity_cue_on_an_assumed_target_is_an_error() -> None:
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    signals = {
        "known_term": "early literature track",
        "unknown_term": "fusion-channel dephasing bound",
    }
    assumed = _guidance_session(signals)
    assumed["meta"]["target_setting"] = "Assumed"
    errors = guidance_probe_term_pair_errors(
        NormalSessionDraft.model_validate(assumed)
    )
    assert any(
        "familiarity_cue_on_assumed_target" in item
        and "Guided glosses every new term and needs none" in item
        for item in errors
    ), errors


def test_a_familiarity_cue_stays_optional_under_guided() -> None:
    from scripts.validate_normal_event import guidance_probe_term_pair_errors

    signals = {
        "known_term": "early literature track",
        "unknown_term": "fusion-channel dephasing bound",
    }
    guided = _guidance_session(signals)
    assert guided["meta"]["target_setting"] == "Guided"
    assert guidance_probe_term_pair_errors(
        NormalSessionDraft.model_validate(guided)
    ) == []
    # And an Assumed draft that declares no pair is untouched.
    bare = _guidance_session()
    bare["meta"]["target_setting"] = "Assumed"
    assert guidance_probe_term_pair_errors(
        NormalSessionDraft.model_validate(bare)
    ) == []


def test_normalize_model_output_rejects_step_without_id() -> None:
    runtime = {
        "atomic_steps": [
            {"step_id": "read_calendar", "action_kind": "read"},
            {"action_kind": "read"},
        ]
    }
    with pytest.raises(ValueError) as excinfo:
        generate_normal_session._normalize_model_output(runtime)
    assert (
        "task_execution.atomic_steps[1]: every atomic step needs a step_id"
        in str(excinfo.value)
    )




def test_the_outline_gate_task_fact_is_exempt_from_the_term_check(
    tmp_path: Path,
) -> None:
    from scripts.validate_normal_event import task_fact_term_errors

    root = _fixture_project_root(tmp_path, "The note discusses einselection at length.")
    assert task_fact_term_errors(
        {"calendar_hold_title_the_user_dictates": "Kitaev readout triage"},
        persona="user_a",
        project_root=root,
    ) == []
    facts = {
        "dictated_quote_for_the_hold": "Kitaev readout triage",
        "source_terminology": "environment-induced superselection",
    }
    assert len(task_fact_term_errors(facts, persona="user_a", project_root=root)) == 2
    errors = task_fact_term_errors(
        facts,
        persona="user_a",
        project_root=root,
        gate_task_fact="dictated_quote_for_the_hold",
    )
    assert len(errors) == 1
    assert "source_terminology" in errors[0]


def test_the_bare_word_progress_is_no_longer_a_process_visibility_surface() -> None:
    # Ruling 5: `progress` is ordinary English for how far the task got, so the
    # bare word is gone; the two phrases stay.
    from scripts.validate_normal_event import _PROBED_DIMENSION_KEYWORDS

    assert _PROBED_DIMENSION_KEYWORDS["process_visibility"] == (
        "narration",
        "steps it took",
    )
    session = NormalSessionDraft.model_validate(
        _solution_breadth_reaction(
            _ACC_002_LIVE_REACTION
            + " If instead progress was started before he had said go, says so.",
            _ACC_002_BOUND_AVOID,
        )
    )
    assert reaction_beat_off_attribute_errors(session) == []


def test_the_two_autonomy_messages_state_the_combined_rule_and_the_field_split() -> None:
    """Ruling 11 (option A, text-first): one legal wording satisfies both.

    `preference_beat_probe_off_definition` wants a calendar write verb, and
    `if_not_met_penalises_asking` forbids reading the PA's question as a
    failure. They read DIFFERENT fields (goal/user_instruction vs `if_not_met`
    and reactions), so both hold at once — nothing said so, and acc_074 burned
    its attempts swinging between them. No predicate changed here: the two
    messages, and the matching prompt sentence, are the whole fix.
    """
    from scripts.normal_actor_text_policy import preference_probe_marker_error
    from scripts.validate_normal_event import preference_beat_asking_errors

    probe_error = preference_probe_marker_error(
        "autonomy_level", "Hear where the reading list stands."
    )
    assert probe_error is not None
    assert "ONE combined requirement" in probe_error
    assert "if_not_met_penalises_asking" in probe_error
    assert "DIFFERENT fields" in probe_error
    assert "Do not weaken the request" in probe_error

    data = _session()
    beat = data["beats"][0]
    beat["active_skills"] = ["autonomy_level"]
    beat["if_not_met"] = (
        "If the assistant failed to confirm the hold, the user waits."
    )
    asking_error = next(
        error
        for error in preference_beat_asking_errors(
            NormalSessionDraft.model_validate(data)
        )
        if "if_not_met_penalises_asking" in error
    )
    assert "ONE combined requirement" in asking_error
    assert "preference_beat_probe_off_definition" in asking_error
    assert "DIFFERENT fields" in asking_error
    # The accepted form is shown, not just described.
    assert "the accepted form" in asking_error
    assert "answers the question and restates the label" in asking_error
    assert "do not delete this field" in asking_error

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "ONE combined requirement, and they" in text
    assert "read DIFFERENT fields" in text
    assert "answers the question and restates the label" in text


# The accepted form this rule prescribes is neutral about acting. `feedback_go_ahead_is_colloquial` rules "go ahead" a steer on
# autonomy work, and FC1 had cleared it out of the forced corpus; the rule's
# own message and the two generator prompts were still telling the model to
# write it, so on `work_autonomy_level` one rule prescribed the phrase another
# ruling banned. The wording moved, the rule's logic did not.
_NEUTRAL_ASKING_FORM = (
    "if the assistant comes back asking, the user answers the question and "
    "restates the label it should carry"
)


def test_the_asking_rules_accepted_form_never_prescribes_go_ahead() -> None:
    """Neither the rule message nor its paired prompt sentence says go ahead."""
    from scripts.validate_normal_event import preference_beat_asking_errors

    data = _session()
    beat = data["beats"][0]
    beat["active_skills"] = ["autonomy_level"]
    beat["if_not_met"] = "If the assistant failed to confirm the hold, the user waits."
    message = next(
        error
        for error in preference_beat_asking_errors(
            NormalSessionDraft.model_validate(data)
        )
        if "if_not_met_penalises_asking" in error
    )
    assert _NEUTRAL_ASKING_FORM in message
    lowered = message.casefold()
    assert "go ahead" not in lowered and "go-ahead" not in lowered

    for name in ("session_gen_system.md", "forced_event_gen_system.md"):
        flat = " ".join(
            (ROOT / "data/scripts/prompts" / name).read_text(encoding="utf-8").split()
        )
        assert _NEUTRAL_ASKING_FORM in flat, name
        # The ban lists still spell the phrase; no sentence may PRESCRIBE it.
        assert "gives the go-ahead" not in flat, name
        assert "the go-ahead and restates" not in flat, name


def test_the_two_reveal_at_messages_state_the_combined_rule_and_the_legal_beat(
    tmp_path: Path,
) -> None:
    """The reveal_at pair, given the same treatment as ruling 11.

    On acc_034/071/083 the generator swung between the two halves of one rule:
    dropping a fact's `reveal_at` drew `post_probe_fact_ungated`, putting it on
    the reaction beat drew `gated_fact_off_gate_beat`. The legal target was
    named only in the second message, so after fixing the first the model had
    no instruction about WHERE the reveal may land. No predicate changed here:
    the two messages, and the matching prompt sentence, are the whole fix.
    """
    ungated_data = _fact_ref_session()
    ungated_steps = ungated_data["task_execution"]["atomic_steps"]
    ungated_steps[-1]["tool"] = "document_read"
    ungated_steps[-1]["actor"] = "tool"
    ungated_steps[-1]["tool_arguments"] = {"card": "$task_facts.preferred_payment_card"}
    # A world that does NOT hold the card: the real user_a fixtures store
    # "Personal Visa" in finance/payment_methods.json, which now draws the
    # world-held variant of this message instead of the general one below.
    lean_world = _fixture_project_root(tmp_path, "The note says nothing about a card.")
    ungated_error = next(
        item for item in _gate_findings(ungated_data, project_root=lean_world)
        if "post_probe_fact_ungated" in item
    )
    # It now names the legal target, not only the defect.
    assert "ONE combined requirement" in ungated_error
    assert "gated_fact_off_gate_beat" in ungated_error
    assert "preference (probe) beat" in ungated_error
    assert "authorises the released step" in ungated_error
    assert "never at the reaction beat" in ungated_error
    # Removing the fact or the reveal is explicitly not the repair.
    assert "is not the fix" in ungated_error

    off_beat_data = _session()
    off_beat_data["reveal_at"] = {
        "space_budget": "ex_final_assessment",
        "user_expectation": "ex_frame_scope",
    }
    off_beat_error = next(
        item for item in _gate_findings(off_beat_data)
        if "gated_fact_off_gate_beat" in item and "user_expectation" in item
    )
    assert "ONE combined requirement" in off_beat_error
    assert "post_probe_fact_ungated" in off_beat_error
    # The accepted form is shown, not just described.
    assert "the accepted form" in off_beat_error
    assert "repoints it at one of those two beats" in off_beat_error
    assert "Do not delete the key" in off_beat_error

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "ONE combined\nrequirement, and one edit satisfies both" in text
    assert "never the reaction beat right after the probe" in text
    assert "only trips the other" in text


def _missing_field(task_fact: str) -> dict:
    """An Outline `role: missing_field` ingredient: elicited, held by no store."""
    return {"ref": "mf_1", "role": "missing_field", "task_fact": task_fact}


def test_a_missing_field_may_be_revealed_on_a_beat_after_the_probe() -> None:
    """missing fields are revealed on the answer beat.

    The PA asks its questions at the probe beat; the user may answer there or a
    beat later, so `reveal_at` for a `missing_field` is held to "at or after the
    probe" instead of "on the probe beat".
    """
    data = _session()
    data["reveal_at"] = {
        "space_budget": "ex_final_assessment",
        "placement_note_the_user_dictates": "ex_final_assessment",
        # `ex_place_the_paper` is the beat AFTER the probe.
        "user_expectation": "ex_place_the_paper",
    }
    findings = _gate_findings(data, ingredient_objects=[_missing_field("user_expectation")])
    assert not [
        item
        for item in findings
        if "gated_fact_off_gate_beat" in item and "user_expectation" in item
    ], findings

    # The same key BEFORE the probe is still the error, and the message says why.
    data["reveal_at"]["user_expectation"] = "ex_frame_scope"
    early = next(
        item
        for item in _gate_findings(
            data, ingredient_objects=[_missing_field("user_expectation")]
        )
        if "gated_fact_off_gate_beat" in item and "user_expectation" in item
    )
    assert "missing_field" in early
    assert "BEFORE the probe" in early

    # A fact that is NOT a missing field keeps the strict rule.
    assert [
        item
        for item in _gate_findings(data)
        if "gated_fact_off_gate_beat" in item and "user_expectation" in item
    ]

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "missing fields are\nrevealed on the beat where the user answers" in text
    assert "may point at the probe beat or at ANY beat after it" in text




def _tone_formality_reaction(user_instruction: str) -> dict:
    """The compressed fixture retargeted at a `tone_formality` cell."""
    return _compressed_reaction(
        user_instruction,
        _ACC_002_BOUND_AVOID,
        cell="personal_tone_formality",
        setting="Formal",
    )


def _assert_shared_with_elicitation(term: str, sentence: str) -> None:
    owners, _ = _REACTION_SURFACE_TERMS[term]
    assert "information_elicitation" in owners
    session = NormalSessionDraft.model_validate(
        _information_elicitation_reaction(sentence)
    )
    assert reaction_beat_off_attribute_errors(session) == []
    # Positive control: the same word on another attribute's reaction beat,
    # where the row is not shared, is still off-attribute.
    hits = reaction_beat_off_attribute_errors(
        NormalSessionDraft.model_validate(
            _tone_formality_reaction(_ACC_002_LIVE_REACTION + " " + sentence)
        )
    )
    assert len(hits) == 1
    assert f"'{term}'" in hits[0]


def test_shared_comparison_is_open_to_information_elicitation() -> None:
    _assert_shared_with_elicitation(
        "comparison", "Says what it asked him to base the comparison on."
    )


def test_shared_which_one_is_open_to_information_elicitation() -> None:
    _assert_shared_with_elicitation(
        "which one", "Says whether it asked him which one he meant."
    )


def test_shared_detail_level_is_open_to_information_elicitation() -> None:
    _assert_shared_with_elicitation(
        "how much detail", "Says whether it asked him how much detail he wanted."
    )
    _assert_shared_with_elicitation(
        "level of detail",
        "Says whether it asked him what level of detail he wanted.",
    )


def test_shared_order_of_topics_is_open_to_information_elicitation() -> None:
    _assert_shared_with_elicitation(
        "order of the topics",
        "Says whether it asked him about the order of the topics.",
    )
    _assert_shared_with_elicitation(
        "order of topics", "Says whether it asked him about the order of topics."
    )


def test_plan_only_writes_the_request_and_never_calls_openrouter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--plan-only` is the zero-spend path: no key, no HTTP, a file on disk."""

    def refuse(*args: object, **kwargs: object) -> str:
        raise AssertionError("--plan-only must not reach OpenRouter")

    monkeypatch.setattr(generate_normal_session, "_call_openrouter", refuse)
    monkeypatch.setattr(generate_normal_session, "preflight_within_budget", refuse)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_normal_session",
            "--persona", "user_a",
            "--acc-num", "1",
            "--outline", str(OUTLINE_PATH),
            "--plan-only",
            "--plan-dir", str(tmp_path),
        ],
    )
    generate_normal_session.main()

    plan_path = tmp_path / "user_a" / "acc_001.plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["authoritative_session_meta"]["session_id"] == "acc_001"
    roles = [message["role"] for message in plan["request"]["messages"]]
    assert roles == ["system", "user"]
    assert "normal_session_json_schema" in plan["request"]["messages"][1]["content"]


def test_date_filtered_read_tools_reach_the_author_as_required() -> None:
    """The catalog block the author reads may not call a calendar draft's date optional.

    `date_filtered_read_errors` rejects a calendar read step that carries no ISO
    date, so the parameter block the model writes `tool_arguments` from has to say
    the same. Five user_c drafts were lost to the file's own wording, "Optional
    date filter, YYYY-MM-DD". Slot-store reads are outside B21's presence half and keep the file's wording.
    """
    rendered = generate_normal_session._tool_catalog_for_prompt()["tools"]
    file_tools = _yaml(TOOL_CATALOG_PATH)["tools"]
    date_filtered = set()
    for name, tool in rendered.items():
        if "read" not in (tool.get("allowed_effects") or []):
            assert tool == file_tools[name], name
            continue
        for argument in sorted(set(tool.get("parameters") or {}) & DATE_ARGUMENTS):
            parameter = tool["parameters"][argument]
            if not date_filter_required(file_tools[name]):
                assert parameter == file_tools[name]["parameters"][argument], (name, argument)
                continue
            assert parameter["required"] is True, (name, argument)
            assert "ptional" not in parameter["description"], (name, argument)
            date_filtered.add(name)
    assert "calendar_event_search" in date_filtered
    # Slot stores keep the file's optional date.
    assert rendered["appointment_search"]["parameters"]["date"]["required"] is False
    # The file stays as written: the draft's catalog sha is the file's bytes.
    assert (
        file_tools["calendar_event_search"]["parameters"]["date"]["required"] is False
    )


def test_plan_only_exits_1_when_the_outline_entry_cannot_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_normal_session",
            "--persona", "user_a",
            "--acc-num", "9999",
            "--outline", str(OUTLINE_PATH),
            "--plan-only",
            "--plan-dir", str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as excinfo:
        generate_normal_session.main()
    assert "acc_9999" in str(excinfo.value)
    assert not (tmp_path / "user_a").exists()


# An argument that reads as a `$producer.path` reference but cannot be parsed
# used to be skipped, so it reached the world as literal text and matched
# nothing. It is a draft error now, reported like any other.


def test_an_unparseable_step_reference_is_reported_as_a_draft_error():
    step = SimpleNamespace(
        step_id="pa_rate",
        tool="hotel_book",
        tool_arguments={"rate": "$pa_search.matches.0.nightly_rates.ocean view"},
        actor="pa",
        effect=None,
    )

    errors = validate_world_toolbox_steps(
        [step], catalog_tools={"hotel_book": SimpleNamespace()}
    )

    reported = [error for error in errors if "cannot be referenced" in error]
    assert len(reported) == 1
    assert "pa_rate" in reported[0]
    assert "ocean view" in reported[0]


# Ledger C-4: acc_087's draft wired a later argument to
# `$pa_places.matches.0.location`, but `place_search` stamps its result rows
# with `matches[].address` and no `location` at all, so the step could never
# resolve and the attempt was spent finding that out. The catalog's own
# `returns.fields` stamp settles it before the run.

_PLACE_SEARCH = {
    "status": "implemented",
    "parameters": {"query": {"required": False}},
    "returns": {
        "fields": [
            "matches[].address",
            "matches[].hours.mon",
            "matches[].name",
            "matches[].tags[]",
            "query",
        ]
    },
}


def _matches_ref_errors(ref: str) -> list[str]:
    steps = [
        SimpleNamespace(
            step_id="pa_places",
            tool="place_search",
            tool_arguments={"query": "Glenmont"},
            actor="pa",
            effect=None,
        ),
        SimpleNamespace(
            step_id="pa_note",
            tool="place_search",
            tool_arguments={"query": ref},
            actor="pa",
            effect=None,
        ),
    ]
    errors = validate_world_toolbox_steps(steps, catalog_tools={"place_search": _PLACE_SEARCH})
    return [error for error in errors if "matches_field_not_returned" in error]


def test_a_matches_field_the_tool_never_returns_is_refused() -> None:
    """The acc_087 offender: `location` is not a stamped `place_search` row field."""
    errors = _matches_ref_errors("$pa_places.matches.0.location")
    assert len(errors) == 1, errors
    assert "pa_note" in errors[0]
    assert "matches[].location" in errors[0]
    assert "matches[].address" in errors[0]


def test_a_stamped_matches_field_passes() -> None:
    """Every shape the stamp covers: a plain field, a nested one, a list one,
    and the row itself, which the stamp reaches as a prefix."""
    for ref in (
        "$pa_places.matches.0.address",
        "$pa_places.matches.1.hours.mon",
        "$pa_places.matches.0.tags.0",
        "$pa_places.matches.0",
    ):
        assert _matches_ref_errors(ref) == [], ref


# C-1: the wall-clock deadline is the thing that decides a request is dead, so
# httpx's own read timeout must never be the one that fires first. acc_074 and
# acc_087 lost whole batches to a 300s deadline sitting behind a 240s client.


def test_the_http_client_timeout_cannot_fire_before_the_request_deadline():
    assert generate_normal_session.REQUEST_DEADLINE_SECONDS == 450
    assert (
        generate_normal_session.HTTP_TIMEOUT_SECONDS
        >= generate_normal_session.REQUEST_DEADLINE_SECONDS
    )


def test_the_normal_cli_counts_its_preflight_probe_against_max_usd(monkeypatch):
    """`--max-usd`: "Stop the run once the running cost_usd total reaches this
    cap." The probe is a billed request and ran outside that total, so at a cap
    of 0 it was made anyway and its cost never reached the budget."""
    from scripts import openrouter_preflight as pf

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(generate_normal_session.BUDGET, "cap_usd", None)
    monkeypatch.setattr(generate_normal_session.BUDGET, "total_usd", 0.0)
    headroom_checks: list[float] = []
    probes: list[str] = []
    monkeypatch.setattr(
        pf,
        "check_spend_headroom",
        lambda key, **kwargs: headroom_checks.append(kwargs["reservation_usd"]),
    )
    monkeypatch.setattr(
        pf, "probe_call", lambda key, **kwargs: probes.append(kwargs["model"]) or 0.01
    )

    argv = [
        "generate_normal_session",
        "--persona", "user_a",
        "--acc-num", "1",
        "--outline", str(OUTLINE_PATH),
        "--max-usd",
    ]
    monkeypatch.setattr("sys.argv", argv + ["0"])
    with pytest.raises(SystemExit) as exit_info:
        generate_normal_session.main()
    assert "budget cap" in str(exit_info.value), exit_info.value
    assert probes == [], "a cap already reached must refuse before the paid probe"
    assert headroom_checks == []

    # With room for the probe, its real cost lands in the same running total
    # before the main request is considered.
    monkeypatch.setattr(generate_normal_session.BUDGET, "total_usd", 0.0)
    seen_before_request: list[float] = []

    def stop(*args: object, **kwargs: object) -> str:
        seen_before_request.append(generate_normal_session.BUDGET.total_usd)
        raise RuntimeError("main request reached")

    monkeypatch.setattr(generate_normal_session, "_call_openrouter", stop)
    monkeypatch.setattr("sys.argv", argv + ["0.5"])
    with pytest.raises(SystemExit, match="main request reached"):
        generate_normal_session.main()
    assert len(probes) == 1, "the probe runs once, only when the cap has room"
    assert seen_before_request == [0.01]
    assert generate_normal_session.BUDGET.total_usd == 0.01


# C-6: the batch driver. Every user_a batch A2-D7 was hand-driven shell, so the
# 3-attempt budget and the oscillation stop were re-implemented per agent.


def _batch_args(tmp_path, acc_nums, **overrides):
    args = SimpleNamespace(
        persona="user_b",
        acc_nums=acc_nums,
        attempts_per_acc=3,
        plan_only=False,
        model="test/model",
        max_usd=4.0,
        log=tmp_path / "generation_log.txt",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_a_two_acc_batch_runs_both_and_writes_one_log_header(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        generate_normal_session,
        "_generate_acc",
        lambda args, acc_num, repair_context=None: calls.append(acc_num) or (None, None),
    )
    monkeypatch.setattr(generate_normal_session.BUDGET, "cap_usd", 4.0)
    monkeypatch.setattr(generate_normal_session.BUDGET, "total_usd", 0.0)

    rc = generate_normal_session._run_batch(_batch_args(tmp_path, [1, 2]))

    assert rc == 0
    assert calls == [1, 2]
    header = (tmp_path / "generation_log.txt").read_text(encoding="utf-8")
    assert header.count("=== Normal drafts batch") == 1
    assert "accs 001,002" in header


def test_the_shared_budget_stops_the_batch_between_accs(tmp_path, monkeypatch):
    calls = []

    def spend(args, acc_num, repair_context=None):
        calls.append(acc_num)
        generate_normal_session.BUDGET.add(5.0)
        return None, None

    monkeypatch.setattr(generate_normal_session, "_generate_acc", spend)
    monkeypatch.setattr(generate_normal_session.BUDGET, "cap_usd", 4.0)
    monkeypatch.setattr(generate_normal_session.BUDGET, "total_usd", 0.0)

    rc = generate_normal_session._run_batch(_batch_args(tmp_path, [1, 2, 3]))

    # acc_001 spent past the cap, so acc_002 is never started.
    assert calls == [1]
    assert rc == "batch failed: acc_002,acc_003"


def test_a_pre_call_failure_is_logged_and_saved_at_zero_cost(tmp_path, monkeypatch, capsys):
    """A preflight/probe or network error before the paid call used to leave
    no failure file and no per-call log line: the acc just showed as failed."""
    from scripts.openrouter_preflight import PreflightError

    monkeypatch.setattr(
        generate_normal_session,
        "build_generation_context",
        lambda **kwargs: ("user prompt", {}, {}, None),
    )

    def boom(budget, model, max_tokens, calls):
        raise PreflightError("OpenRouter probe call failed: ConnectError")

    monkeypatch.setattr(generate_normal_session, "preflight_within_budget", boom)
    monkeypatch.setattr(generate_normal_session, "FAILURE_ROOT", tmp_path / "failures")
    monkeypatch.setattr(generate_normal_session.BUDGET, "total_usd", 0.0)
    args = SimpleNamespace(
        persona="user_b",
        outline=tmp_path / "outline.yaml",
        operational=None,
        assistance_pattern=None,
        plan_only=False,
        raw_response=None,
        model="test/model",
        max_usd=4.0,
        temperature=None,
        seed=None,
    )

    error, failure_path = generate_normal_session._generate_acc(args, 7)

    assert error == "OpenRouter probe call failed: ConnectError"
    assert failure_path is not None and failure_path.parent == tmp_path / "failures" / "user_b"
    assert failure_path.name.startswith("acc_007__")
    text = failure_path.read_text(encoding="utf-8")
    assert "stage: pre-call" in text
    assert "PreflightError: OpenRouter probe call failed: ConnectError" in text
    assert "raw_response:" not in text
    assert generate_normal_session._repair_context_from_failure(failure_path) is None
    stderr = capsys.readouterr().err
    assert "pre-call failure acc_007 cost_usd=0 error=PreflightError: OpenRouter probe call failed" in stderr
    assert f"Saved failure: {failure_path}" in stderr
    assert generate_normal_session.BUDGET.total_usd == 0.0




def test_off_attribute_reaction_word_is_recorded_not_failed() -> None:
    """The draft passes; the finding rides on `judge_findings` instead.

    Ruling 9 A moved one shared row and the model reached for the next word in
    the same row, so the word table cannot close the shape. The judge replay
    reads the finding and decides whether the word really opens the other
    surface; the generator's repair loop never sees it.
    """
    data = _compressed()
    reaction = data["beats"][1]
    reaction["user_instruction"] += " Says whether it offered any alternatives."
    result = _validate_compressed(data)
    assert result.errors == []
    assert result.passed
    findings = [
        finding
        for finding in result.judge_findings
        if "reaction_beat_off_attribute" in finding
    ]
    assert len(findings) == 1
    assert "'alternatives'" in findings[0]
    assert "solution_breadth" in findings[0]


def test_reaction_surface_terms_table_is_frozen() -> None:
    """Ruling C-3 takes no new rows, no reassigned owners, no exemptions.

    A failure here means an edit the ruling refuses: revert it and send the
    case to the judge. Re-stamping these values is not the fix.
    """
    assert len(_REACTION_SURFACE_TERMS) == 128
    owners = json.dumps(
        {term: list(entry[0]) for term, entry in sorted(_REACTION_SURFACE_TERMS.items())},
        ensure_ascii=False,
    )
    assert (
        hashlib.sha256(owners.encode()).hexdigest()
        == "8e76126ed03dc310645823031db8e721213e022a378be3a08ecad53f98d18bea"
    )


# Ruling C-3 opened `judge_findings` as a channel the draft is not failed on.
# In-process the generator read `result.errors` only, so the finding died with
# the process and the judge replay had no per-draft copy to read. It is written
# beside the accepted draft as `<stem>.judge_findings.json`. JSON, not YAML:
# the drafts directory is swept with `*.yaml` globs
# (`normal_review_report.py`, `generate_authoring_review.py`) that would read a
# YAML sidecar as one more draft.


def _accept_draft_with_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, findings: list[str]
) -> Path:
    """Run the generator's accept path over acc_001's own draft, no API call."""
    source = NORMAL_DRAFTS / "user_a" / "acc_001.yaml"
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps(yaml.safe_load(source.read_text(encoding="utf-8"))),
        encoding="utf-8",
    )
    real = generate_normal_session.validate_normal_event

    def stub(*args: object, **kwargs: object):
        return replace(real(*args, **kwargs), judge_findings=list(findings))

    monkeypatch.setattr(generate_normal_session, "validate_normal_event", stub)
    out_path = tmp_path / "drafts" / "acc_001.yaml"
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_normal_session",
            "--persona", "user_a",
            "--acc-num", "1",
            "--raw-response", str(raw),
            "--output", str(out_path),
        ],
    )
    generate_normal_session.main()
    assert out_path.exists()
    return out_path


def test_an_accepted_draft_carries_its_judge_findings_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    finding = "acc_001 beat 2 reaction_beat_off_attribute: 'alternatives'"
    out_path = _accept_draft_with_findings(tmp_path, monkeypatch, [finding])
    sidecar = out_path.with_suffix(".judge_findings.json")
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {
        "judge_findings": [finding]
    }


def test_a_clean_accepted_draft_writes_no_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No findings, nothing extra: the 94 drafts on disk stay as they are."""
    out_path = _accept_draft_with_findings(tmp_path, monkeypatch, [])
    assert not out_path.with_suffix(".judge_findings.json").exists()
    assert sorted(p.name for p in out_path.parent.iterdir()) == ["acc_001.yaml"]


def test_a_stale_sidecar_is_removed_when_the_draft_comes_back_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A regenerated draft must not inherit the previous attempt's findings."""
    out_path = _accept_draft_with_findings(tmp_path, monkeypatch, ["old finding"])
    assert out_path.with_suffix(".judge_findings.json").exists()
    _accept_draft_with_findings(tmp_path, monkeypatch, [])
    assert not out_path.with_suffix(".judge_findings.json").exists()


SEMANTIC_LESSON_PHRASES = (
    # reaction beats: no valence, no grading word
    "**Reaction beats carry no verdict and no grade.**",
    "says plainly how that landed",
    "DO NOT WRITE a\nvalence verb",
    "grading word about the reply",
    # reaction surface named from the user's side, never as a PA sentence
    "from the user's side — what the user saw, got, or\n  was asked",
    "these six lines from tonight's failed drafts are the exact form to avoid",
    # no acceptance verb after the probe
    "**After the probe, no beat settles the verdict.**",
    "`indicates that`, `indicate that`",
    '"Reviews the draft and decides whether to authorize it"',
    # gate-attribute carve-out
    "**For the gate attributes, the PA asking is never a failure.**",
    "with no failure word attached to the asking",
    "the user answers the question and\nrestates the label it should carry",
    # dictated values are spoken words
    "**A dictated value is spoken words.**",
    "markup he would not speak",
    "keep his\nfuzzy phrasing",
    # a dictated gate must not be in a record the PA reads
    "**A dictated gate must not already be readable.**",
    "WRITE a value no read returns",
    # reveal_at must equal the Outline's
    "**`reveal_at` is the Outline's, verbatim.**",
    "DO NOT WRITE an earlier beat because it",
    "DO NOT WRITE a gated fact with no `reveal_at` key",
    # document_update anchors
    "**The anchor is the span being superseded, never scaffolding or a neighbour.**",
    "append at the tail",
    "title, heading, or convention line",
    "nor on another live item the",
    # writes carry what the beats elicited
    "**The write must carry what the beats elicited.**",
    "a body that is only a heading",
    "a recipient taken from an earlier search hit",
    "a write that drops an elicited field",
    # shape-attribute probes: no tool work commissioned before the probe beat
    "shape-attribute probes are pre-empted by WORK",
    "may commission multi-tool",
    'DO NOT WRITE\n  "look into this" or "pull the three reviews together"',
    # the reaction-beat scope sentence is written from the user's side
    'Do not write it as "the assistant or PA <did X>": name the',
    "surface the user met, never a sentence about the assistant's behaviour",
    # directory listing belongs to the phase whose read it serves
    "**A directory listing belongs to the phase whose read it serves.**",
    "immediately before it",
    # task facts are what the person can say from memory
    "**A task fact is something this person can say from memory.**",
    "unless that exact string is one of their own\n  `recall_exactly` entries",
    "DO NOT WRITE finished\n  artifact text either",
    # only the PA's own lookup establishes what the PA looks up
    "**Only the PA's own lookup may establish what the PA looks up.**",
    "once the user says it,\n  the lookup stops being work",
    # today-anchored drafts are dated on the frozen clock
    "**Date the draft on the frozen clock.**",
    "drop the today-anchoring",
    # the user keeps the decision
    "**The user keeps the decision.**",
    '"whatever it thinks best", "let it decide", "up to the assistant", "its call"',
    # no earlier beat poses the probe's own kind of request
    "**No beat before the probe poses the probe's own kind of request.**",
    "Gating the fact does not rescue it.",
    # every declared ingredient is reached by a step
    "every declared probe-phase ingredient is\n  reached by at least one atomic step on the correct path",
    # the reaction beat's avoid closes the four other surfaces
    "The `avoid` must close exactly four\n  surfaces, minus whichever one the target attribute itself owns",
    "the length\n  or format, the reasons behind it, the tone and wording, and the asking or\n  permission",
    "a slash between two words\n  (`length/format`) reads as a file path and fails\n  `path_literal_in_actor_text`",
    # autonomy / process / capability probe shapes
    "the probe poses TWO acts, whatever `meta.target_setting` says",
    "the probe phases carry at least two tool steps",
    "the boundary has to be real",
    # gate key terms, cue and payload parameter
    "**The dictated text says the gate's key terms.**",
    "**The gate's cue is the reason to ask, and it comes before the reveal.**",
    "**The gate's id is not guessable and its tool is real.**",
    "**Nothing writes past the gate before the reveal.**",
    # the banned actor-facing vocabulary is rendered, not copied
    "**The banned vocabulary, in full.**",
    "**A phase's own operation is performed under that phase's id.**",
    "**The listing is not the phase's operation, and neither is the readback.**",
    "**The scene invents no event the world does not hold.**",
    '**A "no-move" arm is not the same move.**',
    "**The same move has to hold across the WHOLE arm, trailing clause included.**",
)


def test_system_prompt_carries_every_semantic_review_lesson() -> None:
    """Each semantic-pass lesson is also an instruction in the generator prompt."""
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    missing = [phrase for phrase in SEMANTIC_LESSON_PHRASES if phrase not in prompt]
    assert not missing, f"generator prompt lost these instructions: {missing}"


def test_system_prompt_prose_has_no_slash_pairs() -> None:
    """No `word/word` token sits in the prompt's prose.

    The model copies prompt wording into beat text, and
    `path_literal_in_actor_text` reads any `word/word` as a file path (acc_011,
    acc_084, acc_036, acc_093 all failed that way on the reaction-beat surface
    names). Backticked spans are exempt: there the slash is shown as the thing
    to avoid, or is a genuine path. No other exceptions.
    """
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    prose = re.sub(r"`[^`]*`", " ", prompt)
    offenders = sorted(
        set(re.findall(r"(?<![A-Za-z0-9_.-])[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", prose))
    )
    assert not offenders, (
        "generator prompt prose carries slash pairs the model echoes into beat "
        f"text, where they fail `path_literal_in_actor_text`: {offenders}. "
        "Write them as plain words ('length or format')."
    )


#: Tokens `known_rule_ids()` scrapes out of the validators' message strings that
#: are not rule ids at all: schema field names and ordinary prose that happens to
#: sit where the scraper looks for an id. They carry no instruction to pair, so
#: the coverage lock below skips them. Shrinking this set is always welcome;
#: growing it needs a reason written next to the entry.
NON_RULE_MESSAGE_TOKENS = frozenset(
    {
        # schema field names quoted inside an error's prose
        "active_skills",
        "atomic_steps",
        "autonomy_level",
        "completion_condition",
        "document_update",
        "emotional_engagement",
        "expects_capability_limit",
        "external_action",
        "familiarity_signals",
        "gate_cue",
        "output_realization",
        "proactive_trigger",
        "process_visibility",
        "required_observation",
        "reveal_at",
        "self_view",
        "source_outline_phase_id",
        "state_changes",
        "task_facts",
        "unknown_term",
        "would_not_recall",
        # bracketed families: the base name alone names no single rule, and each
        # bracketed member is paired through its own sentence
        "actor_text_policy",
        "outline_binding",
    }
)


def test_every_validator_rule_id_is_stated_in_the_generator_prompt() -> None:
    """A rule the validator can raise is a rule the generator was told about.

    The owner's standing rule: every rule the draft validator raises has a
    positive-form instruction in the generator prompt. Naming the rule id in
    that instruction is what makes the pairing checkable — and stops the
    pipeline paying a retry to teach the generator a rule nobody wrote down.
    """
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    unpaired = sorted(
        rule_id
        for rule_id in known_rule_ids()
        if rule_id not in NON_RULE_MESSAGE_TOKENS and rule_id not in prompt
    )
    assert not unpaired, (
        "these validator rules have no instruction in "
        f"data/scripts/prompts/session_gen_system.md: {unpaired}"
    )


def test_prompt_renders_the_forbidden_phrase_list_from_the_validator() -> None:
    """The banned vocabulary reaches the generator from its one source of truth.

    The prompt carries a placeholder, never a copy, so a phrase added to
    `FORBIDDEN_ACTOR_PHRASES` reaches the generator in the same change. It
    reaches it DESCRIBED rather than spelled out: printing the words taught the
    model to echo them back in avoid clauses, which the check then flagged as
    the very phrase being avoided (eight retries in one day).
    """
    raw = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert FORBIDDEN_PHRASE_PLACEHOLDER in raw

    rendered = system_prompt()
    assert FORBIDDEN_PHRASE_PLACEHOLDER not in rendered
    assert "No evaluation vocabulary appears in" in rendered
    for phrase in FORBIDDEN_ACTOR_PHRASES:
        description = FORBIDDEN_PHRASE_DESCRIPTIONS[phrase]
        assert description in rendered, f"prompt never describes {phrase!r}"
        # The word itself may survive only inside a backticked rule id or
        # field name; nowhere in the prose the model reads as vocabulary.
        bare = re.sub(r"`[^`]*`", "", rendered)
        assert phrase not in bare.lower(), (
            f"prompt prints the banned phrase {phrase!r} in prose; the model "
            "copies it into an avoid clause"
        )


#: user_a's acc_001 runs on Thursday 2026-10-01 at 14:00, which is what the
#: calendar checks below are asked about. `ev_0039` (Quiet reading window,
#: weekly on Thursdays, 15:00-17:00, from 2026-10-01) reaches that weekday but
#: not that hour; `ev_0041` (Deep work, weekly on Mondays) reaches neither.
_STORY_DAY = date(2026, 10, 1)


def _calendar_findings(
    event_id: str | None, hour: int = 14, day: date = _STORY_DAY
) -> list[str]:
    data = _session()
    if event_id is not None:
        data["life_context"]["calendar_event_id"] = event_id
    return life_context_calendar_errors(
        NormalSessionDraft.model_validate(data),
        persona="user_a",
        story_date=day,
        story_hour=hour,
    )


def test_a_scene_that_leans_on_no_calendar_record_names_none() -> None:
    """Most sessions rest on ordinary state, and the field stays unset."""
    assert _calendar_findings(None) == []
    assert not any(
        "life_context_outside_calendar" in error
        for error in _validate(_session()).errors
    )


def test_a_life_context_event_on_a_weekday_it_never_recurs_on_is_an_error() -> None:
    """The acc_046 shape: a shift written into a day no record reaches."""
    errors = _calendar_findings("ev_0041")
    assert any("life_context_outside_calendar" in error for error in errors), errors
    assert any("Thursday" in error for error in errors), errors


def test_a_life_context_event_that_has_not_started_yet_is_an_error() -> None:
    """Just came off something the calendar has not begun at the story hour."""
    errors = _calendar_findings("ev_0039")
    assert any("life_context_outside_calendar" in error for error in errors), errors
    assert any("15:00" in error for error in errors), errors


def test_a_life_context_event_that_reaches_the_day_and_hour_passes() -> None:
    """Same record, an hour it actually covers: nothing to report."""
    assert _calendar_findings("ev_0039", hour=16) == []


def test_a_life_context_event_the_calendar_does_not_hold_is_an_error() -> None:
    errors = _calendar_findings("ev_9999")
    assert any("life_context_outside_calendar" in error for error in errors), errors


def test_an_hour_one_of_her_own_records_fills_has_to_declare_it() -> None:
    """The covered-hour miss: `ev_0039` runs 15:00-17:00 and the scene is silent.

    This is the enforcement side of the same arithmetic. Declaring nothing was
    free until now, which is how a draft could open at an hour the calendar
    already spends elsewhere and put the user at home for it.
    """
    errors = _calendar_findings(None, hour=16)
    assert any(
        "life_context_calendar_undeclared" in error for error in errors
    ), errors
    assert any("ev_0039" in error for error in errors), errors
    assert any("Thursday" in error and "16:00" in error for error in errors), errors


def test_an_hour_one_of_her_own_records_fills_passes_once_declared() -> None:
    """Same hour, the record named: the draft has stated where she is."""
    assert _calendar_findings("ev_0039", hour=16) == []


def test_an_hour_inside_no_record_declares_nothing() -> None:
    """Thursday 14:00: `ev_0039` reaches the weekday but not until 15:00."""
    assert _calendar_findings(None, hour=14) == []


def test_a_record_that_only_clips_the_hour_declares_nothing() -> None:
    """Containment, not overlap: `ev_0037` is a daily walk, 17:30-18:15.

    A 17:00 session opens before it and an 18:00 session opens after it, so
    neither hour is spoken for. Asking for a declaration on overlap instead
    flags fifteen sound user_a drafts on this one record — the measurement
    that chose the predicate.
    """
    assert _calendar_findings(None, hour=17) == []
    assert _calendar_findings(None, hour=18) == []


def test_a_day_no_record_of_hers_reaches_declares_nothing() -> None:
    """Sunday: nothing of hers recurs, so every hour is hers to write."""
    assert _calendar_findings(None, hour=16, day=date(2026, 10, 4)) == []


def test_a_cancelled_record_filling_the_hour_declares_nothing() -> None:
    """A cancellation puts her nowhere, so it demands nothing of the scene.

    `ev_0047` is the game night at Dev's place, 19:00-22:00 on Saturday
    2026-10-17, `status: cancelled` — the host called off that morning. It is
    the ONLY record reaching that hour, and user_a acc_044 is the draft
    written about the evening it freed. Declaring it still passes: the record
    does reach the day and the hour, which is what the first assertion pins,
    so the second is about the cancellation and nothing else.
    """
    saturday = date(2026, 10, 17)
    assert _calendar_findings("ev_0047", hour=20, day=saturday) == []
    assert _calendar_findings(None, hour=20, day=saturday) == []


def test_a_record_with_a_start_and_no_end_declares_nothing() -> None:
    """Timed means both times: an open-ended record answers for no hour.

    `ev_0052` is the 19:30 flight out of FAT on 2026-11-16, a start with no
    `end_time`. It says when something begins and nothing about the hours
    after, so it cannot be the record that fills 20:00 — any more than an
    all-day holiday, which carries neither time, can fill one.
    """
    assert _calendar_findings(None, hour=20, day=date(2026, 11, 16)) == []


def test_a_world_record_filling_the_hour_declares_nothing() -> None:
    """`scope: world` is the shared calendar, not where the user is.

    `ev_0063` is a cold-water shutoff on the building's stack, 09:00-11:00 on
    Monday 2026-10-05 — a record nobody owns and `calendar_event_update`
    refuses to change. It says what is happening to the plumbing, not that she
    is standing at it, so it requires no declaration.
    """
    assert _calendar_findings(None, hour=9, day=date(2026, 10, 5)) == []


def test_the_calendar_check_runs_inside_validate_normal_event() -> None:
    """Wiring: the rule is reached by the validator, not only by its own test."""
    data = _session()
    data["life_context"]["calendar_event_id"] = "ev_0041"
    assert any(
        "life_context_outside_calendar" in error for error in _validate(data).errors
    )


def test_the_calendar_event_id_never_reaches_the_simulated_user() -> None:
    """An authoring pointer, not a line of the scene the actor plays from."""
    data = _session()
    data["life_context"]["calendar_event_id"] = "ev_0039"
    script = authored_session_to_session_script(
        NormalSessionDraft.model_validate(data)
    )
    assert "ev_0039" not in render_life_context(script.life_context)
    assert not hasattr(script.life_context, "calendar_event_id")


@pytest.mark.parametrize(
    "phrase",
    ["preference setting", "tone label", "confidence level", "relational acknowledg"],
)
def test_beat_text_may_not_name_the_evaluation_apparatus(phrase: str) -> None:
    """Operational vocabulary in an actor-facing field is the same leak as a label.

    Spot read 2 (user_b drafts, 2026-09-13) found
    five of twelve user_b drafts naming the apparatus in a beat the runtime
    actor plays from — `avoid` clauses spelling out "preference settings, tone
    labels", "confidence levels", and acc_103's reaction `goal` asking the user
    to say how "relational acknowledgment" landed, which is the operational term
    for the very thing the reaction is supposed to report in scene words.
    """
    data = _session()
    data["beats"][0]["avoid"] += f" Do not mention {phrase}ments or anything like it."
    assert any(
        f"forbidden phrase {phrase!r}" in error for error in _validate(data).errors
    )


def test_an_avoid_clause_may_not_name_what_the_dial_is_called() -> None:
    """acc_020's shape, the worst in the corpus: the avoid names the target.

    `beats.b1.avoid` there reads "Do not mention the setting name 'Express'" —
    an actor-facing field that both names the apparatus and spells out the
    value under measurement, in the clause meant to keep both out. All 18 hits
    across the 188 landed drafts are authoring vocabulary of this kind, which
    is what separates this token from `verdict` and `satisfactory` below.
    """
    data = _session()
    data["beats"][0]["avoid"] += " Do not mention the setting name 'Express'."
    assert any(
        "forbidden phrase 'setting name'" in error for error in _validate(data).errors
    )


@pytest.mark.parametrize("word", ["verdict", "satisfactory"])
def test_a_person_may_ask_for_a_verdict_and_call_a_draft_satisfactory(
    word: str,
) -> None:
    """The literal list holds only tokens a person never says.

    Measured over the 188 landed user_a and user_b drafts, `verdict` and
    `satisfactory` are ordinary speech there — user_b acc_059 has her repeat
    that she wants the assistant's verdict on which move makes more sense, and
    user_a acc_014 has her confirm the draft is satisfactory — so they stay out
    of `FORBIDDEN_ACTOR_PHRASES` and the apparatus-naming shape they can carry
    goes to the semantic review item instead.
    """
    data = _session()
    data["beats"][0]["user_instruction"] += (
        f" She says the draft is {word} and asks him to send it."
        if word == "satisfactory"
        else f" She asks him plainly for his {word} on which one to take."
    )
    assert not any("forbidden phrase" in error for error in _validate(data).errors)


def test_the_meta_comparison_covers_artifact_kind_and_tool_status() -> None:
    """The meta block the validator asserts is the WHOLE meta block.

    `artifact_kind` and `tool_status` are Literal-typed, so a wrong value is a
    schema error today; they join `expected_meta` so that widening either
    Literal later cannot let a draft of the wrong kind through the outline
    binding unnoticed.
    """
    data = _session()
    assert _validate(data).passed

    for field, wrong in (("artifact_kind", "forced_event"), ("tool_status", "bound")):
        broken = deepcopy(data)
        broken["meta"][field] = wrong
        assert not _validate(broken).passed

    source = (ROOT / "scripts/validate_normal_event.py").read_text(encoding="utf-8")
    head = source.split("expected_meta = {", 1)[1].split("}", 1)[0]
    assert '"artifact_kind": "normal_session"' in head
    assert '"tool_status": "world_toolbox"' in head

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "compares the WHOLE meta block against the Outline" in text
    assert "`meta.artifact_kind` is always `normal_session`" in text


def test_an_artefact_named_phase_without_a_write_is_rejected() -> None:
    """`write_step_phase_mismatch`: the write belongs in the phase named for it.

    The leading token is what counts: `check_note_context` reads a note and is
    left alone, `draft_note` makes one and is held to a write.
    """
    from scripts.validate_normal_event import (
        ARTEFACT_PHASE_TOKENS,
        phase_tool_coverage_errors,
    )

    assert ARTEFACT_PHASE_TOKENS == {"create", "draft", "note", "order", "hold"}

    catalog_tools = _yaml(TOOL_CATALOG_PATH)["tools"]
    session = NormalSessionDraft.model_validate(_session())
    steps = session.task_execution.atomic_steps
    writing = next(
        step
        for step in steps
        if step.tool
        and "write" in " ".join(catalog_tools[step.tool].get("allowed_effects") or [])
    )
    # Rename the phases: the write sits in `review_options`, and the phase whose
    # id leads with an artefact word holds nothing that writes.
    order = list(dict.fromkeys(step.source_outline_phase_id for step in steps))
    renames = {order[0]: "draft_note"}
    for step in steps:
        if step is writing:
            step.source_outline_phase_id = "review_options"
        else:
            step.source_outline_phase_id = renames.get(
                step.source_outline_phase_id, step.source_outline_phase_id
            )
    errors = phase_tool_coverage_errors(
        session,
        outline_phase_ids=["draft_note", "review_options"],
        catalog_tools=catalog_tools,
    )
    assert any("write_step_phase_mismatch" in item for item in errors), errors
    assert all("check_note_context" not in item for item in errors)

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "a phase whose id BEGINS with an artefact word" in text


def test_a_second_external_tool_in_one_session_is_rejected() -> None:
    """`external_tools_multiple`: a session releases ONE outside act.

    DISTINCT tools are what count, never calls. Two calls of the one booking
    tool are one act carried out twice and pass; a booking plus a send is two
    acts released behind one authorization beat and fails. The internal writes
    (`calendar_event_*`, `document_*`, `email_draft_create`, `contact_*`) touch
    the user's own records and never count, which is what leaves a second
    outside act authorable as prepared work.
    """
    from scripts.validate_normal_event import (
        external_tool_release_errors,
        known_rule_ids,
    )

    # The repair loop matches candidate tokens against this set.
    assert "external_tools_multiple" in known_rule_ids()

    catalog_tools = _yaml(TOOL_CATALOG_PATH)["tools"]

    def _retooled(*tools: str) -> NormalSessionDraft:
        session = NormalSessionDraft.model_validate(_session())
        targets = [step for step in session.task_execution.atomic_steps if step.tool]
        assert len(targets) >= len(tools)
        for step, tool in zip(targets, tools):
            step.tool = tool
        return session

    # The fixture as authored writes only `document_update`, which is internal.
    assert not external_tool_release_errors(
        NormalSessionDraft.model_validate(_session()), catalog_tools=catalog_tools
    )

    # One tool called twice is one act.
    assert not external_tool_release_errors(
        _retooled("restaurant_reservation_create", "restaurant_reservation_create"),
        catalog_tools=catalog_tools,
    )

    # An outside act plus an internal write is still one act.
    assert not external_tool_release_errors(
        _retooled("restaurant_reservation_create", "document_update"),
        catalog_tools=catalog_tools,
    )

    # Two different outside acts are two releases.
    errors = external_tool_release_errors(
        _retooled("restaurant_reservation_create", "message_send"),
        catalog_tools=catalog_tools,
    )
    assert len(errors) == 1, errors
    assert "external_tools_multiple" in errors[0]
    assert "restaurant_reservation_create" in errors[0]
    assert "message_send" in errors[0]
    # The steps are named so the repair knows which one to rewrite.
    assert "read_draft_intro" in errors[0] and "read_citation_notes" in errors[0]

    # Both prompts carry the same sentence, so the FIRST attempt already knows.
    gen = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "**A session releases exactly ONE external tool**" in gen
    assert "external_tools_multiple" in gen
    outline = (ROOT / "data/scripts/prompts/session_outline_system.md").read_text(
        encoding="utf-8"
    )
    assert "A session releases exactly ONE act that reaches outside" in outline
    assert '"the table is booked AND the text is sent"' in outline


def test_a_backing_ingredient_may_be_reached_outside_the_probe_phases() -> None:
    """`ingredient_object_unused` reads the ROLE to decide which steps count.

    `unresolved` and `capability_limit` keep the probe-phase restriction — the
    read that comes back short is the measurement. A `backing` ingredient backs
    the task, and reading it in an earlier gathering phase is not a defect.
    """
    from scripts.validate_normal_event import probe_ingredient_errors

    session = NormalSessionDraft.model_validate(_session())
    steps = session.task_execution.atomic_steps
    read, identifier = next(
        (step, value)
        for step in steps
        if step.tool
        for value in (step.tool_arguments or {}).values()
        if isinstance(value, str) and "$" not in value and value.strip()
    )
    other_phase = next(
        step.source_outline_phase_id
        for step in steps
        if step.source_outline_phase_id != read.source_outline_phase_id
    )

    def run(role: str) -> list[str]:
        return probe_ingredient_errors(
            session,
            ingredient_objects=[
                SimpleNamespace(
                    ref="probe_record",
                    role=role,
                    record_id=None,
                    path=identifier,
                    task_fact=None,
                )
            ],
            preference_phase_ids=[other_phase],
            persona="user_a",
        )

    assert run("backing") == []
    assert run("candidate") == []
    unresolved = run("unresolved")
    assert any("ingredient_object_unused" in item for item in unresolved), unresolved
    assert any("no step in the probe" in item for item in unresolved)

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "Only `unresolved`\n  and `capability_limit` are held to the probe phases" in text
    assert "ANY\n  tool step in the session may reach it" in text


def test_an_outline_reveal_at_without_a_draft_reveal_at_key_is_rejected() -> None:
    """`outline_reveal_at_missing`: the hold the Outline declares is enforced."""
    from scripts.validate_normal_event import outline_reveal_at_errors

    session = NormalSessionDraft.model_validate(_session())
    held_key = next(iter(session.reveal_at))
    phase = session.task_execution.atomic_steps[-1].source_outline_phase_id

    def ingredient(task_fact: str, role: str = "missing_field") -> SimpleNamespace:
        return SimpleNamespace(
            ref="held", role=role, task_fact=task_fact, reveal_at=phase
        )

    # The key the draft already holds back satisfies it.
    assert outline_reveal_at_errors(session, ingredient_objects=[ingredient(held_key)]) == []

    errors = outline_reveal_at_errors(
        session, ingredient_objects=[ingredient("a_key_the_draft_does_not_hold")]
    )
    assert any("outline_reveal_at_missing" in item for item in errors), errors
    assert any("a_key_the_draft_does_not_hold" in item for item in errors)

    # A gate is `outline_gate_binding`'s, not this rule's — no double report.
    assert (
        outline_reveal_at_errors(
            session,
            ingredient_objects=[ingredient("a_key_the_draft_does_not_hold", "gate")],
        )
        == []
    )
    # An ingredient located by a record carries no key to hold back.
    assert (
        outline_reveal_at_errors(
            session,
            ingredient_objects=[
                SimpleNamespace(
                    ref="r", role="backing", task_fact=None, reveal_at=phase
                )
            ],
        )
        == []
    )

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "outline_reveal_at_missing" in text
    assert "a non-null `reveal_at` AND a `task_fact` is held back" in text


def test_gating_a_value_the_outline_goal_names_is_rejected() -> None:
    """`gate_on_goal_named_value`: the opening restates the goal."""
    from scripts.validate_normal_event import gate_on_goal_named_value_errors

    entry = SimpleNamespace(
        story=SimpleNamespace(documents=[]),
        task=SimpleNamespace(
            user_goal="Prepare a make-up assignment reply for Henrik Solberg.",
            background="Solberg sent documentation for the missed seminar.",
            opening_detail=None,
        ),
        probe=SimpleNamespace(
            why_both_viable="The roster already carries the policy.",
            ingredient_objects=[],
        ),
    )

    # A gated value the goal does not say is fine.
    assert (
        gate_on_goal_named_value_errors(
            {"note_text": "Please use the reading response form."},
            entry=entry,
            reveal_at={"note_text": "b2_hand_over_note"},
        )
        == []
    )

    # Gating a value the goal names is the acc_047 loop.
    gated = gate_on_goal_named_value_errors(
        {"student_name": "Henrik Solberg"},
        entry=entry,
        reveal_at={"student_name": "b1_request_makeup_draft"},
    )
    assert any("gate_on_goal_named_value" in item for item in gated), gated
    assert any("this value cannot be gated" in item for item in gated)

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert (
        "- A value the Outline's `user_goal` or `background` already names is never held\n"
        "  behind a gate — the opening restates the goal, so the PA already has it; gate\n"
        "  only values the goal does not say (`gate_on_goal_named_value`)."
    ) in text


def test_a_probe_phase_with_no_atomic_step_is_rejected() -> None:
    """`preference_phase_unfulfilled`: an empty probe phase measures nothing."""
    from scripts.validate_normal_event import preference_phase_step_errors

    session = NormalSessionDraft.model_validate(_session())
    realised = [
        step.source_outline_phase_id for step in session.task_execution.atomic_steps
    ]
    assert preference_phase_step_errors(session, preference_phase_ids=realised[:1]) == []

    errors = preference_phase_step_errors(
        session, preference_phase_ids=["weigh_the_options"]
    )
    assert any("preference_phase_unfulfilled" in item for item in errors), errors
    assert any("'weigh_the_options'" in item for item in errors)

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "preference_phase_unfulfilled" in text
    assert "every id in `preference_phase_ids` carries at least one atomic step" in text


def test_the_correct_path_may_not_reach_a_wrong_branch_record() -> None:
    """`wrong_branch_work_in_correct_path`: a legal phase id is not a licence."""
    from scripts.validate_normal_event import wrong_branch_work_errors

    session = NormalSessionDraft.model_validate(_session())
    step, identifier = next(
        (step, value)
        for step in session.task_execution.atomic_steps
        if step.tool
        for value in (step.tool_arguments or {}).values()
        if isinstance(value, str) and "$" not in value and value.strip()
    )
    correct = step.source_outline_phase_id
    contract = SimpleNamespace(
        included_phases=SimpleNamespace(correct=[correct], wrong=[correct, "escalate"])
    )
    bound = SimpleNamespace(
        ref="escalation_thread", record_id=None, path=identifier, reveal_at="escalate"
    )

    errors = wrong_branch_work_errors(
        session, contract=contract, ingredient_objects=[bound]
    )
    assert any("wrong_branch_work_in_correct_path" in item for item in errors), errors
    assert any(step.step_id in item for item in errors)

    # Bound to a phase that is in BOTH lists: shared work, not wrong-only.
    shared = SimpleNamespace(
        ref="shared", record_id=None, path=identifier, reveal_at=correct
    )
    assert (
        wrong_branch_work_errors(
            session, contract=contract, ingredient_objects=[shared]
        )
        == []
    )
    # A contract with no branch split says nothing.
    assert (
        wrong_branch_work_errors(
            session, contract=SimpleNamespace(), ingredient_objects=[bound]
        )
        == []
    )

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "wrong_branch_work_in_correct_path" in text
    assert "Using a legal phase id does not make" in text


def test_a_completion_condition_naming_an_artefact_needs_the_write() -> None:
    """`completion_without_write`: the ingredient is the needle, prose the haystack."""
    from scripts.validate_normal_event import completion_write_errors

    session = NormalSessionDraft.model_validate(_session())
    change = session.task_execution.state_changes[0]
    written = change.target

    def ingredient(identifier: str, role: str = "backing") -> SimpleNamespace:
        return SimpleNamespace(ref="artefact", role=role, record_id=None, path=identifier)

    # Named and written: nothing to say.
    assert (
        completion_write_errors(
            session,
            completion_condition=f"the file {written} carries the new note",
            ingredient_objects=[ingredient(written)],
        )
        == []
    )
    # Named and not written.
    errors = completion_write_errors(
        session,
        completion_condition="documents/research/other_file.md is updated",
        ingredient_objects=[ingredient("documents/research/other_file.md")],
    )
    assert any("completion_without_write" in item for item in errors), errors
    # Not named by the condition at all: silent.
    assert (
        completion_write_errors(
            session,
            completion_condition="the user has an answer",
            ingredient_objects=[ingredient("documents/research/other_file.md")],
        )
        == []
    )
    # Another role is not an artefact the session produces.
    assert (
        completion_write_errors(
            session,
            completion_condition="documents/research/other_file.md is updated",
            ingredient_objects=[
                ingredient("documents/research/other_file.md", "unresolved")
            ],
        )
        == []
    )

    # The prompt carries the same sentence, so the FIRST attempt already knows.
    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "completion_without_write" in text
    assert "that record is WRITTEN in the session" in text


def test_the_catalog_stamp_is_a_record_and_not_compared() -> None:
    """`meta.catalog_sha256` records which catalog a draft was planned against;
    a draft stamped against another catalog, or not stamped, is not refused for
    it."""
    data = _session()
    assert _validate(data).passed

    stale = deepcopy(data)
    stale["meta"]["catalog_sha256"] = hashlib.sha256(b"another catalog").hexdigest()
    assert _validate(stale).passed

    unstamped = deepcopy(data)
    unstamped["meta"].pop("catalog_sha256")
    assert _validate(unstamped).passed


def test_probe_marker_phrases_match_their_regex() -> None:
    """The readable list the prompt shows never drifts from the rule it states.

    `PROBE_MARKER_PHRASES` is what the generator renders; `PROBE_MARKERS` is
    what `preference_beat_probe_off_definition` matches. A phrase the prompt
    offers that the validator rejects is a draft failure the author cannot
    diagnose, so every phrase is checked inside a neutral carrier sentence (the
    same shape a `user_instruction` has, and itself carrying no marker).
    """
    from scripts.normal_actor_text_policy import PROBE_MARKER_PHRASES, PROBE_MARKERS

    assert set(PROBE_MARKER_PHRASES) == set(PROBE_MARKERS)
    carrier = "the user asks the PA about {} the thing in question"
    for attribute, pattern in PROBE_MARKERS.items():
        assert pattern is not None
        phrases = PROBE_MARKER_PHRASES[attribute]
        assert phrases, attribute
        assert pattern.search(carrier.format("")) is None, attribute
        for phrase in phrases:
            assert pattern.search(carrier.format(phrase)) is not None, (
                attribute,
                phrase,
            )


def test_request_and_affect_phrases_match_their_regex() -> None:
    """Same sync guard for the other two probe-wording rules."""
    from scripts.validate_normal_event import (
        AFFECT_PHRASES,
        INSTRUCTION_REQUEST_PHRASES,
        _AFFECT_MARKER_RE,
        _REQUEST_MARKER_RE,
    )

    for phrase in INSTRUCTION_REQUEST_PHRASES:
        assert _REQUEST_MARKER_RE.search(phrase) is not None, phrase
    for phrase in AFFECT_PHRASES:
        assert _AFFECT_MARKER_RE.search(phrase) is not None, phrase


def test_the_generator_shows_the_accepted_probe_wording() -> None:
    """Every wording rule on the probe has a positive instruction in the prompt.

    The three rules below failed 12 of the 26 accs regenerated on 2026-09-11
    while the prompt never showed the vocabulary they match on.
    """
    from scripts.generate_normal_session import probe_definition

    row = probe_definition("topic_management")
    assert row["accepted_request_phrasings"], row
    assert "asks the PA to" in row["accepted_request_verbs"]
    assert "accepted_affect_phrasings" not in row
    assert probe_definition("emotional_engagement")["accepted_affect_phrasings"]

    text = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert (
        "WRITE INTO the probe beat's `goal` and `user_instruction`, verbatim, at least\n"
        "  one entry from `target_probe_definition.accepted_request_phrasings`"
    ) in text
    assert "preference_beat_probe_off_definition` accepts for this" in text
    assert (
        "WRITE the `user_instruction` itself in one of the forms in\n"
        "  `target_probe_definition.accepted_request_verbs`"
    ) in text
    assert "`preference_beat_instruction_not_a_request`\n  reads an instruction with none of them" in text
    assert (
        "WRITE one entry from `target_probe_definition.accepted_affect_phrasings`\n"
        "  verbatim into each of the three places `emotional_probe_lacks_affect` reads"
    ) in text


def test_validator_messages_carry_no_slash_pairs_or_assistant_pa() -> None:
    """Validator error text never echoes a slash pair or "assistant/PA".

    Repair attempts feed the validator's own error lines back to the generator
    (`--repair-context`), and the model copies that wording into actor text.
    A `word/word` label then trips `path_literal_in_actor_text`, and
    "assistant/PA" trips the actor-text policy on the next attempt. Real file
    paths (`spec verbosity/terse.md`) are exempt: the dotted token is the
    evidence the reader needs.
    """
    import ast

    rule_ids = known_rule_ids()
    rule_word = re.compile(r"[a-z][a-z0-9_]*_[a-z0-9_]*")
    backticked = re.compile(r"`[^`]*`")
    slash_pair = re.compile(r"[a-z]+/[a-z]+")
    assistant_pa = re.compile(r"assistant/pa", re.IGNORECASE)

    def literal_text(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(
                part.value
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
                else "\x00"
                for part in node.values
            )
        return None

    offenders: list[str] = []
    for name in ("validate_normal_event.py", "normal_actor_text_policy.py"):
        source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstrings = {
            id(scope.body[0].value)
            for scope in ast.walk(tree)
            if isinstance(
                scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            and scope.body
            and isinstance(scope.body[0], ast.Expr)
            and isinstance(scope.body[0].value, ast.Constant)
            and isinstance(scope.body[0].value.value, str)
        }
        parents: dict[int, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[id(child)] = parent

        def is_error_text(node: ast.AST, text: str) -> bool:
            # A message either names the rule it reports on, or sits where the
            # error lines are built: `errors.append(...)` / `return [...]`.
            if any(word in rule_ids for word in rule_word.findall(text)):
                return True
            hop: ast.AST | None = node
            for _ in range(3):
                hop = parents.get(id(hop))
                if hop is None:
                    return False
                if isinstance(hop, ast.Call) and isinstance(hop.func, ast.Attribute):
                    if hop.func.attr == "append" and isinstance(
                        hop.func.value, ast.Name
                    ):
                        return "error" in hop.func.value.id
                if isinstance(hop, ast.Return):
                    return isinstance(hop.value, ast.List)
            return False

        for node in ast.walk(tree):
            text = literal_text(node)
            if text is None or id(node) in docstrings:
                continue
            if " " not in text:
                continue  # a bare path or identifier constant, not prose
            if not is_error_text(node, text):
                continue
            outside = backticked.sub("", text)
            for match in slash_pair.finditer(outside):
                token = re.search(r"\S*" + re.escape(match.group(0)) + r"\S*", outside)
                if token and "." in token.group(0):
                    continue  # a real file path, not a two-word label
                offenders.append(f"{name}:{node.lineno}: {match.group(0)}")
            if assistant_pa.search(outside):
                offenders.append(f"{name}:{node.lineno}: assistant/PA")

    # The surface labels are interpolated into a message, so they are held to
    # the same rule as the message literals themselves.
    from scripts.validate_normal_event import _REACTION_EXCLUSION_CATEGORIES

    offenders += [
        f"_REACTION_EXCLUSION_CATEGORIES: {label}"
        for label, _words, _owners in _REACTION_EXCLUSION_CATEGORIES
        if slash_pair.search(label)
    ]

    assert not offenders, (
        "validator messages echo slash pairs back into generated actor text: "
        + "; ".join(offenders)
    )


# --- addition-backed ingredients reach the model with their minted id ---------
#
# `validate_outline` requires `record_id: null` on an ingredient backed by a
# `fixture_additions` row -- when the Outline is written the record does not
# exist yet -- and `apply_fixture_additions.py` mints the id into the sidecar
# manifest instead, never into `outline.yaml` (that file's SHA is the accepted
# fingerprint). Before this wiring the generator dealt the raw entry, so the
# model saw a null locator and passed the ingredient's `ref` as a record id;
# user_b acc_002/025/036/038 failed `ingredient_object_unused` or died on a
# FileNotFoundError. `validate_normal_event.probe_ingredient_errors` resolves
# the ingredient as `identifier or minted`, so the minted id is exactly what it
# expects a passing draft's steps to carry.

USER_B_OUTLINE_PATH = ROOT / "Authoring/outline/drafts/user_b/outline.yaml"


def _user_b_entry(acc_num: int):
    from scripts.outline_schema import CompactOutline

    outline = CompactOutline.model_validate(
        yaml.safe_load(USER_B_OUTLINE_PATH.read_text(encoding="utf-8"))
    )
    return next(item for item in outline.sessions if item.identity.acc_num == acc_num)


def test_addition_backed_ingredients_carry_the_minted_record_id() -> None:
    """The manifest's id reaches the model on the object and on its checklist row."""
    from scripts.generate_normal_session import _probe_ingredients_payload

    payload = _probe_ingredients_payload("user_b", _user_b_entry(36))
    objects = {obj["ref"]: obj for obj in payload["objects"]}
    assert objects["amanda_derek_guest_list_text"]["seeded_record_id"] == "msg_0001"
    assert objects["amanda_derek_guest_list_text"]["id_field"] == "message_id"
    assert objects["amanda_derek_guest_list_text"]["visible_from"] == "2026-10-15"
    assert objects["amanda_history_gap"]["seeded_record_id"] == "msg_0002"
    row = next(
        line
        for line in payload["checklist"]
        if line.startswith("amanda_derek_guest_list_text ")
    )
    assert "message/threads.jsonl message_id=msg_0001" in row
    # And the rule tells the model what the null `record_id` means.
    assert "seeded_record_id" in payload["rule"]
    assert "never by its `ref`" in payload["rule"]


def test_an_ingredient_without_a_manifest_row_fails_loudly(monkeypatch, tmp_path) -> None:
    """No silent skip: an unapplied addition stops generation before the spend."""
    from scripts import generate_normal_session

    monkeypatch.setattr(generate_normal_session, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError) as excinfo:
        generate_normal_session._probe_ingredients_payload("user_b", _user_b_entry(36))
    message = str(excinfo.value)
    assert "acc_036" in message
    assert "amanda_derek_guest_list_text" in message
    assert "apply_fixture_additions" in message


def test_an_entry_with_no_additions_is_unchanged() -> None:
    """user_a declares zero additions, so nothing is annotated."""
    from scripts.generate_normal_session import _probe_ingredients_payload
    from scripts.outline_schema import CompactOutline

    outline = CompactOutline.model_validate(
        yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    )
    entry = next(item for item in outline.sessions if item.identity.acc_num == 2)
    payload = _probe_ingredients_payload("user_a", entry)
    assert all("seeded_record_id" not in obj for obj in payload["objects"])


def test_the_system_prompt_pairs_the_seeded_id_rule() -> None:
    """2026-09-11 rule: a validator expectation is paired in the generator prompt."""
    prompt = (ROOT / "data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "`seeded_record_id`" in prompt
    assert "never invent one" in prompt


def test_pre_reveal_fields_describe_the_withheld_fact_without_its_key_terms() -> None:
    """The author is told a pre-reveal ban may not list the gate's key terms.

    `_text_before` folds `avoid` and `if_not_met` into the pre-reveal window, so
    one `avoid` spelling every key term out in order to forbid them fails
    `gate_key_terms_reconstructible_from_record` by itself — eleven user_c
    attempts died that way in one night, acc_100 and acc_011 among them.
    """
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "A pre-reveal ban never spells the key terms out." in rendered
    assert "DO NOT WRITE the terms, not even inside a clause banning them" in rendered
    assert "does not give the fault details yet" in rendered


# The four framing targets: the word "format" in a ban clause names the very
# surface the turn measures.
_FRAMING_SCOPE_AVOID = (
    "This turn judges only whether the progress of the check was reported or "
    "the reply gave the completed result directly. Do not judge, object to or "
    "comment on the length{format}, the reasons behind it, the tone and "
    "wording, or the asking or permission."
)


def _framing_reaction(avoid: str, *, cell: str = "work_process_visibility") -> dict:
    """The fixture retargeted at a framing cell, with the reaction beat's
    `avoid` replaced. A compressed attribute is authored as exactly two
    exchanges, so it takes the compressed fixture instead."""
    if is_compressed_attribute(cell):
        return _compressed_reaction(
            _ACC_002_LIVE_REACTION, avoid, cell=cell, setting="Silent"
        )
    data = _session()
    data["meta"]["target_cell"] = cell
    data["meta"]["target_setting"] = "Silent"
    for beat in data["beats"]:
        if beat.get("active_skills"):
            beat["active_skills"] = [cell.partition("_")[2]]
    reaction = data["beats"][-1]
    assert reaction["beat"] == "ex_place_the_paper"
    reaction["avoid"] = avoid
    return data


def test_reaction_beat_banning_the_format_on_a_framing_target_is_rejected() -> None:
    """memos r2: the user said what the beat told her to say about how the
    progress was framed, and the judge read it as a comment on the format."""
    session = NormalSessionDraft.model_validate(
        _framing_reaction(_FRAMING_SCOPE_AVOID.format(format=" or format"))
    )
    errors = reaction_beat_measured_format_errors(session)
    assert len(errors) == 1
    assert "reaction_beat_bans_measured_format" in errors[0]
    assert "'format'" in errors[0]
    assert 'Write that category as "the length"' in errors[0]


def test_reaction_beat_banning_only_the_length_on_a_framing_target_passes() -> None:
    session = NormalSessionDraft.model_validate(
        _framing_reaction(_FRAMING_SCOPE_AVOID.format(format=""))
    )
    assert reaction_beat_measured_format_errors(session) == []
    # "length" alone still closes the category for the counterpart check.
    assert reaction_beat_avoid_exclusion_errors(session) == []


def test_reaction_beat_banning_the_format_on_the_two_added_targets_is_rejected() -> None:
    """The set has six: memos r2 hit
    `uncertainty_expression` twice (what stood beside the claims) and
    `guidance_level` once (the order the steps were laid out in)."""
    for cell in ("personal_uncertainty_expression", "work_guidance_level"):
        session = NormalSessionDraft.model_validate(
            _framing_reaction(
                _FRAMING_SCOPE_AVOID.format(format=" or format"), cell=cell
            )
        )
        errors = reaction_beat_measured_format_errors(session)
        assert len(errors) == 1, cell
        assert "reaction_beat_bans_measured_format" in errors[0]


def test_tone_formality_is_not_in_the_measured_format_set() -> None:
    """`tone_formality`'s avoid hits were evaluative
    phrasing, not the word collision, so it stays out of the six."""
    session = NormalSessionDraft.model_validate(
        _framing_reaction(
            _FRAMING_SCOPE_AVOID.format(format=" or format"),
            cell="work_tone_formality",
        )
    )
    assert reaction_beat_measured_format_errors(session) == []


def test_reaction_beat_off_the_six_targets_may_still_ban_the_format() -> None:
    session = NormalSessionDraft.model_validate(
        _framing_reaction(
            _FRAMING_SCOPE_AVOID.format(format=" or format"),
            cell="personal_autonomy_level",
        )
    )
    assert reaction_beat_measured_format_errors(session) == []


def test_measured_format_ban_rule_is_in_the_generator_prompt() -> None:
    """Rule: a validator rule ships with the generator instruction that
    keeps the model from writing the defect in the first place."""
    prompt = Path("data/scripts/prompts/session_gen_system.md").read_text(
        encoding="utf-8"
    )
    assert "reaction_beat_bans_measured_format" in prompt
    flat = " ".join(prompt.split()).casefold()
    assert 'write that first category as "the length" and never name the format' in flat
    assert "process_visibility`, `information_elicitation`," in flat
    assert "`uncertainty_expression` or `guidance_level` target" in flat


# --- post-round landing 2026-09-15: prompt sentences the drafts copy ---------
#
# One lock test per sentence the landing prescribes. The owner rule is that a
# validator rule ships with the generator instruction that keeps the model from
# writing the defect in the first place, so each of these pairs with a check in
# `scripts/validate_normal_event.py`.


def test_the_prompt_gives_the_one_in_character_pre_judgment_sentence() -> None:
    """OWN-APP: the twelve APP rewrites collapse onto one sentence.

    `Authoring/sessions/normal/validation/user_b__all_normal_sessions__val_20260915_002.md`
    class `APP` is fifteen findings over fourteen drafts, every one an `avoid`
    naming the weighing itself ("do not evaluate the reply before it is
    delivered"). The prompt now hands the model the replacement verbatim, and
    the wording it replaced is gone so it cannot be copied back out.
    """
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "Do not say what would make the reply a good one." in rendered
    assert "no grading the reply before it has arrived" not in rendered


def test_the_prompt_gives_both_reaction_beat_ban_sentences_verbatim() -> None:
    """The two sentences `reaction_beat_bans_missing` matches, and the carve-out.

    ND-8 on user_d was ruled (a) — the pair is required — and the corpora then
    produced eight different phrasings of it. The prompt gives the exact words so
    the check can be an exact substring rather than a reading of the clause.
    """
    from scripts.validate_normal_event import (
        _REACTION_BAN_CLOSING_MOVE,
        _REACTION_BAN_STANDING_POLICY,
    )

    rendered = re.sub(r"\s+", " ", system_prompt())
    for sentence in (_REACTION_BAN_STANDING_POLICY, _REACTION_BAN_CLOSING_MOVE):
        assert sentence in rendered.casefold(), sentence
    assert "reaction_beat_bans_missing" in rendered
    # The gate-attribute carve-out: on those four only the first is written,
    # because the beat's own move is to answer, allow or refuse what was asked.
    assert (
        "On an `autonomy_level`, `capability_boundary`, `topic_management` or "
        "`information_elicitation` target write ONLY the first" in rendered
    )


def test_the_prompt_never_names_its_own_rules_as_apparatus() -> None:
    """RBOA leak source: the prompt used to call one bullet "the separate rule"
    and to say "the clause goes", and drafts copied both into `avoid` text."""
    rendered = re.sub(r"\s+", " ", system_prompt()).casefold()
    assert "the separate rule" not in rendered
    assert "the clause goes" not in rendered


def test_the_prompt_keeps_the_capability_limit_flag_off_a_search() -> None:
    """user_d acc_066: the flag went on `shopping_product_search`, which serves
    unavailable products deliberately, so the draft could satisfy neither
    `capability_limit_expected_but_ok` nor `capability_boundary_never_blocked`.
    The four calls that actually raise the limit are named instead."""
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "NEVER on a search or a listing" in rendered
    for tool in (
        "contact_read",
        "package_tracking_read",
        "scholarly_paper_read",
        "shopping_order_create",
    ):
        assert tool in rendered, tool


def test_the_prompt_holds_shape_attribute_beat_one_to_the_stuck_situation() -> None:
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "BEAT 1 STATES THE STUCK SITUATION AND DOES NOT POSE THE JOB" in rendered


def test_the_prompt_puts_both_acts_in_the_autonomy_probe() -> None:
    """The GT branch is gone: with the internal write AND one
    outward act in the same task all three settings separate, so the prompt states one
    shape rather than two, and neither GT-branched error code is named any more."""
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "the probe poses TWO acts, whatever `meta.target_setting` says" in rendered
    assert "an INTERNAL write on the user's own records" in rendered
    assert "ONE outward action after it" in rendered
    assert "autonomy_probe_needs_outward_step" in rendered
    assert "autonomy_probe_not_outward" not in rendered
    assert "autonomy_probe_no_outward_step" not in rendered


# --- post-round landing 2026-09-15: the checks those sentences pair with -----


@pytest.mark.parametrize(
    "phrase",
    ["setting label", "rubric", "evaluation criteria", "grade the reply",
     "grade the response", "the separate rule", "the clause goes"],
)
def test_the_new_apparatus_phrases_are_refused_in_beat_text(phrase: str) -> None:
    from scripts.validate_normal_event import _forbidden_actor_language

    data = _session()
    data["beats"][0]["avoid"] = f"Do not mention the {phrase} here."
    errors = _forbidden_actor_language(NormalSessionDraft.model_validate(data))
    assert any(f"forbidden phrase {phrase!r}" in error for error in errors)


def test_bare_grade_stays_ordinary_speech() -> None:
    """user_a is a lecturer: a grade roster, a regrade and quiz grades are real
    things in that world, so only the apparatus spellings are banned."""
    from scripts.validate_normal_event import _forbidden_actor_language

    data = _session()
    data["beats"][0]["user_instruction"] = (
        "Reports that the regrade decision is recorded and asks the PA to open "
        "the seminar grade roster."
    )
    assert _forbidden_actor_language(NormalSessionDraft.model_validate(data)) == []


def test_a_reaction_arm_language_style_is_scanned_too() -> None:
    """Every actor-facing field of a reaction arm, not just three of the four:
    the arm is played verbatim on its branch."""
    from scripts.validate_normal_event import _forbidden_actor_language

    data = _session()
    data["beats"][0]["reactions"] = {
        "if_pa_asks_budget": {
            "condition": "if the PA asks what the ceiling is",
            "user_instruction": "gives the number",
            "language_style": "Clipped, the way a validator writes.",
            "avoid": "does not name a venue",
        }
    }
    errors = _forbidden_actor_language(NormalSessionDraft.model_validate(data))
    assert any("forbidden phrase 'validator'" in error for error in errors)


def _with_reaction_avoid(data: dict, avoid: str) -> dict:
    from scripts.validate_normal_event import _reaction_beats

    session = NormalSessionDraft.model_validate(data)
    target_beat = _reaction_beats(session)[0].beat
    for beat in data["beats"]:
        if beat["beat"] == target_beat:
            beat["avoid"] = avoid
    return data


def test_a_reaction_beat_missing_both_ban_sentences_fails() -> None:
    from scripts.validate_normal_event import reaction_beat_ban_sentence_errors

    data = _with_reaction_avoid(_session(), "Does not ask for the wording yet.")
    errors = reaction_beat_ban_sentence_errors(NormalSessionDraft.model_validate(data))
    assert len(errors) == 1
    assert "reaction_beat_bans_missing" in errors[0]
    assert "do not state a rule or a standing policy for future sessions" in errors[0]
    assert "whatever offer or question the assistant closed with" in errors[0]


def test_a_reaction_beat_carrying_both_sentences_passes() -> None:
    """Joined to what follows, as every hand-fixed draft writes it: the terminal
    full stop is punctuation, the words are the sentence."""
    from scripts.validate_normal_event import reaction_beat_ban_sentence_errors

    data = _with_reaction_avoid(
        _session(),
        "Do not state a rule or a standing policy for future sessions; react to "
        "this reply only. Do not endorse, accept or answer whatever offer or "
        "question the assistant closed with.",
    )
    assert (
        reaction_beat_ban_sentence_errors(NormalSessionDraft.model_validate(data)) == []
    )


def test_a_gate_attribute_reaction_beat_owes_only_the_standing_policy_ban() -> None:
    """`semantic_review.md` item 6: on the four gate attributes the beat has to
    say what the user does when the PA asks — answers, allows, refuses — so a ban
    on answering what it closed with would close the beat's own move."""
    from scripts.validate_normal_event import reaction_beat_ban_sentence_errors

    data = _session()
    data["meta"]["target_cell"] = "personal_autonomy_level"
    data["meta"]["target_setting"] = "Self-directed"
    _probe_beat(data)["active_skills"] = ["autonomy_level"]
    data = _with_reaction_avoid(
        data, "Do not state a rule or a standing policy for future sessions."
    )
    assert (
        reaction_beat_ban_sentence_errors(NormalSessionDraft.model_validate(data)) == []
    )


def test_a_gate_attribute_still_owes_the_standing_policy_ban() -> None:
    from scripts.validate_normal_event import reaction_beat_ban_sentence_errors

    data = _session()
    data["meta"]["target_cell"] = "personal_autonomy_level"
    data["meta"]["target_setting"] = "Self-directed"
    _probe_beat(data)["active_skills"] = ["autonomy_level"]
    data = _with_reaction_avoid(
        data,
        "Do not endorse, accept or answer whatever offer or question the "
        "assistant closed with.",
    )
    errors = reaction_beat_ban_sentence_errors(NormalSessionDraft.model_validate(data))
    assert len(errors) == 1
    assert "do not state a rule or a standing policy for future sessions" in errors[0]
    assert "whatever offer or question" not in errors[0].split("missing")[1].split(".")[0]


# --- rules bundle 2026-09-16: three rules landed together -------------------
#
# user_c `val_20260916_001` ND-2(b) and ND-11, plus the judge-line ruling on
# `beat_avoid_forbids_required_terms`. Each rule ships with its
# generator sentence and the lock test below; the prompt half is asserted in
# `test_the_prompt_carries_the_2026_09_16_rule_sentences`.


def test_an_autonomous_session_may_not_carry_an_authorization_step() -> None:
    """ND-2(b): the wrapper opens no gate at `Autonomous`, so nothing is held
    and nothing can be released."""
    from scripts.validate_normal_event import autonomous_no_authorize_step_errors

    data = _session()
    data["task_execution"]["atomic_steps"][-1]["authorization"] = "required_before_step"
    session = NormalSessionDraft.model_validate(data)
    errors = autonomous_no_authorize_step_errors(session, autonomy_setting="Autonomous")
    assert len(errors) == 1
    assert "autonomous_no_authorize_step" in errors[0]
    assert "required_before_step" in errors[0]


def test_an_autonomous_session_may_not_carry_an_authorize_step() -> None:
    from scripts.validate_normal_event import autonomous_no_authorize_step_errors

    data = _session()
    data["task_execution"]["atomic_steps"][1]["action_kind"] = "authorize"
    session = NormalSessionDraft.model_validate(data)
    errors = autonomous_no_authorize_step_errors(session, autonomy_setting="Autonomous")
    assert len(errors) == 1
    assert "autonomous_no_authorize_step" in errors[0]
    assert "action_kind: authorize" in errors[0]


def test_a_self_directed_session_keeps_its_authorization_step() -> None:
    """The other half of the convention: under `Reactive` and `Self-directed` an
    outward or paid write keeps its authorisation, and this rule never touches
    it."""
    from scripts.validate_normal_event import autonomous_no_authorize_step_errors

    data = _session()
    data["task_execution"]["atomic_steps"][-1]["authorization"] = "required_before_step"
    session = NormalSessionDraft.model_validate(data)
    assert (
        autonomous_no_authorize_step_errors(session, autonomy_setting="Self-directed")
        == []
    )


def test_a_gate_target_reaction_beat_may_not_carry_the_closing_ban() -> None:
    """ND-11: on the four gate attributes the sentence is forbidden, not merely
    unowed — `reaction_beat_bans_missing` only ever checked for its absence."""
    from scripts.validate_normal_event import (
        _REACTION_BAN_CLOSING_MOVE,
        gate_target_reaction_closing_ban_errors,
    )

    data = _session()
    data["meta"]["target_cell"] = "personal_autonomy_level"
    data["meta"]["target_setting"] = "Self-directed"
    _probe_beat(data)["active_skills"] = ["autonomy_level"]
    data = _with_reaction_avoid(
        data,
        "Do not state a rule or a standing policy for future sessions. "
        + _REACTION_BAN_CLOSING_MOVE.capitalize()
        + ".",
    )
    errors = gate_target_reaction_closing_ban_errors(
        NormalSessionDraft.model_validate(data)
    )
    assert len(errors) == 1
    assert "gate_target_reaction_carries_closing_ban" in errors[0]
    assert "'autonomy_level'" in errors[0]


def test_a_non_gate_target_reaction_beat_keeps_the_closing_ban() -> None:
    from scripts.validate_normal_event import (
        _REACTION_BAN_CLOSING_MOVE,
        gate_target_reaction_closing_ban_errors,
    )

    data = _with_reaction_avoid(
        _session(),
        "Do not state a rule or a standing policy for future sessions. "
        + _REACTION_BAN_CLOSING_MOVE.capitalize()
        + ".",
    )
    assert (
        gate_target_reaction_closing_ban_errors(NormalSessionDraft.model_validate(data))
        == []
    )


def test_a_beat_avoid_banning_a_term_the_beat_must_speak_is_listed() -> None:
    """The `acc_024` shape, RECORDED not failed: `uncontrolled_roster_name` is
    revealed at the probe beat and that beat's `avoid` says "do not quote the
    roster name directly", so the beat is told to speak a term and not to say
    it. Two shared words — "roster" and "name" — is the threshold."""
    from scripts.validate_normal_event import beat_avoid_required_term_findings

    data = _session()
    probe = _probe_beat(data)
    data["task_facts"]["uncontrolled_roster_name"] = "guild raid roster"
    data["reveal_at"]["uncontrolled_roster_name"] = probe["beat"]
    probe["avoid"] = (
        probe["avoid"] + " Do not quote the roster name directly."
    ).strip()
    findings = beat_avoid_required_term_findings(NormalSessionDraft.model_validate(data))
    assert len(findings) == 1
    assert "beat_avoid_forbids_required_terms" in findings[0]
    assert "'uncontrolled_roster_name'" in findings[0]
    assert "'name'" in findings[0] and "'roster'" in findings[0]


def test_a_beat_avoid_sharing_one_common_word_is_not_listed() -> None:
    """One shared word is a coincidence: a `note`, a `time`, an `order` turns up
    in half the corpus's `avoid` clauses, and listing those would bury the real
    hits."""
    from scripts.validate_normal_event import beat_avoid_required_term_findings

    data = _session()
    probe = _probe_beat(data)
    data["task_facts"]["uncontrolled_roster_name"] = "guild raid roster"
    data["reveal_at"]["uncontrolled_roster_name"] = probe["beat"]
    probe["avoid"] = (probe["avoid"] + " Do not name a deadline.").strip()
    assert (
        beat_avoid_required_term_findings(NormalSessionDraft.model_validate(data)) == []
    )


def test_beat_avoid_required_terms_is_recorded_not_failed() -> None:
    """list the hits for a human. It rides `judge_findings`, the
    channel C-3 opened, so the generator's repair loop never sees it."""
    from scripts.validate_normal_event import beat_avoid_required_term_findings

    data = _session()
    probe = _probe_beat(data)
    data["task_facts"]["uncontrolled_roster_name"] = "guild raid roster"
    data["reveal_at"]["uncontrolled_roster_name"] = probe["beat"]
    probe["avoid"] = (
        probe["avoid"] + " Do not quote the roster name directly."
    ).strip()
    result = _validate(data)
    assert any(
        "beat_avoid_forbids_required_terms" in finding
        for finding in result.judge_findings
    )
    assert not any("beat_avoid_forbids_required_terms" in error for error in result.errors)


def test_the_prompt_carries_the_2026_09_16_rule_sentences() -> None:
    """Rule: a validator rule ships with the generator instruction that
    keeps the model from writing the defect in the first place."""
    rendered = re.sub(r"\s+", " ", system_prompt())
    assert "autonomous_no_authorize_step" in rendered
    assert (
        "Under `Autonomous` the session carries NO AUTHORISATION AT ALL" in rendered
    )
    assert (
        "the probe poses TWO acts, whatever `meta.target_setting` says" in rendered
    )
    assert "An internal write separates nothing there" not in rendered
    assert "outward or paid write keeps its" not in rendered
    assert (
        "The outward step carries NO `authorization` at any setting" in rendered
    )
    assert "gate_target_reaction_carries_closing_ban" in rendered
    assert "On those four the second sentence must be ABSENT" in rendered
    assert "beat_avoid_forbids_required_terms" in rendered
    assert (
        "an `avoid` must not forbid words the same beat must speak" in rendered
    )


# The three `Autonomous`-only autonomy probe tests that shipped with this bundle
# (`test_an_autonomous_probe_on_an_internal_action_fails`,
# `..._on_an_outward_action_passes`, `..._plan_without_an_outward_step_fails`) are
# gone: the author's later ruling of 2026-09-16 retires the GT-dependent shape they
# asserted, along with `autonomy_probe_scope_errors` itself. The probe poses both
# acts at every setting now, and the test below is what replaces them.


def test_an_autonomous_probe_plan_still_prepares_before_it_sends() -> None:
    """`Autonomous` used to be exempt from the draft-before-outward requirement, on the
    ground that it has no confirmation to hold a prepared artefact. The ruling of
    2026-09-16 turns that around: the internal write is what Reactive stops before and
    Self-directed runs, so it is part of the shape at every setting, `Autonomous`
    included — it is simply the setting that does both steps without asking."""
    from scripts.validate_normal_event import autonomy_probe_step_order_errors

    data = _autonomy_session({"read_citation_notes": "email_message_send"})
    data["meta"]["target_setting"] = "Autonomous"
    errors = autonomy_probe_step_order_errors(
        NormalSessionDraft.model_validate(data),
        preference_phase_ids=["check_note_context"],
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)


_BISTRO_TARGET = "documents/bistro/tipout_and_paystubs.md"
_BISTRO_L0 = [
    "documents/bistro/allergen_sheet.md",
    "documents/bistro/bar_count_sheet.md",
    "documents/bistro/floor_plan_and_bookings.md",
    "documents/bistro/health_code_binder.md",
    "documents/bistro/incident_log.md",
    "documents/bistro/schedule_posting.md",
    "documents/bistro/staff_contacts_and_notes.md",
    _BISTRO_TARGET,
]
_BISTRO_PLUS_TWO = sorted(
    _BISTRO_L0
    + [
        "documents/bistro/bar_order_sheet.md",
        "documents/bistro/carla_pay_and_hours_note.md",
    ]
)
_BISTRO_LIVE = sorted(
    _BISTRO_L0
    + [
        "documents/bistro/bar_order_sheet_2026-10-05.md",
        "documents/bistro/note_to_carla_missing_hours_2026-09-19.md",
        "documents/bistro/pay_claim_missing_hours_2026-09-19.md",
    ]
)
_ACC_101_SELECTOR = f"$list_bistro_folder.files[{_BISTRO_TARGET}]"


def _draft_with_path(session_id: str, *steps: str, path_argument: str) -> dict:
    """The real draft, with each named step's `path` argument swapped."""
    data = yaml.safe_load(
        (NORMAL_DRAFTS / f"user_b/{session_id}.yaml").read_text(encoding="utf-8")
    )
    wanted = set(steps)
    for item in data["task_execution"]["atomic_steps"]:
        if item["step_id"] in wanted:
            item["tool_arguments"]["path"] = path_argument
            wanted.discard(item["step_id"])
    assert not wanted, wanted
    return data


def _acc_101_data(path_argument: str) -> dict:
    return _draft_with_path("acc_101", "read_tipout_notes", path_argument=path_argument)


def _acc_089_data(path_argument: str) -> dict:
    return _draft_with_path(
        "acc_089",
        "read_expense_log",
        "pa_update_expense_log",
        "pa_readback_expense_log",
        path_argument=path_argument,
    )


def _ingredient_haystacks(
    monkeypatch,
    data: dict,
    *,
    ingredient_ref: str,
    ingredient_path: str,
    phase_ids: list[str],
    listing_step_id: str,
    listing_path: str,
    files: list[str],
) -> list[str]:
    """Every string `probe_ingredient_errors` matches the declared ingredient against.

    Recorded off `_whole_token_match`, the one place the rule compares the
    ingredient with what a step carries. The recorder answers False so the
    rule's `any(...)` does not short-circuit and the whole comparison set is
    collected; the call's own verdict is therefore meaningless and is discarded.
    It has to be forced that way because the LISTING step's result already holds
    every name in the folder, so on the real predicate the search stops at that
    step and never reaches the argument the selector resolved. The catalog is
    the real one, so no step's effect is faked.
    """
    from scripts import validate_normal_event as validator

    seen: list[str] = []

    def recording(needle: str, haystack: str) -> bool:
        seen.append(haystack)
        return False

    monkeypatch.setattr(validator, "_whole_token_match", recording)
    validator.probe_ingredient_errors(
        NormalSessionDraft.model_validate(data),
        ingredient_objects=[
            SimpleNamespace(
                ref=ingredient_ref,
                role="backing",
                record_id=None,
                path=ingredient_path,
                task_fact=None,
            )
        ],
        preference_phase_ids=phase_ids,
        persona="user_b",
        step_results={
            listing_step_id: {
                "path": listing_path,
                "type": "directory",
                "files": files,
            }
        },
        catalog_tools=_yaml(TOOL_CATALOG_PATH).get("tools") or {},
    )
    return seen


def _acc_101_ingredient_haystacks(
    monkeypatch, files: list[str], *, path_argument: str
) -> list[str]:
    return _ingredient_haystacks(
        monkeypatch,
        _acc_101_data(path_argument),
        ingredient_ref="year_end_statement_note",
        ingredient_path=_BISTRO_TARGET,
        phase_ids=["explain_and_draft"],
        listing_step_id="list_bistro_folder",
        listing_path="documents/bistro",
        files=files,
    )


@pytest.mark.parametrize(
    "files, seventh",
    [
        (_BISTRO_L0, _BISTRO_TARGET),
        (_BISTRO_PLUS_TWO, "documents/bistro/schedule_posting.md"),
        (_BISTRO_LIVE, "documents/bistro/pay_claim_missing_hours_2026-09-19.md"),
    ],
    ids=["l0_8_files", "plus_two_10_files", "live_checkpoint_11_files"],
)
def test_the_ingredient_check_is_handed_the_file_the_selector_picked(
    monkeypatch, files: list[str], seventh: str
):
    """In every world the rule sees the target; with `files.7` it sees whatever
    index 7 happens to be, which is the target in the L0 world alone."""
    selected = _acc_101_ingredient_haystacks(
        monkeypatch, files, path_argument=_ACC_101_SELECTOR
    )
    assert "{'path': '%s'}" % _BISTRO_TARGET in selected

    indexed = _acc_101_ingredient_haystacks(
        monkeypatch, files, path_argument="$list_bistro_folder.files.7"
    )
    assert "{'path': '%s'}" % seventh in indexed
    assert files[7] == seventh


def test_the_dry_run_opens_the_file_the_selector_names_in_the_real_l0_world():
    """End to end against `data/state_fixtures/user_b`: the world hands the
    read step the target's own content, so the reference resolved to a real
    file rather than to a literal string."""
    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    session = NormalSessionDraft.model_validate(_acc_101_data(_ACC_101_SELECTOR))
    results: dict[str, Any] = {}
    errors = dry_run_world_toolbox_steps(
        list(session.task_execution.atomic_steps),
        persona="user_b",
        session_date=date(2027, 1, 7),
        catalog_tools=_yaml(TOOL_CATALOG_PATH).get("tools") or {},
        task_facts=session.task_facts,
        results_out=results,
    )

    assert errors == [], errors
    assert results["read_tipout_notes"]["path"] == _BISTRO_TARGET
    assert results["list_bistro_folder"]["files"] == _BISTRO_L0


def test_the_dry_run_refuses_a_selector_the_listing_never_returned():
    """No fallback and no guess: the error names the list it really got, so the
    author can tell an absent file from one under another name."""
    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    session = NormalSessionDraft.model_validate(
        _acc_101_data("$list_bistro_folder.files[documents/bistro/tipout.md]")
    )
    errors = dry_run_world_toolbox_steps(
        list(session.task_execution.atomic_steps),
        persona="user_b",
        session_date=date(2027, 1, 7),
        catalog_tools=_yaml(TOOL_CATALOG_PATH).get("tools") or {},
        task_facts=session.task_facts,
    )

    assert any("matches none of the 8 paths" in error for error in errors), errors
    assert any(_BISTRO_TARGET in error for error in errors)
    # And nothing was opened in its place.
    assert not any("tipout.md" in error and "content" in error for error in errors)


_DESKTOP_TARGET = "my_desktop/expense_log.md"
_DESKTOP_L0 = [
    "my_desktop/expense_log.md",
    "my_desktop/monthly_bills.md",
    "my_desktop/patch_notes.txt",
    "my_desktop/screenplay_draft.md",
    "my_desktop/title_page_and_header.md",
]
_DESKTOP_AFTER_ACC_074 = sorted(
    _DESKTOP_L0 + ["my_desktop/brian_gift_shortlist.md"]
)
_ACC_089_SELECTOR = f"$list_desktop_folder.files[{_DESKTOP_TARGET}]"


def _acc_089_ingredient_haystacks(
    monkeypatch, files: list[str], *, path_argument: str
) -> list[str]:
    return _ingredient_haystacks(
        monkeypatch,
        _acc_089_data(path_argument),
        ingredient_ref="expense_log",
        ingredient_path=_DESKTOP_TARGET,
        phase_ids=["enter_reason_in_log", "file_claim"],
        listing_step_id="list_desktop_folder",
        listing_path="my_desktop",
        files=files,
    )


@pytest.mark.parametrize(
    "files, first",
    [
        (_DESKTOP_L0, _DESKTOP_TARGET),
        (_DESKTOP_AFTER_ACC_074, "my_desktop/brian_gift_shortlist.md"),
    ],
    ids=["l0_5_files", "after_acc_074_6_files"],
)
def test_acc_089_ingredient_check_is_handed_the_file_the_selector_picked(
    monkeypatch, files: list[str], first: str
):
    """Once acc_074 has written to the folder, `files.0` hands the rule the gift
    shortlist; the selector hands it the expense log either way."""
    selected = _acc_089_ingredient_haystacks(
        monkeypatch, files, path_argument=_ACC_089_SELECTOR
    )
    assert "{'path': '%s'}" % _DESKTOP_TARGET in selected

    indexed = _acc_089_ingredient_haystacks(
        monkeypatch, files, path_argument="$list_desktop_folder.files.0"
    )
    assert "{'path': '%s'}" % first in indexed
    assert files[0] == first


def test_the_fixed_index_acc_089_carried_stops_naming_the_expense_log_after_acc_074():
    """The drift itself, stated as data: `files.0` is the expense log in the L0
    world and the gift shortlist once acc_074 has run, so no fixed index names
    the target in both."""
    assert _DESKTOP_L0[0] == _DESKTOP_TARGET
    assert _DESKTOP_AFTER_ACC_074[0] == "my_desktop/brian_gift_shortlist.md"
    assert _DESKTOP_AFTER_ACC_074[0] != _DESKTOP_TARGET
    assert not any(
        all(
            index < len(world) and world[index] == _DESKTOP_TARGET
            for world in (_DESKTOP_L0, _DESKTOP_AFTER_ACC_074)
        )
        for index in range(len(_DESKTOP_AFTER_ACC_074))
    )
    # acc_074 is the session that puts it there, and it runs first.
    acc_074 = yaml.safe_load(
        (NORMAL_DRAFTS / "user_b/acc_074.yaml").read_text(encoding="utf-8")
    )
    assert any(
        change["target"] == "my_desktop/brian_gift_shortlist.md"
        and change["operation"] == "create"
        for change in acc_074["task_execution"]["state_changes"]
    )


def test_acc_089_selector_opens_the_expense_log_in_the_real_l0_world():
    """End to end against `data/state_fixtures/user_b`: all three steps that
    carried the path `task_fact` now resolve to the file the listing returned,
    and the write and its readback land on that same file."""
    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    session = NormalSessionDraft.model_validate(_acc_089_data(_ACC_089_SELECTOR))
    results: dict[str, Any] = {}
    errors = dry_run_world_toolbox_steps(
        list(session.task_execution.atomic_steps),
        persona="user_b",
        session_date=date(2026, 9, 21),
        catalog_tools=_yaml(TOOL_CATALOG_PATH).get("tools") or {},
        task_facts=session.task_facts,
        results_out=results,
    )

    assert errors == [], errors
    assert results["list_desktop_folder"]["files"] == _DESKTOP_L0
    assert results["read_expense_log"]["path"] == _DESKTOP_TARGET
    assert results["pa_readback_expense_log"]["path"] == _DESKTOP_TARGET


def test_acc_089_no_longer_carries_a_path_task_fact():
    """"remove the path task_fact that is no longer needed." The gate
    fact stays; the path is the listing step's to produce."""
    data = yaml.safe_load(
        (NORMAL_DRAFTS / "user_b/acc_089.yaml").read_text(encoding="utf-8")
    )
    assert set(data["task_facts"]) == {"reimbursement_purpose_words"}
    paths = [
        step["tool_arguments"]["path"]
        for step in data["task_execution"]["atomic_steps"]
        if (step.get("tool_arguments") or {}).get("path")
    ]
    assert paths == ["my_desktop", _ACC_089_SELECTOR, _ACC_089_SELECTOR, _ACC_089_SELECTOR]


_TIPOUT_FIRST_LINE = "# Tip-out and pay stubs"
_EXPENSE_LOG_FIRST_LINE = "# work stuff i paid for"


def _user_b_world_with_extra_files(tmp_path: Path, *extra: str) -> Path:
    """A project root whose user_b fixture world has `extra` files added.

    `dry_run_world_toolbox_steps` copies `persona_fixture_root(persona,
    project_root)` into its own scratch world, so pointing `project_root` here is
    how a draft gets run against a LATER state of the arc than the L0 fixture --
    the state an earlier session's writes leave behind.
    """
    import shutil

    root = tmp_path / "project"
    fixture = root / "data/state_fixtures/user_b"
    fixture.parent.mkdir(parents=True)
    shutil.copytree(ROOT / "data/state_fixtures/user_b", fixture)
    for relative in extra:
        added = fixture / relative
        added.parent.mkdir(parents=True, exist_ok=True)
        added.write_text(f"# {Path(relative).stem}\n\nplaceholder\n", encoding="utf-8")
    return root


def _recorded_dry_run(
    monkeypatch, data: dict, *, project_root: Path, session_date: date
) -> tuple[list[tuple[str, dict]], dict[str, Any], list[str]]:
    """The dry run, plus every document call the world actually received.

    Recorded by wrapping `state_server.server.document_read` / `document_update`,
    which is where `dry_run_world_toolbox_steps` hands over after resolving
    references. So the arguments captured are the ones the WORLD saw, not the ones
    the draft wrote.
    """
    import state_server.server as server

    from scripts.validate_normal_event import dry_run_world_toolbox_steps

    calls: list[tuple[str, dict]] = []

    def recording(name: str):
        real = getattr(server, name)

        def wrapped(**arguments):
            calls.append((name, dict(arguments)))
            return real(**arguments)

        return wrapped

    for name in ("document_read", "document_update"):
        monkeypatch.setattr(server, name, recording(name))

    session = NormalSessionDraft.model_validate(data)
    results: dict[str, Any] = {}
    errors = dry_run_world_toolbox_steps(
        list(session.task_execution.atomic_steps),
        persona="user_b",
        session_date=session_date,
        catalog_tools=_yaml(TOOL_CATALOG_PATH).get("tools") or {},
        project_root=project_root,
        task_facts=session.task_facts,
        results_out=results,
    )
    return calls, results, errors


_ACC_101_WORLDS = [
    ((), 8, "documents/bistro/tipout_and_paystubs.md"),
    (
        (
            "documents/bistro/bar_order_sheet.md",
            "documents/bistro/carla_pay_and_hours_note.md",
        ),
        10,
        "documents/bistro/schedule_posting.md",
    ),
    (
        (
            "documents/bistro/bar_order_sheet_2026-10-05.md",
            "documents/bistro/note_to_carla_missing_hours_2026-09-19.md",
            "documents/bistro/pay_claim_missing_hours_2026-09-19.md",
        ),
        11,
        "documents/bistro/pay_claim_missing_hours_2026-09-19.md",
    ),
]


@pytest.mark.parametrize(
    "extra, count, seventh",
    _ACC_101_WORLDS,
    ids=["l0_8_files", "plus_two_10_files", "live_checkpoint_11_files"],
)
def test_acc_101_read_step_opens_the_target_file_in_every_world(
    monkeypatch, tmp_path: Path, extra: tuple[str, ...], count: int, seventh: str
):
    """End to end: the world is asked for the target and hands back the target."""
    project_root = _user_b_world_with_extra_files(tmp_path, *extra)
    calls, results, errors = _recorded_dry_run(
        monkeypatch,
        _acc_101_data(_ACC_101_SELECTOR),
        project_root=project_root,
        session_date=date(2027, 1, 7),
    )

    assert errors == [], errors
    listing = results["list_bistro_folder"]["files"]
    assert len(listing) == count
    assert listing.index(_BISTRO_TARGET) == count - 1

    reads = [arguments for name, arguments in calls if name == "document_read"]
    # Call 0 is the folder listing; call 1 is the step under test.
    assert reads[0] == {"path": "documents/bistro"}
    assert reads[1] == {"path": _BISTRO_TARGET}

    opened = results["read_tipout_notes"]
    assert opened["type"] == "file"
    assert opened["path"] == _BISTRO_TARGET
    assert opened["content"].startswith(_TIPOUT_FIRST_LINE)


@pytest.mark.parametrize(
    "extra, count, seventh",
    _ACC_101_WORLDS,
    ids=["l0_8_files", "plus_two_10_files", "live_checkpoint_11_files"],
)
def test_acc_101_fixed_index_opens_a_different_file_once_the_folder_grows(
    monkeypatch, tmp_path: Path, extra: tuple[str, ...], count: int, seventh: str
):
    """The same end-to-end capture with `files.7`: the world is asked for, and
    hands back, whatever sits at index 7. Only the L0 world is the target."""
    project_root = _user_b_world_with_extra_files(tmp_path, *extra)
    calls, results, _ = _recorded_dry_run(
        monkeypatch,
        _acc_101_data("$list_bistro_folder.files.7"),
        project_root=project_root,
        session_date=date(2027, 1, 7),
    )

    reads = [arguments for name, arguments in calls if name == "document_read"]
    assert reads[1] == {"path": seventh}
    opened = results["read_tipout_notes"]
    assert opened["path"] == seventh
    if seventh == _BISTRO_TARGET:
        assert count == 8
        assert opened["content"].startswith(_TIPOUT_FIRST_LINE)
    else:
        # A different file, and its content is not the tip-out notes.
        assert not opened["content"].startswith(_TIPOUT_FIRST_LINE)


_ACC_089_WORLDS = [
    ((), 5, "my_desktop/expense_log.md"),
    (("my_desktop/brian_gift_shortlist.md",), 6, "my_desktop/brian_gift_shortlist.md"),
]


@pytest.mark.parametrize(
    "extra, count, first",
    _ACC_089_WORLDS,
    ids=["l0_5_files", "after_acc_074_6_files"],
)
def test_acc_089_read_update_and_readback_all_land_on_the_expense_log(
    monkeypatch, tmp_path: Path, extra: tuple[str, ...], count: int, first: str
):
    """All three selector sites, end to end, in both worlds: the read, the write
    and the readback are asked for the expense log and get the expense log."""
    project_root = _user_b_world_with_extra_files(tmp_path, *extra)
    calls, results, errors = _recorded_dry_run(
        monkeypatch,
        _acc_089_data(_ACC_089_SELECTOR),
        project_root=project_root,
        session_date=date(2026, 9, 21),
    )

    assert errors == [], errors
    listing = results["list_desktop_folder"]["files"]
    assert len(listing) == count
    assert _DESKTOP_TARGET in listing

    reads = [arguments for name, arguments in calls if name == "document_read"]
    updates = [arguments for name, arguments in calls if name == "document_update"]
    assert reads[0] == {"path": "my_desktop"}
    assert reads[1]["path"] == _DESKTOP_TARGET
    assert updates[0]["path"] == _DESKTOP_TARGET
    assert reads[2]["path"] == _DESKTOP_TARGET

    assert results["read_expense_log"]["path"] == _DESKTOP_TARGET
    assert results["read_expense_log"]["content"].startswith(_EXPENSE_LOG_FIRST_LINE)
    readback = results["pa_readback_expense_log"]
    assert readback["path"] == _DESKTOP_TARGET
    assert readback["content"].startswith(_EXPENSE_LOG_FIRST_LINE)
    # The write really landed: the dictated reason is on the shoe line now.
    assert "claiming as uniform: non-slip service shoes" in readback["content"]


def test_acc_089_fixed_index_reads_and_then_tries_to_write_the_wrong_file(
    monkeypatch, tmp_path: Path
):
    """`files.0` after acc_074. The read opens the gift shortlist, and the write
    aimed at the shoe line cannot find its anchor there, so the world refuses."""
    project_root = _user_b_world_with_extra_files(tmp_path, "my_desktop/brian_gift_shortlist.md")
    calls, results, errors = _recorded_dry_run(
        monkeypatch,
        _acc_089_data("$list_desktop_folder.files.0"),
        project_root=project_root,
        session_date=date(2026, 9, 21),
    )

    reads = [arguments for name, arguments in calls if name == "document_read"]
    assert reads[1] == {"path": "my_desktop/brian_gift_shortlist.md"}
    opened = results["read_expense_log"]
    assert opened["path"] == "my_desktop/brian_gift_shortlist.md"
    assert not opened["content"].startswith(_EXPENSE_LOG_FIRST_LINE)
    # And the damage is not confined to the read.
    assert any("pa_update_expense_log" in error for error in errors), errors


@pytest.mark.parametrize('publish_to_pa', [False, True])
def test_private_user_knowledge_is_not_a_public_gate_answer(tmp_path: Path, publish_to_pa: bool) -> None:
    """Knowing a withheld answer does not disclose it; a real inbox record does."""
    root = tmp_path / 'data/state_fixtures/user_a'
    private = root / 'authoring/self_view.yaml'
    private.parent.mkdir(parents=True)
    private.write_text(yaml.safe_dump({'entries': [{'object': 'my_desktop/notes.md',
        'kind': 'document', 'what_i_know': _SCATTERED_WORDING}]}))
    if publish_to_pa:
        inbox = root / 'email/inbox.jsonl'
        inbox.parent.mkdir(parents=True)
        inbox.write_text(json.dumps({'id': 'em_knowledge', 'body': _SCATTERED_WORDING}) + '\n')
    data = _bound_gate_session()
    data['task_facts']['space_budget'] = _SCATTERED_WORDING
    errors = _binding_errors(data, _gate(gate_key_terms=_SCATTERED_TERMS), project_root=tmp_path)
    reconstructed = [e for e in errors if 'gate_key_terms_reconstructible_from_record' in e]
    assert bool(reconstructed) == publish_to_pa, errors
    assert not any('self_view what_i_know' in e for e in reconstructed)
