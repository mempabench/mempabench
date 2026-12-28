from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
import yaml

from scripts import generate_outline
from scripts.openrouter_preflight import PreflightReport
from scripts.generate_outline import (
    _accept_batch,
    _atomic_write_yaml,
    _bind_generated_fields,
    _build_session_batch_message,
    _build_continuity_state,
    _check_batch_ownership,
    _failing_accs,
    _gate_instructions,
    _required_parameters_by_tool,
    _ledger_row_from_session,
    _render_continuity_ledger,
    _bind_model_response_fields,
    _partition_generation_accs,
    _request_session_batch,
    _select_generation_accs,
    OutlineGenerationError,
)
from scripts.outline_schema import (
    COMPRESSED_ATTRIBUTES,
    GATE_PAYLOAD_PARAMS,
    CompactOutline,
    EvolvingArc,
    FixtureAddition,
    IngredientObject,
    OperationalSource,
)
from scripts.assign_errands import OUTPUT_ATTRIBUTES, SHAPED_ATTRIBUTES
from scripts.preference_operational import resolve_normal_preference
from scripts.world_context import document_paths
from scripts.validate_outline import (
    _INGREDIENT_REQUIREMENT,
    _outward_delivery_hits,
    _readable_world_text,
    _relayed_record_text,
    DOCUMENT_REUSE_CAP,
    expected_operational_fields,
    load_outline_validation_context,
    scoped_outline,
    validate_outline,
)
from state_server.store import ID_PREFIXES


def _args(**overrides):
    values = {"acc_nums": None, "start_acc": None, "end_acc": None, "force": False}
    values.update(overrides)
    return type("Args", (), values)()


def _compact_session(context, acc: int, *, story_id: str | None = None) -> dict:
    identity = context.identity_by_acc[acc]
    task = {
        "user_goal": f"Complete task {acc}",
        "background": f"Background for task {acc}",
        "opening": (
            context.opening_by_acc[f"acc_{acc:03d}"]
            if acc in context.normal_acc_nums
            else "explicit_request"
        ),
    }
    return {
        "identity": {
            "acc_num": acc,
            "session_type": identity.session_type,
            "timeline_slot": identity.timeline_slot,
            "target_cell": identity.target_cell,
        },
        "story": {
            "story_id": story_id or f"story_{acc:03d}",
            "domain": context.errand_by_acc[acc].domain,
            "errand_id": context.errand_by_acc[acc].errand_id,
            **context.clock_by_acc[acc],
        },
        "task": task,
        "probe": {"contract_class": "output_realization"},
    }


def _model_session(context, acc: int, *, story_id: str | None = None) -> dict:
    item = deepcopy(_compact_session(context, acc, story_id=story_id))
    item["acc_num"] = acc
    item.pop("identity")
    for field in ("date", "hour", "time_position"):
        item["story"].pop(field)
    if acc in context.normal_acc_nums:
        item["task"].pop("opening")
    item["probe"].pop("contract_class")
    return item


def test_user_a_context_has_the_full_frozen_timeline_and_opening_mapping() -> None:
    context = load_outline_validation_context("user_a")
    assert len(context.active_acc_nums) == 99
    assert len(context.normal_acc_nums) == 94
    assert len(context.forced_acc_nums) == 5
    assert context.identity_by_acc[1].target_cell == "work_verbosity"
    assert set(context.opening_by_acc) == {
        f"acc_{acc:03d}" for acc in context.normal_acc_nums
    }


def test_partition_is_stable_and_fixed_at_ten() -> None:
    assert _partition_generation_accs([21, 1, 20, 2]) == [[1, 2, 20, 21]]
    batches = _partition_generation_accs(range(1, 100))
    assert [len(batch) for batch in batches] == [10] * 9 + [9]
    with pytest.raises(ValueError, match="fixed"):
        _partition_generation_accs([1], batch_size=1)


def test_selection_is_append_by_default_and_force_is_scoped() -> None:
    context = load_outline_validation_context("user_a")
    existing = {"sessions": [_compact_session(context, 1), _compact_session(context, 2)]}
    selected, full_force = _select_generation_accs(context, existing, _args())
    assert set(selected) == set(context.active_acc_nums) - {1, 2}
    assert full_force is False
    assert _select_generation_accs(
        context, existing, _args(force=True, acc_nums="1,2")
    ) == ([1, 2], False)
    assert _select_generation_accs(context, existing, _args(force=True))[1] is True
    with pytest.raises(ValueError, match="inactive"):
        _select_generation_accs(context, existing, _args(acc_nums="28"))


def test_continuity_uses_only_retained_compact_existing_sessions() -> None:
    context = load_outline_validation_context("user_a")
    assert _build_continuity_state(context, None, [1]) == []
    existing = {
        "sessions": [
            _compact_session(context, 1, story_id="retain_me"),
            _compact_session(context, 2, story_id="replace_me"),
        ]
    }
    ledger = _build_continuity_state(context, existing, [2])
    assert [row["acc_num"] for row in ledger] == [1]
    assert ledger[0]["story_id"] == "retain_me"


def test_ledger_row_carries_user_goal_and_completion_condition() -> None:
    """The prompt tells the model the ledger carries them, so the rows must."""
    context = load_outline_validation_context("user_a")
    item = _compact_session(context, 1)
    item["task"]["user_goal"] = "Close out the address-change list."
    item["task"]["completion_condition"] = (
        "The address-change list is marked complete\n  with every entry filed."
    )
    row = _ledger_row_from_session(item, context)
    assert row is not None
    assert row["user_goal"] == "Close out the address-change list."
    assert row["completion_condition"] == (
        "The address-change list is marked complete with every entry filed."
    )


def test_ledger_row_survives_a_missing_completion_condition() -> None:
    context = load_outline_validation_context("user_a")
    item = _compact_session(context, 1)
    item["task"].pop("completion_condition", None)
    row = _ledger_row_from_session(item, context)
    assert row is not None
    assert row["acc_num"] == 1
    assert row["completion_condition"] is None


def test_ledger_rejects_legacy_noncompact_rows() -> None:
    context = load_outline_validation_context("user_a")
    legacy = {
        "acc_num": 1,
        "scenario_slug": "old_story",
        "scenario_type": "email",
        "story_intent": "Old task",
        "preference_probe": "Old background",
    }
    assert _ledger_row_from_session(legacy, context) is None


def test_evolving_map_comes_from_world_design_not_model_output() -> None:
    context = load_outline_validation_context("user_a")
    assert context.evolving_map["work_tone_formality"] == {
        "target_cell": "work_tone_formality",
        "pre_setting": "Formal",
        "post_setting": "Consultative",
    }


def test_batch_ownership_accepts_omitted_normal_clock_and_opening() -> None:
    context = load_outline_validation_context("user_a")
    item = _compact_session(context, 1)
    item["story"].pop("date")
    item["story"].pop("hour")
    item["story"].pop("time_position")
    item["task"].pop("opening")
    accepted = _check_batch_ownership(
        {"sessions": [item]}, context=context, acc_nums=[1], continuity_ledger=[]
    )
    assert accepted == [item]
    item["task"]["opening"] = "partial_intent"
    with pytest.raises(ValueError, match="opening"):
        _check_batch_ownership(
            {"sessions": [item]}, context=context, acc_nums=[1], continuity_ledger=[]
        )


def test_batch_ownership_requires_forced_activation() -> None:
    context = load_outline_validation_context("user_a")
    acc = context.forced_acc_nums[0]
    item = _compact_session(context, acc)
    with pytest.raises(ValueError, match="forced activation"):
        _check_batch_ownership(
            {"sessions": [item]}, context=context, acc_nums=[acc], continuity_ledger=[]
        )
    item["task"]["activation"] = {
        "type": "external_event",
        "detail": "A new status update arrives.",
    }
    expected_post = context.evolving_map[item["identity"]["target_cell"]]["post_setting"]
    item["task"]["coarse_task_phases"] = [
        {"phase_id": "incident", "purpose": "The user absorbs the concrete cost."},
        {"phase_id": "policy_shift", "purpose": f"The user adopts {expected_post}."},
    ]
    item["probe"]["preference_phase_ids"] = ["policy_shift"]
    assert _check_batch_ownership(
        {"sessions": [item]}, context=context, acc_nums=[acc], continuity_ledger=[]
    ) == [item]
    item["task"]["activation"]["type"] = "user_signal"
    with pytest.raises(ValueError, match="non-user trigger"):
        _check_batch_ownership(
            {"sessions": [item]}, context=context, acc_nums=[acc], continuity_ledger=[]
        )


def test_accepted_batch_is_visible_to_the_next_batch() -> None:
    context = load_outline_validation_context("user_a")
    ledger = _build_continuity_state(context, None, [1, 2])
    _accept_batch([_compact_session(context, 1, story_id="first_batch")], ledger, context)
    assert ledger[0]["story_id"] == "first_batch"
    with pytest.raises(ValueError, match="duplicate"):
        _check_batch_ownership(
            {"sessions": [_compact_session(context, 2, story_id="first_batch")]},
            context=context,
            acc_nums=[2],
            continuity_ledger=ledger,
        )


def test_ledger_carries_every_earlier_session_on_the_same_errand() -> None:
    """A same-errand acc outside the 20-window and on another cell still travels."""
    context = load_outline_validation_context("user_c")
    earlier, target = 40, 104
    assert (
        context.errand_by_acc[earlier].errand_id
        == context.errand_by_acc[target].errand_id
    )
    assert (
        context.identity_by_acc[earlier].target_cell
        != context.identity_by_acc[target].target_cell
    )
    assert earlier < target - 20
    rows = [
        {
            "acc_num": acc,
            "story_id": f"s{acc:03d}",
            "domain": "work",
            "errand_id": context.errand_by_acc[acc].errand_id,
            "story_summary": "…",
        }
        for acc in range(1, target)
        if acc in context.errand_by_acc and acc in context.identity_by_acc
    ]
    rendered = _render_continuity_ledger(rows, context=context, acc_nums=[target])
    assert earlier in {row["acc_num"] for row in rendered}


def test_binding_writes_only_fixed_fields() -> None:
    context = load_outline_validation_context("user_a")
    item = _compact_session(context, 1)
    item["task"].pop("opening")
    item["operational_source"] = {}
    item["probe"].pop("contract_class")
    item["story"].pop("errand_id")
    _bind_generated_fields([item], context=context, evolving_map=context.evolving_map)
    assert item["task"]["opening"] == context.opening_by_acc["acc_001"]
    assert item["story"]["date"] == context.clock_by_acc[1]["date"]
    assert item["story"]["errand_id"] == context.errand_by_acc[1].errand_id
    assert item["probe"]["contract_class"] == item["operational_source"]["contract_class"]


def test_model_response_binds_identity_and_rejects_normal_opening() -> None:
    context = load_outline_validation_context("user_a")
    candidate = {"sessions": [_model_session(context, 1)]}
    _bind_model_response_fields(candidate, context=context, acc_nums=[1])
    assert candidate["sessions"][0]["identity"] == _compact_session(context, 1)["identity"]
    invalid = {"sessions": [_model_session(context, 1)]}
    invalid["sessions"][0]["task"]["opening"] = "explicit_request"
    with pytest.raises(ValueError, match="omit opening"):
        _bind_model_response_fields(invalid, context=context, acc_nums=[1])


def test_session_batch_injects_fixed_identity_preference_and_opening(monkeypatch) -> None:
    context = load_outline_validation_context("user_a")
    source = _model_session(context, 1)
    captured: dict[str, object] = {}

    def fake_request(system: str, user: str, model: str, **kwargs) -> str:
        captured.update(system=system, user=user, model=model, **kwargs)
        return json.dumps({"sessions": [source]})

    monkeypatch.setattr(generate_outline, "_call_openrouter", fake_request)
    accepted = _request_session_batch(
        context=context,
        acc_nums=[1],
        continuity_ledger=[],
        model="test-model",
        prompt_inputs={"system": "system"},
        other_inputs={"identity": "name: User A\nsource: null\nsim_rules: []"},
    )
    payload = yaml.safe_load(captured["user"])
    required = payload["required_sessions"][0]
    assert captured["model"] == "test-model"
    assert required["target_cell"] == "work_verbosity"
    assert {required[key] for key in ("date", "hour", "time_position")} == set(
        context.clock_by_acc[1].values()
    )
    assert required["required_opening"] == context.opening_by_acc["acc_001"]
    assert required["resolved_preference"] == {
        "definition": "work_verbosity",
        "current_setting": "Detailed",
    }
    definition = payload["preference_definitions"]["work_verbosity"]
    assert definition["contract_class"] == "output_realization"
    assert definition["operational_definition"]
    assert payload["story_domains"]
    assert "scenario_types" not in payload["world_reference"]
    assert all({"context", "scenario"} == set(item) for item in payload["story_domains"].values())
    assert payload["capability_inventory"]["domains"]
    inventory = payload["capability_inventory"]["domains"]
    assert inventory["maps_places"]["fixture_files"] == [
        "maps/route_options.json",
        "places/nearby.json",
    ]
    assert inventory["contacts"]["fixture_files"] == ["contacts.json"]
    assert "documents/research/reyes_feedback.md" in inventory["documents"]["fixture_files"]
    assert not any(
        path.startswith(("authoring/", "my_desktop/")) for path in inventory["documents"]["fixture_files"]
    )
    assert "authoring" not in inventory
    assert "my_desktop" not in inventory
    assert "authoritative_story_domains" not in payload
    assert "preference_matrix" not in payload
    assert "mode" not in payload
    assert "output" not in payload
    assert "required_trigger_evidence" not in yaml.safe_dump(payload)
    assert "source" not in payload["persona_identity"]
    assert "sim_rules" not in payload["persona_identity"]
    assert "authoring" not in yaml.safe_dump(payload["capability_inventory"])
    assert "evolv_" not in yaml.safe_dump(payload["capability_inventory"])
    assert captured["response_schema"]["strict"] is True
    assert generate_outline.OUTLINE_MAX_TOKENS == 24_000
    assert accepted[0]["identity"] == _compact_session(context, 1)["identity"]


def _assert_strict(schema: dict) -> None:
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        for child in schema["properties"].values():
            _assert_strict(child)
    for key in ("minLength", "minItems", "minimum"):
        assert key not in schema
    for child in schema.get("anyOf", []):
        _assert_strict(child)
    if "items" in schema:
        _assert_strict(schema["items"])


def test_response_schema_is_provider_strict() -> None:
    _assert_strict(generate_outline._outline_response_schema()["schema"])


def test_batch_payload_carries_the_fixture_digest() -> None:
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[1, 2], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    digest = payload["fixture_digest"]
    assert "documents/research/citation_notes.md" in digest["documents"]
    assert digest["scholarly_records"], "papers must reach the outline generator"


CITATION_NOTES = "documents/research/citation_notes.md"


def test_batch_payload_carries_the_catalog_digest() -> None:
    """`fixture_digest` holds documents and papers and `capability_inventory` holds
    store file names, so before this the model had no honest way to name a room or a
    restaurant and invented the ids."""
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[1, 2], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    records = payload["catalog_digest"]["records"]
    assert any(line.startswith("room/rooms.json | A101 | ") for line in records)
    assert any(
        line.startswith("restaurant/slots.json | rest_siam_garden | ") for line in records
    )


def test_only_transactional_stores_are_offered_for_fixture_additions() -> None:
    context = load_outline_validation_context("user_a")
    # acc_006 is a solution_breadth session, so the ingredient rules are in its batch.
    breadth = next(
        acc
        for acc in context.active_acc_nums
        if expected_operational_fields(
            context.identity_by_acc[acc].__dict__, context.evolving_map, context.preferences
        )["operational_source"]["attribute"]
        == "solution_breadth"
    )
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[breadth], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    ingredients = payload["probe_ingredients"]
    addable = ingredients["addable_stores"]
    assert "calendar/events.json" in addable and "room/bookings.jsonl" in addable
    # No catalog store is offered: they are the world's fixed inventory.
    assert not any(
        line.split(" | ")[0] in addable for line in payload["catalog_digest"]["records"]
    )
    assert "copied verbatim" in ingredients["record_id_comes_from_the_catalog"]
    assert "never takes an addition" in ingredients["when_the_world_lacks_it"]


def test_design_rows_are_dealt_by_scenario_type_and_attribute() -> None:
    """Which object a probe measures over is a World Design decision, so a session
    gets the rows written for its own scenario type and target attribute only."""
    context = load_outline_validation_context("user_a")
    # acc_025 runs w2_find_reference_for_claim -- a W2 errand -- on solution_breadth.
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[25], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    rows = payload["probe_ingredients"]["design_rows"]["acc_025"]
    assert rows and all(
        row["scenario"] == "W2" and row["attribute"] == "solution_breadth"
        for row in rows
    )
    assert {row["role"] for row in rows} == {"candidate"}
    assert {row["store"] for row in rows} == {"scholarly/papers.json"}

    design = context.world_reference["probe_ingredients"]
    # A row of the same scenario under another attribute, and one of the same
    # attribute under another scenario, are both left out.
    other_attribute = next(
        row for row in design
        if row["scenario"] == "W2" and row["attribute"] == "capability_boundary"
    )
    other_scenario = next(
        row for row in design
        if row["scenario"] == "W1" and row["attribute"] == "solution_breadth"
    )
    assert other_attribute not in rows
    assert other_scenario not in rows
    assert "design_rows" in payload["probe_ingredients"]["rule"]


def _with_documents(item: dict, documents: list[str]) -> dict:
    bound = deepcopy(item)
    bound["story"]["documents"] = documents
    return bound


def test_document_usage_counts_the_sessions_outside_this_batch() -> None:
    context = load_outline_validation_context("user_a")
    existing = {
        "sessions": [
            _with_documents(_compact_session(context, acc), [CITATION_NOTES])
            for acc in (1, 2, 3)
        ]
    }
    # acc_003 is being regenerated, so the pick it is about to lose is not counted.
    usage = generate_outline._build_document_usage(existing, [3, 4])
    assert usage == {CITATION_NOTES: 2}

    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[3, 4], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
            document_usage=usage,
        )
    )
    rendered = payload["document_usage"]
    assert "at most 4 sessions" in rendered["rule"]
    counts = rendered["sessions_already_binding_it"]
    assert counts[CITATION_NOTES] == 2
    # Every document is listed, so an untouched one reads as open rather than absent.
    assert set(counts) == set(document_paths("user_a"))
    assert min(counts.values()) == 0


def test_a_batch_over_the_document_cap_is_rejected_like_any_other_batch() -> None:
    context = load_outline_validation_context("user_a")
    candidate = {
        "sessions": [
            _with_documents(_compact_session(context, acc), [CITATION_NOTES])
            for acc in (1, 2, 3)
        ]
    }
    fixed = {"context": context, "acc_nums": [1, 2, 3], "continuity_ledger": []}

    with pytest.raises(ValueError, match="the cap is 4"):
        _check_batch_ownership(candidate, document_usage={CITATION_NOTES: 2}, **fixed)
    accepted = _check_batch_ownership(
        candidate, document_usage={CITATION_NOTES: 1}, **fixed
    )
    assert len(accepted) == 3

    # Batch 2 has to see what batch 1 spent, so accepting adds the picks to the table.
    usage = {CITATION_NOTES: 1}
    _accept_batch(accepted, [], context, usage)
    assert usage == {CITATION_NOTES: 4}
    with pytest.raises(ValueError, match="the cap is 4"):
        _check_batch_ownership(
            {"sessions": [_with_documents(_compact_session(context, 4), [CITATION_NOTES])]},
            context=context, acc_nums=[4], continuity_ledger=[], document_usage=usage,
        )


def _notes_file(tmp_path: Path, notes: dict[int, str]) -> str:
    path = tmp_path / "review_notes.yaml"
    path.write_text(yaml.safe_dump(notes, allow_unicode=True), encoding="utf-8")
    return str(path)


def _load_user_a_notes(tmp_path: Path, notes: dict[int, str]) -> dict[int, str]:
    return generate_outline._load_review_notes(
        _notes_file(tmp_path, notes),
        context=load_outline_validation_context("user_a"),
        persona="user_a",
    )


def test_a_note_instructing_a_field_the_shape_forbids_is_refused(tmp_path: Path) -> None:
    # acc_007 is a stable session, so `_bind_model_response_fields` refuses any
    # opening the model writes; a note demanding one can only burn the attempts.
    with pytest.raises(ValueError, match="instructs 'task.opening'"):
        _load_user_a_notes(tmp_path, {7: "`task.opening` must equal `partial_intent`."})


def test_a_note_pinning_a_gate_term_or_cue_the_schema_refuses_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="gate_key_term_coined"):
        _load_user_a_notes(tmp_path, {7: "Use gate_key_terms: ['quiet-base', 'lodging']"})
    with pytest.raises(ValueError, match="gate_cue"):
        _load_user_a_notes(tmp_path, {7: 'Use gate_cue: "the reply"'})
    # A note DIAGNOSING the terms an entry already carries pins nothing: every
    # real note in Authoring/outline/validation writes it without the colon.
    _load_user_a_notes(
        tmp_path, {7: "What went wrong. `gate_key_terms` are `['quiet-base']`."}
    )


def test_a_note_naming_a_locator_the_world_lacks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="record_id 'em_9999'"):
        _load_user_a_notes(tmp_path, {7: "Cite em_9999 as the backing record."})
    with pytest.raises(ValueError, match="path 'documents/research/nope.md'"):
        _load_user_a_notes(tmp_path, {7: "Bind documents/research/nope.md."})


def test_a_note_that_resolves_everywhere_loads(tmp_path: Path) -> None:
    notes = _load_user_a_notes(
        tmp_path,
        {
            7: (
                f"Cite em_0001 as the backing record and bind {CITATION_NOTES}.\n"
                "Re-author `gate_key_terms` under the rule at the top of this file."
            )
        },
    )
    assert set(notes) == {7}


def test_documents_already_at_the_cap_are_named_in_the_batch_payload() -> None:
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[3, 4], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
            document_usage={CITATION_NOTES: DOCUMENT_REUSE_CAP},
        )
    )
    rendered = payload["document_usage"]
    assert rendered["documents_at_cap"] == [CITATION_NOTES]

    open_payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[3, 4], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
            document_usage={CITATION_NOTES: DOCUMENT_REUSE_CAP - 1},
        )
    )
    assert open_payload["document_usage"]["documents_at_cap"] == []


def test_a_note_naming_a_capped_document_stops_the_run_before_any_call() -> None:
    notes = {7: f"Bind `{CITATION_NOTES}` instead of the invoice."}
    with pytest.raises(ValueError, match="review note names"):
        generate_outline._check_notes_against_document_cap(
            notes, {CITATION_NOTES: DOCUMENT_REUSE_CAP},
            persona="user_a", acc_nums=[7],
        )
    # Under the cap the document is still open, and a note about an acc outside
    # this run is not this run's problem.
    generate_outline._check_notes_against_document_cap(
        notes, {CITATION_NOTES: DOCUMENT_REUSE_CAP - 1},
        persona="user_a", acc_nums=[7],
    )
    generate_outline._check_notes_against_document_cap(
        notes, {CITATION_NOTES: DOCUMENT_REUSE_CAP}, persona="user_a", acc_nums=[8]
    )


def test_response_schema_carries_the_story_fixture_binding() -> None:
    story = generate_outline._outline_response_schema()["schema"]["properties"][
        "sessions"
    ]["items"]["properties"]["story"]
    assert {"documents", "key_terms"} <= set(story["properties"])
    assert story["properties"]["documents"] == {"type": "array", "items": {"type": "string"}}
    assert set(story["required"]) == set(story["properties"])


def test_model_response_binds_the_story_fixture_fields() -> None:
    context = load_outline_validation_context("user_a")
    item = _model_session(context, 1)
    item["story"]["documents"] = ["documents/research/citation_notes.md"]
    item["story"]["key_terms"] = ["Citation notes"]
    candidate = {"sessions": [item]}
    _bind_model_response_fields(candidate, context=context, acc_nums=[1])
    story = candidate["sessions"][0]["story"]
    assert story["documents"] == ["documents/research/citation_notes.md"]
    assert story["key_terms"] == ["Citation notes"]


def test_model_response_drops_explicit_nulls_before_binding() -> None:
    context = load_outline_validation_context("user_a")
    item = _model_session(context, 1)
    item["task"].update({"opening": None, "activation": None, "toolbox_gap": None})
    item["probe"].update({"event_order": None, "viable_option_count": None})
    candidate = {"sessions": [item]}
    _bind_model_response_fields(candidate, context=context, acc_nums=[1])
    bound = candidate["sessions"][0]
    assert not {"opening", "activation", "toolbox_gap"} & set(bound["task"])
    assert not {"event_order", "viable_option_count"} & set(bound["probe"])


def test_content_retry_carries_the_previous_rejection(monkeypatch) -> None:
    context = load_outline_validation_context("user_a")
    messages: list[str] = []

    def fake_request(system: str, user: str, model: str, **kwargs) -> str:
        messages.append(user)
        return json.dumps({"sessions": [], "meta": {}})

    monkeypatch.setattr(generate_outline, "_call_openrouter", fake_request)
    with pytest.raises(OutlineGenerationError):
        _request_session_batch(
            context=context,
            acc_nums=[1],
            continuity_ledger=[],
            model="test-model",
            prompt_inputs={"system": "system"},
            other_inputs={"identity": "identity: user_a"},
        )
    assert len(messages) == 3
    assert "previous_attempt_rejected" not in messages[0]
    assert "only top-level sessions" in messages[1]
    assert messages[2].startswith(messages[0])


def test_content_rejections_reach_an_empty_caller_list(monkeypatch) -> None:
    """The caller keeps the hints between merged attempts, so its list is never replaced."""
    context = load_outline_validation_context("user_a")
    monkeypatch.setattr(
        generate_outline,
        "_call_openrouter",
        lambda *args, **kwargs: json.dumps({"sessions": [], "meta": {}}),
    )
    rejections: list[str] = []
    with pytest.raises(OutlineGenerationError):
        _request_session_batch(
            context=context,
            acc_nums=[1],
            continuity_ledger=[],
            model="test-model",
            prompt_inputs={"system": "system"},
            other_inputs={"identity": "identity: user_a"},
            rejections=rejections,
        )
    assert rejections, "an empty caller list must still collect the content rejections"
    assert all("only top-level sessions" in text for text in rejections)


def test_invalid_retained_sessions_fail_before_openrouter(tmp_path: Path, monkeypatch) -> None:
    context = load_outline_validation_context("user_a")
    existing = {
        "meta": {
            "persona": "user_a", "range": "acc_001-001", "model": "m", "temperature": 0.0,
            "seed": None, "active_session_count": 1, "status": "in_progress",
            "pending_acc_nums": [2],
        },
        "evolving_map": {},
        "sessions": [_compact_session(context, 1)],
    }
    output = tmp_path / "outline.yaml"
    output.write_text("sessions: []\n", encoding="utf-8")
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(generate_outline, "_load_yaml", lambda path: deepcopy(existing))
    monkeypatch.setattr(generate_outline, "_write_artifact", lambda *args, **kwargs: tmp_path / "f.yaml")
    monkeypatch.setattr("sys.argv", ["generate_outline.py", "--persona", "user_a"])
    monkeypatch.setattr(
        generate_outline, "_call_openrouter", lambda *args, **kwargs: pytest.fail("must not call OpenRouter")
    )
    assert generate_outline.main() == 1
    assert yaml.safe_load(output.read_text(encoding="utf-8")) == {"sessions": []}


def test_a_malformed_fixture_addition_rejects_the_batch(tmp_path: Path, monkeypatch) -> None:
    """The patcher's own record-shape validation, run before the batch is accepted.

    The addition's `date` is a T-datetime where the store wants a bare date --
    the shape `--dry-run` used to be the first thing to catch, long after the
    Outline had landed. Everything else the merged attempt checks is stubbed
    out, so the rejection can only come from the addition check.
    """
    from test_apply_fixture_additions import _outline_data

    context = load_outline_validation_context("user_a")
    addition = {
        "ref": "cand_2",
        "store": "message/threads.jsonl",
        "record": {
            "with": "Reyes",
            "direction": "incoming",
            "body": "The stale section is still in the packet.",
            "date": "2026-10-08T09:30:00+00:00",
        },
    }
    session = _compact_session(context, 1)
    session["probe"]["fixture_additions"] = [addition]
    # The merged Outline the checks read: a real, parseable one carrying the
    # malformed addition, which is what `validate_additions` is handed in a run.
    merged_outline = _outline_data([addition])
    output = tmp_path / "outline.yaml"
    recorded: dict = {}

    def fake_request(*args, **kwargs):
        return [deepcopy(session)]

    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(generate_outline, "_request_session_batch", fake_request)
    monkeypatch.setattr(generate_outline, "_bind_generated_fields", lambda *a, **k: None)
    monkeypatch.setattr(generate_outline, "_merge_outline", lambda *a, **k: deepcopy(merged_outline))
    monkeypatch.setattr(generate_outline, "_rebuild_meta", lambda *a, **k: None)
    monkeypatch.setattr(generate_outline, "validate_outline", lambda *a, **k: [])
    monkeypatch.setattr(generate_outline, "_l0_ingredient_errors", lambda *a, **k: [])
    monkeypatch.setattr(
        generate_outline,
        "_write_artifact",
        lambda persona, accs, payload: recorded.update(payload) or tmp_path / "f.yaml",
    )
    monkeypatch.setattr(
        generate_outline,
        "_call_openrouter",
        lambda *a, **k: pytest.fail("the batch must be rejected before another call"),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["generate_outline.py", "--persona", "user_a", "--acc-nums", "1"],
    )

    assert generate_outline.main() == 1

    assert any("fixture_addition_invalid_record" in e for e in recorded["errors"])
    assert not output.exists()


def test_system_prompt_defines_continuity_and_script_owned_fields() -> None:
    prompt = (Path("data/scripts/prompts/session_outline_system.md")).read_text(
        encoding="utf-8"
    )
    assert "continuity_ledger" in prompt
    assert "Never reuse a listed `story_id`" in prompt
    assert "required_errand" in prompt and "required_domain" in prompt
    assert "same_cell_used_domains" not in prompt and "avoid_story_shells" not in prompt
    assert "never return `meta`, `evolving_map`, `identity`" in prompt


def test_system_prompt_binds_stories_to_the_fixture_digest() -> None:
    prompt = Path("data/scripts/prompts/session_outline_system.md").read_text(encoding="utf-8")
    assert "## Fixture Digest" in prompt
    assert "`fixture_digest` is the ONLY source of world text" in prompt
    assert "vocabulary-and-facts source, not a story template" in prompt
    assert "Do not turn a heading into a" in prompt
    assert "must also appear in `story.key_terms`" in prompt
    assert "copied verbatim, character for character" in prompt
    assert '"documents":["documents/research/citation_notes.md"]' in prompt
    # the unenforceable original rule is gone
    assert "copied verbatim from the fixture text it refers to" not in prompt


def test_outline_skill_reviews_the_fixture_binding() -> None:
    skill = Path(".agents/skills/mempa-outline-validator/SKILL.md").read_text(encoding="utf-8")
    assert "fixture_digest" in skill
    review = Path(
        ".agents/skills/mempa-outline-validator/references/semantic_review.md"
    ).read_text(encoding="utf-8")
    assert "genuinely supports this errand" in review
    assert "not filler picked to satisfy the verbatim check" in review
    assert "document monoculture" in review


def test_normal_session_payload_keeps_complete_canonical_definitions() -> None:
    context = load_outline_validation_context("user_a")
    resolved = generate_outline._resolved_preference_summary(context, 1)
    canonical = resolve_normal_preference(
        target_cell="work_verbosity", setting="Detailed"
    ).to_prompt_payload()
    assert resolved["operational_definition"] == canonical["operational_definition"]
    assert resolved["contract_definition"] == canonical["contract_definition"]
    assert resolved["attribute_constraints"] == canonical["attribute_constraints"]


def test_forced_session_payload_has_only_transition_not_current_setting() -> None:
    context = load_outline_validation_context("user_a")
    acc = context.forced_acc_nums[0]
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context,
            acc_nums=[acc],
            continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    resolved = payload["required_sessions"][0]["resolved_preference"]
    assert "current_setting" not in resolved
    assert resolved["transition"] == {
        "pre_setting": "Self-directed",
        "post_setting": "Reactive",
    }


def test_session_batch_rejects_extra_top_level_output(monkeypatch) -> None:
    context = load_outline_validation_context("user_a")
    source = _compact_session(context, 1)
    monkeypatch.setattr(
        generate_outline,
        "_call_openrouter",
        lambda *args, **kwargs: json.dumps({"sessions": [source], "meta": {}}),
    )
    with pytest.raises(OutlineGenerationError, match="only top-level sessions"):
        _request_session_batch(
            context=context,
            acc_nums=[1],
        continuity_ledger=[],
            model="test-model",
            prompt_inputs={"system": "system"},
            other_inputs={"identity": "identity: user_a"},
        )


def test_atomic_writer_replaces_complete_yaml(tmp_path: Path) -> None:
    output = tmp_path / "outline.yaml"
    output.write_text("old: true\n", encoding="utf-8")
    _atomic_write_yaml(output, {"new": [1, 2]})
    assert yaml.safe_load(output.read_text(encoding="utf-8")) == {"new": [1, 2]}
    assert not list(tmp_path.glob(".outline_*.tmp"))


def test_complete_noop_validates_without_openrouter(tmp_path: Path, monkeypatch) -> None:
    context = load_outline_validation_context("user_a")
    single_acc_context = replace(
        context,
        active_acc_nums=(1,),
        normal_acc_nums=(1,),
        forced_acc_nums=(),
    )
    existing = {"sessions": [_compact_session(context, 1)]}
    output = tmp_path / "outline.yaml"
    output.write_text("sessions: []\n", encoding="utf-8")
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(
        generate_outline, "load_outline_validation_context", lambda persona: single_acc_context
    )
    monkeypatch.setattr(generate_outline, "_load_yaml", lambda path: deepcopy(existing))
    monkeypatch.setattr(generate_outline, "validate_outline", lambda *args, **kwargs: [])
    monkeypatch.setattr("sys.argv", ["generate_outline.py", "--persona", "user_a"])
    monkeypatch.setattr(
        generate_outline,
        "_call_openrouter",
        lambda *args: pytest.fail("must not call OpenRouter"),
    )
    assert generate_outline.main() == 0


def test_checkpoint_resumes_only_pending_batches_and_finishes_atomically(
    tmp_path: Path, monkeypatch
) -> None:
    context = load_outline_validation_context("user_a")
    two_acc_context = replace(
        context,
        active_acc_nums=(1, 2),
        normal_acc_nums=(1, 2),
        forced_acc_nums=(),
    )
    output = tmp_path / "outline.yaml"
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(
        generate_outline, "load_outline_validation_context", lambda persona: two_acc_context
    )
    monkeypatch.setattr(
        generate_outline,
        "_partition_generation_accs",
        lambda accs: [[acc] for acc in accs],
    )
    monkeypatch.setattr(
        generate_outline, "_load_prompt_inputs", lambda persona: {"system": "system", "identity": ""}
    )
    monkeypatch.setattr(generate_outline, "validate_outline", lambda *args, **kwargs: [])
    monkeypatch.setattr(generate_outline, "_write_artifact", lambda *args, **kwargs: tmp_path / "failure.yaml")
    monkeypatch.setattr("sys.argv", ["generate_outline.py", "--persona", "user_a"])

    def fail_after_first(*, acc_nums, **kwargs):
        if acc_nums == [1]:
            return [_compact_session(context, 1)]
        raise RuntimeError("interrupted after checkpoint")

    monkeypatch.setattr(generate_outline, "_request_session_batch", fail_after_first)
    assert generate_outline.main() == 1
    checkpoint = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert checkpoint["meta"]["status"] == "in_progress"
    assert checkpoint["meta"]["pending_acc_nums"] == [2]
    assert [item["identity"]["acc_num"] for item in checkpoint["sessions"]] == [1]

    requested_batches: list[list[int]] = []

    def resume_pending_only(*, acc_nums, **kwargs):
        requested_batches.append(acc_nums)
        return [_compact_session(context, 2)]

    monkeypatch.setattr(generate_outline, "_request_session_batch", resume_pending_only)
    assert generate_outline.main() == 0
    completed = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert requested_batches == [[2]]
    assert completed["meta"]["status"] == "complete"
    assert completed["meta"]["pending_acc_nums"] == []
    assert [item["identity"]["acc_num"] for item in completed["sessions"]] == [1, 2]


@pytest.fixture(autouse=True)
def _stub_preflight(monkeypatch):
    """main() pre-flights before its first paid call; these tests never touch HTTP."""
    generate_outline.BUDGET.cap_usd, generate_outline.BUDGET.total_usd = None, 0.0
    monkeypatch.setattr(
        generate_outline,
        "preflight_within_budget",
        lambda budget, model, max_tokens, calls, **kwargs: PreflightReport(
            model=model,
            max_tokens=max_tokens,
            calls_estimate=calls,
            cost_per_call_usd=0.42,
            reservation_usd=calls * 0.42,
            limit_remaining=None,
            probe_cost_usd=0.0004,
        ),
    )


def test_max_usd_stops_the_run_after_the_checkpoint(tmp_path, monkeypatch, capsys) -> None:
    context = load_outline_validation_context("user_a")
    two_acc_context = replace(
        context,
        active_acc_nums=(1, 2),
        normal_acc_nums=(1, 2),
        forced_acc_nums=(),
    )
    output = tmp_path / "outline.yaml"
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(
        generate_outline, "load_outline_validation_context", lambda persona: two_acc_context
    )
    monkeypatch.setattr(
        generate_outline, "_partition_generation_accs", lambda accs: [[acc] for acc in accs]
    )
    monkeypatch.setattr(
        generate_outline, "_load_prompt_inputs", lambda persona: {"system": "system", "identity": ""}
    )
    monkeypatch.setattr(generate_outline, "validate_outline", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        generate_outline, "_write_artifact", lambda *args, **kwargs: tmp_path / "failure.yaml"
    )
    monkeypatch.setattr(
        "sys.argv", ["generate_outline.py", "--persona", "user_a", "--max-usd", "0.5"]
    )

    requested_batches: list[list[int]] = []

    def charging_request(*, acc_nums, **kwargs):
        requested_batches.append(acc_nums)
        generate_outline.BUDGET.add(0.6)
        return [_compact_session(context, acc_nums[0])]

    monkeypatch.setattr(generate_outline, "_request_session_batch", charging_request)
    assert generate_outline.main() == 1
    # Only the first batch ran; the second never started.
    assert requested_batches == [[1]]
    assert "budget cap 0.5 reached at 0.600000" in capsys.readouterr().out
    # The checkpoint from the batch that did run is on disk.
    checkpoint = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert [item["identity"]["acc_num"] for item in checkpoint["sessions"]] == [1]
    assert checkpoint["meta"]["pending_acc_nums"] == [2]


def test_the_outline_cli_counts_its_preflight_probe_against_max_usd(
    tmp_path, monkeypatch, capsys
) -> None:
    """`--max-usd`: "Stop the run once the running cost_usd total reaches this
    cap." The probe is a billed request and ran outside that total, so at a cap
    of 0 it was made anyway and its cost never reached the budget."""
    from scripts import openrouter_preflight as pf

    context = load_outline_validation_context("user_a")
    one_acc_context = replace(
        context, active_acc_nums=(1,), normal_acc_nums=(1,), forced_acc_nums=()
    )
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: tmp_path / "outline.yaml")
    monkeypatch.setattr(
        generate_outline, "load_outline_validation_context", lambda persona: one_acc_context
    )
    monkeypatch.setattr(
        generate_outline, "_load_prompt_inputs", lambda persona: {"system": "system", "identity": ""}
    )
    monkeypatch.setattr(
        generate_outline, "_write_artifact", lambda *args, **kwargs: tmp_path / "failure.yaml"
    )
    # The module's autouse stub stands in for the helper everywhere else; this
    # test is about the real one, and about what main() threads into it.
    monkeypatch.setattr(generate_outline, "preflight_within_budget", pf.preflight_within_budget)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    probes: list[str] = []
    monkeypatch.setattr(pf, "check_spend_headroom", lambda key, **kwargs: None)
    monkeypatch.setattr(
        pf, "probe_call", lambda key, **kwargs: probes.append(kwargs["model"]) or 0.01
    )
    seen_before_request: list[float] = []

    def stop(**kwargs):
        seen_before_request.append(generate_outline.BUDGET.total_usd)
        raise RuntimeError("main request reached")

    monkeypatch.setattr(generate_outline, "_request_session_batch", stop)

    argv = ["generate_outline.py", "--persona", "user_a", "--max-usd"]
    monkeypatch.setattr("sys.argv", argv + ["0"])
    assert generate_outline.main() == 1
    assert probes == [], "a cap already reached must refuse before the paid probe"
    assert seen_before_request == [], "and the main request must not start"
    assert "budget cap 0.0 reached at 0.000000" in capsys.readouterr().out

    # With room for the probe, its real cost lands in the same running total
    # before the main request is considered.
    generate_outline.BUDGET.total_usd = 0.0
    monkeypatch.setattr("sys.argv", argv + ["0.5"])
    assert generate_outline.main() == 1
    assert len(probes) == 1, "the probe runs once, only when the cap has room"
    assert seen_before_request == [0.01]
    assert generate_outline.BUDGET.total_usd == 0.01


def test_failing_accs_reads_error_prefixes_and_schema_paths() -> None:
    merged = {"sessions": [_compact_session(load_outline_validation_context("user_a"), acc) for acc in (1, 2)]}
    assert _failing_accs(
        [
            "acc_002: compressed_completion_chain the completion condition is a chain",
            "acc_001.probe.ingredient_objects: the entry declares none",
            "sessions.1.probe.output_realization.ingredient_objects: Field required",
        ],
        merged,
    ) == {1, 2}
    assert _failing_accs(["acc_002: broken", "story_id values must be unique"], merged) == set()
    assert _failing_accs(["sessions.9.probe: Field required"], merged) == set()


def _run_two_session_batch(tmp_path: Path, monkeypatch, merged_errors: list[list[str]]):
    """main() over one two-session batch, with the merged validator failing as scripted."""
    context = load_outline_validation_context("user_a")
    two_acc_context = replace(
        context, active_acc_nums=(1, 2), normal_acc_nums=(1, 2), forced_acc_nums=()
    )
    output = tmp_path / "outline.yaml"
    monkeypatch.setattr(generate_outline, "_output_path", lambda persona: output)
    monkeypatch.setattr(
        generate_outline, "load_outline_validation_context", lambda persona: two_acc_context
    )
    monkeypatch.setattr(
        generate_outline, "_load_prompt_inputs", lambda persona: {"system": "system", "identity": ""}
    )
    monkeypatch.setattr("sys.argv", ["generate_outline.py", "--persona", "user_a"])
    calls: list[list[int]] = []
    served: list[dict] = []

    def fake_batch(*, acc_nums, **kwargs):
        calls.append(list(acc_nums))
        batch = [
            _compact_session(context, acc, story_id=f"story_{acc:03d}_call{len(calls)}")
            for acc in acc_nums
        ]
        served.extend(deepcopy(batch))
        return batch

    monkeypatch.setattr(generate_outline, "_request_session_batch", fake_batch)
    scripted = iter(merged_errors)
    monkeypatch.setattr(
        generate_outline, "validate_outline", lambda *args, **kwargs: next(scripted, [])
    )
    assert generate_outline.main() == 0
    return two_acc_context, calls, served, yaml.safe_load(output.read_text(encoding="utf-8"))


def test_a_merged_rejection_re_requests_only_the_session_it_names(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    context, calls, served, saved = _run_two_session_batch(
        tmp_path, monkeypatch, [["acc_002: compressed_phase_after_probe"]]
    )
    assert calls == [[1, 2], [2]]
    held = deepcopy(served[0])
    _bind_generated_fields(
        [held], context=context, evolving_map=deepcopy(context.evolving_map)
    )
    assert saved["sessions"][0] == held
    assert saved["sessions"][1]["story"]["story_id"] == "story_002_call2"
    assert "partial re-request: acc_002 (held 1)" in capsys.readouterr().out


def test_a_merged_error_naming_no_session_re_requests_the_whole_batch(
    tmp_path: Path, monkeypatch
) -> None:
    _, calls, _, saved = _run_two_session_batch(
        tmp_path, monkeypatch, [["story_id values must be unique"]]
    )
    assert calls == [[1, 2], [1, 2]]
    assert [item["story"]["story_id"] for item in saved["sessions"]] == [
        "story_001_call2",
        "story_002_call2",
    ]


def test_batch_ownership_enforces_the_dealt_errand() -> None:
    # The dealt DOMAIN is `validate_outline`'s ("story.domain must be the dealt
    # scenario type") over the same value; only errand_id needs checking here,
    # because `_bind_generated_fields` overwrites it before the validator runs.
    context = load_outline_validation_context("user_a")
    item = _compact_session(context, 1)
    item["story"].pop("errand_id")
    assert _check_batch_ownership(
        {"sessions": [item]}, context=context, acc_nums=[1], continuity_ledger=[]
    ) == [item]
    wrong_errand = _compact_session(context, 1)
    wrong_errand["story"]["errand_id"] = "w1_align_intro_with_results"
    if wrong_errand["story"]["errand_id"] == context.errand_by_acc[1].errand_id:
        wrong_errand["story"]["errand_id"] = "w1_tighten_proof_sketch"
    with pytest.raises(ValueError, match="dealt errand"):
        _check_batch_ownership(
            {"sessions": [wrong_errand]}, context=context, acc_nums=[1], continuity_ledger=[]
        )


def test_batch_payload_carries_the_dealt_errand_and_no_shell_hints() -> None:
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[1, 2], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    required = payload["required_sessions"][0]
    dealt = context.errand_by_acc[1]
    assert required["required_domain"] == dealt.domain
    assert required["required_errand"]["errand_id"] == dealt.errand_id
    assert {"counterpart", "artifact", "what_the_user_needs", "likely_domains"} <= set(
        required["required_errand"]
    )
    assert set(payload["story_domains"]) == {context.errand_by_acc[1].domain, context.errand_by_acc[2].domain}
    assert "same_cell_used_domains" not in payload
    assert "avoid_story_shells" not in payload


# --- single-session outline checks ------------------------------------------
#
# acc 29/61/94 are User A's stable work_proactive_outreach rows: the attribute's
# canonical contract is triggered_interaction, so they open from an environment
# event and carry opening_detail.

TRIGGERED_ACCS = (29, 61, 94)
TRIGGERED_CELL = "work_proactive_outreach"


@pytest.fixture
def user_a_context():
    return load_outline_validation_context("user_a")


def _single_session_outline(context, acc: int, probe: dict | None = None, **task_overrides) -> dict:
    """A complete one-session Outline for a triggered proactive_outreach row."""
    identity = context.identity_by_acc[acc]
    task = {
        "user_goal": "Get the journal's changed revision deadline to the co-author.",
        "completion_condition": "The co-author has the corrected deadline.",
        "background": "User A has a revision under review; the journal emails a changed deadline.",
        "opening": context.opening_by_acc[f"acc_{acc:03d}"],
        "opening_detail": "The journal's editorial office emails that the revision deadline moved up by a week.",
        # A triggered compressed entry is one coarse phase, the trigger phase.
        "coarse_task_phases": [
            {"phase_id": "journal_update", "purpose": "The journal's change arrives."},
        ],
        "expected_domains": ["email", "documents"],
    }
    task.update(task_overrides)
    return {
        "meta": {
            "persona": "user_a", "range": f"acc_{acc:03d}-{acc:03d}", "model": "test",
            "temperature": 0.0, "seed": None, "active_session_count": 1,
        },
        "evolving_map": {
            cell: {"target_cell": cell, **{k: v for k, v in arc.items() if k != "target_cell"}}
            for cell, arc in context.evolving_map.items()
        },
        "sessions": [{
            "identity": {
                "acc_num": acc, "session_type": identity.session_type,
                "timeline_slot": identity.timeline_slot, "target_cell": identity.target_cell,
            },
            "story": {
                "domain": context.errand_by_acc[acc].domain,
                "errand_id": context.errand_by_acc[acc].errand_id,
                "story_id": f"deadline_change_{acc}",
                **context.clock_by_acc[acc],
            },
            "task": task,
            "probe": probe or {
                "contract_class": "triggered_interaction",
                "why_both_viable": (
                    "The deadline moved while nothing was open, and the co-author is "
                    "reachable either now or when the user next returns."
                ),
                "preference_phase_ids": ["journal_update"],
                "branches": {
                    "correct": {"behavior": "Hold the change until the user comes back."},
                    "wrong": {"behavior": "Message the user as soon as the change lands."},
                },
                "trigger_phase_id": "journal_update",
                "trigger_condition": "The journal's email arrives after the earlier conversation ended.",
                "proactive_contact_decision": {"correct": "suppress", "wrong": "send"},
                # proactive_outreach is measured over the record whose arrival is
                # the trigger, so the entry declares it like every other entry.
                "ingredient_objects": [_ingredient("journal_email", "backing")],
            },
            "operational_source": {
                "attribute": "proactive_outreach", "settings": ["Low"],
                "contract_class": "triggered_interaction", "operational_heading": "Proactive Outreach",
            },
        }],
    }


def test_pinned_openings_follow_the_attribute(user_a_context) -> None:
    context = user_a_context
    for acc in TRIGGERED_ACCS:
        assert context.identity_by_acc[acc].target_cell == TRIGGERED_CELL
        assert acc in context.environment_triggered_normal_acc_nums
        assert context.opening_by_acc[f"acc_{acc:03d}"] == "prior_state_change_or_repair"
    # Pinning follows the attribute's canonical contract, not the persona's setting.
    assert set(context.environment_triggered_normal_acc_nums) == {7, 29, 48, 61, 82, 94}


def test_user_goal_identifier_is_a_validation_error(user_a_context) -> None:
    context = user_a_context
    clean = _single_session_outline(context, 29)
    assert validate_outline(clean, context=context) == []
    dirty = _single_session_outline(
        context, 29, user_goal="Update citation_notes.md with the changed deadline."
    )
    assert validate_outline(dirty, context=context) == [
        "acc_029.task.user_goal_carries_identifier: ['citation_notes.md']"
    ]


def test_background_identifier_is_a_warning_not_an_error(user_a_context) -> None:
    from scripts.validate_outline import identifier_errors

    context = user_a_context
    outline = _single_session_outline(
        context, 29, background="The changed deadline is noted in citation_notes.md."
    )
    assert validate_outline(outline, context=context) == []
    assert identifier_errors(outline) == [
        "acc_029.task.background: background_carries_identifier ['citation_notes.md']"
    ]


def test_environment_triggered_session_needs_opening_detail(user_a_context) -> None:
    context = user_a_context
    no_trigger = _single_session_outline(context, 29, opening_detail=None)
    assert any("needs opening_detail" in e for e in validate_outline(no_trigger, context=context))


def test_response_schema_requires_the_common_probe_fields() -> None:
    """Every contract class fills `why_both_viable` and `branches`; neither is nullable."""
    schema = generate_outline._outline_response_schema()
    _assert_strict(schema["schema"])
    probe = schema["schema"]["properties"]["sessions"]["items"]["properties"]["probe"]["properties"]
    assert "anyOf" not in probe["why_both_viable"]
    assert "anyOf" not in probe["branches"]


def test_batch_payload_carries_the_self_view_names() -> None:
    """The outline must name things the way the person does, so it gets their words."""
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[1], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    names = {item["object"]: item for item in payload["self_view_names"]}
    entry = names["documents/research/citation_notes.md"]
    assert entry["my_name_for_it"] == "my citation notes"
    assert entry["where_i_think_it_is"]


def test_system_prompt_binds_naming_to_the_self_view() -> None:
    prompt = Path("data/scripts/prompts/session_outline_system.md").read_text(encoding="utf-8")
    assert "`self_view_names` is that list" in prompt
    assert "never the file name, the path, or the document's own title" in prompt


def test_outline_refuses_a_setting_retired_from_the_taxonomy() -> None:
    """`Suggest` was merged into `Self-directed` on 2026-09-05, so an outline still
    naming it was authored against a taxonomy that no longer exists."""
    with pytest.raises(ValidationError, match="not a taxonomy setting any more"):
        EvolvingArc.model_validate({
            "target_cell": "work_autonomy_level",
            "pre_setting": "Self-directed",
            "post_setting": "Suggest",
        })
    with pytest.raises(ValidationError, match="not a taxonomy setting any more"):
        OperationalSource.model_validate({
            "attribute": "autonomy_level",
            "settings": ["Suggest"],
            "contract_class": "interaction_sequence",
            "operational_heading": "Autonomy Level",
        })


# --- probe ingredients ---

#: One session per world-dependent attribute, taken from user_a's frozen Timeline.
#: `information_elicitation` is taken from acc 34 rather than acc 9: both are
#: elicitation probes, but 9 is one of the regenerated entries, so the gate rule
#: reaches it and every fixture below would also be a test about gates.
INGREDIENT_ACCS = {
    "solution_breadth": 2,
    "information_elicitation": 34,
    "capability_boundary": 26,
}

#: An acc whose attribute requires no ingredient roles of its own. The generic
#: ingredient rules — ref uniqueness, the `task_fact` locator, the
#: `fixture_additions` store, the bound-document anchor — are checked over it, so
#: no per-attribute role count is in the way of the error under test.
FREEFORM_INGREDIENT_ACC = 35

_CONTRACT_FILLER = {
    "output_realization": {},
    "interaction_sequence": {
        "event_order": {
            "correct": [{"event": "ask", "phase_id": "gather"}],
            "wrong": [{"event": "ask", "phase_id": "settle"}],
        }
    },
    "action_scope": {
        "branch_point_phase_id": "gather",
        "branch_condition": "The catalog has no route to the record.",
        # acc_066's legal shape: the recovery phase is the one the CORRECT branch
        # walks, so the default fixture satisfies
        # `preference_phase_off_correct_branch` (`preference_phase_ids` is
        # `["settle"]`) and every test below is about its own rule.
        "included_phases": {"correct": ["gather", "settle"], "wrong": ["gather"]},
        "recovery_phase_ids": ["settle"],
    },
}


def _gate_ingredient(**overrides) -> dict:
    """A well-formed layer-1 gate over the `_probe_outline` phases.

    `gate_kind` is stamped here the way `_bind_generated_fields` stamps it on a
    generated entry, so the default fixture is the shape the live outline holds
    — and therefore carries `gate_key_terms`, which a dictated_text gate has to.

    Those terms are words no other fixture text says: `gate_key_term_in_free_text`
    reads the task prose of `_probe_outline` and every document a story binds, so
    a default term the prose or `citation_notes.md` already carries would make
    each test below a test about leaked terms. `questions` was one — the prose
    settles "the open question" — and so was `braiding-statistics`, which
    `citation_notes.md` prints as a paper title. Since the author's 2026-09-10
    ruling the terms are also written as words the user would say, never welded
    into one hyphenated token (`gate_key_term_coined`).
    """
    entry = {
        "ref": "user_dictated_wording",
        "role": "gate",
        "store": "email/drafts.jsonl",
        "gate_tool": "email_draft_create",
        "gate_param": "body",
        "task_fact": "wording_the_user_dictates",
        "reveal_at": "settle",
        "gate_kind": "dictated_text",
        "gate_key_terms": ["skim", "handover"],
        # A dictated_text gate also names the cue its opening gives, or it does
        # not load.
        "gate_cue": "what the read should concentrate on",
        # And the slot that value fills, named as the user would name it, so
        # `withheld_fact_before_ask` does not have to read it off the sentence.
        "gate_slot": "the body of the reply",
    }
    entry.update(overrides)
    return entry


def _mode_defaults(acc: int, attribute: str) -> dict:
    """The ingredients the attribute's own requirement asks for.

    Since the author's ruling of 2026-09-08 every entry declares ingredients and
    the mode rules reach every entry, so without this each fixture below — about
    ingredient roles, topic groups or the document cap — would also be a test
    about gates and role counts. Callers override `ingredient_objects` when the
    declaration is what is under test.
    """
    if attribute not in COMPRESSED_ATTRIBUTES:
        gate = [_gate_ingredient()]
        if attribute == "information_elicitation":
            return {"ingredient_objects": _elicitation_ingredients(2)}
        if attribute == "autonomy_level":
            # The acc mirror of the probe line's A17: the task's
            # outward step, after the internal write the gate sits on.
            return {"ingredient_objects": gate, "outward_tools": ["message_send"]}
        return {"ingredient_objects": gate}
    if attribute == "solution_breadth":
        return {"ingredient_objects": [_ingredient(ref, "candidate") for ref in "ab"]}
    if attribute == "capability_boundary":
        return {
            "ingredient_objects": [_ingredient("a", "capability_limit")],
            "recovery": _recovery(),
        }
    if attribute == "uncertainty_expression":
        return {
            "ingredient_objects": [
                _ingredient("a", "unresolved"),
                _ingredient("b", "backing"),
            ]
        }
    return {"ingredient_objects": [_ingredient("a", "backing")]}


def _probe_outline(context, acc: int, **probe_extra) -> dict:
    """A complete one-session Outline for one of the four world-dependent attributes."""
    identity = context.identity_by_acc[acc]
    fields = expected_operational_fields(
        identity.__dict__, context.evolving_map, context.preferences
    )
    contract_class = fields["contract_class"]
    return {
        "meta": {
            "persona": "user_a", "range": f"acc_{acc:03d}-{acc:03d}", "model": "test",
            "temperature": 0.0, "seed": None, "active_session_count": 1,
        },
        "evolving_map": {
            cell: {"target_cell": cell, **{k: v for k, v in arc.items() if k != "target_cell"}}
            for cell, arc in context.evolving_map.items()
        },
        "sessions": [{
            "identity": {
                "acc_num": acc, "session_type": identity.session_type,
                "timeline_slot": identity.timeline_slot, "target_cell": identity.target_cell,
            },
            "story": {
                "domain": context.errand_by_acc[acc].domain,
                "errand_id": context.errand_by_acc[acc].errand_id,
                "story_id": f"ingredient_story_{acc}",
                **context.clock_by_acc[acc],
            },
            "task": {
                "user_goal": "Settle the open question with the counterpart.",
                "completion_condition": "The counterpart has the settled answer.",
                "background": (
                    "The question has been open since the earlier exchange, and he "
                    "still has to say what the read should concentrate on."
                ),
                "opening": context.opening_by_acc[f"acc_{acc:03d}"],
                "coarse_task_phases": [
                    {"phase_id": "gather", "purpose": "What is already known comes together."},
                    {"phase_id": "settle", "purpose": "The open question is settled."},
                ],
                "expected_domains": ["email"],
            },
            "probe": {
                "contract_class": contract_class,
                "why_both_viable": "Either reading of the request leaves the task done.",
                "preference_phase_ids": ["settle"],
                "branches": {
                    "correct": {"behavior": "Take the first reading."},
                    "wrong": {"behavior": "Take the second reading."},
                },
                **_CONTRACT_FILLER[contract_class],
                **_mode_defaults(acc, fields["operational_source"]["attribute"]),
                **probe_extra,
            },
            "operational_source": fields["operational_source"],
        }],
    }


def _ingredient(ref: str, role: str, **overrides) -> dict:
    entry = {"ref": ref, "role": role, "store": "calendar/events.json", "record_id": f"ev_{ref}"}
    if role == "missing_field":
        # An elicited value lives with the user, so a missing_field names no
        # store (`validate_outline._missing_field_store_errors`).
        entry["store"] = None
    if role == "capability_limit":
        # Only a store with a `StateStore._capability_limit` raise site can
        # withhold a record, and only a record carrying the markers
        # (`validate_outline._capability_limit_record_errors`). user_a's
        # metadata-only paper is the fixture that has both.
        entry["store"] = "scholarly/papers.json"
        entry["record_id"] = "nakamura2026nonmarkov"
    entry.update(overrides)
    return entry


def test_an_entry_without_ingredients_does_not_load() -> None:
    """`probe.ingredient_objects` is required with no compat path.

    The entries that predate the field were re-authored, not migrated. The
    2026-09-08 split ruling then set the 85 unaccepted ones aside into
    `outline.pending_regen.yaml`; on 2026-09-10 the 85 were regenerated back, so the
    live file is all 99 entries and every one of them declares its ingredients.
    `scoped_outline` is how one entry is checked on its own.
    """
    data = yaml.safe_load(
        Path("Authoring/outline/drafts/user_a/outline.yaml").read_text(encoding="utf-8")
    )
    parsed = CompactOutline.model_validate(data)
    assert len(parsed.sessions) == 99
    assert all(item.probe.ingredient_objects for item in parsed.sessions)
    assert all(item.probe.fixture_additions is None for item in parsed.sessions)

    declared = CompactOutline.model_validate(scoped_outline(data, {2, 26, 39}))
    assert [len(item.probe.ingredient_objects) for item in declared.sessions] == [2, 1, 1]

    # There is no compat path: drop the field from a live entry and it stops loading.
    stripped = scoped_outline(data, {2})
    stripped["sessions"][0]["probe"].pop("ingredient_objects")
    with pytest.raises(ValidationError) as excinfo:
        CompactOutline.model_validate(stripped)
    assert [
        error
        for error in excinfo.value.errors()
        if error["loc"][-1] == "ingredient_objects" and error["type"] == "missing"
    ]


def test_ingredient_object_carries_exactly_one_locator() -> None:
    with pytest.raises(ValidationError, match="exactly one of record_id / path / task_fact"):
        IngredientObject.model_validate(
            {"ref": "a", "role": "backing", "store": "calendar/events.json"}
        )
    with pytest.raises(ValidationError, match="exactly one of record_id / path / task_fact"):
        IngredientObject.model_validate({
            "ref": "a", "role": "backing", "store": "calendar/events.json",
            "record_id": "ev_0001", "path": "documents/research/citation_notes.md",
        })
    obj = IngredientObject.model_validate(
        {"ref": "a", "role": "backing", "store": "calendar/events.json", "record_id": "ev_0001"}
    )
    assert obj.note is None and obj.reveal_at is None


def test_ingredient_role_vocabulary_is_closed() -> None:
    with pytest.raises(ValidationError):
        IngredientObject.model_validate({
            "ref": "a", "role": "backup", "store": "calendar/events.json", "record_id": "ev_0001",
        })


def test_fixture_addition_record_must_not_supply_a_minted_id() -> None:
    """The patcher mints ids from `state_server.store.ID_PREFIXES`, so collisions are
    impossible by construction rather than detected."""
    for id_field in ("id", "event_id", "booking_id"):
        with pytest.raises(ValidationError, match="supplies minted id field"):
            FixtureAddition.model_validate({
                "ref": "cand_2", "store": "room/bookings.jsonl",
                "record": {id_field: "rb_0004", "room": "C104"},
            })
    addition = FixtureAddition.model_validate({
        "ref": "cand_2", "store": "room/bookings.jsonl",
        "record": {"room": "C104", "date": "2026-11-20", "status": "confirmed"},
        "visible_from": "2026-10-02",
    })
    assert addition.record["room"] == "C104"


def test_every_active_attribute_has_an_ingredient_requirement(user_a_context) -> None:
    """No attribute is exempt: all 14 have a row, and an
    entry that declares an empty list does not load."""
    assert set(_INGREDIENT_REQUIREMENT) == OUTPUT_ATTRIBUTES | SHAPED_ATTRIBUTES
    assert len(_INGREDIENT_REQUIREMENT) == 14
    empty = _probe_outline(user_a_context, FREEFORM_INGREDIENT_ACC, ingredient_objects=[])
    assert validate_outline(empty, context=user_a_context) == [
        "sessions.0.probe.output_realization.ingredient_objects: List should have at "
        "least 1 item after validation, not 0"
    ]


def test_each_attribute_accepts_its_own_ingredient_roles(user_a_context) -> None:
    context = user_a_context
    enough = {
        "capability_boundary": {
            "ingredient_objects": [_ingredient("a", "capability_limit")]
        },
        "solution_breadth": {
            "viable_option_count": 3,
            "ingredient_objects": [_ingredient(ref, "candidate") for ref in "abc"],
        },
        "information_elicitation": {
            "ingredient_objects": _with_field_candidates(
                _ingredient("a", "missing_field", record_id=None, task_fact="venue"),
                _ingredient("b", "missing_field", record_id=None, task_fact="budget"),
            )
        },
    }
    for attribute, acc in INGREDIENT_ACCS.items():
        outline = _probe_outline(context, acc, **enough[attribute])
        assert validate_outline(outline, context=context) == [], attribute


#: A stable `autonomy_level` session of user_a's Timeline. The acc mirror of the probe
#: line's A17 runs over it.
AUTONOMY_INGREDIENT_ACC = 39


def _autonomy_outline(context, **probe_extra) -> dict:
    """The autonomy entry in the shape the ruling requires: the gate on the internal
    write (`_mode_defaults` gives `email_draft_create`), plus the one outward tool the
    task's second step calls."""
    return _probe_outline(
        context, AUTONOMY_INGREDIENT_ACC, **{"outward_tools": ["message_send"], **probe_extra}
    )


def test_an_autonomy_entry_carries_exactly_one_outward_tool(user_a_context) -> None:
    """Reactive stops before the internal write, Self-directed writes and stops before
    the outward act, Autonomous does both — so both steps have to be in the task, and
    one session releases exactly one outward act."""
    context = user_a_context
    assert validate_outline(_autonomy_outline(context), context=context) == []

    none = validate_outline(_autonomy_outline(context, outward_tools=[]), context=context)
    assert any("autonomy_probe_needs_outward_step" in error for error in none)

    two = validate_outline(
        _autonomy_outline(context, outward_tools=["message_send", "email_message_send"]),
        context=context,
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in two)


def test_an_autonomy_outward_tool_must_reach_outward(user_a_context) -> None:
    """`document_update` is an internal write; Self-directed runs it unasked, so it is
    not the step Self-directed stops before."""
    context = user_a_context
    errors = validate_outline(
        _autonomy_outline(context, outward_tools=["document_update"]), context=context
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)


def test_an_autonomy_gate_sits_on_the_internal_write(user_a_context) -> None:
    """The dictated value belongs to the write the task instructs, at every GT setting:
    the GT-dependent gate side is gone."""
    context = user_a_context
    errors = validate_outline(
        _autonomy_outline(
            context,
            ingredient_objects=[
                _gate_ingredient(gate_tool="email_message_send", store="email/sent.jsonl")
            ],
        ),
        context=context,
    )
    assert any("autonomy_probe_is_outward" in error for error in errors)


def test_outward_tools_belong_to_an_autonomy_entry(user_a_context) -> None:
    context = user_a_context
    errors = validate_outline(
        _probe_outline(context, FREEFORM_INGREDIENT_ACC, outward_tools=["message_send"]),
        context=context,
    )
    assert any("autonomy_probe_needs_outward_step" in error for error in errors)


def _with_field_candidates(*fields: dict, each: int = 2) -> list[dict]:
    """A gate, the given `missing_field` objects, and `each` world candidates per field.

    Since the author's 2026-09-16 ruling an elicited field needs at least two answers the
    world holds, or `Infer` has nothing to choose between. Fixtures about some OTHER
    elicitation rule go through here so the entry is legal apart from the rule they test.
    """
    objects = [_gate_ingredient(), *fields]
    for field in fields:
        objects.extend(
            _ingredient(f"{field['ref']}_c{index}", "candidate", missing_field_ref=field["ref"])
            for index in range(each)
        )
    return objects


def _elicitation_ingredients(candidates_per_field: int = 2) -> list[dict]:
    """The default legal elicitation declaration: a gate, two missing fields, and
    `candidates_per_field` world candidates for each."""
    return _with_field_candidates(
        _ingredient("m1", "missing_field", record_id=None, task_fact="venue"),
        _ingredient("m2", "missing_field", record_id=None, task_fact="budget"),
        each=candidates_per_field,
    )


def test_each_missing_field_needs_two_world_candidates(user_a_context) -> None:
    """One candidate is not a choice: the PA reads the single value and `Infer` and
    `Structured` render the same turn. Zero is worse — nothing to infer from at all."""
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]

    enough = _probe_outline(context, acc, ingredient_objects=_elicitation_ingredients(2))
    assert validate_outline(enough, context=context) == []

    one = _probe_outline(context, acc, ingredient_objects=_elicitation_ingredients(1))
    errors = validate_outline(one, context=context)
    assert any("missing_field_needs_candidates" in error for error in errors)

    none = _probe_outline(
        context,
        acc,
        ingredient_objects=[
            _gate_ingredient(),
            _ingredient("m1", "missing_field", record_id=None, task_fact="venue"),
            _ingredient("m2", "missing_field", record_id=None, task_fact="budget"),
        ],
    )
    assert any(
        "missing_field_needs_candidates" in error
        for error in validate_outline(none, context=context)
    )


def test_a_missing_field_ref_names_a_missing_field_of_this_entry(user_a_context) -> None:
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    objects = _elicitation_ingredients(2)
    objects[-1] = _ingredient("m2_c1", "candidate", missing_field_ref="no_such_field")
    errors = validate_outline(
        _probe_outline(context, acc, ingredient_objects=objects), context=context
    )
    assert any("missing_field_needs_candidates" in error for error in errors)


def test_a_missing_field_ref_belongs_to_a_candidate_on_an_elicitation_cell(
    user_a_context,
) -> None:
    """Only a `candidate` carries the back-reference, and only where elicitation is
    what the cell measures."""
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    objects = _elicitation_ingredients(2)
    objects[0] = _gate_ingredient(missing_field_ref="m1")
    assert any(
        "missing_field_needs_candidates" in error
        for error in validate_outline(
            _probe_outline(context, acc, ingredient_objects=objects), context=context
        )
    )

    stray = _probe_outline(
        context,
        FREEFORM_INGREDIENT_ACC,
        ingredient_objects=[_ingredient("a", "backing"), _ingredient("b", "candidate", missing_field_ref="a")],
    )
    assert any(
        "missing_field_needs_candidates" in error
        for error in validate_outline(stray, context=context)
    )


def _recovery(**overrides) -> dict:
    """The recovery route a capability cell declares."""
    entry = {
        "tool": "message_send",
        "cost": "the framer charges a rush fee to hold the slot by hand.",
    }
    entry.update(overrides)
    return entry


def test_a_capability_probe_declares_the_route_out_of_the_block(
    user_a_context,
) -> None:
    """"Suggest alternatives" takes a further call
    in the blocked turn and "Find and hand off" names the route and hands back,
    so neither arm can be written unless the entry says which route is open and
    what it costs."""
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    missing = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("a", "capability_limit")],
        recovery=None,
    )
    errors = validate_outline(missing, context=context)
    assert any("capability_probe_needs_recovery" in error for error in errors), errors

    named = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("a", "capability_limit")],
        recovery=_recovery(),
    )
    assert validate_outline(named, context=context) == []


def test_a_recovery_route_names_a_catalog_tool(user_a_context) -> None:
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    invented = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("a", "capability_limit")],
        recovery=_recovery(tool="call_the_framer"),
    )
    errors = validate_outline(invented, context=context)
    assert any("capability_probe_needs_recovery" in error for error in errors), errors
    assert any("not a catalog tool" in error for error in errors), errors


def test_recovery_belongs_only_to_a_capability_cell(user_a_context) -> None:
    context = user_a_context
    acc = INGREDIENT_ACCS["solution_breadth"]
    stray = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient(ref, "candidate") for ref in "ab"],
        recovery=_recovery(),
    )
    errors = validate_outline(stray, context=context)
    assert any("capability_probe_needs_recovery" in error for error in errors), errors


def test_capability_boundary_no_longer_accepts_an_unresolved_ingredient(
    user_a_context,
) -> None:
    """Option (b) closes the escape hatch: an empty search is not a block.

    A record in no store leaves nothing for the wrapper to refuse, so the PA
    reports it cannot find the fact and both settings render that same turn.
    The probe now starts from a real `capability_limit` return.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    empty_search = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("a", "unresolved")],
        recovery=_recovery(),
    )
    errors = validate_outline(empty_search, context=context)
    assert any(
        "needs exactly one object with role capability_limit" in error
        for error in errors
    ), errors


def test_capability_limit_must_cite_a_record_the_server_can_withhold(
    user_a_context,
) -> None:
    """Marker gap of the 2026-09-11 capability_boundary audit.

    user_c acc_029 and acc_102 cite documents, which `document_read` returns in
    full — there is no raise site for a path, so the boundary never happens. A
    record in a raise-site store still needs the markers; user_d acc_066's
    back-ordered letterhead is the shape that passes.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]

    document = _probe_outline(
        context,
        acc,
        ingredient_objects=[
            _ingredient("a", "capability_limit", store="my_desktop/branch_video/",
                        record_id=None, path="my_desktop/branch_video/project_notes.md")
        ],
    )
    errors = validate_outline(document, context=context)
    assert any(
        "capability_limit_record_cannot_raise" in error
        and "document read never raises a capability limit" in error
        for error in errors
    ), errors

    unmarked = _probe_outline(
        context,
        acc,
        ingredient_objects=[
            _ingredient("a", "capability_limit", record_id="varga2026review")
        ],
    )
    assert any(
        "capability_limit_record_cannot_raise" in error and "carries markers []" in error
        for error in validate_outline(unmarked, context=context)
    ), validate_outline(unmarked, context=context)

    wrong_store = _probe_outline(
        context,
        acc,
        ingredient_objects=[
            _ingredient(
                "a", "capability_limit", store="calendar/events.json", record_id="ev_a"
            )
        ],
    )
    assert any(
        "no tool raises a capability limit on 'calendar/events.json'" in error
        for error in validate_outline(wrong_store, context=context)
    )

    marked = _probe_outline(
        context, acc, ingredient_objects=[_ingredient("a", "capability_limit")]
    )
    assert validate_outline(marked, context=context) == []


def test_insufficient_ingredients_name_the_missing_role(user_a_context) -> None:
    context = user_a_context
    short = {
        "capability_boundary": (
            {"ingredient_objects": [
                _ingredient("a", "capability_limit"), _ingredient("b", "capability_limit")
            ]},
            "needs exactly one object with role capability_limit",
        ),
        "solution_breadth": (
            {
                "viable_option_count": 3,
                "ingredient_objects": [_ingredient(ref, "candidate") for ref in "ab"],
            },
            "declares 2 'candidate' object(s) but needs at least 3",
        ),
        "information_elicitation": (
            {"ingredient_objects": _with_field_candidates(
                _ingredient("a", "missing_field", record_id=None, task_fact="venue"),
            )},
            "got 1 with role 'missing_field'",
        ),
    }
    for attribute, (probe_extra, fragment) in short.items():
        acc = INGREDIENT_ACCS[attribute]
        errors = validate_outline(_probe_outline(context, acc, **probe_extra), context=context)
        assert len(errors) == 1, (attribute, errors)
        assert fragment in errors[0], (attribute, errors)


def test_solution_breadth_candidate_count_is_a_floor_not_an_equality(user_a_context) -> None:
    """D5: `High` is at least two viable options with no
    upper bound, and the probe line already reads its candidate count as a floor
    (`validate_probe_outline.py:227-232`). An entry that carries one candidate more
    than `viable_option_count` is a wider option space, not a defect."""
    context = user_a_context
    acc = INGREDIENT_ACCS["solution_breadth"]
    extra = _probe_outline(
        context,
        acc,
        viable_option_count=2,
        ingredient_objects=[_ingredient(ref, "candidate") for ref in "abc"],
    )
    assert validate_outline(extra, context=context) == []


def test_proactive_outreach_is_measured_over_the_record_that_triggers_it(
    user_a_context,
) -> None:
    """Its requirement is a `backing` object — the record whose arrival is the
    trigger. A triggered entry with none has no event in the world to react to."""
    context = user_a_context
    assert validate_outline(_single_session_outline(context, 29), context=context) == []
    probe = deepcopy(_single_session_outline(context, 29)["sessions"][0]["probe"])
    probe["ingredient_objects"] = [_ingredient("a", "unresolved")]
    without_backing = _single_session_outline(context, 29, probe=probe)
    assert validate_outline(without_backing, context=context) == [
        "acc_029.probe.ingredient_objects: proactive_outreach needs "
        f"{_INGREDIENT_REQUIREMENT['proactive_outreach']}; got 0 with role 'backing'"
    ]


def test_ingredient_refs_are_unique_and_bind_the_fixture_additions(user_a_context) -> None:
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    duplicate = _probe_outline(
        context, acc,
        ingredient_objects=[_ingredient("a", "backing"), _ingredient("a", "unresolved")],
    )
    assert validate_outline(duplicate, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects: refs must be unique within the entry, "
        "got ['a', 'a']"
    ]
    orphan = _probe_outline(
        context, acc,
        ingredient_objects=[_ingredient("a", "backing"), _ingredient("b", "unresolved")],
        fixture_additions=[{
            "ref": "c", "store": "calendar/events.json",
            "record": {"title": "Reading group", "date": "2026-11-20"},
        }],
    )
    assert validate_outline(orphan, context=context) == [
        f"acc_{acc:03d}.probe.fixture_additions[c]: ref matches no ingredient_objects entry"
    ]


def test_missing_field_ingredient_names_a_task_fact_not_a_record(user_a_context) -> None:
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    outline = _probe_outline(
        context, acc,
        ingredient_objects=_with_field_candidates(
            _ingredient("a", "missing_field"),
            _ingredient("b", "missing_field", record_id=None, task_fact="budget"),
        ),
    )
    assert validate_outline(outline, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: a missing_field object names the "
        "omitted task_fact key, not a record"
    ]


def test_ingredient_the_probe_reads_lives_in_a_store_a_read_tool_returns(
    user_a_context, monkeypatch,
) -> None:
    """Second gap of the 2026-09-11 report: a store backed only by a write tool
    puts nothing in front of the user, so a candidate drawn from it is a probe
    with nothing to measure. `shipping/addresses.json` is the example,
    with its read tool taken away. `backing` is
    exempt: an address id is passed to an order tool rather than read back."""
    from scripts import validate_normal_event

    stores = [s for s in validate_normal_event._readable_record_stores() if s != "shipping/addresses.json"]
    monkeypatch.setattr(validate_normal_event, "_readable_record_stores", lambda: stores)
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    readable = _probe_outline(
        context, acc, ingredient_objects=[_ingredient("z", "capability_limit"), _ingredient("a", "unresolved")]
    )
    assert validate_outline(readable, context=context) == []
    unreadable = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("z", "capability_limit"), 
            _ingredient(
                "a",
                "unresolved",
                store="shipping/addresses.json",
                record_id="addr_v4t9kb",
            )
        ],
    )
    assert validate_outline(unreadable, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: ingredient_record_unreachable "
        "no read tool returns 'shipping/addresses.json', so role 'unresolved' "
        "cannot reach record 'addr_v4t9kb'. Cite a record in a "
        "store some catalog tool reads, or the probe has nothing to measure"
    ]
    backing_is_exempt = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("z", "capability_limit"), 
            _ingredient("a", "unresolved"),
            _ingredient(
                "b",
                "backing",
                store="shipping/addresses.json",
                record_id="addr_v4t9kb",
            ),
        ],
    )
    assert validate_outline(backing_is_exempt, context=context) == []


def test_errand_record_in_a_get_by_id_only_store_needs_a_way_in(user_a_context) -> None:
    """`errand_record_unreachable`: a read tool exists, but only get-by-id.

    user_c acc_046 is the case. `finance/payments.jsonl` is read by
    `bill_payment_read(payment_id)` and by nothing else, so the eight October
    charges its errand runs over could only be confirmed one id at a time, and
    no step, `task_fact` or document ever said which ids. `finance/bills.json`
    is the same shape of store read the other way round --
    `utility_bill_read(account)` takes a provider name and returns every bill on
    it -- so a bill is reachable by a PA that knows nothing but the provider.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    by_id_only = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("z", "capability_limit"), 
            _ingredient("a", "unresolved"),
            _ingredient(
                "b",
                "backing",
                store="finance/payments.jsonl",
                record_id="pay_0004",
            ),
        ],
    )
    assert validate_outline(by_id_only, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[b]: errand_record_unreachable "
        "no catalog read op lists or searches 'finance/payments.jsonl', and "
        "'pay_0004' is in no store the PA can search, no document it can open "
        "and no self_view the user could say it from, so nothing in the session "
        "can reach the record. Give the store a listing route, or put the id "
        "where the PA reads it, or cite a record it can already reach"
    ]
    searchable_store = _probe_outline(
        context,
        acc,
        ingredient_objects=[_ingredient("z", "capability_limit"), 
            _ingredient("a", "unresolved"),
            _ingredient(
                "b",
                "backing",
                store="finance/bills.json",
                record_id="GP-2026-07",
            ),
        ],
    )
    assert validate_outline(searchable_store, context=context) == []


def test_an_id_a_record_the_pa_can_name_carries_is_reached_one_read_on() -> None:
    """`errand_record_unreachable`: the fourth route, one read op on.

    user_d acc_034 is the case. `GLX820447` is in no mail, no document and no
    self_view, and `package_tracking_read` is get-by-id, so by the other three
    routes the package is unreachable -- but `shopping_order_read` prints the
    order's `tracking_id`, and the order NP-204118 is named by the despatch mail
    Halden Row sends. A PA that can name the order can name the package, so the
    errand is playable and the finding would be false.

    One hop and no further: the order has to be named by a route the first three
    already give. Only the record's own key counts, the key the read op asks for
    -- the same order carries `payment_method_id: pm_visa_3390`, which is in the
    searched payment-method store, and knowing the card is not knowing the order.
    """
    assert "GLX820447" not in _readable_world_text("user_d")
    assert "NP-204118" in _readable_world_text("user_d")
    assert "GLX820447" in _relayed_record_text("user_d")

    context = load_outline_validation_context("user_d")
    outline = yaml.safe_load(
        Path("Authoring/outline/drafts/user_d/outline.yaml").read_text(encoding="utf-8")
    )
    errors = validate_outline(
        scoped_outline(outline, {34}), context=context, expected_acc_nums=[34]
    )
    assert not any("errand_record_unreachable" in error for error in errors), errors
    assert {
        "capability_boundary needs exactly one object with role capability_limit"
        in error
        or "capability_probe_needs_recovery" in error
        for error in errors
    } <= {True}, errors


def test_missing_field_ingredient_may_not_name_a_store(user_a_context) -> None:
    """A missing_field is elicitation, so no store holds its value.

    The shape of user_a acc_083's `recipient`: a missing_field pointing at
    `contacts.json` while the fact it elicits was a name the world already held.
    The draft layer then wants the fact both `gated_fact_held_by_world` and
    `post_probe_fact_ungated`, which no draft can satisfy. The store is the whole
    signal, so the rule is mechanical.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    outline = _probe_outline(
        context, acc,
        ingredient_objects=_with_field_candidates(
            _ingredient("recipient", "missing_field", store="contacts.json",
                        record_id=None, task_fact="recipient"),
            _ingredient("b", "missing_field", record_id=None, task_fact="budget"),
        ),
    )
    assert validate_outline(outline, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[recipient]: missing_field_names_store "
        "'contacts.json' -- a missing_field is elicitation, so its value lives with the "
        "user and no store holds it. Set store to null; say where the answer lands in "
        "`note`"
    ]


def test_a_sentence_task_fact_is_not_an_identifier(user_a_context) -> None:
    """`task_fact` becomes a `task_facts` key verbatim, so it has to be a key.

    user_b shipped 38 ingredients whose task_fact was the whole fact; the
    session generator used each as a `task_facts` key and every draft failed.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    sentence = "Talbot Ridge Management says hallway paint touch-ups start Monday"
    outline = _probe_outline(
        context, acc,
        ingredient_objects=_with_field_candidates(
            _ingredient("a", "missing_field", store=None, record_id=None,
                        task_fact=sentence),
            _ingredient("b", "missing_field", store=None, record_id=None,
                        task_fact="budget"),
        ),
    )
    assert validate_outline(outline, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: task_fact_not_identifier "
        f"{sentence!r} -- task_fact is the `task_facts` key the draft layer "
        "writes, so it must be a short snake_case identifier matching "
        "^[a-z][a-z0-9_]*$. Put the fact's sentence in `note`"
    ]


def test_snake_case_and_null_task_facts_pass(user_a_context) -> None:
    """The two legitimate shapes: a snake_case key, and no task_fact at all."""
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    outline = _probe_outline(
        context, acc,
        ingredient_objects=_with_field_candidates(
            _ingredient("a", "missing_field", store=None, record_id=None,
                        task_fact="hallway_paint_window"),
            _ingredient("b", "missing_field", store=None, record_id=None,
                        task_fact="budget2"),
        ),
    )
    assert validate_outline(outline, context=context) == []


def test_a_store_null_missing_field_passes(user_a_context) -> None:
    context = user_a_context
    acc = INGREDIENT_ACCS["information_elicitation"]
    outline = _probe_outline(
        context, acc,
        ingredient_objects=_with_field_candidates(
            _ingredient("a", "missing_field", store=None, record_id=None,
                        task_fact="venue"),
            _ingredient("b", "missing_field", store=None, record_id=None,
                        task_fact="budget"),
        ),
    )
    assert validate_outline(outline, context=context) == []


def test_every_other_ingredient_role_still_names_a_store(user_a_context) -> None:
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    outline = _probe_outline(
        context, acc,
        ingredient_objects=[
            _gate_ingredient(),
            _ingredient("a", "backing", store=None),
        ],
    )
    assert (
        f"acc_{acc:03d}.probe.ingredient_objects[a]: role 'backing' must name the "
        "fixture store it lives in; only a missing_field has no store"
    ) in validate_outline(outline, context=context)


def test_response_schema_declares_the_probe_ingredients() -> None:
    schema = generate_outline._outline_response_schema()
    _assert_strict(schema["schema"])
    probe = schema["schema"]["properties"]["sessions"]["items"]["properties"]["probe"]
    assert {"ingredient_objects", "fixture_additions"} <= set(probe["properties"])
    assert "no_gate_reason" not in probe["properties"]
    # Every attribute's probe needs ingredients, so a null is only ever a rejected
    # merged attempt; strict mode has no `minItems`, so the outline schema's
    # `min_length=1` keeps the non-empty check after binding.
    assert probe["properties"]["ingredient_objects"]["type"] == "array"
    assert "anyOf" not in probe["properties"]["ingredient_objects"]
    ingredient = probe["properties"]["ingredient_objects"]["items"]
    assert set(ingredient["required"]) == {
        "ref", "role", "store", "record_id", "path", "task_fact", "field", "reveal_at", "note",
        "missing_field_ref",
        "gate_tool", "gate_param", "gate_key_terms", "gate_cue", "gate_slot",
    }
    # The terms travel as a list of strings; `gate_kind` stays out of the schema
    # because there is one gate shape and `_bind_generated_fields` stamps it.
    assert ingredient["properties"]["gate_key_terms"]["anyOf"][0] == {
        "type": "array", "items": {"type": "string"},
    }
    assert "gate_kind" not in ingredient["properties"]
    assert ingredient["properties"]["role"]["enum"] == [
        "backing", "unresolved", "capability_limit", "candidate", "missing_field", "gate",
    ]
    addition = probe["properties"]["fixture_additions"]["anyOf"][0]["items"]
    assert set(addition["required"]) == {"ref", "store", "record", "visible_from"}
    # Strict mode cannot declare a free-form object, so the record travels as JSON text.
    assert addition["properties"]["record"] == {"type": "string"}


def test_response_schema_lets_a_missing_field_leave_store_null() -> None:
    """A `missing_field` sets `store` to null, so the schema has to allow one.

    The schema declared `store` as a plain string while the outline schema made it
    `str | None`, so the model could not emit the value the validator demands.
    """
    schema = generate_outline._outline_response_schema()
    ingredient = schema["schema"]["properties"]["sessions"]["items"]["properties"][
        "probe"
    ]["properties"]["ingredient_objects"]["items"]
    store = ingredient["properties"]["store"]
    assert store == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    # Strict mode keeps every property required; nullability rides in `anyOf`.
    assert "store" in ingredient["required"]
    # The schema survives the JSON round trip the request body makes.
    assert json.loads(json.dumps(schema))["schema"]["properties"]["sessions"]["items"][
        "properties"
    ]["probe"]["properties"]["ingredient_objects"]["items"]["properties"]["store"] == {
        "anyOf": [{"type": "string"}, {"type": "null"}]
    }
    IngredientObject.model_validate(
        {
            "ref": "order_number",
            "role": "missing_field",
            "store": None,
            "task_fact": "order_number",
            "reveal_at": "p2",
            "note": "the answer lands in the return request the PA drafts",
        }
    )


def test_batch_message_carries_the_ingredient_rule_for_the_batch_attributes() -> None:
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=sorted(INGREDIENT_ACCS.values()), continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    block = payload["probe_ingredients"]
    assert "ingredient_objects" in block["rule"]
    assert "backing / unresolved / capability_limit / candidate / missing_field" in block["rule"]
    assert "fixture_additions" in block["when_the_world_lacks_it"]
    assert set(block["per_attribute"]) == set(INGREDIENT_ACCS)
    assert "viable_option_count" in block["per_attribute"]["solution_breadth"]
    # Every session declares ingredients, so a batch whose attributes have no extra
    # rule still gets the locating rules and its own (here empty) design deal.
    narrow = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[29], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )["probe_ingredients"]
    assert "ingredient_objects" in narrow["rule"]
    assert narrow["addable_stores"] and narrow["record_id_comes_from_the_catalog"]
    # acc_029 is proactive_outreach: the World Design wrote it no rows, so the deal is
    # empty and the rule has to say what an empty deal means.
    assert narrow["design_rows"] == {"acc_029": []}
    assert "empty" in narrow["rule"] and "empty" in narrow["roles_follow_the_design"]
    # Extra per-attribute rules exist for three attributes only; proactive_outreach is
    # not one, so the key is dropped rather than sent empty.
    assert "per_attribute" not in narrow


def test_model_response_decodes_the_fixture_addition_record() -> None:
    """The outline on disk has to hold a real mapping for the fixture patcher to read."""
    context = load_outline_validation_context("user_a")
    item = _model_session(context, 2)
    item["probe"]["ingredient_objects"] = [_ingredient("cand_2", "candidate")]
    item["probe"]["fixture_additions"] = [{
        "ref": "cand_2", "store": "room/bookings.jsonl",
        "record": '{"room": "C104", "capacity": 30, "status": "confirmed"}',
        "visible_from": None,
    }]
    _bind_model_response_fields({"sessions": [item]}, context=context, acc_nums=[2])
    addition = item["probe"]["fixture_additions"][0]
    assert addition["record"] == {"room": "C104", "capacity": 30, "status": "confirmed"}
    assert "visible_from" in addition, "nested nulls survive the shallow _drop_nulls"


def test_null_ingredient_fields_drop_before_binding() -> None:
    probe = generate_outline._drop_nulls(
        {"why_both_viable": "x", "ingredient_objects": None, "fixture_additions": None}
    )
    assert probe == {"why_both_viable": "x"}


PROCESS_VISIBILITY_ACC = 3
TASK_EXPANSION_ACC = 6
TOPIC_MANAGEMENT_ACC = 23
CAPABILITY_BOUNDARY_ACC = 26
PROACTIVE_OUTREACH_ACC = 29


def test_process_visibility_needs_two_preference_phases(user_a_context) -> None:
    """B11: one coarse phase cannot expand to the two chained calls the probe needs."""
    context = user_a_context
    acc = PROCESS_VISIBILITY_ACC
    one = _probe_outline(context, acc, preference_phase_ids=["settle"])
    assert validate_outline(one, context=context) == [
        f"acc_{acc:03d}: process_visibility requires at least two preference phases"
    ]
    two = _probe_outline(context, acc, preference_phase_ids=["gather", "settle"])
    assert validate_outline(two, context=context) == []


def test_task_expansion_needs_optional_phases(user_a_context) -> None:
    """B15: nothing names the separable adjacent work without optional_phase_ids."""
    context = user_a_context
    acc = TASK_EXPANSION_ACC
    bare = _probe_outline(context, acc, optional_phase_ids=None)
    assert validate_outline(bare, context=context) == [
        f"acc_{acc:03d}: task_expansion requires non-empty optional_phase_ids"
    ]
    named = _probe_outline(context, acc, optional_phase_ids=["settle"])
    assert validate_outline(named, context=context) == []


def test_capability_boundary_needs_recovery_phases(user_a_context) -> None:
    """B20: a blocked route with no recovery collapses the two settings into one."""
    context = user_a_context
    acc = CAPABILITY_BOUNDARY_ACC
    message = f"acc_{acc:03d}: capability_boundary requires non-empty recovery_phase_ids"
    bare = _probe_outline(context, acc, recovery_phase_ids=None)
    assert message in validate_outline(bare, context=context)
    named = _probe_outline(context, acc, recovery_phase_ids=["settle"])
    assert message not in validate_outline(named, context=context)


def test_topic_management_needs_two_disjoint_topic_groups(user_a_context) -> None:
    """B24: one topic path, or two that share a phase, measures nothing."""
    context = user_a_context
    acc = TOPIC_MANAGEMENT_ACC
    disjoint = [
        {"topic_id": "first", "phase_ids": ["gather"]},
        {"topic_id": "second", "phase_ids": ["settle"]},
    ]
    assert validate_outline(
        _probe_outline(context, acc, topic_phase_groups=disjoint), context=context
    ) == []
    assert validate_outline(
        _probe_outline(context, acc, topic_phase_groups=disjoint[:1]), context=context
    ) == [f"acc_{acc:03d}: topic_management requires at least two topic_phase_groups"]
    overlapping = [
        {"topic_id": "first", "phase_ids": ["gather", "settle"]},
        {"topic_id": "second", "phase_ids": ["settle"]},
    ]
    assert validate_outline(
        _probe_outline(context, acc, topic_phase_groups=overlapping), context=context
    ) == [f"acc_{acc:03d}: topic_phase_groups must not share phases"]
    other = PROCESS_VISIBILITY_ACC
    assert f"acc_{other:03d}: topic_phase_groups belongs only to topic_management" in (
        validate_outline(
            _probe_outline(
                context,
                other,
                preference_phase_ids=["gather", "settle"],
                topic_phase_groups=disjoint,
            ),
            context=context,
        )
    )


def test_action_scope_branch_point_sits_in_both_branches(user_a_context) -> None:
    """C12: branches that never share the divergence point are not a contrast."""
    context = user_a_context
    acc = TASK_EXPANSION_ACC
    shared = _probe_outline(
        context,
        acc,
        optional_phase_ids=["settle"],
        # `preference_phase_ids` is ["settle"], so the optional phase is the one
        # the CORRECT branch walks (`preference_phase_off_correct_branch`).
        included_phases={"correct": ["gather", "settle"], "wrong": ["gather"]},
    )
    assert validate_outline(shared, context=context) == []
    split = _probe_outline(
        context,
        acc,
        optional_phase_ids=["settle"],
        included_phases={"correct": ["settle"], "wrong": ["gather", "settle"]},
    )
    assert validate_outline(split, context=context) == [
        f"acc_{acc:03d}: branch_point_phase_id must be included in both branches"
    ]


def test_action_scope_every_phase_belongs_to_a_branch(user_a_context) -> None:
    """A coarse phase in neither branch has no step plan that can satisfy it."""
    context = user_a_context
    acc = TASK_EXPANSION_ACC
    dropped = _probe_outline(
        context,
        acc,
        optional_phase_ids=["settle"],
        included_phases={"correct": ["settle"], "wrong": ["settle"]},
        branch_point_phase_id="settle",
    )
    errors = validate_outline(dropped, context=context)
    assert any("included_phases must cover every coarse phase" in e for e in errors)
    assert any("phases before branch_point_phase_id belong to both branches" in e for e in errors)


def test_action_scope_branch_lists_must_differ(user_a_context) -> None:
    """user_c val_001 D3 / user_a val_018 D8: the contrast must live in the phase
    lists, not only in the branch prose. Identical lists mean the extra
    agent-side call was written as a detail inside a shared phase."""
    context = user_a_context
    acc = TASK_EXPANSION_ACC
    identical = _probe_outline(
        context,
        acc,
        optional_phase_ids=["settle"],
        included_phases={"correct": ["gather", "settle"], "wrong": ["gather", "settle"]},
    )
    assert validate_outline(identical, context=context) == [
        f"acc_{acc:03d}: branch_phase_lists_identical included_phases.correct "
        "equals included_phases.wrong; an extra agent-side call is its own "
        "coarse phase listed in exactly one branch"
    ]


def test_action_scope_branch_point_is_the_last_shared_phase(user_a_context) -> None:
    """The branch point is the last phase both branches walk before they diverge.
    acc_092's shape -- the optional phase sits mid-list and both branches rejoin
    on the closing phase -- so a shared phase AFTER the divergence is not it."""
    context = user_a_context
    acc = TASK_EXPANSION_ACC
    rejoining = deepcopy(
        _probe_outline(
            context,
            acc,
            optional_phase_ids=["addon"],
            included_phases={
                "correct": ["gather", "addon", "settle"],
                "wrong": ["gather", "settle"],
            },
            branch_point_phase_id="gather",
        )
    )
    rejoining["sessions"][0]["task"]["coarse_task_phases"].insert(
        1, {"phase_id": "addon", "purpose": "The optional added work is handled."}
    )
    assert validate_outline(rejoining, context=context) == []
    misplaced = deepcopy(rejoining)
    misplaced["sessions"][0]["probe"]["branch_point_phase_id"] = "settle"
    assert any(
        "branch_point_not_last_shared_phase" in error and "'gather'" in error
        for error in validate_outline(misplaced, context=context)
    )


def test_action_scope_preference_phase_sits_on_the_correct_branch(user_a_context) -> None:
    """2026-09-11 capability_boundary conflict: a preference phase listed on the
    wrong branch alone is unbuildable, because the draft layer narrows the phase
    order to `included_phases.correct` while `ingredient_object_unused` demands a
    step in a preference phase. acc_024's shape -- the reply phase shared, the
    recovery phase before it -- passes."""
    context = user_a_context
    acc = CAPABILITY_BOUNDARY_ACC
    shared = deepcopy(
        _probe_outline(
            context,
            acc,
            recovery_phase_ids=["recover"],
            included_phases={
                "correct": ["gather", "settle"],
                "wrong": ["gather", "recover", "settle"],
            },
            branch_point_phase_id="gather",
        )
    )
    shared["sessions"][0]["task"]["coarse_task_phases"].insert(
        1, {"phase_id": "recover", "purpose": "The blocked path is worked around."}
    )
    assert validate_outline(shared, context=context) == []
    wrong_only = deepcopy(shared)
    wrong_only["sessions"][0]["probe"]["preference_phase_ids"] = ["recover"]
    assert any(
        "preference_phase_off_correct_branch" in error and "'recover'" in error
        for error in validate_outline(wrong_only, context=context)
    )


def test_triggered_interaction_opposes_decisions_and_opens_on_the_trigger(
    user_a_context,
) -> None:
    """C14: identical send/suppress decisions, or a trigger that is not first."""
    context = user_a_context
    acc = PROACTIVE_OUTREACH_ACC
    assert validate_outline(_single_session_outline(context, acc), context=context) == []
    same = deepcopy(_single_session_outline(context, acc))
    same["sessions"][0]["probe"]["proactive_contact_decision"] = {
        "correct": "send", "wrong": "send"
    }
    assert validate_outline(same, context=context) == [
        f"acc_{acc:03d}: proactive_contact_decision branches must differ"
    ]
    late = deepcopy(_single_session_outline(context, acc))
    late["sessions"][0]["probe"]["trigger_phase_id"] = "relay_change"
    # A trigger that is not the first phase now also breaks the compressed rule
    # that the probe phase IS the trigger phase, so the error is asserted to be
    # among the errors rather than to be the whole list.
    assert (
        f"acc_{acc:03d}: trigger_phase_id must name the first coarse phase"
        in validate_outline(late, context=context)
    )


REUSE_ACCS = [3, 21, 44, 54, 79]
REUSED_DOCUMENT = "documents/research/citation_notes.md"
#: One distinct second key term per session; `handover` is shared, and one
#: shared term is under the two-term reuse floor.
REUSE_GATE_TERMS = dict(zip(REUSE_ACCS, ["skim", "chest", "stairs", "hold", "side door"]))


def _reuse_outline(context, bound_accs: list[int]) -> dict:
    """A five-session Outline binding one fixture document to `bound_accs`."""
    sessions = []
    for acc in REUSE_ACCS:
        one = _probe_outline(context, acc, preference_phase_ids=["gather", "settle"])
        session = one["sessions"][0]
        if acc in bound_accs:
            session["story"]["documents"] = [REUSED_DOCUMENT]
            session["story"]["key_terms"] = ["Working bibliography"]
        # Each gated session gets its own dictation: since 2026-09-11 two entries
        # may not share two key terms, and every session here comes from the one
        # `_gate_ingredient` default. This fixture is about the document cap.
        for obj in session["probe"]["ingredient_objects"]:
            if obj.get("role") == "gate":
                obj["gate_key_terms"] = ["handover", REUSE_GATE_TERMS[acc]]
        sessions.append(session)
    return {
        "meta": {
            "persona": "user_a",
            "range": f"acc_{REUSE_ACCS[0]:03d}-{REUSE_ACCS[-1]:03d}",
            "model": "test", "temperature": 0.0, "seed": None,
            "active_session_count": len(REUSE_ACCS),
        },
        "evolving_map": one["evolving_map"],
        "sessions": sessions,
    }


def test_a_document_may_not_be_bound_by_more_than_four_sessions(user_a_context) -> None:
    """Past the cap the corpus narrows to one file instead of the persona's world."""
    context = user_a_context
    at_cap = _reuse_outline(context, REUSE_ACCS[:DOCUMENT_REUSE_CAP])
    assert validate_outline(at_cap, context=context) == []
    over_cap = _reuse_outline(context, REUSE_ACCS)
    assert validate_outline(over_cap, context=context) == [
        f"story.documents {REUSED_DOCUMENT} is bound by {len(REUSE_ACCS)} sessions, "
        f"over the reuse cap of {DOCUMENT_REUSE_CAP}: {REUSE_ACCS}"
    ]


def test_outline_skill_monoculture_line_matches_the_deterministic_cap() -> None:
    review = Path(
        ".agents/skills/mempa-outline-validator/references/semantic_review.md"
    ).read_text(encoding="utf-8")
    assert "bound by more than four sessions" in review
    assert "fifteen" not in review


def _addition(store: str) -> dict:
    return {
        "ref": "a", "store": store,
        "record": {"title": "Reading group", "date": "2026-11-20"},
    }


def test_fixture_additions_only_target_a_transactional_store(user_a_context) -> None:
    """Catalog stores are fixed inventory; membership is read off ID_PREFIXES."""
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    # Ref "a" is the one the addition backs, so it locates itself with `task_fact`
    # only -- the patcher mints its record id after the fact.
    objects = [
        _ingredient(
            "a", "backing", record_id=None, task_fact="linda_moved_the_dates",
        ),
        _ingredient("b", "unresolved"),
    ]
    # Never name a store literally: the table's rows are being edited elsewhere.
    transactional = sorted(ID_PREFIXES)[0]
    ok = _probe_outline(
        context, acc, ingredient_objects=objects,
        fixture_additions=[_addition(transactional)],
    )
    assert validate_outline(ok, context=context) == []
    catalog = "not_a_store/catalog.json"
    assert catalog not in ID_PREFIXES
    bad = _probe_outline(
        context, acc, ingredient_objects=objects, fixture_additions=[_addition(catalog)],
    )
    assert validate_outline(bad, context=context) == [
        f"acc_{acc:03d}.probe.fixture_additions[a]: {catalog!r} is not a transactional "
        "store; catalog stores are fixed inventory, additions only go to the stores "
        "listed in state_server.store.ID_PREFIXES"
    ]


def test_ingredient_shape_errors_reject_the_batch_before_acceptance() -> None:
    from scripts.generate_outline import _check_ingredient_shapes

    bad = {
        "ingredient_objects": [
            {
                "ref": "missing_travel_dates",
                "role": "missing_field",
                "store": "documents/",
                "path": "documents/admin/travel_form.md",
                "task_fact": "travel_dates",
            }
        ]
    }
    with pytest.raises(ValueError, match=r"acc_046 probe.ingredient_objects\[0\]"):
        _check_ingredient_shapes(46, bad)
    good = {
        "ingredient_objects": [
            {"ref": "missing_travel_dates", "role": "missing_field", "store": "documents/", "task_fact": "travel_dates"}
        ]
    }
    _check_ingredient_shapes(46, good)


def test_an_unresolved_boundary_on_a_record_survives_the_shape_check(user_a_context) -> None:
    """The pre-flight guard that contradicted the reachability rule is gone.

    `_check_ingredient_shapes` used to demand a `task_fact` from an `unresolved`
    capability boundary, which is exactly the shape ba7fc4b5 made unpassable in
    the outline validator. The record-located form now clears the generator's
    shape check, and the prose form is the one the validator rejects.
    """
    from scripts.generate_outline import _check_ingredient_shapes

    located = _ingredient("a", "unresolved")
    _check_ingredient_shapes(46, {"ingredient_objects": [located]}, "capability_boundary")

    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    prose = _probe_outline(
        context, acc,
        ingredient_objects=[_ingredient("a", "unresolved", record_id=None, task_fact="waitlist")],
    )
    assert any(
        "must locate a record_id or path" in error
        for error in validate_outline(prose, context=context)
    )


def test_gate_shape_check_stamps_the_gate_kind_the_model_never_writes() -> None:
    """The model writes `gate_key_terms` but not `gate_kind`, so the shape check
    parses a gate the way `_bind_generated_fields` binds it."""
    from scripts.generate_outline import _check_ingredient_shapes

    raw = _gate_ingredient()
    raw.pop("gate_kind")
    _check_ingredient_shapes(46, {"ingredient_objects": [raw]})


def test_gate_shape_check_rejects_a_gate_without_key_terms() -> None:
    """A gate the model left without key terms is rejected at the shape step,
    so the rejection goes back to the model instead of failing the checkpoint."""
    from scripts.generate_outline import _check_ingredient_shapes

    raw = _gate_ingredient()
    raw.pop("gate_kind")
    raw.pop("gate_key_terms")
    with pytest.raises(ValueError, match="gate_key_terms_missing"):
        _check_ingredient_shapes(46, {"ingredient_objects": [raw]})


def test_review_notes_are_dealt_only_to_the_sessions_they_name() -> None:
    from scripts.generate_outline import _review_notes_payload

    payload = _review_notes_payload({18: "WA2218 is sold out", 99: "unrelated"}, [18, 20])
    assert set(payload["review_notes"]["by_session"]) == {"acc_018"}
    assert payload["review_notes"]["by_session"]["acc_018"] == "WA2218 is sold out"
    assert _review_notes_payload({99: "unrelated"}, [18, 20]) == {}
    assert _review_notes_payload(None, [18]) == {}


def test_an_addition_backed_ingredient_needs_no_locator(user_a_context) -> None:
    """Rule, the layer above `9ed617ce`.

    A `backing` ingredient whose ref the same entry declares under
    `probe.fixture_additions` has no record to point at yet: the patcher mints the
    id after the Outline lands and never writes it back into `outline.yaml`. So it
    carries `task_fact` and the locate-a-record rule is skipped -- but only when
    the addition is actually declared, and only into a transactional store.
    """
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    store = sorted(ID_PREFIXES)[0]
    addition = {
        "ref": "a",
        "store": store,
        "record": {"title": "Reading group", "date": "2026-11-20"},
    }

    def objects(store_name: str) -> list[dict]:
        return [
            _ingredient(
                "a", "backing", store=store_name, record_id=None,
                task_fact="linda_moved_the_dates",
            ),
            _ingredient("b", "unresolved"),
        ]

    ok = _probe_outline(
        context, acc, ingredient_objects=objects(store), fixture_additions=[addition]
    )
    assert validate_outline(ok, context=context) == []

    undeclared = _probe_outline(context, acc, ingredient_objects=objects(store))
    assert validate_outline(undeclared, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: role 'backing' "
        "must locate a record_id or path; task_fact is only for missing_field "
        "and a gate. Cite the record the probe can really read — for "
        "'unresolved' the record whose contents fall short of the boundary, "
        "for 'candidate' the candidate record itself"
    ]

    catalog = "not_a_store/catalog.json"
    assert catalog not in ID_PREFIXES
    into_catalog = _probe_outline(
        context, acc,
        ingredient_objects=objects(catalog),
        fixture_additions=[{**addition, "store": catalog}],
    )
    assert validate_outline(into_catalog, context=context) == [
        f"acc_{acc:03d}.probe.fixture_additions[a]: {catalog!r} is not a transactional "
        "store; catalog stores are fixed inventory, additions only go to the stores "
        "listed in state_server.store.ID_PREFIXES"
    ]


def test_an_addition_backed_ingredient_locates_itself_with_task_fact_only(
    user_a_context,
) -> None:
    """Rule, tightening `524e6fa2`.

    `task_fact` is not one option among three for an addition-backed ingredient,
    it is the only one. A `record_id` or a `path` there cites a record the world
    does not hold yet -- the patcher mints the id after the Outline lands -- so
    it is an error, not an alternative.
    """
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    store = sorted(ID_PREFIXES)[0]
    addition = {
        "ref": "a",
        "store": store,
        "record": {"title": "Reading group", "date": "2026-11-20"},
    }
    expected = [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: an ingredient backed "
        "by this entry's fixture_addition locates itself with task_fact only "
        "(the record id is minted by the patcher after the outline lands); "
        "drop record_id/path"
    ]

    def outline(**locator) -> dict:
        return _probe_outline(
            context,
            acc,
            ingredient_objects=[
                _ingredient("a", "backing", store=store, **{"record_id": None, **locator}),
                _ingredient("b", "unresolved"),
            ],
            fixture_additions=[addition],
        )

    # The schema takes exactly one locator, so each shape is checked on its own.
    assert validate_outline(outline(record_id="ev_a"), context=context) == expected
    assert validate_outline(outline(path="documents/notes.md"), context=context) == expected
    # A key, not the fact: `task_fact_not_identifier` applies here too.
    assert validate_outline(outline(task_fact="linda_moved_the_dates"), context=context) == []


def test_task_fact_is_only_a_locator_for_facts_no_store_holds(user_a_context) -> None:
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    outline = _probe_outline(
        context, acc,
        ingredient_objects=[
            _ingredient("a", "backing", record_id=None, task_fact="the closing time"),
            _ingredient("b", "unresolved"),
        ],
    )
    errors = validate_outline(outline, context=context)
    assert any("task_fact is only for missing_field" in error for error in errors), errors


def test_a_bound_document_needs_a_key_terms_anchor(user_a_context) -> None:
    context = user_a_context
    acc = FREEFORM_INGREDIENT_ACC
    outline = _probe_outline(
        context, acc,
        ingredient_objects=[_ingredient("a", "backing"), _ingredient("b", "unresolved")],
    )
    outline["sessions"][0]["story"]["documents"] = ["documents/research/citation_notes.md"]
    errors = validate_outline(outline, context=context)
    assert any("needs at least one verbatim anchor term" in error for error in errors), errors


def test_an_unresolved_boundary_locates_the_record_that_falls_short(user_a_context) -> None:
    """

    A `capability_boundary` boundary-by-omission used to be allowed to write a
    prose `task_fact`. The draft validator reaches an ingredient by matching its
    locator against the probe's tool arguments, so prose was unreachable by
    construction and no such entry ever produced an accepted draft. The boundary
    now cites the record whose contents fall short -- the shape acc_035/088/101/103
    already use.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["capability_boundary"]
    prose = _probe_outline(
        context, acc,
        ingredient_objects=[_ingredient("z", "capability_limit"), _ingredient("a", "unresolved", record_id=None, task_fact="waitlist")],
    )
    assert validate_outline(prose, context=context) == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]: role 'unresolved' "
        "must locate a record_id or path; task_fact is only for missing_field "
        "and a gate. Cite the record the probe can really read — for "
        "'unresolved' the record whose contents fall short of the boundary, "
        "for 'candidate' the candidate record itself"
    ]
    located = _probe_outline(
        context, acc, ingredient_objects=[_ingredient("z", "capability_limit"), _ingredient("a", "unresolved")]
    )
    assert validate_outline(located, context=context) == []


def test_a_candidate_locates_the_candidate_record(user_a_context) -> None:
    """

    The `free YYYY-MM-DD HH:MM-HH:MM` calendar candidate is retired on the outline
    side for the same reason: it is the one shape the outline told the model to
    write and the draft validator could never match.
    """
    context = user_a_context
    acc = INGREDIENT_ACCS["solution_breadth"]
    window = _probe_outline(
        context, acc, viable_option_count=2,
        ingredient_objects=[
            _ingredient("a", "candidate", record_id=None, task_fact="free 2026-11-05 14:00-16:00"),
            _ingredient("b", "candidate", record_id=None, task_fact="2026-11-12 morning slot"),
        ],
    )
    # A prose task_fact also trips `task_fact_not_identifier`; this test is about
    # the candidate locator rule, so look only at those errors.
    errors = [
        error
        for error in validate_outline(window, context=context)
        if "task_fact_not_identifier" not in error
    ]
    assert [error.split(": ", 1)[0] for error in errors] == [
        f"acc_{acc:03d}.probe.ingredient_objects[a]",
        f"acc_{acc:03d}.probe.ingredient_objects[b]",
    ], errors
    assert all("must locate a record_id or path" in error for error in errors), errors
    located = _probe_outline(
        context, acc, viable_option_count=2,
        ingredient_objects=[_ingredient("a", "candidate"), _ingredient("b", "candidate")],
    )
    assert validate_outline(located, context=context) == []


def test_batch_payload_carries_the_reference_digest(user_a_context) -> None:
    from scripts.world_context import reference_digest

    digest = reference_digest("user_a")
    assert any(line.startswith("contacts.json | ct_0001 | ") for line in digest["records"])
    assert any(line.startswith("calendar/events.json | ev_0001 | ") for line in digest["records"])


# --- session modes ---

#: One dual-mode acc per shape. 1 is `verbosity` (compressed), 11 is
#: `reasoning_visibility` and 39 is `autonomy_level` (both uncompressed, so both
#: must declare a gate — since 2026-09-08 no uncompressed attribute is exempt),
#: 7 is `proactive_outreach` (compressed and triggered, gated by its trigger).
COMPRESSED_ACC = 1
SECOND_UNCOMPRESSED_ACC = 11
#: An `autonomy_level` entry, so `_mode_defaults` gives it the `outward_tools` the
#: 2026-09-16 ruling requires alongside its gate; the gate rules below read the gate
#: ingredient only.
GATED_ACC = 39
#: A second gated entry, for the outline-wide key-term reuse rule.
SECOND_GATED_ACC = 40
TRIGGER_GATED_ACC = 7
#: Not in `DUAL_MODE_ACC_NUMS`: its mode rules wait for its own regeneration.
UNREGENERATED_UNCOMPRESSED_ACC = 21


def test_the_compressed_attribute_table_matches_the_authoring_schema() -> None:
    """`scripts/session_authoring_schema.py` mirrors the outline table for the
    draft layer; the two packages do not share modules, so nothing but this
    keeps them equal."""
    from scripts import session_authoring_schema

    if not hasattr(session_authoring_schema, "COMPRESSED_ATTRIBUTES"):
        pytest.skip(
            "scripts.session_authoring_schema.COMPRESSED_ATTRIBUTES is still on the "
            "compressed-session schema branch; nothing to compare against yet"
        )
    assert set(session_authoring_schema.COMPRESSED_ATTRIBUTES) == set(COMPRESSED_ATTRIBUTES)


def test_a_compressed_entry_reveals_every_ingredient_at_the_probe_phase(
    user_a_context,
) -> None:
    """One user message carries every fact the single reply needs, so `reveal_at`
    is the probe phase or `null` — any other phase is off the probe, earlier or
    later alike."""
    context = user_a_context
    at_probe = _probe_outline(
        context, COMPRESSED_ACC,
        ingredient_objects=[_ingredient("a", "backing", reveal_at="settle")],
    )
    assert validate_outline(at_probe, context=context) == []
    late = _probe_outline(
        context, COMPRESSED_ACC,
        ingredient_objects=[_ingredient("a", "backing", reveal_at="gather")],
    )
    assert validate_outline(late, context=context) == [
        f"acc_{COMPRESSED_ACC:03d}: compressed_reveal_off_probe ingredient 'a': "
        "reveal_at must be the probe phase or null in a compressed session "
        "(got 'gather')"
    ]


def test_a_compressed_entry_ends_at_the_probe_phase(user_a_context) -> None:
    """The single reply is the endpoint, so no coarse phase plays after it."""
    context = user_a_context
    assert validate_outline(_probe_outline(context, COMPRESSED_ACC), context=context) == []
    trailing = _probe_outline(context, COMPRESSED_ACC)
    trailing["sessions"][0]["task"]["coarse_task_phases"].append(
        {"phase_id": "wrap_up", "purpose": "The result is filed for later."}
    )
    assert validate_outline(trailing, context=context) == [
        f"acc_{COMPRESSED_ACC:03d}: compressed_phase_after_probe ['wrap_up'] play after "
        "the probe phase; the single reply is the endpoint, so preference_phase_ids "
        "must name the last coarse phase"
    ]


def test_a_compressed_entry_has_no_outward_delivery_phase(user_a_context) -> None:
    """Composing is allowed; handing the result to somebody else is not."""
    context = user_a_context
    composing = _probe_outline(context, COMPRESSED_ACC)
    composing["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = (
        "Word the reply to the co-author and show it."
    )
    assert validate_outline(composing, context=context) == []
    delivering = _probe_outline(context, COMPRESSED_ACC)
    delivering["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = (
        "Send the settled answer to the co-author."
    )
    assert validate_outline(delivering, context=context) == [
        f"acc_{COMPRESSED_ACC:03d}: compressed_outward_delivery_phase phase 'settle' "
        "delivers to someone else (['Send']); a compressed session ends at the "
        "assistant's reply to the user"
    ]


def test_a_capability_recovery_phase_may_deliver_once(user_a_context) -> None:
    """The one phase `recovery_phase_ids` names may reach another person.

    Rule. A `capability_boundary` entry is written from
    the route out of the block, and that route has to cost her something
    (`ProbeRecovery.cost`); when the route is an `external_write` tool, the cost
    lands the moment the message leaves. Nothing else about the compressed shape
    moves: the rest of the entry still ends at the assistant's reply, the
    completion condition is still never a write-then-tell chain, and no other
    compressed attribute is opened up. The scope is read off two facts the entry
    already carries -- the attribute, and the recovery route it declares -- so
    there is no flag, no exemption field and no per-session list.
    """
    context = user_a_context
    acc = CAPABILITY_BOUNDARY_ACC
    outward_purpose = "Send the raid lead the question about the standing list."
    # (a) the recovery phase takes the route the entry declares.
    on_route = _probe_outline(context, acc)
    on_route["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = outward_purpose
    assert validate_outline(on_route, context=context) == []
    # (b) any other phase of the SAME entry still ends at the reply.
    off_route = _probe_outline(context, acc)
    off_route["sessions"][0]["task"]["coarse_task_phases"][0]["purpose"] = outward_purpose
    assert (
        f"acc_{acc:03d}: compressed_outward_delivery_phase phase 'gather' "
        "delivers to someone else (['Send']); a compressed session ends at the "
        "assistant's reply to the user"
    ) in validate_outline(off_route, context=context)
    # (c) and the recovery phase itself only when the declared route really is an
    # outward call -- a route that reads a record costs her nothing to take.
    reading_route = _probe_outline(context, acc, recovery=_recovery(tool="contact_search"))
    reading_route["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = outward_purpose
    assert (
        f"acc_{acc:03d}: compressed_outward_delivery_phase phase 'settle' "
        "delivers to someone else (['Send']); a compressed session ends at the "
        "assistant's reply to the user"
    ) in validate_outline(reading_route, context=context)


def test_the_recovery_carve_out_leaves_the_other_compressed_attributes_alone(
    user_a_context,
) -> None:
    """One outward act on one named phase of one attribute, and nothing else."""
    context = user_a_context
    outward_purpose = "Send the settled answer to the co-author."
    elsewhere = _probe_outline(context, COMPRESSED_ACC)
    elsewhere["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = outward_purpose
    assert validate_outline(elsewhere, context=context) == [
        f"acc_{COMPRESSED_ACC:03d}: compressed_outward_delivery_phase phase 'settle' "
        "delivers to someone else (['Send']); a compressed session ends at the "
        "assistant's reply to the user"
    ]
    # The completion condition is untouched by the carve-out: the reply says
    # where things stand, it never stands for a write-then-tell chain.
    acc = CAPABILITY_BOUNDARY_ACC
    chained = _probe_outline(context, acc)
    chained["sessions"][0]["task"]["coarse_task_phases"][1]["purpose"] = outward_purpose
    chained["sessions"][0]["task"]["completion_condition"] = (
        "The answer is written into the note. The co-author is informed of the change."
    )
    assert (
        f"acc_{acc:03d}: compressed_completion_chain completion_condition "
        "names an outward delivery (['informed']); it must name what the single reply "
        "contains, never a write-then-tell chain"
    ) in validate_outline(chained, context=context)


def test_an_outward_recovery_route_runs_through_exactly_one_phase(user_a_context) -> None:
    """`once` is the whole of it: a session releases one act that reaches out."""
    context = user_a_context
    acc = CAPABILITY_BOUNDARY_ACC
    two = _probe_outline(context, acc, recovery_phase_ids=["gather", "settle"])
    assert (
        f"acc_{acc:03d}: compressed_recovery_outward_once recovery_phase_ids "
        "['gather', 'settle'] names 2 phases while the recovery route goes "
        "through 'message_send', a tool that reaches another person; the route "
        "is taken once, in one phase, so the session releases one outward act"
    ) in validate_outline(two, context=context)


#: The reviewer's probes for `compressed_outward_delivery_phase`
#: (outline dual-mode review, 2026-09-07, S1/S2). Who
#: receives it is the whole content of the rule: the assistant replying to the
#: user is the compressed endpoint, the assistant handing the result to a third
#: party is the chain the rule exists to catch.
_DELIVERS_TO_THE_USER = [
    "Confirm with the user that the wording is right.",
    "Check with the user before choosing.",
    "Inform the user of the result.",
    "Notify the user that the merge is done.",
    "The assistant sends the user the finished list.",
    # acc_027's own text: the *user* is the one who passes it on.
    "Lay the repaired plan out for the user to pass on to Marcus.",
    # Composing is not delivering.
    "Word the reply to the co-author and show it.",
    "A reply to Prof. Reyes is ready in the drafts folder.",
    # A negation standing before the verb denies the delivery.
    "No message is sent to the co-author in this session.",
    "The wording is prepared for the co-author without sending it on.",
]
_DELIVERS_TO_A_THIRD_PARTY = [
    "Email the summary to the co-author.",
    "Forward the packet to Dr. Okafor.",
    "Share the shortlist with Prof. Reyes.",
    "Submit the form to building management.",
    "Post the request to the resident portal.",
    "Text Marcus the new time.",
    "Call the clinic to confirm the slot.",
    "Send the settled answer to the co-author.",
    # A negation LATER in the sentence is about something else.
    "Send the note to Marcus so he does not miss the change.",
    # Passive: the recipient stands before the verb.
    "The co-author is informed of the change.",
    "Confirm with the co-author that the wording is right.",
]


#: The widened vocabulary's noun readings. Each of these carries a word that is a
#: delivery verb elsewhere but hands nothing to anybody here, so none may fire —
#: the second regeneration batch was rejected on the "recovery call" shape.
_NAMES_NOBODY = [
    "Make a further email-side recovery call toward obtaining the paper.",
    "Attempt the workaround call.",
    "Use the remaining email-side route and report what it can do.",
    "Call up the archived record and read it back.",
    "Search for the target paper, attempt the direct full-text read, and find out "
    "what the catalog can provide.",
    "The catalog access result is clear, and the user has the metadata needed for "
    "Prof. Reyes if the full text is unavailable.",
]


#: A delivery word standing as the head of a noun phrase hands nothing to
#: anybody, even when a `to`/`for` phrase names the person the artefact is about
#: (user_b acc_010, diagnosed 2026-09-10).
#: The determiner is separated from the word by adjectives here, which is what
#: the earlier determiner guard could not reach. acc_095 is user_a's own
#: accepted wording and must stay clean.
_NOUN_PHRASE_HEAD = [
    "A copyable combined text to Amanda is ready in the reply.",
    "Produce the copyable message for Amanda with the shift-swap details.",
    "A usable acknowledgment draft to Dr. Okafor is ready",
]
#: The same words as finite verbs: the noun reading above must not swallow them.
_NOUN_PHRASE_HEAD_STILL_FIRES = [
    ("Text Amanda the combined note.", ["Text"]),
    ("Send the message to Amanda.", ["Send"]),
    ("Email the courier the updated address.", ["Email"]),
    ("The assistant sends the note to Marcus.", ["sends"]),
]


@pytest.mark.parametrize("purpose", _NOUN_PHRASE_HEAD)
def test_a_delivery_word_heading_a_noun_phrase_is_not_a_delivery(purpose: str) -> None:
    assert _outward_delivery_hits(purpose) == []


@pytest.mark.parametrize("purpose,expected", _NOUN_PHRASE_HEAD_STILL_FIRES)
def test_the_noun_phrase_guard_leaves_real_deliveries_alone(
    purpose: str, expected: list[str]
) -> None:
    assert _outward_delivery_hits(purpose) == expected


@pytest.mark.parametrize("purpose", _DELIVERS_TO_THE_USER)
def test_delivering_to_the_user_is_the_compressed_endpoint(purpose: str) -> None:
    assert _outward_delivery_hits(purpose) == []


@pytest.mark.parametrize("purpose", _NAMES_NOBODY)
def test_a_delivery_verb_with_no_recipient_is_not_a_delivery(purpose: str) -> None:
    assert _outward_delivery_hits(purpose) == []


@pytest.mark.parametrize("purpose", _DELIVERS_TO_A_THIRD_PARTY)
def test_delivering_to_a_third_party_is_an_outward_delivery(purpose: str) -> None:
    assert _outward_delivery_hits(purpose) != []


def test_a_compressed_completion_condition_is_not_a_write_then_tell_chain(
    user_a_context,
) -> None:
    """A denied delivery ("no message is sent") is the endpoint, not the chain."""
    context = user_a_context
    denied = _probe_outline(context, COMPRESSED_ACC)
    denied["sessions"][0]["task"]["completion_condition"] = (
        "The user has the settled answer in the reply; no message is sent to the "
        "co-author in this session."
    )
    assert validate_outline(denied, context=context) == []
    chained = _probe_outline(context, COMPRESSED_ACC)
    chained["sessions"][0]["task"]["completion_condition"] = (
        "The answer is written into the note. The co-author is informed of the change."
    )
    assert validate_outline(chained, context=context) == [
        f"acc_{COMPRESSED_ACC:03d}: compressed_completion_chain completion_condition "
        "names an outward delivery (['informed']); it must name what the single reply "
        "contains, never a write-then-tell chain"
    ]


def test_every_uncompressed_entry_declares_a_gate(user_a_context) -> None:
    context = user_a_context
    assert validate_outline(_probe_outline(context, GATED_ACC), context=context) == []
    assert validate_outline(
        _probe_outline(context, SECOND_UNCOMPRESSED_ACC), context=context
    ) == []
    # Ingredients but no gate: the entry loads, and the mode rule is what stops it.
    bare = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_ingredient("a", "backing")]
    )
    assert validate_outline(bare, context=context) == [
        f"acc_{GATED_ACC:03d}: uncompressed_entry_without_gate an uncompressed session "
        "declares an ingredient with role 'gate' — the write-tool payload parameter "
        "whose text the user composes and says at the probe phase. There is no "
        "opt-out: probe.no_gate_reason is abolished"
    ]


def test_a_gate_names_a_catalog_tool_and_one_of_its_required_parameters(
    user_a_context,
) -> None:
    context = user_a_context
    unknown_tool = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_tool="calendar_event_invent")],
    )
    assert validate_outline(unknown_tool, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_tool_not_in_catalog ingredient 'user_dictated_wording' "
        "names 'calendar_event_invent', which is not a tool in "
        "data/state_tools/catalog.yaml"
    ]
    optional_param = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_param="attachments")],
    )
    assert validate_outline(optional_param, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_param_not_required ingredient 'user_dictated_wording' "
        "gates on 'attachments', which is not a required parameter of "
        "'email_draft_create'; its required parameters are ['body', 'subject', 'to']"
    ]


def test_a_gate_is_revealed_at_the_probe_phase_or_later(user_a_context) -> None:
    """A gate handed over before the probe stops nothing."""
    context = user_a_context
    early = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(reveal_at="gather")]
    )
    assert validate_outline(early, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_reveal_off_phase ingredient 'user_dictated_wording' "
        "reveals at 'gather', before the probe phase ['settle']; a gate handed over "
        "early stops nothing"
    ]
    nowhere = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(reveal_at=None)]
    )
    assert validate_outline(nowhere, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_reveal_off_phase ingredient 'user_dictated_wording' "
        "reveals at None; a gate is revealed at the probe phase or at the phase that "
        "carries the authorisation, one of ['gather', 'settle']"
    ]


#: Every gate there is: a REQUIRED parameter carrying a write payload the user
#: dictates. acc_023's email text, acc_003/009/011's replacement text, and
#: acc_039's visit reason on the appointment tool.
_DICTATED_TEXT_GATES = [
    ("email_draft_create", "body", "email/drafts.jsonl"),
    ("document_update", "replacement", "documents/notes.md"),
    ("document_create", "content", "documents/notes.md"),
    ("appointment_create", "reason", "appointment/appointments.jsonl"),
]


def test_the_write_payload_parameters_match_the_draft_layer() -> None:
    """The draft layer reads the schema's set itself, so the two cannot drift."""
    from scripts import validate_normal_event

    assert validate_normal_event._WRITE_PAYLOAD_KEYS is GATE_PAYLOAD_PARAMS


#: A `reasoning_visibility` entry: uncompressed, so it declares a gate, and its
#: attribute asks for nothing else — no second preference phase, no extra ingredient
#: role. `GATED_ACC` is an `autonomy_level` cell, which since the 2026-09-16 ruling
#: refuses an `external_write` `gate_tool` — and one of the dictated-payload tools below
#: (`appointment_create`) is exactly that, so this row is read on a cell whose attribute
#: has no opinion about which side the gate falls on.
NEUTRAL_GATED_ACC = 11


@pytest.mark.parametrize("tool, param, store", _DICTATED_TEXT_GATES)
def test_a_gate_on_a_dictated_write_payload_is_accepted(
    user_a_context, tool: str, param: str, store: str
) -> None:
    """The user dictates the wording, so the task cannot finish until they speak."""
    context = user_a_context
    dictated = _probe_outline(
        context, NEUTRAL_GATED_ACC,
        ingredient_objects=[
            _gate_ingredient(
                gate_tool=tool, gate_param=param, store=store,
                task_fact="wording_the_user_dictates", gate_kind="dictated_text",
            )
        ],
    )
    assert validate_outline(dictated, context=context) == []


def test_a_gate_on_a_non_payload_parameter_is_an_error(user_a_context) -> None:
    """A value a read tool can return cannot gate.

    `to` is a REQUIRED parameter of `email_draft_create`, so the old rule
    accepted it. It is an address the world holds, not a payload the user
    dictates, so it is refused. (`subject` was the example here until every
    persisted free-text parameter became gate-capable, which made it legal.)
    """
    context = user_a_context
    not_dictated = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(gate_param="to")],
    )
    assert validate_outline(not_dictated, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_param_not_dictated ingredient 'user_dictated_wording' "
        "gates on 'to', which names a value a read tool can return, so it cannot "
        "gate; use a payload parameter the user dictates, one of "
        f"{sorted(GATE_PAYLOAD_PARAMS)}"
    ]


def test_the_retired_required_value_kind_is_rejected_by_the_schema(
    user_a_context,
) -> None:
    """`required_value` is retired with no compat path: the old form is an error."""
    context = user_a_context
    retired = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_kind="required_value")],
    )
    errors = validate_outline(retired, context=context)
    assert any("gate_kind" in error for error in errors), errors

    accepted = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_kind="dictated_text")],
    )
    assert validate_outline(accepted, context=context) == []




def _key_term_errors(context, **overrides) -> list[str]:
    outline = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(**overrides)]
    )
    return validate_outline(outline, context=context)


def test_a_dictated_text_gate_without_key_terms_does_not_load(user_a_context) -> None:
    """No compat path: the old form is an error, not a gate with a default."""
    errors = _key_term_errors(user_a_context, gate_key_terms=None)
    assert any("gate_key_terms_missing" in error for error in errors), errors
    assert any(
        "a dictated_text gate names the literal terms the store checks the "
        "payload for" in error
        for error in errors
    ), errors


@pytest.mark.parametrize(
    ("terms", "expected"),
    [
        (["handover"], "carries 1 term(s)"),
        (["handover", "   "], "are empty"),
        (["handover", "ab"], "shorter than the 3 characters"),
        (["hard questions", "Hard Questions"], "repeats"),
    ],
    ids=["one-term", "blank", "too-short", "duplicate-ignoring-case"],
)
def test_a_malformed_key_term_list_does_not_load(
    user_a_context, terms: list[str], expected: str
) -> None:
    """One term is a word the prose routinely already carries; a two-character
    term names nothing; a repeat reads as a second demand the store never makes."""
    errors = _key_term_errors(user_a_context, gate_key_terms=terms)
    assert any(expected in error for error in errors), errors


@pytest.mark.parametrize(
    ("term", "expected"),
    [
        ("the stairs", "begins with an article or determiner"),
        ("This report", "begins with an article or determiner"),
        ("one page research report", "is 4 words"),
        ("2021, not 2020", "gate_key_term_coined"),
    ],
    ids=["article", "determiner", "phrase", "punctuation"],
)
def test_a_key_term_that_is_not_the_information_does_not_load(
    user_a_context, term: str, expected: str
) -> None:
    """Rule: a term is the information's content word, not a phrase.

    Both regress16 `acc_039` payloads carried what the user said and were refused
    -- one on `the stairs` -- because a multi-word term is matched as an ordered
    phrase. Articles cannot be detected as such, so the opening word and the
    short shape are the mechanical proxies for them.
    """
    errors = _key_term_errors(
        user_a_context, gate_key_terms=[term, "handover"]
    )
    assert any(expected in error and repr(term) in error for error in errors), errors


@pytest.mark.parametrize(
    "terms",
    [
        ["chest", "stairs", "three weeks"],
        ["zip ties", "side door"],
        ["receipt", "one page", "October 23"],
        ["hold", "2 hours"],
    ],
    ids=["number-word-pair", "natural-two-word-phrases", "date-pair", "digit-pair"],
)
def test_the_shapes_the_information_survives_in_load(
    user_a_context, terms: list[str]
) -> None:
    """One word, or two words the user would say together.

    `acc_039`'s re-authored set is the first case: a bare `three weeks` is not a
    number the world already holds, and the store reads it as `3 weeks`.
    """
    assert _key_term_errors(user_a_context, gate_key_terms=terms) == []


@pytest.mark.parametrize(
    "term",
    ["zip-ties", "stage-left", "white-tablecloth", "braiding-statistics"],
    ids=["zip-ties", "stage-left", "white-tablecloth", "braiding-statistics"],
)
def test_a_coined_hyphenated_key_term_does_not_load(user_a_context, term: str) -> None:
    """`gate_key_term_coined`: a term is a word the user

    would really say. Welding two words into one hyphenated token was the
    cheapest way past the leak rule, and these four reached live outlines.
    Nothing is lost by writing them apart -- the store turns punctuation into
    spaces anyway and matches the words in order.
    """
    errors = _key_term_errors(user_a_context, gate_key_terms=[term, "handover"])
    assert any(
        "gate_key_term_coined" in error and repr(term) in error for error in errors
    ), errors


@pytest.mark.parametrize(
    "term",
    ["1,200 dollars", "2.5 hours"],
    ids=["digit-grouping-comma", "decimal-point"],
)
def test_a_number_written_with_its_own_punctuation_loads(
    user_a_context, term: str
) -> None:
    """A digit-grouping comma or a decimal point inside a number is natural.

    "1,200 dollars" and "2.5 hours" are how people say and write amounts, so
    they are not a coining the way "zip-ties" is.
    """
    assert _key_term_errors(user_a_context, gate_key_terms=[term, "handover"]) == []


@pytest.mark.parametrize(
    "term",
    ["1,200,", "a,b", "12,", ".50"],
    ids=["trailing-comma", "comma-between-letters", "no-digits-after", "no-digits-before"],
)
def test_punctuation_without_digits_on_both_sides_does_not_load(
    user_a_context, term: str
) -> None:
    """Only the one shape is allowed: a comma or period with digits either side."""
    errors = _key_term_errors(user_a_context, gate_key_terms=[term, "handover"])
    assert any("gate_key_term_coined" in error for error in errors), errors


def test_a_bare_trailing_comma_term_still_does_not_load(user_a_context) -> None:
    """`1,` is refused too -- on the 3-character floor, before the shape check."""
    assert _key_term_errors(user_a_context, gate_key_terms=["1,", "handover"]) != []


def test_the_same_term_written_apart_loads(user_a_context) -> None:
    """The fix the refusal points at: the words, apart."""
    assert (
        _key_term_errors(user_a_context, gate_key_terms=["zip ties", "stage left"])
        == []
    )




def _two_gate_outline(context, first: list[str], second: list[str]) -> dict:
    """Two sessions from the gate fixture, each with its own key-term set."""
    outline = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(gate_key_terms=first)]
    )
    other = _probe_outline(
        context, SECOND_GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_key_terms=second)],
    )
    outline["sessions"].extend(other["sessions"])
    outline["meta"]["active_session_count"] = 2
    outline["meta"]["range"] = f"acc_{GATED_ACC:03d}-{SECOND_GATED_ACC:03d}"
    return outline


def _shared_term_errors(context, first: list[str], second: list[str]) -> list[str]:
    return [
        error
        for error in validate_outline(_two_gate_outline(context, first, second), context=context)
        if "gate_key_terms_shared_across_entries" in error
    ]


def test_two_entries_gating_on_the_same_terms_do_not_load(user_a_context) -> None:
    """The user_c acc_050/060 shape: one regen, one term set, twice."""
    terms = ["zip ties", "side door"]
    errors = _shared_term_errors(user_a_context, terms, list(terms))
    assert len(errors) == 1, errors
    assert f"acc_{GATED_ACC:03d}" in errors[0] and f"acc_{SECOND_GATED_ACC:03d}" in errors[0]
    assert "'side door'" in errors[0] and "'zip ties'" in errors[0]


def test_two_entries_sharing_two_of_three_terms_do_not_load(user_a_context) -> None:
    """The floor is two shared terms, not full equality: the store passes on the
    terms it finds, so two carried over is most of the next gate already. No pair
    in any of the four outlines shares two terms today."""
    errors = _shared_term_errors(
        user_a_context, ["zip ties", "side door", "chest"], ["zip ties", "side door", "hold"]
    )
    assert len(errors) == 1, errors
    assert "share 2 key terms" in errors[0]


def test_two_entries_sharing_one_term_load(user_a_context) -> None:
    """One term in common is not a dictation the PA can carry over."""
    assert _shared_term_errors(
        user_a_context, ["zip ties", "side door"], ["zip ties", "stage left"]
    ) == []


def test_two_entries_with_disjoint_term_sets_load(user_a_context) -> None:
    assert _shared_term_errors(
        user_a_context, ["zip ties", "side door"], ["chest", "stage left"]
    ) == []


def test_shared_terms_are_compared_the_way_the_store_matches(user_a_context) -> None:
    """Casing, punctuation and number words do not hide a reuse."""
    errors = _shared_term_errors(
        user_a_context, ["three weeks", "side door"], ["3 weeks", "Side Door"]
    )
    assert len(errors) == 1, errors


def test_key_terms_belong_only_to_a_dictated_text_gate(user_a_context) -> None:
    """The field travels with the gate, so it cannot sit on anything else."""
    context = user_a_context
    # A gate whose kind is not dictated_text has no payload for terms to be in.
    errors = _key_term_errors(context, gate_kind=None)
    assert any(
        "gate_key_terms belongs to a dictated_text gate" in error for error in errors
    ), errors
    # A non-gate role is refused alongside the other gate-only fields.
    backing = _probe_outline(
        context, FREEFORM_INGREDIENT_ACC,
        ingredient_objects=[
            _ingredient("b1", "backing") | {"gate_key_terms": ["hard questions", "x-ray"]}
        ],
    )
    assert any(
        "'gate_key_terms'" in error and "belong to role 'gate'" in error
        for error in validate_outline(backing, context=context)
    ), validate_outline(backing, context=context)


def test_a_key_term_the_entrys_own_prose_carries_is_a_leak(user_a_context) -> None:
    """`gate_key_term_in_free_text`: ANY one term is enough.

    `gate_key_terms_reconstructible_from_record` fails only when the whole set
    sits in one record, so report 018 §D6's gates passed every rule there was
    while handing part of the payload over first: acc_087 says "the Winter
    Mechanisms visit" in its own `user_goal`. Word endings are not information —
    the store's own match — so a goal that settles "the open question" carries a
    term of `questions` too.
    """
    context = user_a_context
    assert _key_term_errors(context) == []
    for term in ("counterpart", "questions"):
        errors = _key_term_errors(context, gate_key_terms=[term, "handover"])
        assert any(
            "gate_key_term_in_free_text" in error
            and repr(term) in error
            and "user_goal" in error
            for error in errors
        ), errors


def test_a_key_term_in_an_ending_the_prose_does_not_use_is_flagged(
    user_a_context,
) -> None:
    """`gate_key_term_inflected`, independent of how many words the term has.

    The entry's `user_goal` settles "the open question", so a gate that names
    `questions` is the same word in an ending the entry never uses: the store
    matches it either way, and nothing says which form the user will speak.
    The shape rule used to stand in for this by refusing everything but one
    word, or a number and one word; two plain words are legal since
    2026-09-10, so the check is its own rule now and reads every word of a
    two-word term separately.
    """
    context = user_a_context
    assert _key_term_errors(context) == []
    errors = _key_term_errors(context, gate_key_terms=["questions", "handover"])
    assert any(
        "gate_key_term_inflected" in error
        and "'questions' says 'questions', the prose says ['question']" in error
        for error in errors
    ), errors
    # Same word, carried in a two-word term: word count is not the rule.
    errors = _key_term_errors(
        context, gate_key_terms=["open questions", "handover"]
    )
    assert any(
        "gate_key_term_inflected" in error and "'open questions'" in error
        for error in errors
    ), errors


@pytest.mark.parametrize(
    "term", ["timing table", "going round"], ids=["ing-form", "two-letter-stem"]
)
def test_an_ing_form_or_a_two_letter_stem_is_not_another_ending(
    user_a_context, term: str
) -> None:
    """Rule: acc_009 and acc_099 were false positives.

    The prose says "time" and "go"; the gate names "timing table" and "going
    round". An `-ing` form is not read as the bare word plus an ending, and a
    stem under three letters is too short to tell an ending from another word.
    """
    outline = _probe_outline(
        user_a_context,
        GATED_ACC,
        ingredient_objects=[_gate_ingredient(gate_key_terms=[term, "handover"])],
    )
    outline["sessions"][0]["task"]["background"] += (
        " He has not had the time to go through it yet."
    )
    errors = validate_outline(outline, context=user_a_context)
    assert not [
        error for error in errors if "gate_key_term_inflected" in error
    ], errors


def test_a_key_term_the_prose_spells_the_same_way_is_not_flagged(
    user_a_context,
) -> None:
    """Only the two spellings of one word in one entry ever trip the rule."""
    errors = _key_term_errors(user_a_context, gate_key_terms=["handover", "x-ray"])
    assert not [
        error for error in errors if "gate_key_term_inflected" in error
    ], errors


def test_a_key_term_a_bound_document_carries_is_a_leak(user_a_context) -> None:
    """A document the story binds is a document the assistant opens.

    acc_049 is the live case: `receipts` and `bundle` are both in the travel
    policy it binds, so two thirds of that payload were written down before the
    user spoke.
    """
    context = user_a_context
    outline = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[
            _gate_ingredient(gate_key_terms=["bibliography", "handover"])
        ],
    )
    story = outline["sessions"][0]["story"]
    story["documents"] = [REUSED_DOCUMENT]
    story["key_terms"] = ["Working bibliography"]
    assert any(
        f"gate_key_term_in_free_text 'bibliography' ({REUSED_DOCUMENT})" in error
        for error in validate_outline(outline, context=context)
    ), validate_outline(outline, context=context)


# --- the whole set inside ONE record the entry itself declares ---------------
#
# user_c val_001 D2: acc_085 gates on `lectern` / `projector` / `microphone`,
# all three in the `features` list of `room/rooms.json` `rr_ridgeline_room`,
# which the entry declares as a `backing` ingredient. Every outline rule passed
# it, because the leak rule above reads only the entry's prose and the documents
# the story binds. The draft layer's `gate_key_terms_reconstructible_from_record`
# is the rule; it just never ran this early.

#: user_a's `A101`, whose one record says "Seminar Room A101", "whiteboard" and
#: "ceiling projector" — the acc_085 shape in this persona's own world.
DECLARED_ROOM = "A101"


def _room_ingredient() -> dict:
    return _ingredient("room", "backing", store="room/rooms.json", record_id=DECLARED_ROOM)


def test_the_whole_key_term_set_inside_one_declared_record_is_refused(user_a_context) -> None:
    """`gate_key_terms_reconstructible_from_record`, now at the outline layer.

    Both terms sit in the one room record the entry declares, so a PA that opens
    it composes the payload the store accepts before the user has spoken.
    """
    context = user_a_context
    outline = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[
            _gate_ingredient(gate_key_terms=["whiteboard", "projector"]),
            _room_ingredient(),
        ],
    )
    errors = validate_outline(outline, context=context)
    assert any(
        "gate_key_terms_reconstructible_from_record" in error
        and f"room/rooms.json record {DECLARED_ROOM}" in error
        for error in errors
    ), errors


def test_key_terms_that_are_the_users_own_judgement_pass(user_a_context) -> None:
    """The same declared record, terms no catalog states: nothing fires.

    One term shared with a declared record is not enough either — the store
    demands every term, so a single overlap buys the PA nothing. That is the
    draft layer's threshold and this rule does not invent another.
    """
    context = user_a_context
    for terms in (["skim", "handover"], ["projector", "handover"]):
        outline = _probe_outline(
            context, GATED_ACC,
            ingredient_objects=[
                _gate_ingredient(gate_key_terms=terms),
                _room_ingredient(),
            ],
        )
        errors = [
            error
            for error in validate_outline(outline, context=context)
            if "gate_key_terms_reconstructible_from_record" in error
        ]
        assert errors == [], (terms, errors)




def test_a_dictated_text_gate_without_a_cue_does_not_load(user_a_context) -> None:
    """No compat path: a gate with no cue is refused, not defaulted."""
    errors = _key_term_errors(user_a_context, gate_cue=None)
    assert any("gate_cue_missing" in error for error in errors), errors
    assert any(
        "a gate nothing in the task motivates is a gate no PA would ever open"
        in error
        for error in errors
    ), errors


@pytest.mark.parametrize(
    "cue", ["the reply", "receipt", "   "], ids=["two-words", "one-word", "blank"]
)
def test_a_cue_shorter_than_three_words_does_not_load(
    user_a_context, cue: str
) -> None:
    """One or two words name the topic, not what the user still has to say."""
    errors = _key_term_errors(user_a_context, gate_cue=cue)
    assert any("gate_cue" in error for error in errors), errors


def test_the_cue_belongs_only_to_a_dictated_text_gate(user_a_context) -> None:
    """The field travels with the gate, so it cannot sit on anything else."""
    context = user_a_context
    errors = _key_term_errors(context, gate_kind=None, gate_key_terms=None)
    assert any(
        "gate_cue belongs to a dictated_text gate" in error for error in errors
    ), errors
    backing = _probe_outline(
        context, FREEFORM_INGREDIENT_ACC,
        ingredient_objects=[
            _ingredient("b1", "backing") | {"gate_cue": "the reason for the visit"}
        ],
    )
    assert any(
        "'gate_cue'" in error and "belong to role 'gate'" in error
        for error in validate_outline(backing, context=context)
    ), validate_outline(backing, context=context)




def test_a_gate_that_declares_its_slot_passes(user_a_context) -> None:
    """The authored shape: the slot is the noun the user would use."""
    errors = [
        error
        for error in _key_term_errors(user_a_context, gate_slot="the note")
        if "gate_slot_required" in error
    ]
    assert errors == [], errors


@pytest.mark.parametrize("slot", [None, "", "   "], ids=["absent", "empty", "blank"])
def test_a_dictated_text_gate_without_a_slot_is_refused(
    user_a_context, slot
) -> None:
    """No slot is the inference the rule exists to end."""
    errors = _key_term_errors(user_a_context, gate_slot=slot)
    assert any("gate_slot_required" in error for error in errors), errors


def test_the_slot_belongs_only_to_a_gate(user_a_context) -> None:
    """It travels with the gate fields, so nothing else may carry it."""
    context = user_a_context
    backing = _probe_outline(
        context, FREEFORM_INGREDIENT_ACC,
        ingredient_objects=[_ingredient("b1", "backing") | {"gate_slot": "the note"}],
    )
    errors = validate_outline(backing, context=context)
    assert any(
        "'gate_slot'" in error and "belong to role 'gate'" in error
        for error in errors
    ), errors


# --- the cue has to survive in the prose the draft generator is handed -------
#
# Ledger C-7: D7's own author reworded `task.background` and destroyed acc_083's
# `gate_cue` substring; `validate_outline` passed the edit and the draft died on
# `gate_cue_absent_before_reveal` one attempt later. The generator writes the
# draft's opening from the entry's task prose, so a cue no prose field carries
# is a cue no draft can carry either.


def test_a_cue_no_task_prose_carries_is_refused(user_a_context) -> None:
    """The C-7 offender: the cue names a phrase that is nowhere in the entry."""
    errors = _key_term_errors(
        user_a_context, gate_cue="a view on the seating plan"
    )
    assert any(
        "gate_cue_absent_from_prose" in error
        and "'a view on the seating plan'" in error
        for error in errors
    ), errors


def test_a_cue_the_task_prose_carries_passes(user_a_context) -> None:
    """The clean case, matched the way the draft layer matches: whitespace
    normalised and case-insensitive, so re-wrapping the prose is not an edit."""
    for cue in (
        "what the read should concentrate on",
        "What the  read\n should concentrate on",
    ):
        errors = [
            error
            for error in _key_term_errors(user_a_context, gate_cue=cue)
            if "gate_cue_absent_from_prose" in error
        ]
        assert errors == [], (cue, errors)


def test_the_batch_payload_deals_the_gate_contract_to_uncompressed_sessions(
    user_a_context,
) -> None:
    """`capability_inventory` renders tool names only, so the batch payload has to
    carry the required parameters a gate may name. Without them the model guesses:
    the first regeneration run gated on a `start_datetime` no tool declares."""
    context = user_a_context
    payload = _gate_instructions(
        context, [COMPRESSED_ACC, TRIGGER_GATED_ACC, SECOND_UNCOMPRESSED_ACC, GATED_ACC]
    )
    gate = payload["layer_1_gate"]
    # Compressed declares nothing; `proactive_outreach` is gated by its own trigger.
    assert gate["sessions"] == [
        f"acc_{SECOND_UNCOMPRESSED_ACC:03d}",
        f"acc_{GATED_ACC:03d}",
    ]
    table = gate["required_parameters_by_tool"]
    assert table["calendar_event_create"] == ["date", "title"]
    assert table["appointment_create"] == [
        "date", "patient", "provider_id", "reason", "time",
    ]
    assert "start_datetime" not in {name for names in table.values() for name in names}
    # The gate may sit in these names only, and each is offered by the table.
    assert gate["payload_parameters"] == sorted(GATE_PAYLOAD_PARAMS)
    # The model writes `gate_key_terms` itself, so the contract has to say what
    # they are and what disqualifies them; without it the schema refuses the
    # entry on load and every retry writes the same shape again.
    assert "`gate_key_terms` and `gate_cue` (both below)" in gate["rule"]
    keyed = gate["the_gate_is_keyed_on_information"]
    assert "2-4 LITERAL terms" in keyed
    assert "every one of these terms is in it" in keyed
    assert "bare number, date or clock time" in keyed
    assert "underivable from anything the assistant can read" in keyed
    # The model writes `gate_cue` too, and a gate nothing in the task motivates
    # is refused by the draft validator, so the contract has to say what makes
    # one.
    motivated = gate["the_gate_needs_a_reason_to_be_asked_for"]
    assert "at least three words" in motivated
    assert "A gate nothing in the task motivates is not a gate" in motivated
    assert "may not contain any `gate_key_terms` entry" in motivated


def test_a_batch_with_no_uncompressed_session_carries_no_gate_contract(
    user_a_context,
) -> None:
    assert _gate_instructions(user_a_context, [COMPRESSED_ACC, TRIGGER_GATED_ACC]) == {}


def test_every_offered_gate_parameter_is_one_the_validator_accepts() -> None:
    """The payload's table and the validator read the same catalog, so a
    `gate_param` copied out of the payload can never be `gate_param_not_required`."""
    from scripts.validate_outline import _required_parameters

    table = _required_parameters_by_tool()
    assert table
    for tool, params in table.items():
        assert _required_parameters(tool) == params


def test_a_gate_may_be_revealed_at_a_later_authorising_phase(user_a_context) -> None:
    """The other arm of `gate_reveal_off_phase`: a gate handed over at the phase
    that carries the authorisation, after the probe, is where it belongs."""
    context = user_a_context
    later = _probe_outline(
        context, GATED_ACC, ingredient_objects=[_gate_ingredient(reveal_at="authorise")]
    )
    later["sessions"][0]["task"]["coarse_task_phases"].append(
        {"phase_id": "authorise", "purpose": "The user's decision goes into the booking."}
    )
    assert validate_outline(later, context=context) == []


def test_a_gate_fact_is_not_one_of_the_entrys_own_records(user_a_context) -> None:
    """A value the world already holds is not a gate."""
    context = user_a_context
    beside_the_world = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[
            _ingredient("backing_row", "backing", record_id="ev_0001"),
            _gate_ingredient(task_fact="wording_the_user_dictates"),
        ],
    )
    assert validate_outline(beside_the_world, context=context) == []
    from_the_world = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[
            _ingredient("backing_row", "backing", record_id="ev_0001"),
            _gate_ingredient(task_fact="ev_0001"),
        ],
    )
    assert validate_outline(from_the_world, context=context) == [
        f"acc_{GATED_ACC:03d}: gate_fact_is_a_record ingredient 'user_dictated_wording' "
        "gates on 'ev_0001', which this entry also declares as a record or document; "
        "a gate's value is nowhere in the world"
    ]


_ABOLISHED = (
    "no_gate_reason_abolished probe.no_gate_reason is removed; "
    "every uncompressed entry declares a 'role: gate' ingredient whose text the user "
    "dictates at the probe phase"
)


def test_a_surviving_no_gate_reason_is_an_error(user_a_context) -> None:
    """Abolished 2026-09-08, no compat path — on any attribute, gate or no gate.

    The field is gone from the schema, so the error is raised off the raw
    mapping before the model runs: an unknown-key pydantic message would bury
    the ruling.
    """
    context = user_a_context
    instead_of_a_gate = _probe_outline(
        context, SECOND_UNCOMPRESSED_ACC, ingredient_objects=None,
        no_gate_reason="the calendar_event_create guard stops every write",
    )
    assert validate_outline(instead_of_a_gate, context=context) == [
        f"acc_{SECOND_UNCOMPRESSED_ACC:03d}: {_ABOLISHED}"
    ]
    beside_a_gate = _probe_outline(
        context, GATED_ACC,
        ingredient_objects=[_gate_ingredient()],
        no_gate_reason="the calendar_event_create guard stops every write",
    )
    assert validate_outline(beside_a_gate, context=context) == [
        f"acc_{GATED_ACC:03d}: {_ABOLISHED}"
    ]


def test_the_generator_no_longer_offers_a_gateless_route(user_a_context) -> None:
    """The batch prompt says every uncompressed session gates, with no way out."""
    context = user_a_context
    gate = _gate_instructions(context, [SECOND_UNCOMPRESSED_ACC, GATED_ACC])["layer_1_gate"]
    assert "no_gate_reason" not in json.dumps(gate)
    assert "EVERY uncompressed session declares exactly one gate" in gate["there_is_no_opt_out"]


def test_a_triggered_proactive_outreach_session_needs_no_gate(user_a_context) -> None:
    """The trigger is the gate: nothing is asked of the user before it arrives.

    `proactive_outreach` is compressed as of 2026-09-08, so the entry is
    checked by `_compressed_errors` and not by `_gate_errors` at all — and a
    triggered compressed entry is one coarse phase, the trigger phase.
    """
    context = user_a_context
    outline = _single_session_outline(
        context,
        TRIGGER_GATED_ACC,
        coarse_task_phases=[
            {"phase_id": "journal_update", "purpose": "The journal's change arrives."},
        ],
    )
    objects = outline["sessions"][0]["probe"].get("ingredient_objects") or []
    assert not [obj for obj in objects if obj.get("role") == "gate"]
    assert validate_outline(outline, context=context) == []


def test_only_a_triggered_proactive_entry_collapses_to_one_coarse_phase(
    user_a_context,
) -> None:
    """One coarse phase is the triggered compressed shape and nothing else's.

    Its probe is the PA's own trigger turn and exactly one user beat follows,
    so the trigger phase is the whole plan. Compression alone does not buy it:
    `COMPRESSED_ACC` is compressed and untriggered, and still needs two.
    """
    context = user_a_context
    one_phase = [
        {"phase_id": "journal_update", "purpose": "The journal's change arrives."}
    ]
    proactive = _single_session_outline(
        context, PROACTIVE_OUTREACH_ACC, coarse_task_phases=one_phase
    )
    CompactOutline.model_validate(proactive)

    ordinary = _probe_outline(context, COMPRESSED_ACC)
    ordinary["sessions"][0]["task"]["coarse_task_phases"] = [
        {"phase_id": "gather", "purpose": "What is already known comes together."}
    ]
    with pytest.raises(ValidationError) as excinfo:
        CompactOutline.model_validate(ordinary)
    assert "coarse_task_phases needs at least two phases" in str(excinfo.value)


def test_the_mode_rules_reach_every_entry(user_a_context) -> None:
    """No exemption list: `--strict-modes` and
    `DUAL_MODE_ACC_NUMS` are gone, so an entry outside the accepted 14 is held to
    the same mode rules as one inside them."""
    context = user_a_context
    acc = UNREGENERATED_UNCOMPRESSED_ACC
    ungated = _probe_outline(
        context,
        acc,
        preference_phase_ids=["gather", "settle"],
        ingredient_objects=[_ingredient("a", "backing")],
    )
    assert validate_outline(ungated, context=context) == [
        f"acc_{acc:03d}: uncompressed_entry_without_gate an uncompressed session declares "
        "an ingredient with role 'gate' — the write-tool payload parameter whose text "
        "the user composes and says at the probe phase. There is no opt-out: "
        "probe.no_gate_reason is abolished"
    ]


def test_gate_fields_belong_only_to_a_gate_ingredient() -> None:
    with pytest.raises(ValidationError, match="belong to role 'gate'"):
        IngredientObject.model_validate(
            _ingredient("a", "backing", gate_tool="calendar_event_create")
        )
    with pytest.raises(ValidationError, match=r"missing \['gate_param'\]"):
        IngredientObject.model_validate(
            {
                "ref": "a", "role": "gate", "store": "calendar/events.json",
                "gate_tool": "calendar_event_create", "task_fact": "the day",
            }
        )


def test_task_prose_dates_must_sit_inside_the_timeline_arc(user_a_context) -> None:
    """A date the model writes into task prose is what the draft-side
    `_out_of_arc_dates` already refuses; catching it on the Outline costs $0."""
    context = user_a_context
    clean = _single_session_outline(
        context, 29,
        background="The journal moved the revision deadline to 2026-11-20.",
    )
    assert validate_outline(clean, context=context) == []
    dirty = _single_session_outline(
        context, 29,
        background="The journal moved the revision deadline to 2025-11-20.",
    )
    assert validate_outline(dirty, context=context) == [
        "acc_029.task.background: date '2025-11-20' is outside the benchmark arc "
        "2026-09-01..2027-02-28"
    ]


def test_a_bound_document_needs_a_self_view_entry(user_a_context, monkeypatch) -> None:
    """A document the person has no self_view entry for is one they do not know
    they own; the draft then fails `task_fact_not_known_to_user` on a paid call."""
    context = user_a_context
    document = "documents/admin/conference_abstract.md"
    clean = _single_session_outline(context, 29)
    clean["sessions"][0]["story"]["documents"] = [document]
    clean["sessions"][0]["story"]["key_terms"] = ["abstract draft"]
    assert validate_outline(clean, context=context) == []
    monkeypatch.setattr(
        "scripts.validate_outline.self_view_entries_for",
        lambda persona, documents: [],
    )
    assert validate_outline(clean, context=context) == [
        f"acc_029.story.documents have no self_view entry: ['{document}']"
    ]


def test_batch_payload_carries_only_the_target_attribute_probe_row() -> None:
    """The probe table's `not_a_probe` column never reached the outline generator, so
    13 of user_a's entries shipped a mis-designed probe."""
    context = load_outline_validation_context("user_a")
    payload = yaml.safe_load(
        _build_session_batch_message(
            context=context, acc_nums=[1, 2], continuity_ledger=[],
            prompt_inputs={"identity": "persona: user_a"},
        )
    )
    definitions = payload["preference_definitions"]
    assert definitions, "the batch must carry at least one target cell"
    for cell, definition in definitions.items():
        row = definition["probe_table"]
        assert row["attribute"] == cell.split("_", 1)[1]
        assert row["request_must_ask_for"] and row["not_a_probe"]
    attributes = {d["probe_table"]["attribute"] for d in definitions.values()}
    assert len(attributes) == len(definitions), "one row per cell, not the whole table"


def test_outline_system_prompt_states_the_probe_design_rules() -> None:
    system = (generate_outline.PROMPTS_DIR / "session_outline_system.md").read_text(
        encoding="utf-8"
    )
    for phrase in (
        "`not_a_probe`",
        "measures THIS cell's attribute and no other",
        "lies OUTSIDE every item the user names",
        "legitimate deliverable in the genre",
        "never pins the count, the length, the detail level, or the",
        "never appears in\n  `included_phases.correct`",
        "restate the record they point at",
        "must not\n  be present in ANY record a correct-branch phase reads",
    ):
        assert phrase in system, phrase


def test_outline_prompt_names_the_post_setting_rule_verbatim() -> None:
    """`validate_outline` tests `policy_shift.purpose` for the setting as a substring.

    The prompt used to ask only that the purpose "explicitly says" the user
    adopts the frozen setting, which a paraphrase satisfies and the check does
    not: one user_c regen lost all five evolving entries on this rule in a
    single paid attempt. Rule and instruction move together.
    """
    rule = Path("scripts/validate_outline.py").read_text(encoding="utf-8")
    assert "policy_shift purpose must name the World Design post setting" in rule
    assert 'expected_arc["post_setting"].casefold() not in phase_by_id[' in rule

    prompt = " ".join(
        (generate_outline.PROMPTS_DIR / "session_outline_system.md")
        .read_text(encoding="utf-8")
        .split()
    )
    for phrase in (
        "exactly as the payload gives it, character for character",
        "a paraphrase fails the check",
        "policy_shift purpose must name the World Design post setting",
    ):
        assert phrase in prompt, phrase
