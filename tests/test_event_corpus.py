from __future__ import annotations

from scripts.validate_event_corpus import (
    CorpusMetricRecord,
    normal_progress,
    validate_corpus_records,
)


def _record(index: int, kind: str, pattern: str) -> CorpusMetricRecord:
    is_dense = index < 75
    has_state = index < 45
    return CorpusMetricRecord(
        event_id=(f"acc_{index + 1:03d}" if kind == "normal" else f"evolv_{index + 1:02d}"),
        event_kind=kind,
        meaningful_exchange_count=7,
        atomic_step_count=5,
        dependent_atomic_step_count=2 if index < 60 else 1,
        tool_call_count=3 if is_dense else 1,
        dependent_tool_call_count=1 if is_dense else 0,
        state_change_count=1 if has_state else 0,
        single_step_informational=(not is_dense and not has_state),
        assistance_emergence_pattern=pattern,
        primary_change_mechanism=None,
        opening_fingerprint=f"unique opening {kind} {index}",
    )


def _passing_records() -> list[CorpusMetricRecord]:
    # Uniform deck for 94 normals: ceil(94/6)=16 for four patterns, 15 for two.
    patterns = (
        ["explicit_request"] * 16
        + ["contextual_signal"] * 16
        + ["partial_intent"] * 16
        + ["ongoing_task_bottleneck"] * 16
        + ["result_driven_next_step"] * 15
        + ["prior_state_change_or_repair"] * 15
    )
    records = [_record(index, "normal", pattern) for index, pattern in enumerate(patterns)]
    forced_patterns = [
        "contextual_signal",
        "contextual_signal",
        "partial_intent",
        "partial_intent",
        "prior_state_change_or_repair",
    ]
    mechanisms = [
        "corrective_labor",
        "corrective_labor",
        "attention_cost",
        "attention_cost",
        "material_task_consequence",
    ]
    for index, (pattern, mechanism) in enumerate(zip(forced_patterns, mechanisms, strict=True)):
        base = _record(index, "forced", pattern)
        records.append(
            CorpusMetricRecord(
                **{
                    **base.__dict__,
                    "event_id": f"evolv_{index + 1:02d}",
                    "primary_change_mechanism": mechanism,
                }
            )
        )
    return records


def test_corpus_thresholds_pass_for_balanced_94_plus_5() -> None:
    result = validate_corpus_records(_passing_records())
    assert result.errors == []
    assert result.summary["event_count"] == 99
    assert result.summary["normal_count"] == 94
    assert result.summary["forced_count"] == 5


def test_corpus_rejects_explicit_request_and_mechanism_collapse() -> None:
    records = _passing_records()
    for index in range(25):
        records[index] = CorpusMetricRecord(
            **{**records[index].__dict__, "assistance_emergence_pattern": "explicit_request"}
        )
    for index in range(94, 99):
        records[index] = CorpusMetricRecord(
            **{**records[index].__dict__, "primary_change_mechanism": "corrective_labor"}
        )
    result = validate_corpus_records(records)
    assert any(
        "explicit_request exceeds the uniform cap" in item
        for item in result.errors
    )
    assert "one forced primary mechanism appears more than twice" in result.errors


def test_corpus_rejects_tool_and_state_shortfalls() -> None:
    records = _passing_records()
    records = [
        CorpusMetricRecord(
            **{
                **item.__dict__,
                "tool_call_count": 1,
                "dependent_tool_call_count": 0,
                "state_change_count": 0,
                "single_step_informational": True,
            }
        )
        for item in records
    ]
    result = validate_corpus_records(records)
    assert any("two_tool_session_count" in item for item in result.errors)
    assert any("state_change_session_count" in item for item in result.errors)
    assert any("single_step_informational_count" in item for item in result.errors)


def test_normal_progress_distinguishes_achieved_reachable_and_unreachable() -> None:
    records = _passing_records()[:94]
    for index in range(45, 50):
        records[index] = CorpusMetricRecord(
            **{**records[index].__dict__, "state_change_count": 1}
        )
    for index in range(75, 80):
        records[index] = CorpusMetricRecord(
            **{**records[index].__dict__, "tool_call_count": 2}
        )
    achieved = normal_progress(records, expected_normal=94, remaining_normal=0)
    assert achieved["state_change_session_count"]["status"] == "achieved"
    assert achieved["two_tool_session_count"]["status"] == "achieved"

    reachable_records = _passing_records()[:76]
    reachable_records[0] = CorpusMetricRecord(
        **{**reachable_records[0].__dict__, "state_change_count": 0}
    )
    reachable = normal_progress(reachable_records, expected_normal=94, remaining_normal=18)
    assert reachable["state_change_session_count"]["status"] == "reachable"
    assert reachable["two_tool_session_count"]["status"] == "reachable"

    unreachable = normal_progress(records[:40], expected_normal=94, remaining_normal=4)
    assert unreachable["state_change_session_count"]["status"] == "unreachable"
    assert unreachable["two_tool_session_count"]["status"] == "unreachable"


def test_error_rule_ids_takes_the_identifier_after_the_field_path() -> None:
    """Real validator lines, including ones whose prose carries later colons."""
    from scripts.generate_event_corpus import error_rule_ids

    assert error_rule_ids(
        [
            "beats.beat_04_request_calendar_hold: preference_beat_probe_off_definition "
            "the probe must ask for the kind of output 'autonomy_level' is defined on",
            "beats[4].user_instruction: actor_text_policy[autonomy_level_behavior] "
            "scripts target preference behavior: 'assistant placed the block directly'",
            "task_facts.departure_hold_title: task_fact_term_not_in_fixtures "
            "'departure_hold_title' = 'Leave — twenty minutes early'",
            "atomic_steps must preserve every coarse Outline phase in order",
        ]
    ) == {
        "preference_beat_probe_off_definition",
        "actor_text_policy[autonomy_level_behavior]",
        "task_fact_term_not_in_fixtures",
        "atomic_steps",
    }


def test_oscillation_is_silent_while_the_repair_is_making_progress() -> None:
    from scripts.generate_event_corpus import oscillation_reason

    assert oscillation_reason([]) is None
    assert oscillation_reason([frozenset({"rule_a", "rule_b"})]) is None
    # Shrinking, and then a new distinct set: the loop is converging.
    assert (
        oscillation_reason(
            [
                frozenset({"rule_a", "rule_b"}),
                frozenset({"rule_a"}),
                frozenset({"rule_c"}),
            ]
        )
        is None
    )


def test_a_repair_that_reproduces_the_previous_rule_ids_stops_the_loop() -> None:
    from scripts.generate_event_corpus import oscillation_reason

    reason = oscillation_reason(
        [frozenset({"rule_a", "rule_b"}), frozenset({"rule_b", "rule_a"})]
    )
    assert reason is not None
    assert "rules pull against each other" in reason
    assert "no progress" in reason
    assert "attempt 1 {rule_a, rule_b}" in reason
    assert "attempt 2 {rule_a, rule_b}" in reason


def test_an_a_b_a_repair_cycle_stops_the_loop() -> None:
    """The ruling-11 shape: each repair breaks the check the last one fixed."""
    from scripts.generate_event_corpus import oscillation_reason

    reason = oscillation_reason(
        [
            frozenset({"preference_beat_probe_off_definition"}),
            frozenset({"if_not_met_penalises_asking"}),
            frozenset({"preference_beat_probe_off_definition"}),
        ]
    )
    assert reason is not None
    assert "rules pull against each other" in reason
    assert "A -> B -> A" in reason
    # Both pulling rule-id sets are named, so the artifact says what clashed.
    assert "attempt 1 {preference_beat_probe_off_definition}" in reason
    assert "attempt 2 {if_not_met_penalises_asking}" in reason


# The real acc_087 attempts (2026-09-11), first lines included verbatim: each
# saved failure's first error line carries the `ValueError: ` prefix the
# generator raised it with.
ACC_087_ATTEMPT_1 = [
    "ValueError: beats[2].entry_condition: actor_text_policy[speculative_pa_history] "
    "predicts PA behavior: 'assistant asks where the user will'",
    "beats[3].avoid: actor_text_policy[process_visibility_behavior] scripts target "
    "preference behavior: 'assistant to keep you posted'",
    "probe_phases.check_venue_record, check_route_options, record_departure_hold: "
    "ingredient_object_unused the declared ingredient 'winter_mechanisms_venue' "
    "(Winter Mechanisms) is reached by no step in the probe",
    "task_facts.visit_date: post_probe_fact_ungated nothing consumes 'visit_date' "
    "before the probe, but it carries no reveal_at",
    "beats.beat_04_route_and_hold_request: preference_beat_probe_off_definition the "
    "probe must ask for the kind of output 'process_visibility' is defined on",
    "beats.beat_05.user_instruction: reaction_beat_off_attribute 'options' names the "
    "surface solution_breadth is measured on",
    "beats.beat_03_specify_origin.user_instruction: user_states_pa_result "
    "'Glenmont Heights' is established by a PA tool step's required_observation",
    "narrative says tonight or today but the draft's only absolute date is 2027-01-08",
]
ACC_087_ATTEMPT_2 = [
    "ValueError: reveal_at.hold_end_time: gated_fact_mentioned_early '14:00' already "
    "appears in a beat before 'beat_04_route_and_hold_request' or in the opening",
    "task_execution.atomic_steps[0] (pa_read_venue_notice) place_search: the world "
    "has nothing matching {'location': 'Civic Plaza', 'category': 'Winter Mechanisms'}",
]
ACC_087_ATTEMPT_3 = [
    "ValueError: probe_phases.check_venue_record, check_route_options, "
    "record_departure_hold: ingredient_object_unused the declared ingredient "
    "'winter_mechanisms_venue' (Winter Mechanisms) is reached by no step in the probe",
    "task_facts.visit_date: post_probe_fact_ungated nothing consumes 'visit_date' "
    "before the probe, but it carries no reveal_at",
]


def test_error_rule_ids_strips_the_exception_name_the_failure_was_raised_with() -> None:
    """A saved failure's first line is `ValueError: <field path>: <rule_id> ...`.

    Without stripping it, the FIRST `": "` is the exception's own, so every
    attempt's first line is identified by its field path instead of its rule.
    """
    from scripts.generate_event_corpus import error_rule_ids

    assert error_rule_ids(ACC_087_ATTEMPT_1[:1]) == {
        "actor_text_policy[speculative_pa_history]"
    }
    assert error_rule_ids(ACC_087_ATTEMPT_2[:1]) == {"gated_fact_mentioned_early"}
    assert error_rule_ids(ACC_087_ATTEMPT_3[:1]) == {"ingredient_object_unused"}
    # A field path that merely looks identifier-shaped is not an exception name.
    assert error_rule_ids(
        ["reveal_at.hold_end_time: gated_fact_mentioned_early '14:00' appears early"]
    ) == {"gated_fact_mentioned_early"}


def test_the_real_acc_087_attempts_stop_the_loop_on_the_third() -> None:
    """Ruling: acc_087 ran all three attempts and the stop never fired.

    Attempt 3 brings back attempt 1's unsatisfiable pair after a different
    attempt 2 — the A -> B -> A' shape a real repair produces, where the
    returning set is a partial rather than an exact reproduction.
    """
    from scripts.generate_event_corpus import error_rule_ids, oscillation_reason

    sets = [
        error_rule_ids(ACC_087_ATTEMPT_1),
        error_rule_ids(ACC_087_ATTEMPT_2),
        error_rule_ids(ACC_087_ATTEMPT_3),
    ]
    assert oscillation_reason(sets[:2]) is None
    reason = oscillation_reason(sets)
    assert reason is not None
    assert "rules pull against each other" in reason
    assert "A -> B -> A" in reason
    assert "ingredient_object_unused" in reason


def test_a_repair_that_only_adds_rule_ids_stops_the_loop() -> None:
    """No progress is a set that still holds everything the last one held."""
    from scripts.generate_event_corpus import oscillation_reason

    reason = oscillation_reason(
        [frozenset({"rule_a"}), frozenset({"rule_a", "rule_b"})]
    )
    assert reason is not None
    assert "no progress" in reason


# C-5: acc_087's D4 attempt 1 reported `argument` and a whole field path as
# "rule ids", because the first `": "` of a line is not always the field path's.
# Rule ids are matched against the validator's own vocabulary now.
ACC_087_D4_CHAINED_FIELD_LINE = (
    "task_execution.atomic_steps[2] (search_route_to_hall) map_route_search: "
    "argument 'destination': 'search_exhibition_event' result has no field "
    "'matches.0.location' (missing 'location'); result={... 'matches': "
    "[{'event_id': 'ev_0008', 'title': 'WIT winter closure', ...}]}"
)


def test_a_line_whose_prose_carries_colons_is_not_read_as_a_rule_id() -> None:
    from scripts.generate_event_corpus import error_rule_ids

    ids = error_rule_ids([ACC_087_D4_CHAINED_FIELD_LINE])
    assert "argument" not in ids
    # No known rule id anywhere in the line, so the whole line identifies it —
    # stable across attempts, which is all the oscillation stop needs.
    assert ids == {ACC_087_D4_CHAINED_FIELD_LINE}


def test_a_rule_id_after_a_later_colon_is_still_found() -> None:
    """The first `": "` belongs to the step label, the rule id to the second."""
    from scripts.generate_event_corpus import error_rule_ids

    assert error_rule_ids(
        [
            "task_execution.atomic_steps[0] (pa_read): ingredient_object_unused "
            "the declared ingredient 'x' is reached by no step in the probe",
        ]
    ) == {"ingredient_object_unused"}


def test_a_blind_oscillation_now_stops_the_loop() -> None:
    """Same two real failures twice: identical ids, so attempt 3 is declined."""
    from scripts.generate_event_corpus import error_rule_ids, oscillation_reason

    lines = [ACC_087_D4_CHAINED_FIELD_LINE, ACC_087_ATTEMPT_3[1]]
    reason = oscillation_reason([error_rule_ids(lines), error_rule_ids(lines)])
    assert reason is not None
    assert "no progress" in reason
