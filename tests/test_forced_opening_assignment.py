from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

import pytest
import yaml

from scripts.assign_opening_patterns import (
    OPENING_PATTERNS,
    build_forced_opening_assignment,
    forced_pattern_seed,
    validate_frozen_forced_opening,
)
from scripts.validate_outline import load_outline_validation_context, validate_outline

ROOT = Path(__file__).resolve().parents[1]
OUTLINE_PATH = ROOT / "tests/fixtures/authoring/outline_acc_015.yaml"

#: user_c's forced openings as generated before the deal existed: two patterns
#: over five events, one of them four times. The corpus gate
#: (`validate_event_corpus`) rejects it, so `--record-existing` must too.
USER_C_SHAPE = {
    "acc_015": "result_driven_next_step",
    "acc_030": "prior_state_change_or_repair",
    "acc_045": "prior_state_change_or_repair",
    "acc_060": "prior_state_change_or_repair",
    "acc_075": "prior_state_change_or_repair",
}


def _outline_fixture() -> dict:
    value = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


@pytest.mark.parametrize("slot_count", [4, 5, 6])
def test_forced_deal_satisfies_the_corpus_gate_by_construction(slot_count: int) -> None:
    """One shuffled six-card deck, one card per slot: the gate holds for every
    seed without any search -- at least three patterns, none of them twice."""
    forced = [15 * (index + 1) for index in range(slot_count)]
    for seed in range(300):
        assignment = build_forced_opening_assignment(forced, seed=seed)
        counts = Counter(assignment.values())
        assert set(assignment) == {f"acc_{acc:03d}" for acc in forced}
        assert len(counts) == slot_count >= 3
        assert max(counts.values()) == 1
        validate_frozen_forced_opening(assignment, forced)


def test_forced_deal_is_deterministic_and_differs_between_personas() -> None:
    forced = [15, 30, 45, 60, 75]
    assert build_forced_opening_assignment(forced, seed=forced_pattern_seed("user_c")) == (
        build_forced_opening_assignment(forced, seed=forced_pattern_seed("user_c"))
    )
    deals = {
        persona: tuple(
            build_forced_opening_assignment(
                forced, seed=forced_pattern_seed(persona)
            ).values()
        )
        for persona in ("user_a", "user_b", "user_c", "user_d")
    }
    assert len(set(deals.values())) == len(deals)


def test_forced_deal_rejects_slot_lists_it_cannot_deal() -> None:
    with pytest.raises(ValueError, match="sorted"):
        build_forced_opening_assignment([30, 15], seed=1)
    with pytest.raises(ValueError, match="forced slots"):
        build_forced_opening_assignment(list(range(len(OPENING_PATTERNS) + 1)), seed=1)


def test_frozen_forced_opening_must_cover_the_slots_and_the_gate() -> None:
    forced = [15, 30, 45, 60, 75]
    with pytest.raises(ValueError, match="corpus gate needs 3"):
        validate_frozen_forced_opening(USER_C_SHAPE, forced)
    with pytest.raises(ValueError, match="acc_075: missing"):
        validate_frozen_forced_opening(
            {key: value for key, value in USER_C_SHAPE.items() if key != "acc_075"}, forced
        )
    twice_over = dict(USER_C_SHAPE)
    twice_over["acc_045"] = "explicit_request"
    twice_over["acc_060"] = "contextual_signal"
    validate_frozen_forced_opening(twice_over, forced)
    twice_over["acc_015"] = "prior_state_change_or_repair"
    with pytest.raises(ValueError, match="more than twice"):
        validate_frozen_forced_opening(twice_over, forced)


def _freeze_env(monkeypatch, tmp_path) -> Path:
    """Point the freezer at a throwaway forced_opening_assignment.yaml."""
    from scripts import freeze_forced_opening_assignment

    path = tmp_path / "forced_opening_assignment.yaml"
    monkeypatch.setattr(
        freeze_forced_opening_assignment,
        "forced_opening_assignment_path",
        lambda persona: path,
    )
    return path


def test_freeze_refuses_a_persona_whose_forced_deal_is_already_frozen(
    monkeypatch, tmp_path
) -> None:
    from scripts import freeze_forced_opening_assignment

    path = _freeze_env(monkeypatch, tmp_path)
    assert freeze_forced_opening_assignment.main(["--persona", "user_a"]) == 0
    before = path.read_text(encoding="utf-8")
    assert freeze_forced_opening_assignment.main(["--persona", "user_a"]) == 1
    assert path.read_text(encoding="utf-8") == before


def test_record_existing_refuses_openings_that_fail_the_gate(monkeypatch, tmp_path) -> None:
    from scripts import freeze_forced_opening_assignment

    path = _freeze_env(monkeypatch, tmp_path)
    monkeypatch.setattr(
        freeze_forced_opening_assignment,
        "_outline_forced_openings",
        lambda persona: USER_C_SHAPE,
    )
    with pytest.raises(ValueError, match="corpus gate needs 3"):
        freeze_forced_opening_assignment.main(["--persona", "user_a", "--record-existing"])
    assert not path.exists()


def test_outline_forced_opening_must_equal_the_dealt_one() -> None:
    context = load_outline_validation_context("user_a")
    assert context.forced_opening_by_acc is not None
    outline = _outline_fixture()
    outline["evolving_map"] = context.evolving_map
    accepted = validate_outline(outline, context=context, expected_acc_nums=[15])
    assert [
        error
        for error in accepted
        if "autonomy_probe_needs_outward_step" not in error
    ] == []

    moved = dataclasses.replace(
        context, forced_opening_by_acc={"acc_015": "contextual_signal"}
    )
    assert (
        "acc_015.task.opening must equal fixed forced opening mapping"
        in validate_outline(outline, context=moved, expected_acc_nums=[15])
    )


def test_outline_with_a_forced_entry_and_no_dealt_openings_fails() -> None:
    context = load_outline_validation_context("user_a")
    outline = _outline_fixture()
    outline["evolving_map"] = context.evolving_map
    undealt = dataclasses.replace(context, forced_opening_by_acc=None)
    errors = validate_outline(outline, context=undealt, expected_acc_nums=[15])
    assert any("forced openings are dealt, not chosen" in error for error in errors)
    assert any("must equal fixed forced opening mapping" in error for error in errors)


def test_generation_refuses_a_forced_entry_before_the_deal() -> None:
    from scripts.generate_outline import _required_opening

    context = load_outline_validation_context("user_a")
    undealt = dataclasses.replace(context, forced_opening_by_acc=None)
    assert _required_opening(context, 15) == context.forced_opening_by_acc["acc_015"]
    with pytest.raises(ValueError, match="no dealt forced openings"):
        _required_opening(undealt, 15)


def test_dealt_forced_opening_rule_is_in_the_generator_prompt() -> None:
    """Rule: a validator rule ships with the generator instruction that
    keeps the model from writing the defect in the first place."""
    prompt = (ROOT / "data/scripts/prompts/session_outline_system.md").read_text(
        encoding="utf-8"
    )
    assert "An `evolving_event` entry's opening is dealt, not chosen" in prompt
    assert "you write `task.background` to fit it" in prompt
    assert "no entry — normal or\nforced — outputs `opening`" in prompt
