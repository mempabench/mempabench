from __future__ import annotations

import pytest

from scripts.assign_opening_patterns import (
    DEFAULT_PATTERN_SEED,
    REPAIR,
    build_opening_assignment,
    redeal_frozen_opening,
    validate_frozen_opening,
)
from scripts.validate_outline import load_outline_validation_context


def _freeze_env(monkeypatch, tmp_path):
    """Point both the freezer and the loader at a throwaway opening_assignment.yaml."""
    from scripts import freeze_opening_assignment, validate_outline

    path = tmp_path / "opening_assignment.yaml"
    monkeypatch.setattr(validate_outline, "opening_assignment_path", lambda persona: path)
    monkeypatch.setattr(
        freeze_opening_assignment, "opening_assignment_path", lambda persona: path
    )
    return path


def test_no_frozen_file_deals_exactly_as_today(monkeypatch, tmp_path) -> None:
    path = _freeze_env(monkeypatch, tmp_path)
    assert not path.exists()
    context = load_outline_validation_context("user_a")
    assert context.opening_by_acc == build_opening_assignment(
        list(context.normal_acc_nums),
        list(context.environment_triggered_normal_acc_nums),
        seed=DEFAULT_PATTERN_SEED,
    )


def test_freeze_then_load_round_trips(monkeypatch, tmp_path) -> None:
    from scripts import freeze_opening_assignment

    _freeze_env(monkeypatch, tmp_path)
    before = load_outline_validation_context("user_a").opening_by_acc
    assert freeze_opening_assignment.main(["--persona", "user_a"]) == 0
    assert load_outline_validation_context("user_a").opening_by_acc == before


def test_missing_frozen_file_is_not_an_error_but_a_missing_entry_is(
    monkeypatch, tmp_path
) -> None:
    from scripts.validate_outline import load_frozen_opening_assignment

    _freeze_env(monkeypatch, tmp_path)
    assert load_frozen_opening_assignment("user_a") is None


def _fixture_opening():
    normal = list(range(1, 13))
    pinned = [3]
    return normal, pinned, build_opening_assignment(normal, pinned, seed=DEFAULT_PATTERN_SEED)


def test_frozen_entry_that_no_longer_fits_is_a_hard_error_and_a_redeal_fixes_it() -> None:
    normal, pinned, frozen = _fixture_opening()
    validate_frozen_opening(frozen, normal, pinned)
    # The Timeline moves the environment-triggered slot to acc_005.
    moved = [5]
    with pytest.raises(ValueError, match=rf"acc_005.*must open with {REPAIR}"):
        validate_frozen_opening(frozen, normal, moved)
    # A pin move rebalances the whole sequence, so the repair is a full redeal.
    fixed = redeal_frozen_opening(frozen, normal, moved, set(normal))
    validate_frozen_opening(fixed, normal, moved)
    assert fixed["acc_005"] == REPAIR


def test_redeal_keeps_every_entry_it_was_not_asked_to_move() -> None:
    normal, pinned, frozen = _fixture_opening()
    incomplete = {key: value for key, value in frozen.items() if key != "acc_004"}
    filled = redeal_frozen_opening(incomplete, normal, pinned, set())
    assert filled == frozen


def test_the_error_names_the_freeze_command() -> None:
    normal, pinned, frozen = _fixture_opening()
    del frozen["acc_002"]
    with pytest.raises(ValueError, match=r"freeze_opening_assignment\.py"):
        validate_frozen_opening(frozen, normal, pinned)


def test_frozen_assignment_missing_a_normal_acc_is_an_error() -> None:
    normal, pinned, frozen = _fixture_opening()
    del frozen["acc_002"]
    with pytest.raises(ValueError, match="acc_002: missing from the frozen opening assignment"):
        validate_frozen_opening(frozen, normal, pinned)


def test_an_acc_the_timeline_no_longer_has_is_an_error() -> None:
    normal, pinned, frozen = _fixture_opening()
    frozen["acc_099"] = "explicit_request"
    with pytest.raises(ValueError, match="acc_099: is not a normal session"):
        validate_frozen_opening(frozen, normal, pinned)


def test_an_unknown_pattern_name_is_an_error() -> None:
    normal, pinned, frozen = _fixture_opening()
    frozen["acc_001"] = "small_talk"
    with pytest.raises(ValueError, match="acc_001.*is not an opening pattern"):
        validate_frozen_opening(frozen, normal, pinned)
