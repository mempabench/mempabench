from __future__ import annotations

from datetime import date

import pytest

from scripts.assign_errands import (
    SessionSlot,
    build_errand_assignment,
    redeal_frozen,
    validate_frozen_deal,
)
from scripts.validate_outline import load_outline_validation_context
from test_assign_errands import DOMAINS, _errand, _slot


def _freeze_env(monkeypatch, tmp_path):
    """Point both the freezer and the loader at a throwaway errand_deal.yaml."""
    from scripts import freeze_errand_deal, validate_outline

    path = tmp_path / "errand_deal.yaml"
    monkeypatch.setattr(validate_outline, "errand_deal_path", lambda persona: path)
    monkeypatch.setattr(freeze_errand_deal, "errand_deal_path", lambda persona: path)
    return path


def _slots_of(context) -> list[SessionSlot]:
    return [
        SessionSlot(
            acc_num=acc,
            target_cell=row.target_cell,
            session_type=row.session_type,
            day=date.fromisoformat(row.date),
        )
        for acc, row in context.identity_by_acc.items()
    ]


def test_no_frozen_file_deals_exactly_as_today(monkeypatch, tmp_path) -> None:
    path = _freeze_env(monkeypatch, tmp_path)
    assert not path.exists()
    context = load_outline_validation_context("user_a")
    assert context.errand_by_acc == build_errand_assignment(
        _slots_of(context), context.errand_list, context.authoritative_story_domains
    )


def test_freeze_then_load_round_trips(monkeypatch, tmp_path) -> None:
    from scripts import freeze_errand_deal

    _freeze_env(monkeypatch, tmp_path)
    before = load_outline_validation_context("user_a").errand_by_acc
    assert freeze_errand_deal.main(["--persona", "user_a"]) == 0
    assert load_outline_validation_context("user_a").errand_by_acc == before


def _fixture_deal():
    errands = {
        "w_alpha": [
            _errand("w1_a", "w_alpha", {"output"}),
            _errand("w1_b", "w_alpha", {"autonomy_level"}),
            _errand("w1_c", "w_alpha", {"autonomy_level"}),
        ],
        "w_beta": [_errand("w2_a", "w_beta", {"output"})],
        "p_alpha": [_errand("p1_a", "p_alpha", {"output"})],
    }
    slots = [_slot(1, "work_verbosity"), _slot(2, "work_verbosity", day="2026-10-02")]
    return errands, slots


def test_frozen_entry_that_no_longer_fits_is_a_hard_error_and_a_redeal_fixes_it() -> None:
    errands, slots = _fixture_deal()
    frozen = build_errand_assignment(slots, errands, DOMAINS)
    validate_frozen_deal(frozen, slots, errands, DOMAINS)
    # The Timeline moves acc_002 to an attribute its frozen errand does not fit.
    moved = [slots[0], _slot(2, "work_autonomy_level", day="2026-10-02")]
    with pytest.raises(ValueError, match="acc_002.*does not fit 'autonomy_level'"):
        validate_frozen_deal(frozen, moved, errands, DOMAINS)
    fixed = redeal_frozen(frozen, moved, errands, DOMAINS, {2})
    validate_frozen_deal(fixed, moved, errands, DOMAINS)
    assert fixed[1] == frozen[1]
    assert fixed[2] != frozen[2]


def test_the_error_names_the_freeze_command() -> None:
    errands, slots = _fixture_deal()
    frozen = build_errand_assignment(slots, errands, DOMAINS)
    moved = [slots[0], _slot(2, "work_autonomy_level", day="2026-10-02")]
    with pytest.raises(ValueError, match=r"freeze_errand_deal\.py"):
        validate_frozen_deal(frozen, moved, errands, DOMAINS)


def test_frozen_deal_missing_an_active_acc_is_an_error() -> None:
    errands, slots = _fixture_deal()
    frozen = build_errand_assignment(slots, errands, DOMAINS)
    del frozen[2]
    with pytest.raises(ValueError, match="acc_002: missing from the frozen deal"):
        validate_frozen_deal(frozen, slots, errands, DOMAINS)
