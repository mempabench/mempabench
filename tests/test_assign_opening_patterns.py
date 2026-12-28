from __future__ import annotations

from collections import Counter

import pytest

from scripts.assign_opening_patterns import (
    DEFAULT_PATTERN_SEED,
    REPAIR,
    _deal,
    build_opening_assignment,
)
from scripts.validate_outline import load_outline_validation_context


def test_deal_counts_are_exact_and_prefix_bounded() -> None:
    cards = _deal(94, [6], seed=1)
    counts = Counter(cards)
    assert sum(counts.values()) == 94
    assert max(counts.values()) <= 16
    assert cards[6] == REPAIR
    for prefix in (6, 12, 18, 24):
        assert max(Counter(cards[:prefix]).values()) <= -(-prefix // 6)


def test_deal_is_deterministic_and_rejects_invalid_pins() -> None:
    assert _deal(30, [2], seed=7) == _deal(30, [2], seed=7)
    with pytest.raises(ValueError, match="quota"):
        _deal(12, [0, 1, 2], seed=1)
    with pytest.raises(ValueError, match="outside"):
        _deal(12, [12], seed=1)


def test_assignment_requires_complete_sorted_normal_sequence() -> None:
    normal = [1, 2, 3, 4, 5, 6]
    assignment = build_opening_assignment(normal, [2], seed=3)
    assert assignment["acc_002"] == REPAIR
    assert set(assignment) == {f"acc_{acc:03d}" for acc in normal}
    with pytest.raises(ValueError, match="sorted"):
        build_opening_assignment([2, 1], [], seed=3)
    with pytest.raises(ValueError, match="not normal"):
        build_opening_assignment(normal, [7], seed=3)


def test_current_user_a_mapping_matches_frozen_timeline() -> None:
    context = load_outline_validation_context("user_a")
    normal = list(context.normal_acc_nums)
    pinned = list(context.environment_triggered_normal_acc_nums)
    assignment = build_opening_assignment(normal, pinned, seed=DEFAULT_PATTERN_SEED)
    assert pinned == [7, 29, 48, 61, 82, 94]
    assert assignment == context.opening_by_acc
