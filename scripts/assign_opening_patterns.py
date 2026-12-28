"""Deterministically assign normal-session openings before Outline generation."""

from __future__ import annotations

import hashlib
import random

from scripts.outline_schema import OpeningPattern


OPENING_PATTERNS: tuple[OpeningPattern, ...] = (
    "explicit_request",
    "contextual_signal",
    "partial_intent",
    "ongoing_task_bottleneck",
    "result_driven_next_step",
    "prior_state_change_or_repair",
)
REPAIR: OpeningPattern = "prior_state_change_or_repair"
DEFAULT_PATTERN_SEED = 20260901


def _deal(total: int, pinned_positions: list[int], seed: int) -> list[OpeningPattern]:
    """Deal a balanced opening sequence with repair at pinned positions."""
    if total < 0:
        raise ValueError("total must not be negative")
    if len(set(pinned_positions)) != len(pinned_positions):
        raise ValueError("pinned positions must be unique")
    if any(position < 0 or position >= total for position in pinned_positions):
        raise ValueError("pinned position is outside the normal-session sequence")

    rounds, extra = divmod(total, len(OPENING_PATTERNS))
    if len(pinned_positions) > rounds:
        raise ValueError(
            "triggered sessions exceed the repair quota: "
            f"pinned={len(pinned_positions)} quota=floor({total}/6)={rounds}"
        )
    rng = random.Random(seed)
    cards: list[OpeningPattern] = []
    for _ in range(rounds):
        block = list(OPENING_PATTERNS)
        rng.shuffle(block)
        cards.extend(block)
    if extra:
        block = list(OPENING_PATTERNS[:extra])
        rng.shuffle(block)
        cards.extend(block)

    pinned_set = set(pinned_positions)
    for position in pinned_positions:
        if cards[position] == REPAIR:
            continue
        round_start = (position // len(OPENING_PATTERNS)) * len(OPENING_PATTERNS)
        candidates = [
            index
            for index in range(round_start, min(round_start + len(OPENING_PATTERNS), total))
            if cards[index] == REPAIR and index not in pinned_set
        ]
        if not candidates:
            candidates = [
                index
                for index, card in enumerate(cards)
                if card == REPAIR and index not in pinned_set
            ]
        if not candidates:
            raise ValueError("no unpinned repair card is available")
        donor = min(candidates, key=lambda index: abs(index - position))
        cards[position], cards[donor] = cards[donor], cards[position]
    return cards


def build_opening_assignment(
    normal_acc_nums: list[int],
    pinned_acc_nums: list[int],
    *,
    seed: int = DEFAULT_PATTERN_SEED,
) -> dict[str, OpeningPattern]:
    """Return the fixed ``acc_### → opening`` mapping for one full Timeline."""
    if normal_acc_nums != sorted(normal_acc_nums) or len(set(normal_acc_nums)) != len(normal_acc_nums):
        raise ValueError("normal acc numbers must be unique and sorted")
    normal_set = set(normal_acc_nums)
    if len(set(pinned_acc_nums)) != len(pinned_acc_nums):
        raise ValueError("pinned acc numbers must be unique")
    unknown = sorted(set(pinned_acc_nums) - normal_set)
    if unknown:
        raise ValueError(f"pinned acc numbers are not normal sessions: {unknown}")
    pinned_positions = [normal_acc_nums.index(acc_num) for acc_num in pinned_acc_nums]
    cards = _deal(len(normal_acc_nums), pinned_positions, seed)
    return {
        f"acc_{acc_num:03d}": opening
        for acc_num, opening in zip(normal_acc_nums, cards)
    }


def validate_frozen_opening(
    frozen: dict[str, OpeningPattern],
    normal_acc_nums: list[int],
    pinned_acc_nums: list[int],
) -> None:
    """Raise unless every normal slot holds a frozen opening that is still valid for it.

    Checks per slot: the acc is present in the frozen file and names a real opening
    pattern, and an environment-triggered slot carries the repair opening; plus the
    global balance cap and the absence of accs the Timeline no longer has.
    """
    pinned = set(pinned_acc_nums)
    problems: dict[int, str] = {}
    counts: dict[OpeningPattern, int] = {}
    for acc_num in sorted(normal_acc_nums):
        opening = frozen.get(f"acc_{acc_num:03d}")
        if opening is None:
            problems[acc_num] = "missing from the frozen opening assignment"
            continue
        if opening not in OPENING_PATTERNS:
            problems[acc_num] = f"opening {opening!r} is not an opening pattern"
            continue
        counts[opening] = counts.get(opening, 0) + 1
        if acc_num in pinned and opening != REPAIR:
            problems[acc_num] = (
                f"environment-triggered slot must open with {REPAIR}, not {opening}"
            )
    cap = -(-len(normal_acc_nums) // len(OPENING_PATTERNS))
    for opening, count in sorted(counts.items()):
        if count > cap:
            for acc_num in sorted(normal_acc_nums):
                if frozen.get(f"acc_{acc_num:03d}") == opening:
                    problems.setdefault(
                        acc_num, f"opening {opening} is used more than {cap} times"
                    )
    for key in sorted(frozen):
        acc_num = int(key.removeprefix("acc_"))
        if acc_num not in set(normal_acc_nums):
            problems[acc_num] = "is not a normal session on this Timeline"
    if not problems:
        return
    accs = sorted(problems)
    detail = "; ".join(f"acc_{acc:03d}: {problems[acc]}" for acc in accs)
    raise ValueError(
        f"frozen opening assignment is stale for {len(accs)} acc(s): {detail}. "
        f"Run: python scripts/freeze_opening_assignment.py --persona <persona> --redeal "
        + ",".join(str(acc) for acc in accs)
    )


def redeal_frozen_opening(
    frozen: dict[str, OpeningPattern],
    normal_acc_nums: list[int],
    pinned_acc_nums: list[int],
    redeal: set[int],
    *,
    seed: int = DEFAULT_PATTERN_SEED,
) -> dict[str, OpeningPattern]:
    """Keep every frozen entry except ``redeal``; take those from a fresh deal."""
    fresh = build_opening_assignment(normal_acc_nums, pinned_acc_nums, seed=seed)
    result: dict[str, OpeningPattern] = {}
    for acc_num in sorted(normal_acc_nums):
        key = f"acc_{acc_num:03d}"
        kept = frozen.get(key)
        result[key] = fresh[key] if kept is None or acc_num in redeal else kept
    return result


def forced_pattern_seed(persona: str) -> int:
    """The forced deal's per-persona seed.

    The normal deal varies between personas because their environment-triggered
    slots do; the forced ladder is the same five or six accs for everyone, so
    without a persona term two personas would receive the same forced sequence.
    """
    return DEFAULT_PATTERN_SEED + int(hashlib.sha256(persona.encode()).hexdigest()[:8], 16)


def build_forced_opening_assignment(
    forced_acc_nums: list[int],
    *,
    seed: int,
) -> dict[str, OpeningPattern]:
    """Return the fixed ``acc_### → opening`` mapping for one persona's forced slots.

    One shuffled deck of the six patterns, dealt one card per slot, so the
    corpus gate (`validate_event_corpus`: at least three patterns over the
    forced events, none more than twice) holds by construction rather than by
    search: a persona has at most six forced slots, so every slot draws a
    different pattern.
    """
    if forced_acc_nums != sorted(forced_acc_nums) or len(set(forced_acc_nums)) != len(forced_acc_nums):
        raise ValueError("forced acc numbers must be unique and sorted")
    if not 1 <= len(forced_acc_nums) <= len(OPENING_PATTERNS):
        raise ValueError(
            f"a persona has 1..{len(OPENING_PATTERNS)} forced slots, got {len(forced_acc_nums)}"
        )
    deck = list(OPENING_PATTERNS)
    random.Random(seed).shuffle(deck)
    return {
        f"acc_{acc_num:03d}": opening
        for acc_num, opening in zip(forced_acc_nums, deck)
    }


def validate_frozen_forced_opening(
    frozen: dict[str, OpeningPattern],
    forced_acc_nums: list[int],
) -> None:
    """Raise unless the frozen forced openings cover this persona's forced slots
    and satisfy the corpus gate (at least ``min(3, N)`` patterns, none twice over)."""
    problems: dict[int, str] = {}
    counts: dict[OpeningPattern, int] = {}
    for acc_num in sorted(forced_acc_nums):
        opening = frozen.get(f"acc_{acc_num:03d}")
        if opening is None:
            problems[acc_num] = "missing from the frozen forced opening assignment"
            continue
        if opening not in OPENING_PATTERNS:
            problems[acc_num] = f"opening {opening!r} is not an opening pattern"
            continue
        counts[opening] = counts.get(opening, 0) + 1
    for key in sorted(frozen):
        acc_num = int(key.removeprefix("acc_"))
        if acc_num not in set(forced_acc_nums):
            problems[acc_num] = "is not a forced event on this Timeline"
    required = min(3, len(forced_acc_nums))
    if not problems:
        if len(counts) < required:
            raise ValueError(
                f"frozen forced opening assignment covers {len(counts)} opening "
                f"pattern(s), the corpus gate needs {required}: {dict(sorted(counts.items()))}"
            )
        over = sorted(opening for opening, count in counts.items() if count > 2)
        if over:
            raise ValueError(
                f"frozen forced opening assignment uses {', '.join(over)} more than twice"
            )
        return
    accs = sorted(problems)
    detail = "; ".join(f"acc_{acc:03d}: {problems[acc]}" for acc in accs)
    raise ValueError(
        f"frozen forced opening assignment is stale for {len(accs)} acc(s): {detail}. "
        "Run: python scripts/freeze_forced_opening_assignment.py --persona <persona>"
    )
