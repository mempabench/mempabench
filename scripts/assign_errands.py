"""Deterministically deal one World Design errand to every Outline session.

Mirrors ``assign_opening_patterns.py``: pure functions, fixed seed, no file IO. The
errand list comes from the persona World Design (one table per W/P scenario type);
the generator injects the dealt errand and the validator checks the story against it.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from datetime import date


DEFAULT_ERRAND_SEED = 20260902
MAX_USES_PER_ERRAND = 2
# Attributes whose probe needs no special scene shape; the ``output`` shorthand in a
# table's Fits column stands for exactly these five.
OUTPUT_ATTRIBUTES = frozenset(
    {"tone_formality", "verbosity", "emotional_engagement", "guidance_level", "reasoning_visibility"}
)
SHAPED_ATTRIBUTES = frozenset(
    {
        "solution_breadth",
        "uncertainty_expression",
        "topic_management",
        "autonomy_level",
        "information_elicitation",
        "process_visibility",
        "task_expansion",
        "capability_boundary",
        "proactive_outreach",
    }
)
FITS_VOCABULARY = OUTPUT_ATTRIBUTES | SHAPED_ATTRIBUTES | {"output"}


DateWindow = tuple[date | None, date | None]


def parse_windows(raw: str) -> tuple[DateWindow, ...]:
    """Parse the table's When column: ``any`` or ``;``-separated ``start..end`` ranges.

    Either side of a range may be empty (``..2026-12-18`` means up to that day).
    """
    text = raw.strip()
    if text in {"", "any"}:
        return ((None, None),)
    windows: list[DateWindow] = []
    for part in text.split(";"):
        part = part.strip()
        if ".." not in part:
            raise ValueError(f"When must use start..end ranges or 'any', got {raw!r}")
        start_text, end_text = (piece.strip() for piece in part.split("..", 1))
        start = date.fromisoformat(start_text) if start_text else None
        end = date.fromisoformat(end_text) if end_text else None
        if start is not None and end is not None and start > end:
            raise ValueError(f"When range is reversed: {part!r}")
        windows.append((start, end))
    return tuple(windows)


@dataclass(frozen=True)
class Errand:
    errand_id: str
    domain: str
    counterpart: str
    artifact: str
    need: str
    fits: frozenset[str]
    domains: tuple[str, ...]
    windows: tuple[DateWindow, ...] = ((None, None),)

    def fits_attribute(self, attribute: str) -> bool:
        if attribute in self.fits:
            return True
        return "output" in self.fits and attribute in OUTPUT_ATTRIBUTES

    def open_on(self, day: date) -> bool:
        return any(
            (start is None or start <= day) and (end is None or day <= end)
            for start, end in self.windows
        )

    def when(self) -> str:
        if self.windows == ((None, None),):
            return "any"
        return "; ".join(
            f"{start.isoformat() if start else ''}..{end.isoformat() if end else ''}"
            for start, end in self.windows
        )


@dataclass(frozen=True)
class SessionSlot:
    acc_num: int
    target_cell: str
    session_type: str
    day: date

    @property
    def context(self) -> str:
        return self.target_cell.split("_", 1)[0]

    @property
    def attribute(self) -> str:
        return self.target_cell.split("_", 1)[1]


@dataclass(frozen=True)
class ErrandAssignment:
    domain: str
    errand_id: str


def build_errand_assignment(
    slots: list[SessionSlot],
    errand_list: dict[str, list[Errand]],
    domain_context: dict[str, str],
    *,
    seed: int = DEFAULT_ERRAND_SEED,
) -> dict[int, ErrandAssignment]:
    """Return ``acc_num -> (domain, errand_id)`` for every slot.

    Rules: each errand is used at most twice; a forced event shares its errand with the
    nearest preceding ``evolving_pre`` of the same cell (that pair fills the quota); every
    other session of a cell prefers a scenario type the cell has not used yet; within a
    type the least-used fitting errand wins, ties broken by the seeded shuffle.
    """
    _validate_inputs(slots, errand_list, domain_context)
    rng = random.Random(seed)
    by_id = {errand.errand_id: errand for errands in errand_list.values() for errand in errands}
    uses: Counter[str] = Counter()
    cell_domains: dict[str, set[str]] = {}
    result: dict[int, ErrandAssignment] = {}

    def candidates(
        slot: SessionSlot, *, days: tuple[date, ...], free_uses: int, allow_used_domains: bool
    ) -> list[Errand]:
        used = cell_domains.get(slot.target_cell, set())
        pool = [
            errand
            for domain, errands in errand_list.items()
            if domain_context[domain] == slot.context and (allow_used_domains or domain not in used)
            for errand in errands
            if errand.fits_attribute(slot.attribute)
            and all(errand.open_on(day) for day in days)
            and uses[errand.errand_id] + free_uses <= MAX_USES_PER_ERRAND
        ]
        pool.sort(key=lambda errand: errand.errand_id)
        rng.shuffle(pool)
        pool.sort(key=lambda errand: uses[errand.errand_id])
        return pool

    def assign(slot: SessionSlot, errand: Errand) -> None:
        result[slot.acc_num] = ErrandAssignment(domain=errand.domain, errand_id=errand.errand_id)
        uses[errand.errand_id] += 1
        cell_domains.setdefault(slot.target_cell, set()).add(errand.domain)

    def pick(slot: SessionSlot, *, days: tuple[date, ...], free_uses: int) -> Errand:
        for allow_used in (False, True):
            pool = candidates(slot, days=days, free_uses=free_uses, allow_used_domains=allow_used)
            if pool:
                return pool[0]
        raise ValueError(
            f"no errand left for acc_{slot.acc_num:03d} ({slot.target_cell}, "
            f"{', '.join(day.isoformat() for day in days)}): the World Design errand list needs "
            f"another {slot.context} errand that fits {slot.attribute!r} and is open on that date"
        )

    ordered = sorted(slots, key=lambda slot: slot.acc_num)
    by_cell: dict[str, list[SessionSlot]] = {}
    for slot in ordered:
        by_cell.setdefault(slot.target_cell, []).append(slot)

    # Forced events first: they need a whole unused errand, open on both days, so the
    # nearest preceding pre session of the same cell can share it as the incident's prelude.
    for slot in ordered:
        if slot.session_type != "evolving_event":
            continue
        partner = max(
            (
                other
                for other in by_cell[slot.target_cell]
                if other.session_type == "evolving_pre" and other.acc_num < slot.acc_num
            ),
            key=lambda other: other.acc_num,
            default=None,
        )
        days = (slot.day,) + ((partner.day,) if partner is not None else ())
        errand = pick(slot, days=days, free_uses=2 if partner is not None else 1)
        assign(slot, errand)
        if partner is not None:
            assign(partner, by_id[errand.errand_id])
    for slot in ordered:
        if slot.acc_num in result:
            continue
        assign(slot, pick(slot, days=(slot.day,), free_uses=1))
    return result


def _validate_inputs(
    slots: list[SessionSlot], errand_list: dict[str, list[Errand]], domain_context: dict[str, str]
) -> None:
    acc_nums = [slot.acc_num for slot in slots]
    if len(acc_nums) != len(set(acc_nums)):
        raise ValueError("session slots must have unique acc numbers")
    seen: set[str] = set()
    for domain, errands in errand_list.items():
        if domain not in domain_context:
            raise ValueError(f"errand list names unknown scenario domain {domain!r}")
        for errand in errands:
            if errand.domain != domain:
                raise ValueError(f"errand {errand.errand_id} is filed under the wrong domain")
            if errand.errand_id in seen:
                raise ValueError(f"duplicate errand id {errand.errand_id!r}")
            seen.add(errand.errand_id)
            unknown = errand.fits - FITS_VOCABULARY
            if unknown or not errand.fits:
                raise ValueError(f"errand {errand.errand_id} has invalid Fits {sorted(unknown)}")
    for slot in slots:
        if slot.context not in {"work", "personal"}:
            raise ValueError(f"acc_{slot.acc_num:03d} has an invalid target cell {slot.target_cell!r}")


def validate_frozen_deal(
    frozen: dict[int, ErrandAssignment],
    slots: list[SessionSlot],
    errand_list: dict[str, list[Errand]],
    domain_context: dict[str, str],
) -> None:
    """Raise unless every active slot holds a frozen errand that is still valid for it.

    Checks per slot: the acc is present in the frozen file, the errand exists under the
    named domain, the domain's context matches the slot, the errand fits the slot's
    attribute and is open on its date; plus the global two-use cap.
    """
    by_id = {
        (errand.domain, errand.errand_id): errand
        for errands in errand_list.values()
        for errand in errands
    }
    problems: dict[int, str] = {}
    uses: Counter[str] = Counter()
    for slot in sorted(slots, key=lambda item: item.acc_num):
        assignment = frozen.get(slot.acc_num)
        if assignment is None:
            problems[slot.acc_num] = "missing from the frozen deal"
            continue
        uses[assignment.errand_id] += 1
        errand = by_id.get((assignment.domain, assignment.errand_id))
        if errand is None:
            problems[slot.acc_num] = (
                f"errand {assignment.errand_id!r} is not in domain {assignment.domain!r}"
            )
            continue
        if domain_context.get(assignment.domain) != slot.context:
            problems[slot.acc_num] = (
                f"domain {assignment.domain!r} is not a {slot.context} scenario type"
            )
        elif not errand.fits_attribute(slot.attribute):
            problems[slot.acc_num] = (
                f"errand {assignment.errand_id} does not fit {slot.attribute!r}"
            )
        elif not errand.open_on(slot.day):
            problems[slot.acc_num] = (
                f"errand {assignment.errand_id} is not open on {slot.day.isoformat()}"
            )
    over = sorted(item for item, count in uses.items() if count > MAX_USES_PER_ERRAND)
    for errand_id in over:
        for slot in sorted(slots, key=lambda item: item.acc_num):
            assignment = frozen.get(slot.acc_num)
            if assignment is not None and assignment.errand_id == errand_id:
                problems.setdefault(
                    slot.acc_num, f"errand {errand_id} is used more than {MAX_USES_PER_ERRAND} times"
                )
    if not problems:
        return
    accs = sorted(problems)
    detail = "; ".join(f"acc_{acc:03d}: {problems[acc]}" for acc in accs)
    raise ValueError(
        f"frozen errand deal is stale for {len(accs)} acc(s): {detail}. "
        f"Run: python scripts/freeze_errand_deal.py --persona <persona> --redeal "
        + ",".join(str(acc) for acc in accs)
    )


def redeal_frozen(
    frozen: dict[int, ErrandAssignment],
    slots: list[SessionSlot],
    errand_list: dict[str, list[Errand]],
    domain_context: dict[str, str],
    redeal: set[int],
    *,
    seed: int = DEFAULT_ERRAND_SEED,
) -> dict[int, ErrandAssignment]:
    """Keep every frozen entry except ``redeal``; deal those from what the cap leaves."""
    rng = random.Random(seed)
    kept = {
        slot.acc_num: frozen[slot.acc_num]
        for slot in slots
        if slot.acc_num not in redeal and slot.acc_num in frozen
    }
    uses: Counter[str] = Counter(item.errand_id for item in kept.values())
    result = dict(kept)
    for slot in sorted(slots, key=lambda item: item.acc_num):
        if slot.acc_num in result:
            continue
        pool = [
            errand
            for domain, errands in errand_list.items()
            if domain_context[domain] == slot.context
            for errand in errands
            if errand.fits_attribute(slot.attribute)
            and errand.open_on(slot.day)
            and uses[errand.errand_id] < MAX_USES_PER_ERRAND
        ]
        if not pool:
            raise ValueError(
                f"no errand left for acc_{slot.acc_num:03d} ({slot.target_cell}, "
                f"{slot.day.isoformat()}) once the frozen entries take their quota"
            )
        pool.sort(key=lambda errand: errand.errand_id)
        rng.shuffle(pool)
        pool.sort(key=lambda errand: uses[errand.errand_id])
        chosen = pool[0]
        result[slot.acc_num] = ErrandAssignment(domain=chosen.domain, errand_id=chosen.errand_id)
        uses[chosen.errand_id] += 1
    return result
