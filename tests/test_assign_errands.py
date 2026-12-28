from __future__ import annotations

from collections import Counter
from datetime import date

import pytest

from scripts.assign_errands import (
    Errand,
    SessionSlot,
    build_errand_assignment,
    parse_windows,
)
from scripts.validate_outline import (
    _world_design_path,
    load_errand_list,
    load_outline_validation_context,
    load_story_domain_context,
)


DOMAINS = {"w_alpha": "work", "w_beta": "work", "p_alpha": "personal"}


def _errand(errand_id: str, domain: str, fits: set[str], when: str = "any") -> Errand:
    return Errand(
        errand_id=errand_id,
        domain=domain,
        counterpart="none",
        artifact="none",
        need=f"do {errand_id}",
        fits=frozenset(fits),
        domains=("documents",),
        windows=parse_windows(when),
    )


def _slot(acc: int, cell: str, session_type: str = "stable", day: str = "2026-10-01") -> SessionSlot:
    return SessionSlot(acc_num=acc, target_cell=cell, session_type=session_type, day=date.fromisoformat(day))


def test_parse_windows_accepts_any_open_ended_and_multiple_ranges() -> None:
    assert parse_windows("any") == ((None, None),)
    assert parse_windows("..2026-12-18") == ((None, date(2026, 12, 18)),)
    assert parse_windows("2027-01-06..") == ((date(2027, 1, 6), None),)
    assert parse_windows("2026-10-01..2026-10-05; 2026-12-20..2027-01-15") == (
        (date(2026, 10, 1), date(2026, 10, 5)),
        (date(2026, 12, 20), date(2027, 1, 15)),
    )
    with pytest.raises(ValueError, match="reversed"):
        parse_windows("2026-12-18..2026-10-01")
    with pytest.raises(ValueError, match="start..end"):
        parse_windows("2026-10-01")


def test_deal_is_deterministic_caps_uses_and_spreads_types_per_cell() -> None:
    errands = {
        "w_alpha": [_errand("w1_a", "w_alpha", {"output"}), _errand("w1_b", "w_alpha", {"output"})],
        "w_beta": [_errand("w2_a", "w_beta", {"output"})],
        "p_alpha": [_errand("p1_a", "p_alpha", {"output"})],
    }
    slots = [
        _slot(1, "work_verbosity"),
        _slot(2, "work_verbosity", day="2026-10-02"),
        _slot(3, "work_verbosity", day="2026-10-03"),
        _slot(4, "work_tone_formality", day="2026-10-04"),
    ]
    first = build_errand_assignment(slots, errands, DOMAINS, seed=7)
    assert first == build_errand_assignment(slots, errands, DOMAINS, seed=7)
    uses = Counter(item.errand_id for item in first.values())
    assert max(uses.values()) <= 2
    verbosity_types = [first[acc].domain for acc in (1, 2, 3)]
    assert set(verbosity_types[:2]) == {"w_alpha", "w_beta"}


def test_forced_event_shares_its_errand_with_the_nearest_preceding_pre() -> None:
    errands = {
        "w_alpha": [
            _errand("w1_shared", "w_alpha", {"autonomy_level"}),
            _errand("w1_other", "w_alpha", {"autonomy_level"}),
        ],
        "w_beta": [_errand("w2_x", "w_beta", {"autonomy_level"})],
        "p_alpha": [_errand("p1_a", "p_alpha", {"output"})],
    }
    slots = [
        _slot(5, "work_autonomy_level", "evolving_pre", "2026-10-04"),
        _slot(13, "work_autonomy_level", "evolving_pre", "2026-10-06"),
        _slot(15, "work_autonomy_level", "evolving_event", "2026-10-07"),
        _slot(40, "work_autonomy_level", "evolving_post", "2026-10-15"),
    ]
    dealt = build_errand_assignment(slots, errands, DOMAINS, seed=1)
    assert dealt[15] == dealt[13]
    assert dealt[5] != dealt[15] and dealt[40] != dealt[15]
    assert Counter(item.errand_id for item in dealt.values())[dealt[15].errand_id] == 2


def test_deal_respects_fits_and_date_windows_and_names_the_gap() -> None:
    errands = {
        "w_alpha": [_errand("w1_late", "w_alpha", {"output"}, when="2027-01-06..")],
        "w_beta": [_errand("w2_trig", "w_beta", {"proactive_outreach"})],
        "p_alpha": [_errand("p1_a", "p_alpha", {"output"})],
    }
    with pytest.raises(ValueError, match="acc_001.*work_verbosity.*2026-10-01"):
        build_errand_assignment([_slot(1, "work_verbosity")], errands, DOMAINS)
    dealt = build_errand_assignment([_slot(1, "work_verbosity", day="2027-01-10")], errands, DOMAINS)
    assert dealt[1].errand_id == "w1_late"
    with pytest.raises(ValueError, match="proactive_outreach"):
        build_errand_assignment(
            [_slot(2, "work_proactive_outreach"), _slot(3, "work_proactive_outreach"), _slot(4, "work_proactive_outreach")],
            errands,
            DOMAINS,
        )


def test_invalid_errand_lists_are_rejected() -> None:
    dup = {"w_alpha": [_errand("w1_a", "w_alpha", {"output"}), _errand("w1_a", "w_alpha", {"output"})]}
    with pytest.raises(ValueError, match="duplicate errand id"):
        build_errand_assignment([_slot(1, "work_verbosity")], dup, DOMAINS)
    bad_fit = {"w_alpha": [_errand("w1_a", "w_alpha", {"vibes"})]}
    with pytest.raises(ValueError, match="invalid Fits"):
        build_errand_assignment([_slot(1, "work_verbosity")], bad_fit, DOMAINS)


def test_real_user_a_errand_list_and_deal_hold_the_invariants() -> None:
    path = _world_design_path("user_a")
    errand_list = load_errand_list(path, domains=load_story_domain_context(path))
    assert set(errand_list) == set(load_story_domain_context(path))
    assert all(len(errands) >= 8 for errands in errand_list.values())
    context = load_outline_validation_context("user_a")
    assert set(context.errand_by_acc) == set(context.active_acc_nums)
    uses = Counter(item.errand_id for item in context.errand_by_acc.values())
    assert max(uses.values()) <= 2
    for acc, dealt in context.errand_by_acc.items():
        identity = context.identity_by_acc[acc]
        errand = context.errand(acc)
        assert context.authoritative_story_domains[dealt.domain] == identity.context
        assert errand.fits_attribute(identity.target_cell.split("_", 1)[1])
        assert errand.open_on(date.fromisoformat(identity.date))
    for acc in context.forced_acc_nums:
        cell = context.identity_by_acc[acc].target_cell
        pres = [
            other
            for other in context.active_acc_nums
            if other < acc
            and context.identity_by_acc[other].target_cell == cell
            and context.identity_by_acc[other].session_type == "evolving_pre"
        ]
        assert context.errand_by_acc[max(pres)] == context.errand_by_acc[acc]
