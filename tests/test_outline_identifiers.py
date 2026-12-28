"""Path/file/id literal detection for user-facing Outline task fields."""

from __future__ import annotations

import pytest

from scripts.validate_outline import identifier_hits, identifier_errors


CLEAN = [
    "Decide whether the citation notes still support the draft claim.",
    "Book the Boston flight for the Brandao talk and tell Marcus.",
    "Confirm the reading group room is free and email the department office.",
    "Pick one of the two journals on the shortlist and record the reason.",
    "Ask whether he wants the long or the short version and/or a summary.",
]

DIRTY = [
    ("citation_notes.md records the decision.", "citation_notes.md"),
    ("Open documents/research/draft_section2.md first.", "documents/research/draft_section2.md"),
    ("Mail it to r.reyes@example.edu today.", "r.reyes@example.edu"),
    ("Read https://arxiv.org/abs/2003.06712 first.", "https://arxiv.org/abs/2003.06712"),
    ("Cite 10.1016/j.aop.2020.168274 in the note.", "10.1016/j.aop.2020.168274"),
    ("The preprint is 2003.06712 on arXiv.", "2003.06712"),
    ("Quote booking code X7J2QP9 back to the airline.", "X7J2QP9"),
]


@pytest.mark.parametrize("text", CLEAN)
def test_person_shaped_wording_is_clean(text: str) -> None:
    assert identifier_hits(text) == []


@pytest.mark.parametrize("text,expected", DIRTY)
def test_identifier_shapes_are_detected(text: str, expected: str) -> None:
    assert expected in identifier_hits(text)


def _outline(**overrides: str) -> dict:
    task = {
        "user_goal": "Decide whether the citation notes support the draft claim.",
        "background": "The user flagged the mismatch during an earlier pass.",
        "completion_condition": "The citation decision is recorded in a usable note.",
    }
    task.update(overrides)
    return {"sessions": [{"identity": {"acc_num": 7}, "task": task}]}


def test_clean_task_raises_no_warnings() -> None:
    assert identifier_errors(_outline()) == []


@pytest.mark.parametrize("field", ["background", "completion_condition"])
def test_background_identifier_is_warned(field: str) -> None:
    assert identifier_errors(_outline(**{field: "It lives in citation_notes.md."})) == [
        f"acc_007.task.{field}: background_carries_identifier ['citation_notes.md']"
    ]


def test_user_goal_is_not_covered_by_the_warning_path() -> None:
    """user_goal is an error inside validate_outline, never a warning."""
    assert identifier_errors(_outline(user_goal="Update citation_notes.md today.")) == []
