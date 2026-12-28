"""Witness drafts: one accepted draft per target attribute, held green.

Every rule the normal validator gains is a claim about what a good draft
looks like. A rule that contradicts an older one is invisible at commit time —
it only shows up days later as a generation batch that will not converge. These
14 drafts are the standing counter-example set: one accepted draft per target
attribute, referenced by path rather than copied, so a new rule that would
have rejected an already-accepted draft turns this file red immediately.

The drafts are NOT fixtures to edit. If one of them legitimately has to change
because the author changed a definition, the draft is regenerated and the path
here stays the same.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from scripts.outline_schema import CompactOutline
from scripts.preference_operational import DEFAULT_OPERATIONAL_PATH
from scripts.validate_normal_event import validate_normal_event

ROOT = Path(__file__).resolve().parent.parent
OUTLINE_PATH = ROOT / "Authoring/outline/drafts/user_a/outline.yaml"
PREFERENCES_PATH = ROOT / "data/personas/user_a_preferences.yaml"
DRAFTS = ROOT / "Authoring/sessions/normal/drafts/user_a"

#: attribute -> the acc chosen to witness it, or a reason it has none yet.
#: Chosen 2026-09-11 from the 74 accepted user_a drafts (the lowest acc_num
#: holding each attribute, so the choice is reproducible rather than curated).
#: An attribute with no accepted draft is recorded as an explicit skip reason,
#: never dropped from the table.
WITNESSES: dict[str, str] = {
    "autonomy_level": "acc_005",
    "capability_boundary": "acc_026",
    "emotional_engagement": "acc_027",
    "guidance_level": "acc_019",
    "information_elicitation": "acc_009",
    "proactive_outreach": "acc_007",
    "process_visibility": "acc_003",
    "reasoning_visibility": "acc_011",
    "solution_breadth": "acc_002",
    "task_expansion": "acc_006",
    "tone_formality": "acc_004",
    "topic_management": "acc_016",
    "uncertainty_expression": "acc_020",
    "verbosity": "acc_001",
}

#: attribute -> why no accepted draft witnesses it yet. Empty today: all 14
#: attributes have at least one accepted draft. Entries here become skips.
NO_WITNESS_REASON: dict[str, str] = {}

PENDING_RECUT: dict[str, str] = {}


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("attribute", sorted(WITNESSES | NO_WITNESS_REASON))
def test_the_witness_draft_for_each_attribute_still_validates(
    attribute: str,
) -> None:
    reason = NO_WITNESS_REASON.get(attribute)
    if reason is not None:
        pytest.skip(f"{attribute}: no accepted draft to witness it — {reason}")
    acc = WITNESSES[attribute]
    draft_path = DRAFTS / f"{acc}.yaml"
    assert draft_path.exists(), f"{attribute}: witness draft {draft_path} is missing"
    # The outline load is deliberately NOT skipped past: if the user_a outline
    # does not load, every witness is red and the load error is the failure.
    # That is the honest reading of "no rule may contradict an accepted
    # draft" — a new outline rule that rejects the accepted outline is the
    # same defect one level up.
    outline_data = _yaml(OUTLINE_PATH)
    try:
        CompactOutline.model_validate(outline_data)
    except ValidationError as exc:
        pytest.fail(
            f"{attribute}: the user_a outline itself no longer loads, so no "
            "witness can be validated. This is an outline-rule regression, "
            f"not a draft defect — fix {OUTLINE_PATH}'s rule conflict:\n{exc}"
        )
    result = validate_normal_event(
        _yaml(draft_path),
        outline_data=outline_data,
        outline_path=OUTLINE_PATH,
        preferences=_yaml(PREFERENCES_PATH),
        persona="user_a",
        operational_path=DEFAULT_OPERATIONAL_PATH,
    )
    pending = PENDING_RECUT.get(attribute)
    if pending is not None:
        assert not result.passed, (
            f"{attribute}: witness {acc} passes again, so the re-cut has landed "
            f"— drop {attribute!r} from PENDING_RECUT"
        )
        assert all(pending in error for error in result.errors), (
            f"{attribute}: witness {acc} fails for something other than the "
            f"pending re-cut ({pending}):\n" + "\n".join(result.errors)
        )
        return
    assert result.passed, (
        f"{attribute}: the accepted witness draft {acc} no longer validates, so "
        "a rule added since it was accepted contradicts a rule it was written "
        "against — reconcile the two rules, do not edit the draft:\n"
        + "\n".join(result.errors)
    )


def test_every_target_attribute_has_a_row() -> None:
    """No attribute may be silently absent from the witness table.

    The roster is the persona matrix's own attribute set (14 active
    attributes across the two runtime contexts), so adding or retiring an
    attribute fails here until the table is updated.
    """
    from scripts.persona_matrix import load_preference_matrix_yaml

    matrix = load_preference_matrix_yaml(PREFERENCES_PATH)["matrix"]
    roster = {attribute for cell in matrix.values() for attribute in cell}
    covered = set(WITNESSES) | set(NO_WITNESS_REASON)
    assert covered == roster
    assert not (set(WITNESSES) & set(NO_WITNESS_REASON))
