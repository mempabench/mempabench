"""Identity HITL queue rendering and decision application (plan step 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from data.extractor import apply_identity_decisions as apply
from data.extractor import generate_identity_hitl as hitl
from data.extractor.extract import IDENTITY_BEHAVIOR_SECTIONS
from simulator.schemas import PersonaIdentity

SCENES = ["S01E01 Scene 1", "S01E02 Scene 3", "S01E03 Scene 2"]

FACETS = {
    "openness": ["intellectual_curiosity", "aesthetic_sensitivity", "creative_imagination"],
    "conscientiousness": ["organization", "productiveness", "responsibility"],
    "extraversion": ["sociability", "assertiveness", "energy_level"],
    "agreeableness": ["compassion", "respectfulness", "trust"],
    "negative_emotionality": ["anxiety", "depression", "emotional_volatility"],
}
FUNCTIONS = ["Ni", "Ne", "Si", "Se", "Ti", "Te", "Fi", "Fe"]
STACK = ["Ni", "Te", "Si", "Fe"]


def _mapping(section: str, **fields: Any) -> dict:
    """A life mapping item; three scenes across three episodes make it High."""
    return {
        "item_id": f"{section}.001",
        **fields,
        "evidence": SCENES,
        "n_scenes": 3,
        "n_episodes": 3,
        "confidence": "High",
    }


def _text(section: str, index: int, text: str, confidence: str = "Medium") -> dict:
    count = 3 if confidence == "High" else 1
    return {
        "item_id": f"{section}.{index:03d}",
        "text": text,
        "evidence": SCENES[:count],
        "n_scenes": count,
        "n_episodes": count,
        "confidence": confidence,
    }


def build_synth(*, null_facet: str | None = None) -> dict:
    sections = {
        "life.occupation": [_mapping(
            "life.occupation", role="Marine biologist", field="Physics",
            workplace="Zelbrook", workplace_type="University")],
        "life.living": [_mapping(
            "life.living", place="Quillmere, CA", arrangement="Shares an apartment")],
        "life.relationship": [_mapping(
            "life.relationship", name="Robin Sample", role="roommate",
            closeness="close")],
        "life.routine": [_text("life.routine", 1, "Keeps a fixed weekly meal schedule.")],
        "life.hobby": [_text("life.hobby", 1, "Collects comic books.")],
    }
    for section in IDENTITY_BEHAVIOR_SECTIONS:
        if not section.startswith("life."):
            sections[section] = [_text(section, 1, f"Behavior recorded for {section}.")]
    sections["act"].append(
        _text("act", 2, "Corrects others without being asked.", confidence="High")
    )

    evidence = [{"scene_ref": SCENES[0], "quote": "a quote"}]
    big_five = {
        dimension: {
            "facets": {
                facet: {
                    "level": None if facet == null_facet else "high",
                    "evidence": [] if facet == null_facet else evidence,
                }
                for facet in facets
            },
            "level": "high",
            "flags": [],
        }
        for dimension, facets in FACETS.items()
    }
    functions = {
        function: {
            "level": "high",
            "shows_as": f"{function} shows as a habit",
            "evidence": evidence,
            "flags": [],
        }
        for function in FUNCTIONS
    }
    return {
        "character": "Alex",
        "seasons": [1, 2, 3],
        "sections": sections,
        "personality_model": {
            "rater_model": "test/model",
            "big_five": big_five,
            "jungian": {"functions": functions, "stack": STACK},
        },
        "stats": {"high": 1, "needs_review": 29, "personality_model_items": 29},
    }


def write_queue(tmp_path: Path, synth: dict) -> tuple[Path, Path]:
    synth_path = tmp_path / "alex_s01-s03_identity_pass2.json"
    synth_path.write_text(json.dumps(synth), encoding="utf-8")
    queue_path = tmp_path / "queue.md"
    entries = hitl.life_items(synth) + hitl.personality_items(synth) + hitl.medium_items(synth)
    queue_path.write_text(
        hitl.render_document(entries, "Alex", synth_path, hitl.high_count(synth)),
        encoding="utf-8",
    )
    return synth_path, queue_path


def reviewed(queue_path: Path, overrides: dict[str, dict] | None = None) -> list[dict]:
    """Every block decided `accept`, except the ones the caller overrides."""
    entries = apply.load_queue(queue_path)
    for entry in entries:
        entry.update({"decision": "accept"})
        entry.update((overrides or {}).get(entry["item_id"], {}))
    return entries


# ---------------------------------------------------------------------------
# Queue rendering
# ---------------------------------------------------------------------------

def test_queue_holds_every_medium_and_personality_item(tmp_path: Path) -> None:
    synth = build_synth()
    _, queue_path = write_queue(tmp_path, synth)
    item_ids = [entry["item_id"] for entry in apply.load_queue(queue_path)]

    medium = len([s for s in IDENTITY_BEHAVIOR_SECTIONS if not s.startswith("life.")])
    # The two Medium life items (routine, hobby); the three mappings are High.
    assert len(item_ids) == 2 + medium + 29
    assert len(set(item_ids)) == len(item_ids)
    # High items — behavior and life alike — are auto-accepted, never queued.
    assert "act.002" in apply.behavior_item_ids(synth)
    assert "act.002" not in item_ids
    assert "life.occupation.001" in apply.behavior_item_ids(synth)
    assert "life.occupation.001" not in item_ids
    assert {"life.routine.001", "life.hobby.001"} <= set(item_ids)
    assert "bigfive.facet.organization" in item_ids
    assert "bigfive.dimension.conscientiousness" in item_ids
    assert "jung.Ni" in item_ids
    assert "jungian_stack" in item_ids


def test_summary_header_counts_the_auto_accepted_and_the_queued(tmp_path: Path) -> None:
    synth = build_synth()
    _, queue_path = write_queue(tmp_path, synth)
    entries = apply.load_queue(queue_path)
    document = queue_path.read_text(encoding="utf-8")

    # 3 life mappings + 1 High behavior item.
    assert hitl.high_count(synth) == 4
    assert (
        f"**Summary**: 4 items auto-accepted (High confidence) · "
        f"**{len(entries)} to review**"
    ) in document
    assert "- Life: 2" in document
    assert "- Personality model: 29" in document


def test_every_block_starts_undecided(tmp_path: Path) -> None:
    _, queue_path = write_queue(tmp_path, build_synth())
    entries = apply.load_queue(queue_path)
    assert all(entry["decision"] is None for entry in entries)
    assert all(entry["final_text"] is None for entry in entries)


def test_stack_block_shows_the_mbti_its_order_implies(tmp_path: Path) -> None:
    assert hitl.mbti_from_stack(STACK) == "INTJ"
    assert hitl.mbti_from_stack(["Se", "Ti", "Fe", "Ni"]) == "ESTP"
    assert hitl.mbti_from_stack([]) == "????"

    _, queue_path = write_queue(tmp_path, build_synth())
    document = queue_path.read_text(encoding="utf-8")
    assert "**MBTI reference** (display only, never written to file): `INTJ`" in document


# ---------------------------------------------------------------------------
# Applying decisions
# ---------------------------------------------------------------------------

def test_an_undecided_block_rejects_the_whole_run(tmp_path: Path) -> None:
    synth = build_synth()
    _, queue_path = write_queue(tmp_path, synth)
    entries = reviewed(queue_path, {"jung.Ni": {"decision": None}})

    errors = apply.validate_queue(entries, synth)

    assert errors == ["jung.Ni: decision not filled"]


def test_accept_on_a_personality_item_without_a_level_is_rejected(tmp_path: Path) -> None:
    synth = build_synth(null_facet="organization")
    _, queue_path = write_queue(tmp_path, synth)

    errors = apply.validate_queue(reviewed(queue_path), synth)
    assert len(errors) == 1
    assert errors[0].startswith("bigfive.facet.organization: decision='accept' needs a level")

    # Dropping it, or overriding it with a level, is the way out.
    assert apply.validate_queue(
        reviewed(queue_path, {"bigfive.facet.organization": {"decision": "drop"}}), synth
    ) == []
    assert apply.validate_queue(
        reviewed(queue_path, {"bigfive.facet.organization":
                              {"decision": "override", "final_text": "mid"}}), synth
    ) == []


def test_override_without_final_text_is_rejected(tmp_path: Path) -> None:
    synth = build_synth()
    _, queue_path = write_queue(tmp_path, synth)
    errors = apply.validate_queue(
        reviewed(queue_path, {"act.001": {"decision": "override"}}), synth
    )
    assert errors == ["act.001: decision='override' requires final_text"]


def build_identity_file(tmp_path: Path, overrides: dict[str, dict] | None = None) -> Path:
    synth = build_synth()
    synth_path, queue_path = write_queue(tmp_path, synth)
    entries = reviewed(queue_path, overrides)
    assert apply.validate_queue(entries, synth) == []
    identity = apply.build_identity(
        synth, entries, character="Alex Example", source="Example Show",
        synth_path=synth_path, queue_path=queue_path,
    )
    output = tmp_path / "alex_identity.yaml"
    apply.write_identity(identity, output, queue_path)
    return output


def test_applied_decisions_build_a_complete_v2_identity(tmp_path: Path) -> None:
    identity = PersonaIdentity.from_yaml(build_identity_file(tmp_path))

    assert identity.name == "Alex Example"
    assert identity.source == "Example Show"
    assert identity.background
    assert identity.life.occupation.role == "Marine biologist"
    assert identity.life.occupation.workplace == "Zelbrook"
    assert identity.life.living.place == "Quillmere, CA"
    assert [r.name for r in identity.life.relationships] == ["Robin Sample"]
    assert identity.life.routines and identity.life.hobbies
    assert identity.personality_traits
    assert identity.triggers.irritated_by and identity.triggers.pleased_by
    assert sorted(identity.personality_model.big_five) == sorted(FACETS)
    assert all(
        dimension.level and dimension.evidence
        for dimension in identity.personality_model.big_five.values()
    )
    assert [fn.fn for fn in identity.personality_model.jungian_stack] == STACK
    assert all(fn.level and fn.shows_as for fn in identity.personality_model.jungian_stack)
    assert identity.speech_style.tone and identity.speech_style.vocabulary_level
    assert identity.speech_style.sentence_patterns
    assert identity.speech_style.catchphrases and identity.speech_style.quirks
    assert all(
        getattr(identity.register_by_audience, key)
        for key in ("close", "colleague", "institution", "stranger_or_service")
    )
    assert all(
        getattr(identity.reaction.to_others, key) for key in apply.REACTION_TO_OTHERS
    )
    assert all(
        getattr(identity.reaction.to_events, key) for key in apply.REACTION_TO_EVENTS
    )
    # The High item is copied in verbatim next to the reviewed Medium one.
    assert len(identity.act_repertoire) == 2
    assert "Corrects others without being asked." in identity.act_repertoire
    assert identity.knowledge_bounds.expert_in and identity.knowledge_bounds.weak_in


def test_absent_vocabulary_uses_schema_default(tmp_path: Path) -> None:
    synth = build_synth()
    synth["sections"]["speech.vocabulary"] = []
    synth_path, queue_path = write_queue(tmp_path, synth)
    identity = apply.build_identity(
        synth, reviewed(queue_path), character="Pam", source="The Office",
        synth_path=synth_path, queue_path=queue_path,
    )

    assert "vocabulary_level" not in identity["speech_style"]
    assert PersonaIdentity.model_validate(identity).speech_style.vocabulary_level == ""


def test_life_mixes_the_auto_accepted_high_item_with_the_queued_medium_one(
    tmp_path: Path,
) -> None:
    import yaml

    document = yaml.safe_load(build_identity_file(tmp_path).read_text(encoding="utf-8"))

    # The High mapping never reached the queue; it is copied from the synth.
    assert document["life"]["occupation"]["workplace"] == "Zelbrook"
    # The Medium routine is in the file because the reviewer accepted it.
    assert document["life"]["routines"] == ["Keeps a fixed weekly meal schedule."]


def test_background_is_rendered_from_life(tmp_path: Path) -> None:
    import yaml

    document = yaml.safe_load(build_identity_file(tmp_path).read_text(encoding="utf-8"))
    assert document["background"] == apply.render_background(document["life"])
    assert document["background"] == (
        "Marine biologist at Zelbrook. "
        "Lives in Quillmere, CA. Shares an apartment. Closest to Robin Sample (roommate)."
    )


def test_render_background_is_pure_and_degrades_with_the_data() -> None:
    assert apply.render_background({}) == ""
    assert apply.render_background(
        {"occupation": {"field": "Food service"}}
    ) == "Food service."
    assert apply.render_background(
        {"living": {"place": "Glenmont, CA"},
         "relationships": [{"name": "Marcus Chen", "closeness": "distant"}]}
    ) == "Lives in Glenmont, CA. Closest to Marcus Chen."


def test_dropped_items_leave_the_file(tmp_path: Path) -> None:
    import yaml

    path = build_identity_file(tmp_path, {
        "life.hobby.001": {"decision": "drop"},
        "bigfive.dimension.openness": {"decision": "drop"},
    })
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document["life"]["hobbies"] == []
    assert document["personality_model"]["big_five"]["openness"]["level"] is None
