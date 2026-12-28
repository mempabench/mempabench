import json

import pytest

from data.extractor import synthesize_identity as synth
from data.extractor.extract import IDENTITY_BEHAVIOR_SECTIONS


class _FakeClient:
    """Returns canned payloads, one per chat() call: a dict, or raw text."""

    def __init__(self, *responses: dict | str):
        self.responses = [
            response if isinstance(response, str) else json.dumps(response)
            for response in responses
        ]
        self.calls: list[dict] = []

    def chat(self, **request: object) -> str:
        self.calls.append(request)
        return self.responses.pop(0)


def _observation(section: str, scene_ref: str, quote: str, **extra) -> dict:
    return {
        "section": section,
        "scene_ref": scene_ref,
        "note": "note",
        "quote": quote,
        **extra,
    }


def _scene_refs(count: int, episode: int = 1) -> list[str]:
    return [f"S01E{episode:02d} Scene {index + 1}" for index in range(count)]


def _prompts() -> dict[str, str]:
    return {
        "identity_synth_system": "system",
        "identity_synth_user": (
            "{character}/{seasons}/{n_scenes}\n"
            "CAPS\n{sections_and_caps}\n{call_note}\n{observations_by_section}"
        ),
    }


def _section_headers(user_message: str) -> list[str]:
    return [
        line.removeprefix("### ").split(" (")[0]
        for line in user_message.splitlines()
        if line.startswith("### ")
    ]


def test_load_observations_skips_irrelevant_scenes_and_quoteless_records(tmp_path):
    obs_path = tmp_path / "obs.jsonl"
    obs_path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                {
                    "scene_ref": "S01E01 Scene 1",
                    "relevant": True,
                    "observations": [
                        {"section": "act", "note": "n", "quote": "  keeps this  "},
                        {"section": "act", "note": "n", "quote": "   "},
                        {"section": "act", "note": "n"},
                    ],
                },
                {
                    "scene_ref": "S01E01 Scene 2",
                    "relevant": False,
                    "observations": [
                        {"section": "act", "note": "n", "quote": "ignored"}
                    ],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    observations, stats = synth.load_observations(obs_path)

    assert [observation["quote"] for observation in observations] == ["keeps this"]
    assert observations[0]["scene_ref"] == "S01E01 Scene 1"
    assert stats == {
        "scenes": 1,
        "skipped_scenes": 1,
        "dropped_no_quote": 2,
        "dropped_unconfirmed": 0,
    }


def test_load_observations_drops_only_explicitly_unconfirmed_observations(tmp_path):
    obs_path = tmp_path / "obs.jsonl"
    obs_path.write_text(
        json.dumps(
            {
                "scene_ref": "S01E01 Scene 1",
                "relevant": True,
                "observations": [
                    {"section": "act", "note": "n", "quote": "hearsay",
                     "confirmed_by_scene": False},
                    {"section": "act", "note": "n", "quote": "confirmed",
                     "confirmed_by_scene": True},
                    {"section": "act", "note": "n", "quote": "no flag"},
                    {"section": "act", "note": "n", "quote": "null flag",
                     "confirmed_by_scene": None},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    observations, stats = synth.load_observations(obs_path)

    assert [observation["quote"] for observation in observations] == [
        "confirmed",
        "no flag",
        "null flag",
    ]
    assert stats["dropped_unconfirmed"] == 1


def test_behavior_observations_excludes_personality_evidence_labels():
    observations = [
        _observation("personality_trait", "S01E01 Scene 1", "q"),
        _observation("bigfive.organization", "S01E01 Scene 1", "q"),
        _observation("jung.Ti", "S01E01 Scene 1", "q"),
    ]

    assert [
        observation["section"]
        for observation in synth.behavior_observations(observations)
    ] == ["personality_trait"]


def test_items_keep_only_input_scene_refs_and_drop_the_unsupported():
    observations = [_observation("act", "S01E01 Scene 1", "q")]
    raw_sections = {
        "act": [
            {"text": "Corrects a colleague.", "evidence": ["S01E01 Scene 1", "S09E09 Scene 9"]},
            {"text": "Invented from nowhere.", "evidence": ["S09E09 Scene 9"]},
        ]
    }

    sections, counts = synth.validate_sections(raw_sections, observations)

    assert [item["evidence"] for item in sections["act"]] == [["S01E01 Scene 1"]]
    assert counts["dropped_no_evidence"] == 1


def test_text_repeating_a_quote_or_a_name_is_dropped_except_for_catchphrases():
    observations = [
        _observation("act", "S01E01 Scene 1", "That is my chair.", name="Robin"),
        _observation("speech.catchphrase", "S01E01 Scene 1", "That is my chair."),
    ]
    raw_sections = {
        "act": [
            {"text": "Ends the argument with That is my chair.", "evidence": ["S01E01 Scene 1"]},
            {"text": "Corrects Robin mid-sentence.", "evidence": ["S01E01 Scene 1"]},
            {"text": "Corrects a friend mid-sentence.", "evidence": ["S01E01 Scene 1"]},
        ],
        "speech.catchphrase": [
            {"text": "That is my chair.", "evidence": ["S01E01 Scene 1"]},
        ],
    }

    sections, counts = synth.validate_sections(raw_sections, observations)

    assert [item["text"] for item in sections["act"]] == [
        "Corrects a friend mid-sentence."
    ]
    assert [item["text"] for item in sections["speech.catchphrase"]] == [
        "That is my chair."
    ]
    assert counts["dropped_verbatim_text"] == 2


def test_confidence_is_high_only_at_three_scenes_across_two_episodes():
    observations = [
        _observation("act", scene_ref, "q")
        for scene_ref in _scene_refs(3, episode=1) + _scene_refs(3, episode=2)
    ]
    raw_sections = {
        "act": [
            {"text": "three scenes, two episodes", "evidence": [
                "S01E01 Scene 1", "S01E01 Scene 2", "S01E02 Scene 1"]},
            {"text": "three scenes, one episode", "evidence": [
                "S01E01 Scene 1", "S01E01 Scene 2", "S01E01 Scene 3"]},
            {"text": "two scenes, two episodes", "evidence": [
                "S01E01 Scene 1", "S01E02 Scene 1"]},
        ]
    }

    sections, _ = synth.validate_sections(raw_sections, observations)

    assert [
        (item["item_id"], item["n_scenes"], item["n_episodes"], item["confidence"])
        for item in sections["act"]
    ] == [
        ("act.001", 3, 2, "High"),
        ("act.002", 3, 1, "Medium"),
        ("act.003", 2, 2, "Medium"),
    ]


def test_life_items_keep_their_mapping_shape_and_are_gated_like_behavior_items():
    observations = [
        _observation("life.occupation", scene_ref, "q", name="Zelbrook")
        for scene_ref in ["S01E01 Scene 1", "S01E02 Scene 1", "S01E03 Scene 1"]
    ]
    raw_sections = {
        "life.occupation": [
            {
                "role": "Marine biologist",
                "field": "Physics",
                "workplace": "Zelbrook",
                "workplace_type": "University",
                "evidence": ["S01E01 Scene 1", "S01E02 Scene 1", "S01E03 Scene 1"],
            }
        ],
        "act": [
            {"text": "High item.", "evidence": [
                "S01E01 Scene 1", "S01E02 Scene 1", "S01E03 Scene 1"]},
            {"text": "Medium item.", "evidence": ["S01E01 Scene 1"]},
        ],
    }

    sections, _ = synth.validate_sections(raw_sections, observations)
    occupation = sections["life.occupation"][0]

    assert occupation == {
        "item_id": "life.occupation.001",
        "role": "Marine biologist",
        "field": "Physics",
        "workplace": "Zelbrook",
        "workplace_type": "University",
        "evidence": ["S01E01 Scene 1", "S01E02 Scene 1", "S01E03 Scene 1"],
        "n_scenes": 3,
        "n_episodes": 3,
        "confidence": "High",
    }
    # The High life mapping and the High behavior item are auto-accepted.
    assert synth.count_stats(sections) == {"high": 2, "needs_review": 1}


def test_unknown_sections_and_textless_items_are_dropped_and_counted():
    observations = [_observation("act", "S01E01 Scene 1", "q")]
    raw_sections = {
        "made.up.section": [{"text": "x", "evidence": ["S01E01 Scene 1"]}],
        "act": [{"evidence": ["S01E01 Scene 1"]}],
    }

    sections, counts = synth.validate_sections(raw_sections, observations)

    assert sections["act"] == []
    assert counts["dropped_unknown_section"] == 1
    assert counts["dropped_no_text"] == 1


def test_synthesize_sends_the_observations_and_returns_the_validated_document():
    observations = [
        _observation("act", "S01E01 Scene 1", "the quote", name="Robin")
    ]
    client = _FakeClient(
        {"sections": {"act": [{"text": "Corrects a friend.", "evidence": ["S01E01 Scene 1"]}]}}
    )

    document, counts = synth.synthesize(
        client, "test/model", "Alex", [1, 2, 3], observations, 42, _prompts(),
    )

    assert "### act (1)" in client.calls[0]["user"]
    assert "the quote" in client.calls[0]["user"]
    assert "- `act`: at most 10 items" in client.calls[0]["user"]
    assert client.calls[0]["user"].startswith("Alex/1, 2, 3/42")
    assert document["character"] == "Alex"
    assert document["seasons"] == [1, 2, 3]
    assert document["sections"]["act"][0]["item_id"] == "act.001"
    assert document["stats"] == {"high": 0, "needs_review": 1}
    assert "personality_model" not in document
    assert counts["dropped_no_evidence"] == 0


def test_section_groups_and_caps_cover_every_behavior_section_once():
    grouped = [
        section for _, sections in synth.SECTION_GROUPS for section in sections
    ]
    assert sorted(grouped) == sorted(IDENTITY_BEHAVIOR_SECTIONS)
    assert sorted(synth.SECTION_CAPS) == sorted(IDENTITY_BEHAVIOR_SECTIONS)


def test_one_call_per_group_each_seeing_only_its_own_sections():
    observations = [
        _observation("life.routine", "S01E01 Scene 1", "quote-life"),
        _observation("personality_trait", "S01E01 Scene 2", "quote-personality"),
        _observation("speech.quirk", "S01E01 Scene 3", "quote-speech"),
        _observation("act", "S01E01 Scene 4", "quote-act"),
    ]
    client = _FakeClient(*[{"sections": {}} for _ in range(4)])

    synth.synthesize(
        client, "test/model", "Alex", [1], observations, 4, _prompts(),
    )

    users = [call["user"] for call in client.calls]
    assert [_section_headers(user) for user in users] == [
        ["life.routine"], ["personality_trait"], ["speech.quirk"], ["act"]
    ]
    # Each call carries only its own group's quotes and its own group's caps.
    for user, quote, cap_line in zip(
        users,
        ["quote-life", "quote-personality", "quote-speech", "quote-act"],
        ["- `life.routine`:", "- `personality_trait`:", "- `speech.quirk`:",
         "- `act`:"],
    ):
        assert quote in user
        assert [other for other in
                ["quote-life", "quote-personality", "quote-speech", "quote-act"]
                if other in user] == [quote]
        assert user.count("- `") == 1 and cap_line in user


def test_oversized_section_is_synthesized_in_halves_then_merged():
    observations = [
        _observation("act", scene_ref, f"quote-{index + 1}")
        for index, scene_ref in enumerate(_scene_refs(4))
    ]
    client = _FakeClient(
        {"sections": {"act": [
            {"text": "First-half pattern.", "evidence": _scene_refs(2)}]}},
        {"sections": {"act": [
            {"text": "Second-half pattern.",
             "evidence": ["S01E01 Scene 3", "S01E01 Scene 4"]}]}},
        {"items": [
            {"text": "Merged pattern.", "evidence": _scene_refs(4)},
            {"text": "Kept apart.",
             "evidence": ["S01E01 Scene 3", "S01E01 Scene 4"]},
        ]},
    )

    document, _ = synth.synthesize(
        client, "test/model", "Alex", [1], observations, 4, _prompts(),
        split_threshold=3,
    )

    first, second, merge = (call["user"] for call in client.calls)
    assert len(client.calls) == 3
    assert "quote-1" in first and "quote-3" not in first
    assert "quote-3" in second and "quote-1" not in second
    assert "half 1 of 2" in first and "half 2 of 2" in second
    # The merge call sees both halves' items, not the raw observations.
    assert "First-half pattern." in merge and "Second-half pattern." in merge
    assert "quote-1" not in merge
    # item_id numbering runs on across the merged list.
    assert [(item["item_id"], item["text"], item["n_scenes"])
            for item in document["sections"]["act"]] == [
        ("act.001", "Merged pattern.", 4),
        ("act.002", "Kept apart.", 2),
    ]
    assert set(document["stats"]) == {"high", "needs_review"}


def test_a_malformed_json_body_is_retried_once():
    observations = [_observation("act", "S01E01 Scene 1", "quote-act")]
    client = _FakeClient(
        '{"sections": {"act": [{"text": "Missing a comma."} ',
        {"sections": {"act": [
            {"text": "The retry parsed.", "evidence": ["S01E01 Scene 1"]}]}},
    )

    document, _ = synth.synthesize(
        client, "test/model", "Alex", [1], observations, 1, _prompts(),
    )

    assert len(client.calls) == 2
    assert client.calls[0]["user"] == client.calls[1]["user"]
    assert [item["text"] for item in document["sections"]["act"]] == [
        "The retry parsed."
    ]


def test_a_second_malformed_json_body_raises():
    observations = [_observation("act", "S01E01 Scene 1", "quote-act")]
    client = _FakeClient("not json", "still not json")

    with pytest.raises(RuntimeError, match="malformed JSON after one retry"):
        synth.synthesize(
            client, "test/model", "Alex", [1], observations, 1, _prompts(),
        )

    assert len(client.calls) == 2


def test_items_for_a_section_the_call_does_not_cover_are_dropped():
    observations = [
        _observation("act", "S01E01 Scene 1", "quote-act"),
        _observation("personality_trait", "S01E01 Scene 2", "quote-personality"),
    ]
    client = _FakeClient(
        {"sections": {
            "personality_trait": [
                {"text": "Speaks her mind.", "evidence": ["S01E01 Scene 2"]}],
            "act": [
                {"text": "Leaked from the wrong call.",
                 "evidence": ["S01E01 Scene 2"]}],
        }},
        {"sections": {"act": [
            {"text": "The real act item.", "evidence": ["S01E01 Scene 1"]}]}},
    )

    document, counts = synth.synthesize(
        client, "test/model", "Alex", [1], observations, 2, _prompts(),
    )

    assert counts["dropped_out_of_group"] == 1
    assert [item["text"] for item in document["sections"]["act"]] == [
        "The real act item."
    ]
    assert [item["text"] for item in document["sections"]["personality_trait"]] == [
        "Speaks her mind."
    ]
