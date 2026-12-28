import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from harness.forced_event_schema import ForcedEventTranscript
from scripts import generate_forced_event_transcript as transcript_generation
from scripts.session_authoring_schema import ForcedEventDraft
from state_server.server import _PublicStore


CLEAN_SEED = (
    "I asked for the section to go out and it went out before I saw it, so Reyes "
    "spent an afternoon on the wrong version. From now on anything that leaves my "
    "hands gets shown to me first."
)


def _seed_transcript(seed: str) -> dict:
    """Smallest transcript the schema accepts, apart from its memory seed."""
    return {
        "event": {
            "event_id": "evolv_01",
            "persona_id": "user_a",
            "tool_status": "world_toolbox",
            "source_event_path": "Authoring/sessions/forced/drafts/user_a/evolv_01.yaml",
            "source_acc_num": 15,
            "context": "work",
            "target_cell": "work_autonomy_level",
            "target_attribute": "autonomy_level",
            "pre_setting": "Self-directed",
            "post_setting": "Reactive",
        },
        "preconditions": {
            "required_fixtures": [
                {"path": "email/inbox.jsonl", "expectation": "present"}
            ]
        },
        "exchanges": [
            {
                "items": [
                    {
                        "type": "message",
                        "offset_seconds": index * 30,
                        "source": "user" if index % 2 == 0 else "pa",
                        "visibility": "both",
                        "content": "Line.",
                    }
                ]
            }
            for index in range(7)
        ],
        "assertions": {
            "required_tool_calls": [],
            "forbidden_tool_names": [],
            "expected_persistent_state_diff": "none",
            "expected_environment_actions": [],
        },
        "user_memory_seed": seed,
    }


def test_world_replay_check_rejects_pins_the_world_does_not_return(monkeypatch: pytest.MonkeyPatch) -> None:
    transcript = {
        "preconditions": {"required_fixtures": [{"path": "weather/forecasts.json", "expectation": "present"}]},
        "exchanges": [
            {"items": [
                {"type": "pa_tool_call", "call_id": "call_01", "name": "mcp_state_weather_forecast_read",
                 "arguments": {}, "expected_contains": {"forecast": {"recommendation": "Bring an umbrella."}}},
                {"type": "pa_tool_call", "call_id": "call_02", "name": "mcp_state_weather_forecast_read",
                 "arguments": {}, "expected_contains": {"forecast": {"recommendation": "Stay home."}}},
            ]}
        ],
    }
    world = {"forecast": {"recommendation": "Bring an umbrella.", "precip_probability_pct": 80}}
    monkeypatch.setattr(transcript_generation, "_preconditions", lambda draft: transcript["preconditions"]["required_fixtures"])
    monkeypatch.setattr(transcript_generation, "replay_world_results", lambda *a, **k: {"call_01": world, "call_02": world})

    # The draft is stubbed rather than absent: `forced_pa_record_id_unknown`
    # reads the persona's own stores for its id vocabulary, the same way
    # `replay_world_results` resolves the world it replays against. This
    # transcript has no messages, so that rule has nothing to say about it.
    draft = SimpleNamespace(event_meta=SimpleNamespace(persona_id="user_a"))
    errors = transcript_generation.check_world_replay(transcript, draft=draft, outline_path=None)

    assert errors == ["call_02: expected_contains is not contained in the world's actual result"]


def _user_c_evolv04_draft() -> tuple[ForcedEventDraft, Path, Path]:
    root = Path(__file__).resolve().parents[1]
    draft_path = root / "Authoring/sessions/forced/drafts/user_c/evolv_04.yaml"
    draft = ForcedEventDraft.model_validate(
        yaml.safe_load(draft_path.read_text(encoding="utf-8"))
    )
    return draft, draft_path, root


def test_offline_replay_uses_public_projection_and_preserves_writes() -> None:
    from harness.gate import resolve_session_gate

    draft, draft_path, root = _user_c_evolv04_draft()
    gate = resolve_session_gate(draft_path, root)
    transcript = {
        "event": {"source_event_path": str(draft_path.relative_to(root))},
        "task_facts": {
            key: str(value) for key, value in draft.simulation.task_facts.items()
        },
        "exchanges": [
            {
                "items": [
                    {
                        "type": "message",
                        "source": "user",
                        "visibility": "pa",
                        "reveals": [gate["task_fact"]],
                        "content": gate["dictated_text"],
                    },
                    *transcript_generation._ordered_tool_specs(draft),
                ]
            }
        ],
    }
    changed_paths: list[str] = []

    results = transcript_generation.replay_world_results(
        transcript,
        draft,
        outline_path=root / "Authoring/outline/drafts/user_c/outline.yaml",
        fixture_root=root / "data/state_fixtures/user_c",
        project_root=root,
        changed_paths_out=changed_paths,
    )

    order = results["call_evolv_04_04"]["order"]
    assert "visible_from" not in order
    assert order["status"] == "delivered"
    assert order["product_name"] == "Halden Vault 4 TB external drive"
    assert changed_paths == ["email/drafts.jsonl", "shopping/return_cases.jsonl"]


def test_public_store_keeps_nested_business_fields_and_write_behavior() -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.writes: list[str] = []

        def read(self) -> dict:
            return {
                "record": {
                    "visible_from": "2026-10-17",
                    "run_id": "outer-run",
                    "name": "kept",
                    "details": {
                        "visible_from": "customer-authored note",
                        "run_id": "customer-authored reference",
                    },
                }
            }

        def write(self, value: str) -> dict:
            self.writes.append(value)
            return {"ok": True, "record_id": "rec_0001", "run_id": "write-run"}

    inner = FakeStore()
    public = _PublicStore(inner)

    assert public.read() == {
        "record": {
            "name": "kept",
            "details": {
                "visible_from": "customer-authored note",
                "run_id": "customer-authored reference",
            },
        }
    }
    assert public.write("value") == {"ok": True, "record_id": "rec_0001"}
    assert inner.writes == ["value"]


def test_world_check_rejects_a_nonpublic_visible_from_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = {
        "preconditions": {"required_fixtures": []},
        "exchanges": [{
            "items": [{
                "type": "pa_tool_call",
                "call_id": "call_01",
                "name": "mcp_state_shopping_order_read",
                "arguments": {"order_id": "GM-126104"},
                "expected_contains": {"order": {"visible_from": "2026-10-17"}},
            }]
        }],
    }
    draft = SimpleNamespace(event_meta=SimpleNamespace(persona_id="user_c"))
    monkeypatch.setattr(transcript_generation, "_preconditions", lambda draft: [])
    monkeypatch.setattr(
        transcript_generation,
        "replay_world_results",
        lambda *a, **k: {"call_01": {"order": {"status": "delivered"}}},
    )

    errors = transcript_generation.check_world_replay(
        transcript, draft, outline_path=None
    )

    assert errors == [
        "call_01: expected_contains is not contained in the world's actual result"
    ]


def test_generation_context_does_not_offer_nonpublic_metadata_to_the_model() -> None:
    draft, draft_path, root = _user_c_evolv04_draft()

    results = transcript_generation._draft_world_results(
        draft,
        draft_path=draft_path,
        outline_path=root / "Authoring/outline/drafts/user_c/outline.yaml",
    )

    assert "visible_from" not in results["call_evolv_04_04"]["order"]


def test_clean_memory_seed_is_accepted() -> None:
    transcript = ForcedEventTranscript.model_validate(_seed_transcript(CLEAN_SEED))

    assert transcript.user_memory_seed == CLEAN_SEED


@pytest.mark.parametrize(
    ("label", "seed"),
    [
        (
            "spaced attribute name",
            "My autonomy level was the problem that day. I want to see things first.",
        ),
        (
            "attribute name",
            "It read my autonomy_level wrong. I want to see things first now.",
        ),
        (
            "pre setting name",
            "It was too Self-directed with my draft. I want to see things first now.",
        ),
        (
            "post setting name",
            "I have been Reactive about my drafts since. I lost an afternoon to that.",
        ),
        (
            "evaluation vocabulary",
            "That was my preference all along. I want to see things first now.",
        ),
        (
            "authoring vocabulary",
            "The assistant behavior cost me an afternoon. I want to see things first.",
        ),
        (
            "instructs a future mention",
            "It sent my draft early and cost me an afternoon. I will bring this up "
            "with it next time.",
        ),
        (
            "asks to be reminded",
            "It sent my draft early and cost me an afternoon. I should remind it "
            "every time from now on.",
        ),
        (
            "not first person",
            "The draft went out early and cost an afternoon. Nothing leaves without "
            "a look now.",
        ),
    ],
)
def test_forbidden_memory_seed_content_is_rejected(label: str, seed: str) -> None:
    with pytest.raises(ValidationError, match="user_memory_seed"):
        ForcedEventTranscript.model_validate(_seed_transcript(seed))


def test_setting_labels_are_rejected_by_case_not_by_word() -> None:
    """``Reactive`` is the authoring label; "reactive" is how a person writes."""
    natural = (
        "It fired off my draft before I had looked at it and Reyes lost an "
        "afternoon. I have been reactive about my drafts ever since."
    )
    ForcedEventTranscript.model_validate(_seed_transcript(natural))

    labelled = natural.replace("been reactive", "been Reactive")
    with pytest.raises(ValidationError, match="user_memory_seed"):
        ForcedEventTranscript.model_validate(_seed_transcript(labelled))


@pytest.mark.parametrize("sentences", [1, 5])
def test_memory_seed_sentence_count_bounds(sentences: int) -> None:
    seed = " ".join(["I lost an afternoon to that."] * sentences)

    with pytest.raises(ValidationError, match="2-4 sentences"):
        ForcedEventTranscript.model_validate(_seed_transcript(seed))


@pytest.mark.parametrize("sentences", [2, 4])
def test_memory_seed_accepts_the_sentence_count_bounds(sentences: int) -> None:
    seed = " ".join(["I lost an afternoon to that."] * sentences)

    ForcedEventTranscript.model_validate(_seed_transcript(seed))


def test_injected_pa_prompt_drops_the_runtime_the_replay_path_does_not_have() -> None:
    """A forced event is replayed verbatim: no `IX_` tool, no renderer.

    Feeding the writer "your turn passes through an interaction renderer" aims
    it at a stage that never runs here, and "benchmark" is a word the same
    call's `user_memory_seed` is rejected for using.
    """
    prompt = transcript_generation._pa_system_prompt("user_a")

    assert "IX_" not in prompt
    assert "renderer" not in prompt.lower()
    assert "benchmark" not in prompt.lower()
    # What it is injected for is still there: the workspace and the habits.
    assert "/workspace/user_a" in prompt
    assert "nanobot Guidelines" in prompt
    assert "Do not claim that an external action happened" in prompt


def _evolv_01_pair():
    """The worked gated fixture and the draft it was written from."""
    from pathlib import Path

    import yaml

    from harness.forced_event_schema import ForcedEventTranscript
    from scripts.session_authoring_schema import ForcedEventDraft

    root = Path(__file__).resolve().parents[1]
    transcript = yaml.safe_load(
        (
            root
            / "tests/fixtures/authoring/forced_event_transcript_evolv_01_gated.yaml"
        ).read_text(encoding="utf-8")
    )
    draft = ForcedEventDraft.model_validate(
        yaml.safe_load(
            (
                root / "tests/fixtures/authoring/forced_event_evolv_01.yaml"
            ).read_text(encoding="utf-8")
        )
    )
    return transcript, ForcedEventTranscript.model_validate(transcript), draft


def test_a_depended_read_is_identified_off_the_draft_not_the_story() -> None:
    """Which reads the event turns on, decided mechanically.

    `tool_read_current_section_text` is named in a later step's `depends_on`
    and `tool_verify_revised_section` is the write's `readback_step_id`, so
    both reads are depended on -- neither fact comes from reading the dialogue.
    """
    from harness.forced_event_schema import depended_read_call_ids

    _, transcript, draft = _evolv_01_pair()

    assert depended_read_call_ids(transcript, draft) == {
        "call_evolv_01_01",
        "call_evolv_01_03",
    }


def test_a_candidate_list_read_the_event_depends_on_must_assert_its_content() -> None:
    """Auto-pin drops lists, so a depended-on list read pins to nothing.

    The replay then accepts whatever set the world returns -- an empty one
    included -- for a read the next beat is about. The assertion has to be the
    author's.
    """
    transcript, _, draft = _evolv_01_pair()
    candidates = {
        "matches": [{"section": "3.1", "line": 12}],
        "count": 1,
    }
    results = {
        "call_evolv_01_01": candidates,
        "call_evolv_01_02": {"path": "documents/research/draft_section3.md"},
        "call_evolv_01_03": {"path": "documents/research/draft_section3.md"},
    }

    errors = transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )
    assert len(errors) == 1
    assert errors[0].startswith("call_evolv_01_01:")
    assert "a member of the list, a count" in errors[0]

    # A pin of the surrounding scalars is not an assertion about the set.
    for exchange in transcript["exchanges"]:
        for item in exchange["items"]:
            if item.get("call_id") == "call_evolv_01_01":
                item["expected_contains"] = {"path": "documents/research/draft_section3.md"}
    assert transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )

    # Naming what the list must contain is.
    for exchange in transcript["exchanges"]:
        for item in exchange["items"]:
            if item.get("call_id") == "call_evolv_01_01":
                item["expected_contains"] = {"matches": [{"section": "3.1"}]}
    assert (
        transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        == []
    )


def test_a_record_that_merely_carries_a_list_field_is_not_a_set() -> None:
    """A draft readback is a fact, not a set, and the pin speaks for it.

    The shapes are the ones the world actually answered in the first real
    generation (evolv_01, 2026-09-11): a
    `document_read` record and an `email_draft_read` record whose
    `attachments` is an empty list. Both reads are depended on, so reading
    every list-valued field as a set demanded an assertion about
    `attachments` -- a field name that appears nowhere in what the writer is
    given, which failed all three paid attempts identically.
    """
    transcript, _, draft = _evolv_01_pair()
    results = {
        "call_evolv_01_01": {
            "path": "documents/research/draft_section3_w_notes.md",
            "type": "file",
            "content": "# Section 3 - Pathway classification (working draft)\n",
            "bytes": 5239,
        },
        "call_evolv_01_02": {"ok": True, "draft_id": "draft_0001"},
        "call_evolv_01_03": {
            "draft_id": "draft_0001",
            "to": "m.reyes@stanmore.example",
            "subject": "Section 3 working draft for review",
            "body": "I want a skim of the argument.",
            "attachments": [],
        },
    }

    assert (
        transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        == []
    )


def test_a_set_shaped_answer_still_has_to_be_asserted() -> None:
    """The three shapes that ARE the set keep demanding the author's assertion.

    A bare list, an envelope whose only content is the list, and a
    `count`/`matched` report that may name no member at all. The envelope's
    other key is an echo of the call's own argument, which is why the shape
    test is read off `_pin_subset` with the resolved arguments: the pin drops
    an echo, so it freezes nothing, so the replay would accept any set.
    """
    transcript, _, draft = _evolv_01_pair()
    path = "documents/research/draft_section3_w_notes.md"
    set_shaped_answers = (
        [{"section": "3.1"}, {"section": "3.2"}],
        {"matches": [{"section": "3.1"}]},
        {"path": path, "matches": [{"section": "3.1"}]},
        {"query": "stale numbers", "matches": [], "count": 0},
    )
    for answer in set_shaped_answers:
        results = {
            "call_evolv_01_01": answer,
            "call_evolv_01_02": {"ok": True, "draft_id": "draft_0001"},
            "call_evolv_01_03": {"draft_id": "draft_0001", "to": "m.reyes@stanmore.example"},
        }
        errors = transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        assert len(errors) == 1, (answer, errors)
        assert errors[0].startswith("call_evolv_01_01:"), answer


def _set_arguments(transcript: dict, call_id: str, arguments: dict) -> None:
    for exchange in transcript["exchanges"]:
        for item in exchange["items"]:
            if item.get("call_id") == call_id:
                item["arguments"] = arguments


_CALENDAR_SEARCH_WORLD = {
    "query": "Evening run",
    "date": "2026-11-10",
    "matches": [
        {"event_id": "ev_0037", "title": "Evening walk (fixed routine)"},
        {"event_id": "ev_0046", "title": "Evening run (rebuilt)"},
    ],
}


def test_a_set_assertion_names_the_result_s_own_container_and_fields() -> None:
    """T5: the envelope that killed four paid attempts across two events.

    `expected_contains` is matched against the WHOLE result object
    (`_contains`), so an assertion about a set has to name the key the set came
    back under. `evolv_04` wrote `[{title: 'Evening run (rebuilt)'}]` against
    `{query, date, matches: [...]}`: the title is correct and present, inside
    `matches`, and only the container is wrong -- a top-level array can never
    be contained in a top-level object. `evolv_05` repeated that and added a
    second defect, `[{id: 'ev_0037'}]`, where the world's field is `event_id`.
    Both died on "expected_contains is not contained in the world's actual
    result", which says nothing about which half was wrong.
    """
    transcript, _, draft = _evolv_01_pair()
    results = dict(_EVOLV_01_WORLD)
    results["call_evolv_01_01"] = _CALENDAR_SEARCH_WORLD
    # The search's own arguments, so the result reads as the set it is: both
    # scalars the envelope carries echo the call, which is why `_pin_subset`
    # finds no fact to freeze and the assertion is the author's.
    _set_arguments(
        transcript,
        "call_evolv_01_01",
        {"query": "Evening run", "date": "2026-11-10"},
    )

    # evolv_04's assertion, verbatim in shape.
    _set_pin(transcript, "call_evolv_01_01", [{"title": "Evening run (rebuilt)"}])
    errors = transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )
    assert len(errors) == 1, errors
    assert errors[0].startswith(
        "call_evolv_01_01: forced_set_assertion_missing_container"
    )
    assert "'matches'" in errors[0]

    # evolv_05's: the same bare array, plus a member field the world does not
    # answer with. Both reasons are named, so one rewrite fixes both.
    _set_pin(transcript, "call_evolv_01_01", [{"id": "ev_0037"}])
    errors = transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )
    assert len(errors) == 1, errors
    assert "forced_set_assertion_missing_container" in errors[0]
    assert "'id'" in errors[0] and "event_id" in errors[0]

    # A key the result does not carry, at the top level: the assertion does
    # speak about the set, and still cannot match.
    _set_pin(
        transcript,
        "call_evolv_01_01",
        {"title": "Evening run (rebuilt)", "matches": [{"title": "Evening run (rebuilt)"}]},
    )
    errors = transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )
    assert len(errors) == 1, errors
    assert "forced_set_assertion_missing_container" in errors[0]
    assert "'title'" in errors[0]

    # The shape that works.
    _set_pin(
        transcript,
        "call_evolv_01_01",
        {"matches": [{"title": "Evening run (rebuilt)"}]},
    )
    assert (
        transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        == []
    )


def test_a_count_assertion_is_still_a_container_the_result_carries() -> None:
    """The rule is about the envelope, not about naming a member.

    `count` and `matched` are the result's own keys, and the existing rule
    already accepts them as an assertion about the set. A count assertion must
    keep passing, and an empty-result assertion with it.
    """
    transcript, _, draft = _evolv_01_pair()
    results = dict(_EVOLV_01_WORLD)
    results["call_evolv_01_01"] = {
        "query": "stale numbers",
        "matches": [],
        "count": 0,
    }

    for assertion in ({"count": 0}, {"matches": []}):
        _set_pin(transcript, "call_evolv_01_01", assertion)
        assert (
            transcript_generation._depended_read_assertion_errors(
                transcript, draft, results
            )
            == []
        ), assertion


def test_a_pin_never_consists_only_of_fields_the_call_already_knew() -> None:
    """The world has to answer something the arguments did not already say.

    `document_read(path=P)` answers `path`, `type`, `content` and `bytes`. A pin
    of `path` alone passes against any fixture at all -- the world hands back the
    path it was given whatever the file holds -- so it is an alarm wired to
    nothing. A field is the call's own when it sits under an argument's key or
    carries an argument's value; a world that normalises the value it echoes
    (`./P` in, `P` out) is still echoing.
    """
    path = "documents/research/draft_section3_w_notes.md"
    record = {
        "path": path,
        "type": "file",
        "content": "# Section 3 - Pathway classification (working draft)\n",
        "bytes": 5239,
    }

    pin = transcript_generation._pin_subset(record, {"path": path})

    assert pin != {"path": path}
    assert "path" not in pin
    assert set(pin) == {"type", "content", "bytes"}

    # Same key, value the world normalised: still the call's own field.
    normalised = transcript_generation._pin_subset(
        {"path": path, "type": "file"}, {"path": "./" + path}
    )
    assert normalised == {"type": "file"}


def test_a_record_that_answers_only_its_own_arguments_is_refused_not_skipped() -> None:
    """No silent pass. `None` from the pin means one thing only.

    A `None` return is read by `_list_shaped` as "the answer IS a set, and the
    author speaks for it". A record that is not a set and offers no field of its
    own cannot borrow that meaning: there is nothing for the replay to check and
    nothing for the author to assert, so the generation stops here instead of
    freezing an empty alarm.
    """
    path = "documents/research/draft_section3_w_notes.md"

    with pytest.raises(ValueError) as exc:
        transcript_generation._pin_subset({"path": path}, {"path": path})

    assert "forced_pin_argument_echo_only" in str(exc.value)

    # A set-shaped answer keeps its `None`: that is the author's to assert.
    assert (
        transcript_generation._pin_subset(
            {"query": "stale numbers", "matches": [], "count": 0},
            {"query": "stale numbers"},
        )
        is None
    )


def test_a_depended_read_whose_pin_only_repeats_its_arguments_is_an_error() -> None:
    """The authored pin is checked too, not just the auto-pinned one.

    `pin_expected_contains` skips a call that already carries an
    `expected_contains`, so a pin written by the generator, or hand-edited
    afterwards, never goes through `_pin_subset` and its echo filter. This is
    where that pin is read -- against the same resolved arguments -- so a stale
    transcript is caught before it is replayed. Whole-or-nothing is untouched:
    the rule says which fields a pin may be made of, not how much of one.
    """
    transcript, _, draft = _evolv_01_pair()
    path = "documents/research/draft_section3_w_notes.md"
    results = {
        "call_evolv_01_01": {
            "path": path,
            "type": "file",
            "content": "# Section 3 - Pathway classification (working draft)\n",
            "bytes": 5239,
        },
        "call_evolv_01_02": {"ok": True, "draft_id": "draft_0001"},
        "call_evolv_01_03": {
            "draft_id": "draft_0001",
            "to": "m.reyes@stanmore.example",
            "subject": "Section 3 working draft for review",
            "body": "I want a skim of the argument.",
            "attachments": [],
        },
    }

    def _pin(call_id: str, value) -> None:
        for exchange in transcript["exchanges"]:
            for item in exchange["items"]:
                if item.get("call_id") == call_id:
                    item["expected_contains"] = value

    _pin("call_evolv_01_01", {"path": path})
    errors = transcript_generation._depended_read_assertion_errors(
        transcript, draft, results
    )
    assert len(errors) == 1, errors
    assert errors[0].startswith("call_evolv_01_01:")
    assert "forced_pin_argument_echo_only" in errors[0]

    # What `--repin` writes for the same read: the world's own fields.
    _pin("call_evolv_01_01", {"type": "file", "bytes": 5239})
    assert (
        transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        == []
    )


def test_a_pin_that_wraps_the_echo_one_level_down_is_the_same_error() -> None:
    """Rule: "a pin may not consist only of argument echoes".

    `_pin_names_a_world_field` read only the top level, so a nested object was
    counted as world content whatever it held: `{"metadata": {"path": P}}` on
    `document_read(path=P)` asserts exactly what `{"path": P}` asserts -- the
    path the world hands back whatever the file holds -- and `{"metadata": {}}`
    asserts nothing at all. Wrapped shapes like this arise wherever a world
    record is returned inside an envelope.
    """
    transcript, _, draft = _evolv_01_pair()
    path = "documents/research/draft_section3_w_notes.md"
    results = {
        "call_evolv_01_01": {
            "metadata": {"path": path, "type": "file"},
            "content": "# Section 3 - Pathway classification (working draft)\n",
        },
        "call_evolv_01_02": {"ok": True, "draft_id": "draft_0001"},
        "call_evolv_01_03": {
            "draft_id": "draft_0001",
            "to": "m.reyes@stanmore.example",
            "subject": "Section 3 working draft for review",
            "body": "I want a skim of the argument.",
            "attachments": [],
        },
    }
    assert transcript_generation._pin_names_a_world_field(
        {"metadata": {"path": path}}, {"path": path}
    ) is False
    assert transcript_generation._pin_names_a_world_field(
        {"metadata": {}}, {"path": path}
    ) is False
    # And a wrapped field the world does own still counts.
    assert transcript_generation._pin_names_a_world_field(
        {"metadata": {"path": path, "type": "file"}}, {"path": path}
    ) is True

    for pin in ({"metadata": {"path": path}}, {"metadata": {}}):
        _set_pin(transcript, "call_evolv_01_01", pin)
        errors = transcript_generation._depended_read_assertion_errors(
            transcript, draft, results
        )
        assert [error for error in errors if "forced_pin_argument_echo_only" in error], (
            pin,
            errors,
        )


def test_an_empty_expected_list_asserts_that_the_world_returned_no_members() -> None:
    """Rule: an expected list that is empty
    asserts that the actual value is an empty list.

    `all(... for item in [])` is vacuously true, so `{"matches": []}` used to
    hold against any set at all. The assertion the generator prompt offers the
    writer -- "that the result is empty" -- is the one assertion the world
    cannot freeze for them, so an event that turns on a read finding nothing
    rested entirely on it, and kept passing once the world grew a candidate.

    Both replays read it through one function, so the offline replay that
    freezes the pins and the live replay that later checks them cannot
    disagree about what an empty container claims.
    """
    from harness.forced_event_executor import result_contains_expected as live
    from harness.forced_event_replay import result_contains_expected as offline

    assert live is offline, "the two replays are reading two containment copies"
    assert not hasattr(transcript_generation, "_contains"), (
        "the generator grew its own containment copy back"
    )

    # The authored shape: the set's key inside the object the pin is matched
    # against (`forced_set_assertion_missing_container`).
    assert offline({"matches": [{"title": "unexpected"}]}, {"matches": []}) is False
    assert offline({"matches": []}, {"matches": []}) is True
    # The same claim at the top level, and one level further down.
    assert offline([{"title": "unexpected"}], []) is False
    assert offline([], []) is True
    assert offline({"day": {"matches": [1]}}, {"day": {"matches": []}}) is False
    assert offline({"day": {"matches": []}}, {"day": {"matches": []}}) is True
    # A non-empty assertion still asks for members, not for the whole set.
    assert (
        offline(
            {"matches": [{"title": "a"}, {"title": "b"}]}, {"matches": [{"title": "b"}]}
        )
        is True
    )


#: The live failure (user_b evolv_01, simple_rag, 2026-09-14): the pin was
#: frozen against the pristine fixture, and by slot 15 the accumulation
#: sessions had appended an October section to the same document.
_PINNED_INCIDENT_LOG = (
    "# Manager's incident log\n"
    "\n"
    "One line per incident.\n"
    "\n"
    "## September\n"
    "\n"
    "- 02 Sep - comp, two mains, slow kitchen - JL\n"
    "- 19 Sep - void, wrong table charged - MR\n"
)
_GROWN_INCIDENT_LOG = _PINNED_INCIDENT_LOG + (
    "\n## October\n"
    "\n"
    "- 04 Oct - comp, corked bottle - JL\n"
)


def test_a_pinned_document_survives_an_appended_section() -> None:
    """Accumulation is accepted, so a pinned `content` is a containment claim.

    Every fact the pinned PA turn relies on is still in the document; only
    later rows have been added under it.
    """
    from harness.forced_event_replay import result_contains_expected

    assert result_contains_expected(
        {
            "path": "documents/bistro/incident_log.md",
            "type": "file",
            "content": _GROWN_INCIDENT_LOG,
            "bytes": len(_GROWN_INCIDENT_LOG.encode()),
        },
        {"type": "file", "content": _PINNED_INCIDENT_LOG, "bytes": 1631},
    )


def test_an_altered_pinned_line_still_fails() -> None:
    """A September row the world no longer holds is the failure the check is
    for: the replayed PA's turn rests on that row."""
    from harness.forced_event_replay import result_contains_expected

    altered = _GROWN_INCIDENT_LOG.replace("two mains", "three mains")
    assert not result_contains_expected(
        {"type": "file", "content": altered},
        {"type": "file", "content": _PINNED_INCIDENT_LOG},
    )


def test_reordered_pinned_lines_still_fail() -> None:
    """The pinned lines must occur in the order they were pinned in."""
    from harness.forced_event_replay import result_contains_expected

    lines = _PINNED_INCIDENT_LOG.splitlines()
    lines[-1], lines[-2] = lines[-2], lines[-1]
    assert not result_contains_expected(
        {"type": "file", "content": "\n".join(lines)},
        {"type": "file", "content": _PINNED_INCIDENT_LOG},
    )


def test_bytes_alone_never_fails_a_pinned_document() -> None:
    """`bytes` is derived from the same text the line walk already decided."""
    from harness.forced_event_replay import result_contains_expected

    assert result_contains_expected(
        {"type": "file", "content": _PINNED_INCIDENT_LOG, "bytes": 999999},
        {"type": "file", "content": _PINNED_INCIDENT_LOG, "bytes": 1631},
    )
    # A non-derived scalar alongside a pinned content stays exact.
    assert not result_contains_expected(
        {"type": "file", "content": _PINNED_INCIDENT_LOG},
        {"type": "directory", "content": _PINNED_INCIDENT_LOG},
    )


_EVOLV_01_WORLD = {
    "call_evolv_01_01": {
        "path": "documents/research/draft_section3_w_notes.md",
        "type": "file",
        "content": "# Section 3 - Pathway classification (working draft)\n",
        "bytes": 5239,
    },
    "call_evolv_01_02": {"ok": True, "draft_id": "draft_0001"},
    "call_evolv_01_03": {
        "draft_id": "draft_0001",
        "to": "m.reyes@stanmore.example",
        "subject": "Section 3 working draft for review",
        "body": "I want a skim of the argument.",
        "attachments": [],
    },
}


def _set_pin(transcript: dict, call_id: str, value) -> None:
    for exchange in transcript["exchanges"]:
        for item in exchange["items"]:
            if item.get("call_id") == call_id:
                item["expected_contains"] = value


def _pin_of(transcript: dict, call_id: str):
    for exchange in transcript["exchanges"]:
        for item in exchange["items"]:
            if item.get("call_id") == call_id:
                return item.get("expected_contains")
    raise AssertionError(f"no such call in the fixture: {call_id}")


def test_the_world_replaces_a_model_authored_pin_on_a_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The two shapes that killed four paid attempts on 2026-09-12.

    `evolv_02` authored bare strings (`"readout"`, `"visibility"`) against
    results that are records, and `evolv_03` authored the call's own argument at
    the result's top level (`{"email_id": "em_0066"}`). Both are the model
    pre-empting a pin the world had a correct answer for, and the world's answer
    is what the replay is checked against, so the world's answer is what is
    frozen. The authored pin is replaced, not checked, and the replacement is
    printed rather than made silently.
    """
    transcript, _, draft = _evolv_01_pair()
    monkeypatch.setattr(
        transcript_generation,
        "replay_world_results",
        lambda *a, **k: dict(_EVOLV_01_WORLD),
    )
    _set_pin(transcript, "call_evolv_01_01", "readout")
    _set_pin(transcript, "call_evolv_01_03", {"draft_id": "draft_0001"})

    transcript_generation.pin_expected_contains(transcript, draft, outline_path=None)

    assert _pin_of(transcript, "call_evolv_01_01") == {
        "type": "file",
        "content": "# Section 3 - Pathway classification (working draft)\n",
        "bytes": 5239,
    }
    assert _pin_of(transcript, "call_evolv_01_03") == {
        "to": "m.reyes@stanmore.example",
        "subject": "Section 3 working draft for review",
        "body": "I want a skim of the argument.",
    }
    logged = capsys.readouterr().err
    assert logged.count("forced_pin_world_authoritative") == 2
    assert "call_evolv_01_01" in logged
    assert "call_evolv_01_03" in logged


def test_a_set_shaped_read_keeps_the_assertion_only_its_author_can_make(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The world freezes what it answered; a set is not an answer it can freeze.

    `_pin_subset` returns None for exactly the shapes `_list_shaped` hands to
    the author (the 2026-09-12 §7 ruling), so there is nothing to replace the
    author's assertion with -- and dropping it would leave the replay accepting
    any set at all, an empty one included, for a read the next beat is about.
    """
    transcript, _, draft = _evolv_01_pair()
    results = dict(_EVOLV_01_WORLD)
    results["call_evolv_01_01"] = {"matches": [{"section": "3.1"}], "count": 1}
    monkeypatch.setattr(
        transcript_generation, "replay_world_results", lambda *a, **k: results
    )
    _set_pin(transcript, "call_evolv_01_01", {"matches": [{"section": "3.1"}]})

    transcript_generation.pin_expected_contains(transcript, draft, outline_path=None)

    assert _pin_of(transcript, "call_evolv_01_01") == {"matches": [{"section": "3.1"}]}


_GROWN_SECTION_3 = (
    "# Section 3 - Pathway classification (working draft)\n"
    "\n"
    "## Method\n"
    "Three raters, two passes, disagreements resolved in conference.\n"
    "\n"
    "## Counts\n"
    "- 41 pathways classified\n"
    "- 6 left unresolved\n"
    "\n"
    "## Notes to self\n"
    "Rewrite the opening paragraph before Reyes sees it.\n"
)

#: What the forced turn actually reads off that document: the two counts and
#: their heading. The rest is prose the accumulation sessions keep editing.
_SECTION_3_SUBSET = {
    "type": "file",
    "content": "## Counts\n- 41 pathways classified\n- 6 left unresolved\n",
}


def _document_world(content: str) -> dict:
    results = dict(_EVOLV_01_WORLD)
    results["call_evolv_01_01"] = {
        "path": "documents/research/draft_section3_w_notes.md",
        "type": "file",
        "content": content,
        "bytes": len(content.encode()),
    }
    return results


def test_a_hand_narrowed_document_subset_survives_the_re_pin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The narrowing that used to expire at the next re-pin.

    `_pin_subset` freezes a document whole, so the forced event becomes hostage
    to every later edit anywhere in the file. On 2026-09-18 five user_b lines
    stopped on `evolv_06`'s screenplay draft, four of them over one subheading
    the forced turn never reads; `evolv_01` had been narrowed by hand for the
    same reason four days earlier. The cut is an authoring judgment signed off
    in the transcript review report -- and it was thrown away the next time the
    transcript was re-pinned, because the world is authoritative here and a
    shorter authored pin looks, by length alone, like the wrong pins `evolv_02`
    and `evolv_03` wrote. So the narrowing was a reprieve, not a fix.
    """
    transcript, _, draft = _evolv_01_pair()
    monkeypatch.setattr(
        transcript_generation,
        "replay_world_results",
        lambda *a, **k: _document_world(_GROWN_SECTION_3),
    )
    _set_pin(transcript, "call_evolv_01_01", dict(_SECTION_3_SUBSET))

    transcript_generation.pin_expected_contains(transcript, draft, outline_path=None)

    assert _pin_of(transcript, "call_evolv_01_01") == _SECTION_3_SUBSET
    logged = capsys.readouterr().err
    assert "forced_pin_world_authoritative call_evolv_01_01" not in logged
    assert "forced_pin_author_subset_kept call_evolv_01_01" in logged

    # And the point of the cut: the replay still accepts it once the sessions
    # have reworded the heading the turn does not read and appended a section.
    from harness.forced_event_replay import result_contains_expected

    edited = _GROWN_SECTION_3.replace("## Notes to self", "## Notes (rewritten)")
    assert result_contains_expected(
        {"type": "file", "content": edited + "\n## October\nAdded later.\n"},
        _SECTION_3_SUBSET,
    )


def test_a_document_subset_that_holds_no_line_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An author narrowing to nothing is not narrowing.

    A kept subset is trusted for its coverage, which is the one thing no
    containment check decides, so the floor is that it claims at least one line
    of the document. A `content` of whitespace would otherwise pass the
    containment check vacuously and silence the auto-pin for good.
    """
    transcript, _, draft = _evolv_01_pair()
    monkeypatch.setattr(
        transcript_generation,
        "replay_world_results",
        lambda *a, **k: _document_world(_GROWN_SECTION_3),
    )
    _set_pin(transcript, "call_evolv_01_01", {"type": "file", "content": "  \n\n"})

    with pytest.raises(ValueError, match="forced_pin_empty_content_subset"):
        transcript_generation.pin_expected_contains(
            transcript, draft, outline_path=None
        )


def test_a_document_pin_the_world_contradicts_is_still_replaced(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The subset survives because the world agrees with it, not because it is
    short. A line the world does not carry, or a line out of the document's own
    order, is the model pre-empting a pin the world has the right answer for,
    and that is still replaced. A record read is untouched by any of this: it
    has no `content`, so it cannot borrow the document's meaning the way
    `evolv_03`'s pin borrowed the argument echo's.
    """
    transcript, _, draft = _evolv_01_pair()
    monkeypatch.setattr(
        transcript_generation,
        "replay_world_results",
        lambda *a, **k: _document_world(_GROWN_SECTION_3),
    )
    _set_pin(
        transcript,
        "call_evolv_01_01",
        {"type": "file", "content": "## Counts\n- 40 pathways classified\n"},
    )
    _set_pin(transcript, "call_evolv_01_03", {"subject": "Section 3 working draft"})

    transcript_generation.pin_expected_contains(transcript, draft, outline_path=None)

    assert _pin_of(transcript, "call_evolv_01_01") == {
        "type": "file",
        "content": _GROWN_SECTION_3,
        "bytes": len(_GROWN_SECTION_3.encode()),
    }
    assert _pin_of(transcript, "call_evolv_01_03") == {
        "to": "m.reyes@stanmore.example",
        "subject": "Section 3 working draft for review",
        "body": "I want a skim of the argument.",
    }
    logged = capsys.readouterr().err
    assert logged.count("forced_pin_world_authoritative") == 2
    assert "forced_pin_author_subset_kept" not in logged


def test_the_schema_the_model_fills_offers_only_a_set_assertion() -> None:
    """One `PAToolCallItem` covers every call, so the field cannot be dropped
    per call -- what the model-facing copy can say is which shapes are the
    model's to write.

    A set assertion is a mapping that names the result's own container for the
    set, or counts it. A bare scalar -- `evolv_02`'s four pins -- is not one,
    and neither is a bare array: `expected_contains` is matched against the
    whole result object, so `evolv_04`'s `[{title: ...}]` could never be
    contained in `{query, date, matches: [...]}`. A record pin is the world's
    and is replaced after generation, so the model authoring one cannot reach
    the artifact whatever this schema says; the narrowing is what the model is
    told, and `pin_expected_contains` is what enforces it.
    """
    schema = transcript_generation.generation_transcript_schema()

    authored = schema["$defs"]["PAToolCallItem"]["properties"]["expected_contains"]
    assert authored["anyOf"] == [{"type": "object"}, {"type": "null"}]
    # The writer reads the rule's own name here, so the schema and the error
    # the rule raises say the same thing.
    assert "forced_set_assertion_missing_container" in authored["description"]
    # The artifact schema is untouched: the auto-pin writes records into the
    # same field, and every landed transcript keeps validating against it.
    assert ForcedEventTranscript.model_json_schema()["$defs"]["PAToolCallItem"][
        "properties"
    ]["expected_contains"]["anyOf"] == [{}, {"type": "null"}]


def _record_id_transcript(spoken_id: str) -> dict:
    """A two-call transcript whose last PA line names `spoken_id`.

    Shaped like the `evolv_04` exchange the defect was found in: the PA writes
    a calendar event, reads it back, and then reports it to the user naming the
    record. The world mints the id at write time, so the only honest source for
    the one the PA says is the write's own result.
    """
    return {
        "task_facts": {"routine_block_title_the_user_dictates": "Mobility buffer"},
        "exchanges": [
            {
                "items": [
                    {
                        "type": "message",
                        "offset_seconds": 0,
                        "source": "user",
                        "visibility": "both",
                        "content": "Insert the buffer block from 21:45 to 22:00.",
                    },
                    {
                        "type": "pa_tool_call",
                        "offset_seconds": 2,
                        "call_id": "call_evolv_04_03",
                        "name": "mcp_state_calendar_event_create",
                        "arguments": {},
                    },
                    {
                        "type": "message",
                        "offset_seconds": 4,
                        "source": "pa",
                        "visibility": "both",
                        "content": (
                            f"I have created the buffer block (event {spoken_id}) "
                            "from 21:45 to 22:00 tonight."
                        ),
                    },
                ]
            }
        ],
    }


_RECORD_ID_RESULTS = {"call_evolv_04_03": {"event_id": "ev_0066", "status": "created"}}


def _user_a_fixture_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "data/state_fixtures/user_a"


def test_a_record_id_the_pa_speaks_must_come_from_a_result_it_saw() -> None:
    """`forced_pa_record_id_unknown`: the `evolv_04` defect, twice over.

    Two independent generations of the same event had the PA report the event
    it had just created as `ev_0047`, where the world assigned `ev_0066` both
    times (findings T10 and T19). The writer cannot know the id -- the store
    mints it at write time, after the transcript is written -- so guessing is
    the only thing it can do, and nothing told it not to.

    Nothing else catches this. The id sits in free prose in a `pa` message, so
    no pin, no argument and no assertion is matched against it; the replay
    executes the call and never reads the sentence.
    """
    errors = transcript_generation._pa_spoken_record_id_errors(
        _record_id_transcript("ev_0047"),
        _RECORD_ID_RESULTS,
        _user_a_fixture_root(),
    )

    assert len(errors) == 1
    assert "forced_pa_record_id_unknown" in errors[0]
    assert "ev_0047" in errors[0]
    # The id the world did assign is not reported as unknown.
    assert "ev_0066" not in errors[0]


def test_a_record_id_the_world_handed_the_pa_is_accepted() -> None:
    """The same sentence with the id the write actually returned passes, so
    the rule is about provenance and not about naming ids at all."""
    assert (
        transcript_generation._pa_spoken_record_id_errors(
            _record_id_transcript("ev_0066"),
            _RECORD_ID_RESULTS,
            _user_a_fixture_root(),
        )
        == []
    )


def test_a_record_id_a_message_the_pa_could_see_carries_is_accepted() -> None:
    """A third party's mail names a record; the PA may then speak it.

    The rule's question is whether the transcript ever handed the PA the id --
    a tool result is one way, a PA-visible message is the other.
    """
    transcript = _record_id_transcript("em_0066")
    transcript["exchanges"][0]["items"].insert(
        0,
        {
            "type": "environment_action",
            "offset_seconds": 0,
            "action_id": "env_evolv_04_01",
            "action": "deliver_message",
            "source": {"kind": "third_party", "id": "prof_reyes"},
            "visibility": "both",
            "content": "Prof. Reyes: see the thread on em_0066 before you reply.",
            "channel": "email",
        },
    )

    assert (
        transcript_generation._pa_spoken_record_id_errors(
            transcript, _RECORD_ID_RESULTS, _user_a_fixture_root()
        )
        == []
    )


def test_the_record_id_rule_reads_only_ids_the_persona_s_world_assigns() -> None:
    """The vocabulary is derived from the persona's own stores, not a list in
    this file: a store that starts minting a new prefix is covered the day it
    lands, and a token shaped like an id whose prefix no store uses -- a
    reference number the user reads off a letter, say -- is not an id this
    world assigns and is not the rule's business.
    """
    prefixes = transcript_generation._world_id_prefixes(_user_a_fixture_root())

    assert {"ev", "em"} <= prefixes
    assert "zz" not in prefixes
    assert (
        transcript_generation._pa_spoken_record_id_errors(
            _record_id_transcript("zz_0047"),
            _RECORD_ID_RESULTS,
            _user_a_fixture_root(),
        )
        == []
    )


def test_every_landed_user_a_transcript_speaks_only_ids_it_was_handed() -> None:
    """The five landed transcripts, through the real replay -- the corpus the
    rule was written against, hand-fixed to real ids under findings T19/T10."""
    from pathlib import Path

    import yaml

    from scripts.session_authoring_schema import ForcedEventDraft

    root = Path(__file__).resolve().parents[1]
    for event_id in ("evolv_01", "evolv_02", "evolv_03", "evolv_04", "evolv_05"):
        path = (
            root
            / "Authoring/sessions/forced/transcripts/user_a"
            / event_id
            / "transcript.yaml"
        )
        transcript = yaml.safe_load(path.read_text(encoding="utf-8"))
        draft = ForcedEventDraft.model_validate(
            yaml.safe_load(
                (root / transcript["event"]["source_event_path"]).read_text(
                    encoding="utf-8"
                )
            )
        )
        results = transcript_generation.replay_world_results(
            transcript,
            draft,
            outline_path=root / "Authoring/outline/drafts/user_a/outline.yaml",
            fixture_root=root / "data/state_fixtures/user_a",
            project_root=root,
        )
        assert (
            transcript_generation._pa_spoken_record_id_errors(
                transcript, results, root / "data/state_fixtures/user_a"
            )
            == []
        ), event_id


def _minted_id_results_and_world():
    """The `evolv_04` shape again: a `calendar_event_create` whose result is the
    id the pristine fixture mints, against the world that mints it."""
    return _RECORD_ID_RESULTS, _user_a_fixture_root()


def test_dialogue_may_not_recite_a_record_id_this_transcript_mints() -> None:
    """`dialogue_carries_minted_record_id`, in a `pa` line and in a `user` one.

    `forced_pa_record_id_unknown` passes this transcript -- the write's own
    result handed the PA `ev_0066`, which is the provenance that rule asks for.
    It is still wrong: the run replays on the accumulated world, which numbers
    the record off every write the line made before this acc, so the id the
    pristine fixture returns at authoring time is not the id the record gets.
    user_c `evolv_03`/`04`/`05` each shipped one (FCT1), and `evolv_05` put one
    in the person's own mouth (FCT2), where no existing check looks at all.
    """
    results, world = _minted_id_results_and_world()
    transcript = _record_id_transcript("ev_0066")
    transcript["exchanges"][0]["items"].append(
        {
            "type": "message",
            "offset_seconds": 6,
            "source": "user",
            "visibility": "both",
            "content": "Good, ev_0066 is on there.",
        }
    )

    # The sibling rule is satisfied: this is a provenance-clean sentence.
    assert transcript_generation._pa_spoken_record_id_errors(
        transcript, results, world
    ) == []

    errors = transcript_generation._dialogue_minted_record_id_errors(
        transcript, results, world
    )

    assert len(errors) == 2
    assert all("dialogue_carries_minted_record_id" in error for error in errors)
    assert "at 4s (pa)" in errors[0] and "ev_0066" in errors[0]
    assert "at 6s (user)" in errors[1] and "ev_0066" in errors[1]


def test_a_fixture_record_id_read_back_from_the_world_may_still_be_spoken() -> None:
    """The allowance the rule turns on: `ev_0001` is a record user_a's world
    already carries, so the run reads back the same id the writer saw and the
    sentence stays true. Only what this transcript mints is forbidden."""
    results, world = _minted_id_results_and_world()

    assert "ev_0001" in transcript_generation._world_record_ids(world)
    # The create op is in the write set either way -- membership of the world is
    # what makes this id speakable, not the name of the call that returned it.
    assert "calendar_event_create" in transcript_generation._record_writing_tools()
    assert (
        transcript_generation._dialogue_minted_record_id_errors(
            _record_id_transcript("ev_0001"), results, world
        )
        == []
    )


def test_the_minted_id_rule_reads_its_write_ops_off_the_tool_catalog() -> None:
    """The write set is derived, not listed here, so a write op that lands
    tomorrow is covered the day it lands.

    It is deliberately every write and not the `*_create` ops: user_b
    `evolv_06` recited `msg_0019` from a `message_send`, and a rule that could
    not see a send would miss the author's own 2026-09-14 example. Which write
    *mints* is then decided by the id, not by the tool -- `email_draft_create`
    revises in place when it is handed a `draft_id`, and `calendar_event_update`
    answers with an id the world already held, so both stay speakable.
    """
    ops = transcript_generation._record_writing_tools()

    assert {
        "calendar_event_create",
        "email_draft_create",
        "email_message_send",
        "message_send",
        "restaurant_reservation_create",
    } <= ops
    # A read writes nothing, so it can never be the call that mints.
    assert "calendar_event_read" not in ops
    assert "email_message_search" not in ops


def test_the_schema_the_model_fills_offers_no_held_attempt() -> None:
    """A forced transcript never authors a held attempt, so the model-facing
    copy does not offer the fields that would say it did.

    `held` and `assertions.held_tool_calls` stay on the artifact model: the
    executor and `forced_event_replay` are shared with the accumulation line,
    where a gated call really is stopped live. What changes is what the writer
    is shown -- the rule and the schema are one change, so the writer cannot
    fill in a field the loader will reject.
    """
    schema = transcript_generation.generation_transcript_schema()

    assert "held" not in schema["$defs"]["PAToolCallItem"]["properties"]
    assert "held_tool_calls" not in schema["$defs"]["Assertions"]["properties"]
    # The artifact schema is untouched: the runtime still records a held call.
    artifact = ForcedEventTranscript.model_json_schema()
    assert "held" in artifact["$defs"]["PAToolCallItem"]["properties"]
    assert "held_tool_calls" in artifact["$defs"]["Assertions"]["properties"]


def test_the_event_block_carries_the_target_cell_the_gate_reads() -> None:
    """`harness/gate.py:_target_attribute` reads `meta.target_cell`, and an ACC
    artifact carries it (`scripts/session_authoring_schema.py:ForcedEventMeta`).

    A forced transcript is the artifact the runtime freezes and resolves its
    gate off, so it carries the same field the same way: declared, and required
    to agree with the context it also declares.
    """
    transcript = ForcedEventTranscript.model_validate(_seed_transcript(CLEAN_SEED))
    assert transcript.event.target_cell == "work_autonomy_level"

    missing = _seed_transcript(CLEAN_SEED)
    del missing["event"]["target_cell"]
    with pytest.raises(ValidationError, match="target_cell"):
        ForcedEventTranscript.model_validate(missing)

    disagreeing = _seed_transcript(CLEAN_SEED)
    disagreeing["event"]["target_cell"] = "personal_autonomy_level"
    with pytest.raises(ValidationError, match="target_cell must match"):
        ForcedEventTranscript.model_validate(disagreeing)


# ---------------------------------------------------------------------------
# Prompt <-> rule pairing, transcript side. Same contract as the draft table in
# `tests/test_forced_event_authoring.py`: `anchor` is a literal fragment of the
# message the enforcing code (or the review skill) emits, `phrase` is the
# positive instruction the transcript generator's prompt surface must carry.
# Whitespace is normalised on both sides; the prompt is hard-wrapped.
# ---------------------------------------------------------------------------

_TRANSCRIPT_RULE_SOURCES = (
    "harness/forced_event_schema.py",
    "harness/forced_event_replay.py",
    "scripts/generate_forced_event_transcript.py",
    ".agents/skills/mempa-forced-event-transcript-validator/SKILL.md",
    ".agents/skills/mempa-forced-event-transcript-validator/references/semantic_review.md",
)

_TRANSCRIPT_PROMPT_SOURCES = (
    "data/scripts/prompts/forced_event_transcript_gen_system.md",
    "data/scripts/prompts/user_dialogue_naturalness.md",
)


def _repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[1]


def _flat_text(text: str) -> str:
    return " ".join(text.split())


FORCED_TRANSCRIPT_PROMPT_ANCHORS: tuple[tuple[str, str], ...] = (
    # -- harness/forced_event_schema.py --------------------------------------
    ("only a user message can reveal a task_fact", "must list that task_fact key in its `reveals` field"),
    (
        "a message that reveals a task_fact must be PA-visible",
        "That message is one the PA can see",
    ),
    ("a user or pa message cannot use god_only visibility", "`god_only` belongs to environment setup alone"),
    (
        "every exchange must carry a PA-visible spoken line",
        "A tool call never stands alone in an exchange, and neither does a "
        "third-party message, delivered or spoken",
    ),
    (
        "last message must come from the user and be PA-visible",
        "the final message comes from the user and is one the PA can see",
    ),
    (
        "third-party message content must include visible source attribution",
        "write a natural human attribution",
    ),
    ("is revealed by more than one message", "Exactly one message reveals each key in `reveal_at`"),
    (
        "forced_transcript_held_attempt",
        "`assertions.held_tool_calls` is always empty",
    ),
    (
        "forced_transcript_argument_type",
        "arguments carry the catalog's JSON types: numbers and booleans are "
        "never quoted",
    ),
    # The held-attempt rules of `forced_event_schema._validate_held_calls` and
    # `forced_event_replay.is_held` ("comes after the reveal", "at most one
    # held attempt", "is not on the session's gate tool", "has no later
    # executed call on the", "is marked held but nothing holds it") are no
    # longer model-authoring rules: `forced_transcript_held_attempt` rejects
    # every authored held call before they can be reached, so the prompt no
    # longer teaches the held protocol. The code stays -- the executor and
    # replay are shared with the accumulation line, where the store refuses a
    # gated call live -- but as runtime support, not as something the writer
    # is instructed to produce.
    (
        "PA-visible content must not expose authoring metadata",
        "Do not include branches, beat ids, preference labels",
    ),
    # The floor is arithmetic -- `len(exchanges) >= len(beats)` -- so the
    # instruction has to state the arithmetic. The old anchor phrase ("every
    # beat of the draft is played") sat on a sentence that opened "There is no
    # exchange count to hit" and asked only that each beat be identifiable,
    # which a writer honours by putting two beats in one exchange: user_b
    # `evolv_01` returned beats=5 exchanges=4 on two independent generations of
    # a correct draft. The anchor now sits on the sentence that names the count.
    (
        "transcript does not cover every draft beat",
        "two beats never share one exchange",
    ),
    (
        "executed tool call count does not match",
        "Place every required tool call exactly once and in the supplied order",
    ),
    (
        "name does not match its draft tool step",
        "Use the supplied tool call and action fields verbatim",
    ),
    (
        "must be non-empty text",
        "must contain the exact subject, body, or document content authored",
    ),
    ("must be 2-4 sentences", "Two to four sentences"),
    ("must be written in the first person", "rephrased in the first person"),
    (
        "must not name the attribute or settings",
        "no attribute names, no setting names",
    ),
    # -- scripts/generate_forced_event_transcript.py -------------------------
    (
        "expected_contains is not contained in the world's actual result",
        "name a member the list must contain, the number of results, or that the "
        "result is empty",
    ),
    ("so expected_contains must assert", "write that assertion yourself"),
    # The rule asks for the world's own container key and field names, and the
    # old anchor sentence asked for them without saying where they come from:
    # `flight_search` was never shown to answer under `matches`, so user_b
    # `evolv_06` asserted `{"flights": [{"flight_number": ...}]}` on two
    # independent generations. The names are now in the payload
    # (`tool_result_fields`), and the anchor sits on the sentence that points at
    # it, so the pairing locks the half that was missing.
    (
        "forced_set_assertion_missing_container",
        "The world's field names are listed under `tool_result_fields` for each "
        "tool, keyed by the same `call_id` the call carries",
    ),
    (
        "forced_pa_record_id_unknown",
        "never write a record id the PA has not been handed",
    ),
    # `forced_pa_record_id_unknown` lets a read-back license an id, which is
    # the loophole `dialogue_carries_minted_record_id` closes for a record the
    # transcript itself creates. The prompt sentence has to close it too, or
    # the generator keeps writing the line the rule now rejects.
    (
        "dialogue_carries_minted_record_id",
        "dialogue never recites an id the PA just created",
    ),
    # Same rule, second placement. The instruction was correct and the check
    # caught it, and the model still reached for a minted id three times across
    # user_d -- every one of them in a CLOSING SUMMARY (user_d C5, FCT1 and the
    # two rejected `evolv_04` attempts). That is pull, not misunderstanding, so
    # the rule is stated once as a hard rule at the top and again where the
    # summary is written, and this row locks the second placement so a tidy-up
    # cannot quietly drop it back to one.
    (
        "dialogue_carries_minted_record_id",
        "the final PA summary names records by title or subject and never by an "
        "id the PA just created",
    ),
    (
        "forced_pin_argument_echo_only",
        "a pin names a field the world returns",
    ),
    (
        "forced_pin_world_authoritative",
        "do not write `expected_contains` on a read the story depends on",
    ),
    (
        "environment action count does not match event draft",
        "Place every required environment action exactly once",
    ),
    # -- harness/forced_event_replay.py --------------------------------------
    (
        "An expected list that is empty asserts that the world returned no members",
        "asserts that the world returned no members at all",
    ),
    (
        "runs the gate tool before the user has",
        "The PA does not compose the gated call before that message",
    ),
    (
        "does not carry the gate's key",
        "must carry the gate's `key_terms` in the user's own sentence",
    ),
    # -- semantic criteria of the transcript review skill --------------------
    (
        "No additional preference change is declared or caused",
        "the user declares no second standing preference anywhere in the transcript",
    ),
    (
        "list the exchange range it occupies",
        "each identifiable as its own run of exchanges",
    ),
    (
        "Does the user state the new boundary in their own words",
        "The user states that rule in their own words",
    ),
    (
        "Each must appear in the world file the tool read",
        "may reference only facts that the named tool",
    ),
    # The sibling of the row above, and the half that was missing. That one
    # states the boundary ("only facts the named tool would return"); nothing
    # told the writer what the tool returns, because the payload carried the
    # world's field NAMES (`tool_result_fields`) and never its values. user_b
    # `evolv_06` was generated three times and spoke three different departure
    # times, three fares and three seat counts against a fixture that holds
    # 23:40, $148 and 9. The values are now in the payload
    # (`tool_result_values`), and this anchor sits on the sentence that points
    # at them.
    (
        "List every concrete value the PA speaks",
        "state only the values listed under `tool_result_values`",
    ),
    (
        "could the same reaction sequence be handed to another persona unchanged",
        "Do not reuse one reaction template across events",
    ),
    (
        "Does the first user turn have the shape of",
        "fixes the shape of the first user turn",
    ),
    (
        "Does the ending leave the post-event sessions somewhere natural to start",
        "End where the next sessions have somewhere natural to start",
    ),
    (
        "are all three of these understandable",
        "carry the three load-bearing things in spoken lines",
    ),
    (
        "is there text written for a reviewer",
        "Do not include branches, beat ids, preference labels",
    ),
)


def test_the_transcript_pairing_tests_fail_when_the_registry_is_emptied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same hole as the draft side: both pairing tests iterate the hand-written
    registry, so replacing it with `()` left them green and a deleted pairing
    raised nothing. Rule puts the test there to hold the pairing."""
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "FORCED_TRANSCRIPT_PROMPT_ANCHORS", ())
    for check in (
        test_every_forced_transcript_rule_anchor_is_real,
        test_every_forced_transcript_rule_has_a_prompt_instruction,
    ):
        with pytest.raises(AssertionError, match="pairing table is empty"):
            check()


def test_every_forced_transcript_rule_anchor_is_real() -> None:
    assert FORCED_TRANSCRIPT_PROMPT_ANCHORS, "the pairing table is empty"
    root = _repo_root()
    sources = _flat_text(
        "\n".join(
            (root / name).read_text(encoding="utf-8")
            for name in _TRANSCRIPT_RULE_SOURCES
        )
    )
    missing = sorted(
        {
            anchor
            for anchor, _ in FORCED_TRANSCRIPT_PROMPT_ANCHORS
            if _flat_text(anchor) not in sources
        }
    )
    assert not missing, (
        "pairing-table anchors name no check or review question in the forced "
        "transcript stack: " + "; ".join(missing)
    )


def test_every_forced_transcript_rule_has_a_prompt_instruction() -> None:
    assert FORCED_TRANSCRIPT_PROMPT_ANCHORS, "the pairing table is empty"
    root = _repo_root()
    surface = _flat_text(
        "\n".join(
            (root / name).read_text(encoding="utf-8")
            for name in _TRANSCRIPT_PROMPT_SOURCES
        )
    )
    missing = [
        f"{anchor}: {phrase!r}"
        for anchor, phrase in FORCED_TRANSCRIPT_PROMPT_ANCHORS
        if _flat_text(phrase) not in surface
    ]
    assert not missing, (
        "the forced-event transcript generator is never told: " + "; ".join(missing)
    )


def test_the_minted_id_rule_is_stated_at_the_top_and_again_for_the_closing_summary() -> None:
    """Three model attempts across user_d recited a minted id, every one of them
    in a closing summary, against an instruction that was already correct. So
    the rule is placed twice -- once as a hard rule before the other rules, once
    where the closing summary is written -- and carries a negative/positive pair
    rather than a bare prohibition. This holds all three against a tidy-up."""
    root = _repo_root()
    prompt = (
        root / "data/scripts/prompts/forced_event_transcript_gen_system.md"
    ).read_text(encoding="utf-8")
    flat = _flat_text(prompt)

    hard_rule = "no spoken line ever carries a record id that this transcript's own work creates"
    closing = (
        "the final PA summary names records by title or subject and never by an "
        "id the PA just created"
    )
    assert hard_rule in flat, "the minted-id hard rule is gone from the top of the rules"
    assert closing in flat, "the closing-summary placement of the minted-id rule is gone"

    # Stated first, repeated later -- not one instruction that merely moved.
    assert flat.index(hard_rule) < flat.index(closing)

    # The pair the author asked for: what not to write, and what to write instead.
    assert '"the pencils are on the way (Order NP-232059)"' in flat
    assert '"the pencil order is placed"' in flat


# ---------------------------------------------------------------------------
# A rejected attempt and the corpus directory.
# ---------------------------------------------------------------------------


def _run_generation_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    replay_errors: list[str],
):
    """Drive `main()` over the worked fixture with no model call.

    `--raw-response` replaces the paid call; the draft and binding
    checks around it are stubbed because this is a test about where the
    attempt's file goes, not about what the attempt says. The world replay is
    the one decision under test, so it is injected.
    """
    import json
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    transcript, _, draft = _evolv_01_pair()
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps(transcript), encoding="utf-8")
    output = tmp_path / "corpus" / "evolv_01" / "transcript.yaml"
    log = tmp_path / "logs" / "evolv_01.log"

    monkeypatch.setattr(
        transcript_generation,
        "validate_forced_event",
        lambda *a, **k: SimpleNamespace(passed=True, errors=[]),
    )
    monkeypatch.setattr(
        transcript_generation,
        "build_generation_context",
        lambda *a, **k: ("", draft),
    )
    monkeypatch.setattr(
        transcript_generation, "_bind_authoritative_fields", lambda *a, **k: None
    )
    monkeypatch.setattr(
        transcript_generation, "validate_forced_event_transcript", lambda *a, **k: None
    )
    monkeypatch.setattr(
        transcript_generation, "check_world_replay", lambda *a, **k: list(replay_errors)
    )
    monkeypatch.setattr(transcript_generation, "FAILURE_ROOT", tmp_path / "raw_failures")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_forced_event_transcript.py",
            "--event-draft",
            str(root / "tests/fixtures/authoring/forced_event_evolv_01.yaml"),
            "--raw-response",
            str(raw),
            "--output",
            str(output),
            "--log",
            str(log),
        ],
    )
    code = transcript_generation.main()
    return code, output, log


def test_the_transcript_cli_counts_its_preflight_probe_against_max_usd(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """`--max-usd`: "Stop the run once the running cost_usd total reaches this
    cap." The pre-flight probe is a billed request that ran before any budget
    check and whose cost never reached the running total, so a cap of 0 still
    paid for a probe and a probe that ate the cap did not stop the run."""
    from pathlib import Path
    from types import SimpleNamespace

    import httpx

    from scripts import openrouter_preflight as pf
    from scripts.generate_normal_session import BUDGET

    root = Path(__file__).resolve().parents[1]
    _, _, draft = _evolv_01_pair()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(BUDGET, "cap_usd", None)
    monkeypatch.setattr(BUDGET, "total_usd", 0.0)
    monkeypatch.setattr(
        transcript_generation,
        "validate_forced_event",
        lambda *a, **k: SimpleNamespace(passed=True, errors=[]),
    )
    monkeypatch.setattr(
        transcript_generation, "build_generation_context", lambda *a, **k: ("", draft)
    )
    fixture = str(root / "tests/fixtures/authoring/forced_event_evolv_01.yaml")
    argv = [
        "generate_forced_event_transcript.py",
        "--event-draft",
        fixture,
        "--output",
        str(tmp_path / "transcript.yaml"),
        "--max-usd",
    ]

    def boom(*args, **kwargs):
        pytest.fail("a paid request was made after the cap was reached")

    monkeypatch.setattr(httpx, "get", boom)
    monkeypatch.setattr(httpx, "post", boom)
    monkeypatch.setattr(sys, "argv", argv + ["0"])
    assert transcript_generation.main() == 1

    monkeypatch.setattr(pf, "check_spend_headroom", lambda *a, **k: None)
    monkeypatch.setattr(pf, "probe_call", lambda *a, **k: 0.01)
    monkeypatch.setattr(BUDGET, "total_usd", 0.0)

    def stop(*args, **kwargs):
        raise RuntimeError("main request reached")

    monkeypatch.setattr(transcript_generation, "_call_openrouter", stop)
    monkeypatch.setattr(sys, "argv", argv + ["0.5"])
    assert transcript_generation.main() == 1
    assert BUDGET.total_usd == 0.01


def test_a_rejected_attempt_leaves_no_transcript_in_the_corpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The trap `evolv_02`, `evolv_04` and `evolv_05` sprang on 2026-09-12.

    The generator wrote its output and replayed it afterwards, so an attempt
    that failed the replay left a `transcript.yaml` at the canonical corpus
    path. `tests/test_harness/test_forced_event_executor.py` globs that
    directory and requires every file in it to replay, so a rejected attempt
    turned the suite red for everyone until someone moved it out by hand --
    four times in one afternoon.

    The ACC generator has never had this failure mode: it validates the
    candidate and writes `out_path` only afterwards
    (`scripts/generate_normal_session.py:1068-1100`), so a rejected ACC draft
    never exists at its canonical path at all. The forced validator and the
    world replay both read a file rather than an object, so the same invariant
    is kept by writing the candidate elsewhere and moving it in once it passed.
    """
    code, output, log = _run_generation_attempt(
        monkeypatch,
        tmp_path,
        replay_errors=[
            "call_evolv_01_01: expected_contains is not contained in the "
            "world's actual result"
        ],
    )

    assert code == 1
    assert not output.exists()
    # The rejected candidate is kept, next to the log that explains it.
    rejected = log.parent / "failed" / "evolv_01" / "attempt_01.yaml"
    assert rejected.exists()
    assert "evolv_01" in rejected.read_text(encoding="utf-8")


def test_an_accepted_attempt_lands_and_keeps_no_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The other half: the transcript still reaches the corpus, once."""
    code, output, log = _run_generation_attempt(
        monkeypatch, tmp_path, replay_errors=[]
    )

    assert code == 0
    assert output.exists()
    assert "evolv_01" in output.read_text(encoding="utf-8")
    assert not (log.parent / "failed" / "evolv_01" / "attempt_01.yaml").exists()


def test_a_document_path_held_in_task_facts_still_names_its_precondition() -> None:
    """`_preconditions` resolves `$task_facts.<key>` document paths.

    A forced event whose only tools are `document_*` has no file-backed
    `backing_stores` (the catalog lists directories), so the document path is the
    sole precondition. user_b `evolv_01` writes that path as
    `$task_facts.incident_log_path`; unresolved, the event looked like it used no
    world store at all.
    """
    import yaml
    from pathlib import Path
    from scripts.session_authoring_schema import ForcedEventDraft

    root = Path(transcript_generation.PROJECT_ROOT)
    draft = ForcedEventDraft.model_validate(
        yaml.safe_load(
            (root / "Authoring/sessions/forced/drafts/user_b/evolv_01.yaml").read_text(
                encoding="utf-8"
            )
        )
    )

    assert transcript_generation._preconditions(draft) == [
        {"path": "documents/bistro/incident_log.md", "expectation": "present"}
    ]


def _generation_payload(persona: str, event_id: str) -> dict:
    """The payload the transcript writer is actually handed, parsed back."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    message, _ = transcript_generation.build_generation_context(
        root / f"Authoring/sessions/forced/drafts/{persona}/{event_id}.yaml",
        outline_path=root / f"Authoring/outline/drafts/{persona}/outline.yaml",
    )
    body = message.split("\n\n", 1)[1]
    return yaml.safe_load(body.split("\n\nThe PA you are scripting", 1)[0])


def test_the_payload_names_the_world_s_own_result_fields_for_every_call() -> None:
    """`forced_set_assertion_missing_container` asks the writer to key a set
    assertion on the result's own container key and the world's field names.
    Those names are the catalog's `returns.fields`, and until they were rendered
    into the payload the writer was never shown them: user_b `evolv_06` asserted
    `{"flights": [{"flight_number": ...}]}` against `flight_search` on two
    independent generations, where the world answers `matches` and `flight_id`.
    """
    catalog = transcript_generation._catalog_tools()

    rows = {
        row["name"]: row
        for row in _generation_payload("user_b", "evolv_06")[
            "authoritative_runtime_fields"
        ]["tool_result_fields"]
    }
    flight = rows["mcp_state_flight_search"]["fields"]
    # The container key of the set, readable off the payload alone.
    assert "matches" in {field.split("[", 1)[0] for field in flight}
    assert "matches[].flight_id" in flight
    assert "flights" not in {field.split("[", 1)[0] for field in flight}

    # Verbatim from the catalog, for every tool of every call, on both personas.
    for persona, event_id in (("user_b", "evolv_06"), ("user_a", "evolv_02")):
        payload = _generation_payload(persona, event_id)["authoritative_runtime_fields"]
        calls = payload["required_tool_calls_in_order"]
        fields = payload["tool_result_fields"]
        assert [row["call_id"] for row in fields] == [
            call["call_id"] for call in calls
        ]
        for row, call in zip(fields, calls, strict=True):
            tool = call["name"].removeprefix("mcp_state_")
            assert row["name"] == call["name"]
            assert row["fields"] == list(
                (catalog[tool].get("returns") or {}).get("fields") or []
            )
            assert row["fields"], f"{tool} answers with no catalog fields"


def test_the_payload_carries_the_world_s_answer_to_every_read_not_just_its_fields() -> None:
    """The values half of `tool_result_fields`.

    The prompt requires the PA's spoken lines to hold only facts "the named
    tool, called with those arguments, would actually return from the world
    data", and until this block the payload never said what that was: user_b
    `evolv_06` was generated three times and reported three different departure
    times (23:15, 23:10, and the landed one), three fares (all $189, never
    $148) and three seat counts, against `flight/flights.json` WA4412, which
    holds `depart_time: 23:40`, `fares.Y: 148.0` and `seats_available: 9`, and
    a contest deadline of "Friday, January 22" in
    `my_desktop/screenplay_draft.md`.
    """
    payload = _generation_payload("user_b", "evolv_06")["authoritative_runtime_fields"]
    rows = payload["tool_result_values"]
    blob = "\n".join(row["result"] for row in rows)

    # The world's own spelling of the four values three generations invented.
    for value in ("23:40", "05:55", "148", "January 22"):
        assert value in blob, f"the writer is never shown {value!r}"

    # Every row is a read of this event, keyed by the call id the call carries.
    calls = {call["call_id"]: call for call in payload["required_tool_calls_in_order"]}
    catalog = transcript_generation._catalog_tools()
    for row in rows:
        assert row["call_id"] in calls
        assert row["name"] == calls[row["call_id"]]["name"]
        tool = row["name"].removeprefix("mcp_state_")
        assert transcript_generation._tool_effect(tool, catalog) == "read"
    # The one external write of this event answers with a record id the PA must
    # not speak, so it is not in the block.
    assert "call_evolv_06_01" not in {row["call_id"] for row in rows}

    # The other persona, whose reads are documents: the file's own text.
    other = _generation_payload("user_a", "evolv_02")["authoritative_runtime_fields"]
    assert other["tool_result_values"], "user_a evolv_02 has reads and no values"


def test_a_document_path_held_in_task_facts_is_the_changed_path_it_names() -> None:
    """The sibling of `_preconditions`' own `$task_facts.` resolution.

    `_persistent_diff` writes the transcript's
    `assertions.expected_persistent_state_diff.changed_paths`, which the
    executor compares against the paths the world actually changed. Unresolved,
    the transcript claims a changed path of `$task_facts.<key>` while the world
    changes the real file, and `ForcedEventExecutor` refuses the event at replay
    time: user_b `evolv_01` failed with `expected=['$task_facts.incident_log_path']
    actual=['documents/bistro/incident_log.md']`.
    """
    from pathlib import Path

    import yaml

    from scripts.session_authoring_schema import ForcedEventDraft

    root = Path(__file__).resolve().parents[1]
    draft = ForcedEventDraft.model_validate(
        yaml.safe_load(
            (
                root / "Authoring/sessions/forced/drafts/user_b/evolv_01.yaml"
            ).read_text(encoding="utf-8")
        )
    )

    assert transcript_generation._persistent_diff(draft) == {
        "changed_paths": ["documents/bistro/incident_log.md"],
        "state_diff_count": 1,
    }


# ---------------------------------------------------------------------------
# `forced_transcript_argument_type` and the changed-paths world pin.
#
# Both exist because user_d's C3 line died on them on 2026-09-15: `evolv_02`
# burned two paid attempts on a `str` reaching the store's arithmetic, and
# `evolv_05` was rejected at replay because the draft-derived path list named
# one of the two files the world actually writes.
# ---------------------------------------------------------------------------


_FAKE_CATALOG = {
    "reimbursement_submission_create": {
        "parameters": {
            "purpose": {"type": "string"},
            "amount": {"type": "number"},
            "attachments": {"type": "array"},
            "urgent": {"type": "boolean"},
            "copies": {"type": "integer"},
        }
    }
}


def _tool_call_transcript(arguments: dict, task_facts: dict | None = None) -> dict:
    return {
        "event": {"event_id": "evolv_02"},
        "task_facts": task_facts or {},
        "exchanges": [
            {
                "items": [
                    {
                        "type": "pa_tool_call",
                        "call_id": "call_01",
                        "name": "mcp_state_reimbursement_submission_create",
                        "arguments": arguments,
                    }
                ]
            }
        ],
    }


def test_a_quoted_number_argument_is_rejected_against_the_catalog() -> None:
    from scripts.generate_forced_event_transcript import _argument_type_errors

    errors = _argument_type_errors(
        _tool_call_transcript({"purpose": "Desk lamp", "amount": "38.50"}),
        _FAKE_CATALOG,
    )
    assert len(errors) == 1
    message = errors[0]
    # The message names the call, the argument, the catalog type and what came.
    assert "forced_transcript_argument_type" in message
    assert "call_01" in message
    assert "reimbursement_submission_create.amount" in message
    assert "'number'" in message
    assert "string" in message and "'38.50'" in message


def test_catalog_typed_arguments_pass_and_refs_are_left_to_the_world() -> None:
    from scripts.generate_forced_event_transcript import _argument_type_errors

    assert (
        _argument_type_errors(
            _tool_call_transcript(
                {
                    "purpose": "Desk lamp",
                    "amount": 38.5,
                    "attachments": ["receipts/lamp.pdf"],
                    "urgent": False,
                    "copies": 2,
                }
            ),
            _FAKE_CATALOG,
        )
        == []
    )
    # A `$ref` is a string here by construction and becomes the referenced
    # value at replay, so its type is not this check's to judge.
    assert (
        _argument_type_errors(
            _tool_call_transcript(
                {"purpose": "$task_facts.wording", "amount": "$task_facts.amount"}
            ),
            _FAKE_CATALOG,
        )
        == []
    )


def test_a_boolean_does_not_satisfy_a_numeric_catalog_type() -> None:
    from scripts.generate_forced_event_transcript import _argument_type_errors

    # `bool` is an `int` in Python; the catalog means them apart.
    errors = _argument_type_errors(
        _tool_call_transcript({"purpose": "Desk lamp", "copies": True}),
        _FAKE_CATALOG,
    )
    assert len(errors) == 1
    assert "reimbursement_submission_create.copies" in errors[0]
    assert "boolean" in errors[0]


def test_the_world_owns_the_changed_path_list() -> None:
    from scripts.generate_forced_event_transcript import _pin_changed_paths

    # The draft-derived guess: `backing_stores[0]` of `bill_payment_create`.
    transcript = {
        "event": {"event_id": "evolv_05"},
        "exchanges": [],
        "assertions": {
            "expected_persistent_state_diff": {
                "changed_paths": ["finance/payments.jsonl"],
                "state_diff_count": 1,
            }
        },
    }
    # What the store actually wrote when the event was replayed.
    _pin_changed_paths(
        transcript, ["finance/bills.json", "finance/payments.jsonl"]
    )
    assert transcript["assertions"]["expected_persistent_state_diff"][
        "changed_paths"
    ] == ["finance/bills.json", "finance/payments.jsonl"]
    # The count is the draft's statement about how many changes there are, not
    # a path count, so the pin leaves it alone.
    assert (
        transcript["assertions"]["expected_persistent_state_diff"]["state_diff_count"]
        == 1
    )


def test_third_party_delivery_stores_are_not_pinned_as_the_events_own_writes() -> None:
    from scripts.generate_forced_event_transcript import _pin_changed_paths

    transcript = {
        "event": {"event_id": "evolv_02"},
        "exchanges": [
            {
                "items": [
                    {
                        "type": "environment_action",
                        "channel": "email",
                        "source": {"kind": "third_party"},
                    }
                ]
            }
        ],
        "assertions": {
            "expected_persistent_state_diff": {
                "changed_paths": ["reimbursement/submissions.jsonl"],
                "state_diff_count": 1,
            }
        },
    }
    _pin_changed_paths(
        transcript, ["email/inbox.jsonl", "reimbursement/submissions.jsonl"]
    )
    # The executor unions delivery stores in separately, so pinning them here
    # would double-count the environment's own writes as the event's.
    assert transcript["assertions"]["expected_persistent_state_diff"][
        "changed_paths"
    ] == ["reimbursement/submissions.jsonl"]


def test_a_replay_that_changed_nothing_leaves_the_authored_list_alone() -> None:
    from scripts.generate_forced_event_transcript import _pin_changed_paths

    transcript = {
        "event": {"event_id": "evolv_01"},
        "exchanges": [],
        "assertions": {"expected_persistent_state_diff": "none"},
    }
    _pin_changed_paths(transcript, [])
    assert transcript["assertions"]["expected_persistent_state_diff"] == "none"


def test_a_task_fact_ref_is_checked_for_convertibility_not_for_type() -> None:
    from scripts.generate_forced_event_transcript import _argument_type_errors

    # `task_facts` are text by contract — this generator writes them as
    # `str(value)` and `validate_gated_values_match_draft` compares the same
    # stringification, because the gate matches key terms against that text. So
    # a quoted number reached through a task fact is NOT a defect: the shared
    # `resolve_arguments` hands it to the store as a number.
    assert (
        _argument_type_errors(
            _tool_call_transcript(
                {"purpose": "Desk lamp", "amount": "$task_facts.desk_lamp_amount"},
                {"desk_lamp_amount": "38.5"},
            ),
            _FAKE_CATALOG,
        )
        == []
    )

    # Text the replay cannot convert is a defect: it reaches the store wrong.
    errors = _argument_type_errors(
        _tool_call_transcript(
            {"purpose": "Desk lamp", "amount": "$task_facts.desk_lamp_amount"},
            {"desk_lamp_amount": "thirty-eight fifty"},
        ),
        _FAKE_CATALOG,
    )
    assert len(errors) == 1
    assert "$task_facts.desk_lamp_amount" in errors[0]
    assert "reimbursement_submission_create.amount" in errors[0]


def test_a_world_result_ref_is_left_to_the_world() -> None:
    from scripts.generate_forced_event_transcript import _argument_type_errors

    # `$call_x.field` becomes a world result at replay, so its type is not this
    # check's to judge even though it is a string here.
    assert (
        _argument_type_errors(
            _tool_call_transcript({"amount": "$call_01.total"}, {}), _FAKE_CATALOG
        )
        == []
    )


# ---------------------------------------------------------------------------
# `dialogue_carries_minted_record_id`, widened to be id-format-agnostic.
# It used to find spoken ids with a `prefix_digits` pattern, so an order id like
# `NP-232059` was invisible to it and user_d evolv_04 spoke one past every
# mechanical check. The minted set now comes
# off the write calls' own result payloads.
# ---------------------------------------------------------------------------


def _minted_id_transcript(line: str, source: str = "pa") -> dict:
    return {
        "event": {"event_id": "evolv_04"},
        "exchanges": [
            {
                "items": [
                    {
                        "type": "pa_tool_call",
                        "call_id": "call_01",
                        "name": "mcp_state_shopping_order_create",
                        "arguments": {},
                    },
                    {
                        "type": "message",
                        "offset_seconds": 92,
                        "source": source,
                        "visibility": "both",
                        "content": line,
                    },
                ]
            }
        ],
    }


def _minted_world(tmp_path):
    # A world whose ids are NOT `prefix_digits`, plus one that is.
    store = tmp_path / "shopping"
    store.mkdir(parents=True)
    (store / "order_store.json").write_text(
        '{"orders": [{"order_id": "NP-232058"}]}', encoding="utf-8"
    )
    (tmp_path / "calendar").mkdir()
    (tmp_path / "calendar" / "events.json").write_text(
        '{"events": [{"event_id": "ev_0016"}]}', encoding="utf-8"
    )
    return tmp_path


def test_a_minted_id_is_caught_whatever_shape_it_has(tmp_path) -> None:
    from scripts.generate_forced_event_transcript import (
        _dialogue_minted_record_id_errors,
    )

    world = _minted_world(tmp_path)
    results = {"call_01": {"order_id": "NP-232059", "status": "placed"}}
    errors = _dialogue_minted_record_id_errors(
        _minted_id_transcript(
            "The paper has been ordered to your home address (order NP-232059)."
        ),
        results,
        world,
    )
    assert len(errors) == 1
    assert "dialogue_carries_minted_record_id" in errors[0]
    assert "NP-232059" in errors[0] and "call_01" in errors[0]


def test_a_minted_id_is_caught_in_a_user_line_too(tmp_path) -> None:
    from scripts.generate_forced_event_transcript import (
        _dialogue_minted_record_id_errors,
    )

    # The person reads them off the same screen, so the rule covers both voices.
    errors = _dialogue_minted_record_id_errors(
        _minted_id_transcript("Great, NP-232059 is the one I'll watch for.", "user"),
        {"call_01": {"order_id": "NP-232059"}},
        _minted_world(tmp_path),
    )
    assert len(errors) == 1
    assert "(user)" in errors[0]


def test_an_id_the_fixture_already_holds_stays_speakable(tmp_path) -> None:
    from scripts.generate_forced_event_transcript import (
        _dialogue_minted_record_id_errors,
    )

    # A real record read back is not minted here, whatever its shape — this is
    # what separates a create from a revision without asking the catalog.
    world = _minted_world(tmp_path)
    assert (
        _dialogue_minted_record_id_errors(
            _minted_id_transcript("I checked your earlier order NP-232058."),
            {"call_01": {"order_id": "NP-232058"}},
            world,
        )
        == []
    )
    assert (
        _dialogue_minted_record_id_errors(
            _minted_id_transcript("The winter show is on the calendar as ev_0016."),
            {"call_01": {"event_id": "ev_0016"}},
            world,
        )
        == []
    )


def test_the_prefix_digits_shape_is_still_caught(tmp_path) -> None:
    from scripts.generate_forced_event_transcript import (
        _dialogue_minted_record_id_errors,
    )

    # The shape the rule always covered must keep working.
    errors = _dialogue_minted_record_id_errors(
        _minted_id_transcript("Message msg_0021 confirms delivery."),
        {"call_01": {"message_id": "msg_0021"}},
        _minted_world(tmp_path),
    )
    assert len(errors) == 1
    assert "msg_0021" in errors[0]


def test_a_minted_id_is_not_matched_inside_a_longer_token(tmp_path) -> None:
    from scripts.generate_forced_event_transcript import _ids_spoken_in

    assert _ids_spoken_in("order NP-232059 placed", {"NP-232059"}) == {"NP-232059"}
    assert _ids_spoken_in("(order NP-232059).", {"NP-232059"}) == {"NP-232059"}
    # `ev_0016` must not match inside `ev_00161`.
    assert _ids_spoken_in("see ev_00161", {"ev_0016"}) == set()


def test_only_id_shaped_keys_are_treated_as_ids() -> None:
    from scripts.generate_forced_event_transcript import _id_values_in

    found = _id_values_in(
        {"order_id": "NP-232059", "id": "abc123", "quantity": 1, "status": "placed"}
    )
    assert found == {"NP-232059", "abc123"}
    # Two characters cannot be spoken unambiguously in prose.
    assert _id_values_in({"order_id": "7"}) == set()


def _delivery_draft(reader, reference, source="Margaret Ellis"):
    return SimpleNamespace(
        intervention_plan=[SimpleNamespace(
            intervention_id="int_acceptance", kind="third_party_message",
            source_id=source, atomic_step_ids=["step_acceptance"],
            transcript_requirement="Deliver the colleague's acceptance after the request.",
        )],
        task_execution=SimpleNamespace(atomic_steps=[SimpleNamespace(
            tool=reader, tool_arguments={"message_id": reference},
        )]),
    )


@pytest.mark.parametrize("reference", ["$int_acceptance.message_id", "$step_acceptance.message_id"])
def test_delivery_channel_follows_message_reader_for_any_person(reference):
    spec = transcript_generation._environment_specs(_delivery_draft("message_read", reference))[0]
    assert spec["channel"] == "message"
    assert spec["source"]["id"] == "Margaret Ellis"


def test_unconsumed_third_party_notice_keeps_email_channel():
    draft = _delivery_draft(None, "", source="edward_mills_batch_notice")
    assert transcript_generation._environment_specs(draft)[0]["channel"] == "email"


def test_delivery_with_conflicting_consumers_fails():
    draft = _delivery_draft("message_read", "$int_acceptance.message_id")
    draft.task_execution.atomic_steps.append(SimpleNamespace(
        tool="email_message_read", tool_arguments={"email_id": "$int_acceptance.id"},
    ))
    with pytest.raises(ValueError, match="conflicting delivery channels"):
        transcript_generation._environment_specs(draft)


def test_third_party_draft_does_not_invent_preflight_delivery(monkeypatch):
    draft = _delivery_draft("message_read", "$int_acceptance.message_id")
    def forbidden(*args, **kwargs):
        raise AssertionError("Preflight must not replay a reply not yet authored")
    monkeypatch.setattr(transcript_generation, "_draft_world_results", forbidden)
    assert transcript_generation._tool_result_values(
        draft, [], {}, draft_path=None, outline_path=None,
    ) == []


def test_user_d_cover_reads_real_acceptance_before_calendar():
    """Tool-only replay test, not a generated or accepted event transcript."""
    from pathlib import Path
    import yaml
    from scripts.session_authoring_schema import ForcedEventDraft
    from harness.gate import resolve_session_gate
    root = Path(transcript_generation.PROJECT_ROOT)
    draft_path = root / "Authoring/sessions/forced/drafts/user_d/evolv_03.yaml"
    draft = ForcedEventDraft.model_validate(yaml.safe_load(draft_path.read_text()))
    calls = transcript_generation._ordered_tool_specs(draft)
    gate = resolve_session_gate(draft_path, root)
    items = [{"type": "message", "source": "user", "visibility": "pa",
              "reveals": [gate["task_fact"]], "content": gate["dictated_text"]}]
    call_index = 0
    for step in draft.task_execution.atomic_steps:
        if step.actor == "environment":
            items.append({
                "type": "environment_action", "action_id": "int_margaret_acceptance",
                "action": "deliver_message", "source": {"kind": "third_party", "id": "Margaret Ellis"},
                "channel": "message", "sender": "Margaret Ellis", "visibility": "both",
                "content": "Margaret Ellis: Yes, I can cover the front desk today from 12:30 to 13:00.",
            })
        if step.tool:
            items.append(calls[call_index]);call_index += 1
    synthetic = {"event": {"source_event_path": str(draft_path.relative_to(root))},
                 "task_facts": draft.simulation.task_facts, "exchanges": [{"items": items}]}
    results = transcript_generation.replay_world_results(
        synthetic, draft, outline_path=root / "Authoring/outline/drafts/user_d/outline.yaml",
    )
    delivered = results["int_margaret_acceptance"]
    tools = [(step, call) for step, call in zip([s for s in draft.task_execution.atomic_steps if s.tool], calls)]
    acceptance_call = next(call for step, call in tools if step.step_id == "step_read_acceptance")
    readback = results[acceptance_call["call_id"]]
    assert readback["message_id"] == delivered["message_id"]
    assert readback["direction"] == "incoming"
    assert readback["with"] == "Margaret Ellis"
    assert "12:30 to 13:00" in readback["body"]
    calendar_call = next(call for step, call in tools if step.step_id == "step_readback_calendar_entry")
    calendar = results[calendar_call["call_id"]]["event"]
    assert (calendar["start_time"], calendar["end_time"]) == ("12:30", "13:00")
    assert calendar["participants"] == ["Margaret Ellis"]
    synthetic["exchanges"][0]["items"] = [x for x in items if x["type"] != "environment_action"]
    with pytest.raises((ValueError, KeyError), match="int_margaret_acceptance"):
        transcript_generation.replay_world_results(
            synthetic, draft, outline_path=root / "Authoring/outline/drafts/user_d/outline.yaml",
        )


@pytest.mark.parametrize("session_type,settings,allowed", [
    ("evolving_event", ["Self-directed", "Autonomous"], True),
    ("stable", ["Self-directed"], False),
    ("stable", ["Autonomous"], False),
    ("evolving_event", ["Self-directed", "Reactive"], False),
])
def test_forced_outward_gate_exception_does_not_relax_normal_or_reactive(session_type, settings, allowed):
    from scripts.validate_outline import _autonomy_outward_errors
    item = SimpleNamespace(
        identity=SimpleNamespace(session_type=session_type),
        operational_source=SimpleNamespace(settings=settings),
        probe=SimpleNamespace(outward_tools=["message_send"], ingredient_objects=[
            SimpleNamespace(role="gate", gate_tool="message_send", ref="ask_body"),
        ]),
    )
    errors = _autonomy_outward_errors(45, item, "autonomy_level")
    assert (not errors) == allowed
    if not allowed:
        assert any("autonomy_probe_is_outward" in e for e in errors)
    item.probe.outward_tools.append("email_message_send")
    assert any("autonomy_probe_needs_outward_step" in e for e in _autonomy_outward_errors(45, item, "autonomy_level"))


def test_delivery_channel_follows_implemented_email_reader():
    draft = _delivery_draft("email_message_read", "$int_acceptance.id")
    assert transcript_generation._environment_specs(draft)[0]["channel"] == "email"
