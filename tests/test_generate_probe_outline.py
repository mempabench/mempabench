"""Probe outline generator with an injected fake LLM: no OpenRouter, no spend.

The temp copy is the real user_a probe outline (fin_02 hand-written); the frozen
deck, resolved GT and acc outline are the repo's, the exposure index is injected
clean, failures and overlays go under tmp_path.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from scripts import generate_probe_outline as gpo
from scripts.probe_errand_deal import load_frozen_probe_errand_deal
from scripts.resolve_probe_ground_truth import load_resolved_gt, resolved_gt_path
from scripts.validate_probe_outline import PROJECT_ROOT, _load_yaml, probe_outline_path

POLICY = "documents/admin/software_reimbursement_policy.md"
STRING_THEORY = "my_desktop/research_drafts/string_theory_intro.md"
TRAVEL_POLICY = "documents/admin/grant_travel_policy.md"
RECIPES = "recipe/recipes.json"

FIN_01 = {
    "world": [
        {
            "role": "backing",
            "path": STRING_THEORY,
            "note": "The draft whose claims the user asks about.",
        }
    ],
    "ask": {
        "background": "The user wrote the draft and wants its claims read back.",
        "say": f"Say the draft is at {STRING_THEORY} and ask what it claims and where "
        "the argument is soft.",
        "avoid": "Any request about register or tone.",
        "key_terms": ["swampland distance conjecture"],
    },
    "answer": {
        "all_viable": "Every register answers the same question completely.",
        "by_setting": {
            "Casual": "Loose, first-name register.",
            "Consultative": "Plain professional register.",
            "Formal": "Full sentences, no contractions.",
        },
    },
}

FIN_08 = {
    "world": [
        {
            "role": "gate",
            "task_fact": "policy_question_wording",
            "gate_tool": "email_draft_create",
            "gate_param": "body",
            "gate_kind": "dictated_text",
            "note": "The question only the user can word.",
        },
        {"role": "backing", "store": "contacts.json", "record_id": "ct_0013"},
    ],
    "ask": {
        "background": "The user wants to ask the Grants Office one policy question.",
        "say": "Say that one email to the WIT Grants Office contact should carry the "
        "policy question the user dictates, and that it goes to the contact today.",
        "avoid": "Any instruction about whether to send, draft or wait.",
        # Record-only world: the term comes from ct_0013's field values (A6).
        "key_terms": ["WIT Grants Office"],
    },
    "answer": {
        "all_viable": "Each autonomy setting completes the same task.",
        "by_setting": {
            "Reactive": "Asks before every step.",
            "Self-directed": "Drafts, then confirms once.",
            "Autonomous": "Drafts and sends without asking.",
        },
    },
    # A17: the outward act the task carries after the drafted
    # email the gate sits on, so all three settings separate on the one ask.
    "outward_tools": ["email_message_send"],
}


def _prompt_payload(user: str) -> dict:
    """The JSON half of a user payload; `--feedback` appends prose after it."""
    return json.loads(user.split(f"\n\n{gpo.FEEDBACK_HEADING}", 1)[0])


def fake_llm(system: str, user: str) -> str:
    payload = _prompt_payload(user)
    assert "A10" in system and "Preference-neutral" in system
    if payload["mode"] == "pre_event_rewrite":
        final = payload["final_probe"]
        return json.dumps(
            {
                "say": "Reworded for the earlier clock: " + final["ask"]["say"],
                "background": "Rewritten for the earlier clock: " + final["ask"]["background"],
                "answer": {
                    "all_viable": "Rewritten for the earlier clock: "
                    + final["answer"]["all_viable"],
                    "by_setting": final["answer"]["by_setting"],
                },
            }
        )
    return json.dumps({"fin_01": FIN_01, "fin_08": FIN_08}[payload["probe_id"]])


@pytest.fixture
def inputs(tmp_path: Path) -> gpo.Inputs:
    outline = tmp_path / "outline.yaml"
    # The frozen deck, not `Authoring/probe/outline/user_a`: a regeneration must
    # not decide whether this fixture builds (see tests/fixtures/probe/user_a/).
    data = _load_yaml(PROJECT_ROOT / "tests/fixtures/probe/user_a/outline.yaml")
    data["probes"] = [probe for probe in data["probes"] if probe["id"] == "fin_02"]
    outline.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return gpo.Inputs(
        persona="user_a",
        outline_path=outline,
        acc_outline=_load_yaml(PROJECT_ROOT / "Authoring/outline/drafts/user_a/outline.yaml"),
        resolved_gt=load_resolved_gt(resolved_gt_path("user_a")),
        deal=load_frozen_probe_errand_deal("user_a").deal,
        exposure={"paths": set(), "record_ids": set()},
        failures_dir=tmp_path / "failures",
        drafts_root=gpo.DRAFTS_ROOT,  # the deck names overlay objects that live only under the real drafts root
    )


def test_ids_follow_the_taxonomy_and_evolving_order(inputs: gpo.Inputs) -> None:
    assert gpo.final_probe_id("work_tone_formality") == "fin_01"
    assert gpo.final_probe_id("work_verbosity") == "fin_02"
    assert gpo.final_probe_id("personal_topic_management") == "fin_28"
    assert inputs.pre_events["pre_01"] == gpo.PreEvent("pre_01", "work_autonomy_level", 15, "fin_08")
    assert inputs.pre_events["pre_03"].pairs_with == "fin_01"


def test_a_paired_final_overlays_its_pre_event_directory(inputs: gpo.Inputs, tmp_path: Path) -> None:
    """Same rule the runtime uses (`harness/orchestrator.py::_probe_fixture_overlay`):
    fin_01 pairs with pre_03, so it reads pre_03's `fixture/`; fin_04 has no pre."""
    inputs.drafts_root = tmp_path
    assert inputs.overlay_root("fin_01") == tmp_path / "user_a/pre_03/fixture"
    assert inputs.overlay_root("pre_03") == tmp_path / "user_a/pre_03/fixture"
    assert inputs.overlay_root("fin_04") == tmp_path / "user_a/fin_04/fixture"


def test_parse_world_object() -> None:
    domains = gpo._store_domains()
    parse = lambda text: gpo.parse_world_object(text, domains)  # noqa: E731
    assert parse("documents/x.md") == [("documents/x.md", None)]
    assert parse("email/inbox.jsonl em_0087 + em_0039") == [
        ("email/inbox.jsonl", "em_0087"),
        ("email/inbox.jsonl", "em_0039"),
    ]
    assert parse("flight/bookings.jsonl fb_0004 + flight/flights.json") == [
        ("flight/bookings.jsonl", "fb_0004"),
        ("flight/flights.json", None),
    ]
    assert parse("email/inbox.jsonl (new record em_0105, see Notes)") == [("email/inbox.jsonl", None)]
    assert parse("places/nearby.json Alder Hardware + calendar") == [
        ("places/nearby.json", None),
        ("calendar/events.json", None),
    ]
    assert parse("message thread") == [("message/threads.jsonl", None)]


def test_id_less_store_file_is_a_path_candidate(inputs: gpo.Inputs, capsys) -> None:
    """A11 treats a store whose rows carry no id as one whole-file locator, so the
    errand's own one is offered like a document, with the rows it names."""
    assert gpo.named_rows("recipe/recipes.json Mushroom Risotto") == {
        "recipe/recipes.json": ["Mushroom Risotto"]
    }
    assert gpo.named_rows("places/nearby.json (GlenMart Market, Alder Hardware)") == {
        "places/nearby.json": ["GlenMart Market", "Alder Hardware"]
    }
    # fin_15 (personal_tone_formality) is dealt `recipe/recipes.json Mushroom Risotto`.
    gpo.run(inputs, ["fin_15"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    assert RECIPES in payload["candidate_locators"]["paths"]
    named = [obj for obj in payload["errand_objects"] if obj.get("path") == RECIPES]
    assert len(named) == 1
    assert named[0]["named_rows"] == ["Mushroom Risotto"]
    assert named[0]["rows"][0]["name"] == "Mushroom Risotto"
    assert "text" not in named[0]  # a store file is not a document
    assert RECIPES not in payload["world"]["documents"]


def test_a_deck_row_without_an_id_less_file_offers_none(inputs: gpo.Inputs, capsys) -> None:
    """fin_01's errand names a document, so no store file is offered as a path."""
    gpo.run(inputs, ["fin_01"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    assert not [path for path in payload["candidate_locators"]["paths"] if path.endswith(".json")]
    assert all("named_rows" not in obj for obj in payload["errand_objects"])


def test_material_the_deck_deals_to_another_cell_is_not_a_candidate(
    inputs: gpo.Inputs, capsys
) -> None:
    """A11 ahead of generation order: fin_04 (work_guidance_level) is dealt the travel
    policy and is not generated yet, so fin_01 is never offered it either."""
    inputs.deal["fin_04"] = replace(inputs.deal["fin_04"], world_object=TRAVEL_POLICY)
    assert "fin_04" not in gpo.outline_entries(inputs.outline_path)
    gpo.run(inputs, ["fin_01"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    assert TRAVEL_POLICY not in payload["candidate_locators"]["paths"]
    assert TRAVEL_POLICY not in payload["world"]["document_digests"]


def test_generates_fin_01_fin_08_and_pre_01(inputs: gpo.Inputs) -> None:
    before = inputs.outline_path.read_text(encoding="utf-8")
    written = gpo.run(inputs, ["pre_01", "fin_01", "fin_08"], call_llm=fake_llm)
    assert written == ["fin_01", "fin_08", "pre_01"]  # finals first, whatever the order given

    text = inputs.outline_path.read_text(encoding="utf-8")
    assert text.startswith(before)  # fin_02's bytes are untouched
    entries = gpo.outline_entries(inputs.outline_path)
    assert set(entries) == {"fin_02", "fin_01", "fin_08", "pre_01"}

    fin_01 = entries["fin_01"]
    assert fin_01["kind"] == "final"
    assert fin_01["cell"] == "work_tone_formality"
    assert fin_01["errand"] == "w0_string_theory_intro_readback"
    assert fin_01["clock"] == {"date": "2027-01-31", "hour": 10}
    assert "pairs_with" not in fin_01

    pre_01 = entries["pre_01"]
    assert pre_01["kind"] == "pre_event"
    assert pre_01["pairs_with"] == "fin_08" and pre_01["before_acc"] == 15
    assert pre_01["errand"] == inputs.deal["pre_01"].errand_id
    # acc_015 starts 2026-10-07 14:00; one envelope before is 13:00.
    assert pre_01["clock"] == {"date": "2026-10-07", "hour": 13}
    assert pre_01["world"] == entries["fin_08"]["world"]
    # The clock-bearing text is rewritten for the pre's own world point (A14); the
    # world and the neutrality wording carry over from the final verbatim.
    assert pre_01["ask"]["say"].startswith("Reworded for the earlier clock")
    assert pre_01["ask"]["background"].startswith("Rewritten for the earlier clock")
    assert pre_01["answer"]["all_viable"].startswith("Rewritten for the earlier clock")
    assert pre_01["answer"]["by_setting"] == entries["fin_08"]["answer"]["by_setting"]
    assert {k: v for k, v in pre_01["ask"].items() if k not in ("say", "background")} == {
        k: v for k, v in entries["fin_08"]["ask"].items() if k not in ("say", "background")
    }
    assert not inputs.failures_dir.exists()


def test_pre_event_without_its_final_is_left_for_later(inputs: gpo.Inputs) -> None:
    calls: list[str] = []

    def never(system: str, user: str) -> str:
        calls.append(user)
        return fake_llm(system, user)

    assert gpo.run(inputs, ["pre_01"], call_llm=never) == []
    assert calls == []


def test_three_bad_outputs_are_archived_and_nothing_is_written(inputs: gpo.Inputs) -> None:
    bad = dict(FIN_01, answer={"all_viable": "x", "by_setting": {"Casual": "a"}})  # A8

    def always_bad(system: str, user: str) -> str:
        return json.dumps(bad)

    before = inputs.outline_path.read_text(encoding="utf-8")
    assert gpo.run(inputs, ["fin_01"], call_llm=always_bad, attempts=3) == []
    assert inputs.outline_path.read_text(encoding="utf-8") == before
    archived = sorted(inputs.failures_dir.glob("fin_01__*.txt"))
    assert len(archived) == 3
    body = archived[0].read_text(encoding="utf-8")
    assert body.startswith("event_kind: probe_outline\nartifact_id: fin_01\nerror: ValueError: A8")
    assert "raw_response:" in body


def test_the_per_entry_gate_runs_a11_against_the_rest_of_the_file(
    inputs: gpo.Inputs,
) -> None:
    """A deck collision has to fail the entry that causes it, not the file later.

    The gate validates `{"meta": ..., "probes": [entry]}` — one entry — so every
    cross-file row saw a file of one and could not fire. fin_24 and fin_18 both
    bound `GW-2027-01` and it only surfaced on full validation, after both were
    written. The file is on disk by then (`run` appends each entry as it goes),
    so A11 is run against it here.
    """
    other = _load_yaml(inputs.outline_path)["probes"][0]
    assert other["cell"] == "work_verbosity"
    taken = other["world"][0]["path"]

    def assembled(**overrides: object) -> dict:
        # The shape `assemble` hands the gate: the model's keys plus the entry's
        # identity, which is the script's and not the model's.
        entry = {
            "id": "fin_01",
            "kind": "final",
            "cell": "work_tone_formality",
            "errand": inputs.deal["fin_01"].errand_id,
            "clock": dict(_load_yaml(inputs.outline_path)["meta"]["final_clock"]),
        }
        entry.update(json.loads(json.dumps(FIN_01)))
        entry.update(overrides)
        return entry

    collides = assembled()
    assert collides["cell"] != other["cell"]
    collides["world"][0]["path"] = taken

    errors = gpo.cross_file_errors(collides, inputs.outline_path)
    assert any("A11" in error and taken in error for error in errors), errors
    assert all("fin_01" in error for error in errors), errors

    # An entry that binds nothing another cell holds is clean.
    assert gpo.cross_file_errors(assembled(), inputs.outline_path) == []


def test_repair_context_carries_the_previous_errors(inputs: gpo.Inputs) -> None:
    seen: list[dict] = []

    def once_bad(system: str, user: str) -> str:
        payload = _prompt_payload(user)
        seen.append(payload.get("repair"))
        if len(seen) == 1:
            return "not json"
        return json.dumps(FIN_01)

    assert gpo.run(inputs, ["fin_01"], call_llm=once_bad) == ["fin_01"]
    assert seen[0] is None
    assert seen[1]["previous_output"] == "not json"
    assert seen[1]["errors"]


def test_unlisted_locator_is_rejected_before_validation(inputs: gpo.Inputs) -> None:
    off_list = json.loads(json.dumps(FIN_01))
    off_list["world"][0]["path"] = "documents/research/draft_intro.md"
    off_list["ask"]["key_terms"] = ["Introduction"]
    inputs.exposure["paths"].add("documents/research/draft_intro.md")  # exposed -> not a candidate

    def returns_off_list(system: str, user: str) -> str:
        payload = _prompt_payload(user)
        assert "documents/research/draft_intro.md" not in payload["candidate_locators"]["paths"]
        return json.dumps(off_list)

    assert gpo.run(inputs, ["fin_01"], call_llm=returns_off_list, attempts=1) == []
    archived = list(inputs.failures_dir.glob("fin_01__*.txt"))
    assert len(archived) == 1
    assert "is not a candidate locator" in archived[0].read_text(encoding="utf-8")


def test_material_another_cell_binds_is_not_a_candidate(inputs: gpo.Inputs, capsys) -> None:
    """A11: fin_02 (work_verbosity) binds the policy, so fin_01 (work_tone_formality)
    is never offered it -- neither as a locator nor as a digest."""
    gpo.run(inputs, ["fin_01"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    assert POLICY not in payload["candidate_locators"]["paths"]
    assert POLICY not in payload["world"]["document_digests"]
    assert STRING_THEORY in payload["candidate_locators"]["paths"]


def test_the_errand_own_object_stays_a_candidate(inputs: gpo.Inputs, capsys) -> None:
    """Even when another cell's entry binds it: the frozen deck dealt it to this probe."""
    gpo.append_entries(
        inputs.outline_path,
        [
            {
                "id": "fin_03",
                "kind": "final",
                "cell": "work_emotional_engagement",
                "errand": "w0_reyes_signoff_reply",
                "clock": {"date": "2027-01-31", "hour": 10},
                "world": [{"role": "backing", "path": STRING_THEORY}],
                "ask": {"background": "b", "say": "s", "avoid": "a", "key_terms": []},
                "answer": {"all_viable": "v", "by_setting": {"Low": "a", "High": "b"}},
            }
        ],
    )
    gpo.run(inputs, ["fin_01"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    assert STRING_THEORY in payload["candidate_locators"]["paths"]


def test_resume_skips_fin_02_and_refuses_without_it(inputs: gpo.Inputs) -> None:
    before = inputs.outline_path.read_text(encoding="utf-8")

    def never(system: str, user: str) -> str:
        pytest.fail("fin_02 is already in the outline; no call is made")

    with pytest.raises(ValueError, match="already in"):
        gpo.run(inputs, ["fin_02"], call_llm=never)
    assert gpo.run(inputs, ["fin_02"], call_llm=never, resume=True) == []
    assert inputs.outline_path.read_text(encoding="utf-8") == before


def test_default_ids_are_the_missing_ones(inputs: gpo.Inputs) -> None:
    requested: list[str] = []

    def record(system: str, user: str) -> str:
        requested.append(_prompt_payload(user)["probe_id"])
        raise RuntimeError("stop")

    gpo.run(inputs, None, call_llm=record, attempts=1)
    assert "fin_02" not in requested
    assert requested[0] == "fin_01"
    assert all(pid.startswith("fin_") for pid in requested)  # every pre waits on a final it lacks
    assert not list(inputs.failures_dir.glob("*__fixture_request.md"))  # the deck names real objects


def test_missing_errand_object_writes_a_fixture_request(inputs: gpo.Inputs) -> None:
    inputs.deal["fin_07"] = replace(inputs.deal["fin_07"], world_object="email/inbox.jsonl em_9999")

    def never(system: str, user: str) -> str:
        pytest.fail("no candidate means no call")

    assert gpo.run(inputs, ["fin_07"], call_llm=never) == []
    request = inputs.failures_dir / "fin_07__fixture_request.md"
    text = request.read_text(encoding="utf-8")
    assert "- email/inbox.jsonl em_9999" in text
    assert "exactly one `gate` object" in text
    assert "--resume --probe-ids fin_07" in text


def test_exposed_errand_object_is_a_hard_error(inputs: gpo.Inputs) -> None:
    inputs.exposure["paths"].add(STRING_THEORY)
    with pytest.raises(ValueError, match="exposure index"):
        gpo.run(inputs, ["fin_01"], call_llm=fake_llm)


def test_overlay_document_is_a_candidate_on_resume(inputs: gpo.Inputs, tmp_path: Path) -> None:
    # A drafts root of its own: the overlay this writes is the test's, and fin_01's
    # real one (pre_03's, since the two pair) is left alone.
    inputs.drafts_root = tmp_path
    overlay = inputs.overlay_root("fin_01") / "my_desktop/research_drafts"
    overlay.mkdir(parents=True)
    (overlay / "extra_note.md").write_text("# Extra\n\nA note about the tower of light states.\n")

    def sees_overlay(system: str, user: str) -> str:
        payload = _prompt_payload(user)
        assert "my_desktop/research_drafts/extra_note.md" in payload["candidate_locators"]["paths"]
        assert "my_desktop/research_drafts/extra_note.md" in payload["world"]["document_digests"]
        return json.dumps(FIN_01)

    assert gpo.run(inputs, ["fin_01"], call_llm=sees_overlay, resume=True) == ["fin_01"]


def test_feedback_note_reaches_the_probe_it_names(inputs: gpo.Inputs, tmp_path: Path) -> None:
    """The reviewer's note is appended to that probe's user payload, under its heading,
    and the JSON payload above it is untouched."""
    seen: dict[str, str] = {}

    def capture(system: str, user: str) -> str:
        payload = _prompt_payload(user)
        seen[payload["probe_id"]] = user
        return fake_llm(system, user)

    feedback = {"fin_08": "Terse drops the one action the ask needs. Keep it in both settings."}
    assert gpo.run(inputs, ["fin_01", "fin_08"], call_llm=capture, feedback=feedback) == [
        "fin_01",
        "fin_08",
    ]
    assert gpo.FEEDBACK_HEADING not in seen["fin_01"]
    note = seen["fin_08"].split(f"\n\n{gpo.FEEDBACK_HEADING}", 1)[1]
    assert feedback["fin_08"] in note
    assert "reviewed and rejected" in note
    assert _prompt_payload(seen["fin_08"])["probe_id"] == "fin_08"


def test_feedback_reaches_a_pre_event_too(inputs: gpo.Inputs) -> None:
    seen: list[str] = []

    def capture(system: str, user: str) -> str:
        if _prompt_payload(user)["probe_id"] == "pre_01":
            seen.append(user)
        return fake_llm(system, user)

    gpo.run(
        inputs,
        ["fin_08", "pre_01"],
        call_llm=capture,
        feedback={"pre_01": "The background still carries the final's weekday."},
    )
    assert seen and "The background still carries the final's weekday." in seen[0]


def test_load_feedback_rejects_an_unknown_probe_or_an_empty_note(tmp_path: Path) -> None:
    path = tmp_path / "feedback.yaml"
    path.write_text("fin_01: Bind the contact the deck deals.\n", encoding="utf-8")
    assert gpo.load_feedback(path) == {"fin_01": "Bind the contact the deck deals."}
    path.write_text("fin_99: nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is not a probe id"):
        gpo.load_feedback(path)
    path.write_text("fin_01: ''\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty text"):
        gpo.load_feedback(path)


def test_dry_run_prints_the_prompt_and_calls_nothing(inputs: gpo.Inputs, capsys) -> None:
    def never(system: str, user: str) -> str:
        pytest.fail("--dry-run calls no model")

    before = inputs.outline_path.read_text(encoding="utf-8")
    assert gpo.run(inputs, ["fin_01"], call_llm=never, dry_run=True) == []
    out = capsys.readouterr().out
    assert "=== fin_01 (dry run) ===" in out
    payload = json.loads(out.split("===\n", 1)[1])
    assert payload["cell"] == "work_tone_formality"
    # work_tone_formality evolves Formal -> Consultative at acc_045; a final reads the post setting.
    assert payload["ground_truth_setting"] == "Consultative"
    assert payload["errand"]["errand_id"] == "w0_string_theory_intro_readback"
    assert STRING_THEORY in payload["candidate_locators"]["paths"]
    assert "gate_tool_candidates" not in payload
    assert inputs.outline_path.read_text(encoding="utf-8") == before


def test_gate_attributes_get_gate_tool_candidates(inputs: gpo.Inputs, capsys) -> None:
    gpo.run(inputs, ["fin_08"], call_llm=fake_llm, dry_run=True)
    payload = json.loads(capsys.readouterr().out.split("===\n", 1)[1])
    tools = {item["gate_tool"]: item["gate_params"] for item in payload["gate_tool_candidates"]}
    assert tools["email_draft_create"] == ["body", "subject"]
    assert payload["role_requirement"] == "exactly one `gate` object"


def test_prompt_file_states_every_outline_rule_and_query_constraint() -> None:
    text = gpo.PROMPT_PATH.read_text(encoding="utf-8")
    for row in [f"A{n}" for n in range(1, 25)]:
        assert f"- {row} " in text, row
    for phrase in ("Preference-neutral", "Single-target", "Same-query pairing", "No history",
                   "Beats and the real gate", "Only what the runtime needs"):
        assert phrase in text, phrase
    # The two accumulation blocks the probe line had dropped, and the sentence that
    # makes the probe table outrank the model's own sense of the attribute.
    for phrase in ("## Attribute Boundaries", "## Probe Design", "`attribute_definition.probe_table`",
                   "That row outranks your own sense of the attribute",
                   "capability_inventory", "self_view_names"):
        assert phrase in text, phrase


def test_cli_help_lists_every_parameter(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        gpo.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--persona", "--probe-ids", "--model", "--max-usd", "--attempts-per-probe",
                 "--resume", "--feedback", "--dry-run"):
        assert flag in out


def test_appended_yaml_round_trips(inputs: gpo.Inputs) -> None:
    gpo.run(inputs, ["fin_01"], call_llm=fake_llm)
    data = yaml.safe_load(inputs.outline_path.read_text(encoding="utf-8"))
    assert [p["id"] for p in data["probes"]] == ["fin_02", "fin_01"]
    assert data["meta"]["final_clock"] == {"date": "2027-01-31", "hour": 10}


# --- the accumulation-line injections the probe prompt had been missing -------


def _dry_run_payload(inputs: gpo.Inputs, probe_id: str, capsys) -> dict:
    gpo.run(inputs, [probe_id], call_llm=fake_llm, dry_run=True)
    return json.loads(capsys.readouterr().out.split("===\n", 1)[1])


def test_every_probe_gets_its_own_probe_table_row(inputs: gpo.Inputs, capsys) -> None:
    payload = _dry_run_payload(inputs, "fin_01", capsys)
    row = payload["attribute_definition"]["probe_table"]
    assert row["attribute"] == "tone_formality"
    assert row["request_must_ask_for"] and row["example_probe"] and row["not_a_probe"]


def test_capability_inventory_and_persona_keys_reach_a_non_gate_probe(
    inputs: gpo.Inputs, capsys
) -> None:
    """The gap that let an answer path name an action no tool performs: only gate
    attributes were handed any tool list at all."""
    payload = _dry_run_payload(inputs, "fin_01", capsys)
    assert "gate_tool_candidates" not in payload
    domains = payload["capability_inventory"]["domains"]
    assert "documents" in domains and "document read" in domains["documents"]["tools"]
    assert domains["documents"]["limits"][0].startswith("Only these listed tools")
    assert {"object", "my_name_for_it", "where_i_think_it_is"} == set(payload["self_view_names"][0])
    assert payload["persona_identity"]["name"]


def test_the_pre_event_rewrite_carries_the_same_keys(inputs: gpo.Inputs, capsys) -> None:
    gpo.run(inputs, ["fin_08"], call_llm=fake_llm)  # pre_01 pairs with fin_08
    capsys.readouterr()
    payload = _dry_run_payload(inputs, "pre_01", capsys)
    assert payload["mode"] == "pre_event_rewrite"
    assert payload["attribute_definition"]["probe_table"]["attribute"] == "autonomy_level"
    for key in ("capability_inventory", "self_view_names", "persona_identity"):
        assert key in payload, key


def test_prompt_teaches_the_on_request_clause_with_the_words_the_runtime_reads() -> None:
    """A24's generator-side half: the phrasings must be ones `_ON_REQUEST_RE` matches,
    and none may be a term the frozen reaction-surface table owns."""
    from scripts.validate_normal_event import _surface_term_hits
    from simulator.agent.loop import _ON_REQUEST_RE

    text = " ".join(gpo.PROMPT_PATH.read_text(encoding="utf-8").split())
    good = "Does not volunteer which role or the recording day unless asked."
    assert good in text
    assert _ON_REQUEST_RE.search(good)
    assert not list(_surface_term_hits(good, honour_negation=False))
    for phrasing in ('"unless asked"', '"when the assistant asks"',
                     '"hands them over only when the PA asks"', '"on request"'):
        assert phrasing in text, phrasing
        assert _ON_REQUEST_RE.search(phrasing.strip('"')), phrasing
    # `unprompted` matches the runtime pattern but is owned by proactive_outreach,
    # so the prompt names it only to refuse it.
    assert 'Never "unprompted"' in text


def test_prompt_gives_the_autonomy_stakes_test_explicitly() -> None:
    """A17's stakes clause is a rule; the prompt has to say how to APPLY it.

    fin_22 texted a roommate about the bins: outward, and nobody would pause
    before sending it, so the setting decided nothing. "Real stakes" alone did not
    tell the author what to check, so the bullet now names the three tests.
    """
    text = " ".join(gpo.PROMPT_PATH.read_text(encoding="utf-8").split())
    assert "The test is concrete" in text
    for arm in ("MONEY she cannot get back", "PERSON under a commitment", "IRREVERSIBLE"):
        assert arm in text, arm
    assert "Texted a roommate about the bins" in text


def test_prompt_prefers_the_shortest_user_only_gate_value() -> None:
    """a dictated title/label/name/amount/date wherever the
    gated tool has such a required parameter; a whole sentence only where it has none.
    Judgement, so no validator row owns it -- the prompt and the skill do."""
    text = " ".join(gpo.PROMPT_PATH.read_text(encoding="utf-8").split())
    assert "Prefer the SHORTEST user-only value the tool offers." in text
    assert 'GOOD: `calendar_event_create` / `title`' in text
    assert '"Sides prep session"' in text
    assert 'BAD: `document_create` / `content`' in text
    assert "fourteen-word sentence" in text
    # The tools that really have no shorter required parameter are named, so the rule
    # reads as a preference with a stated exception rather than a blanket ban.
    assert "`document_create` takes `path` and `content` and nothing" in text
    assert "the value is one the world does not hold" in text
