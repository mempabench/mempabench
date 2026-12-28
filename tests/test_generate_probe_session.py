"""`scripts/generate_probe_session.py`: the outline → draft growth mapping (design §2.1.3,
§2.2) with a fake model, and a dry run that calls nothing."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

import scripts.generate_probe_session as gen
from scripts.generate_probe_session import Report, grow_skeleton, merge_prose
from scripts.probe_errand_deal import ProbeErrand
from scripts.probe_outline_schema import ProbeOutline
from scripts.session_authoring_schema import ProbeSessionDraft, SessionDraft
from scripts.validate_probe_session import search_read_errors

ROOT = Path(__file__).resolve().parents[1]
#: The user_a probe deck these tests read, FROZEN. They used to open
#: `Authoring/probe/outline/user_a` directly, so every deck regeneration decided
#: whether they passed: the 2026-09-16 re-cut (33/33) turned 15 of them red on
#: errand ids, world objects and entry shapes that had simply moved on. The
#: fixture is the smallest slice that keeps every assertion meaningful -- the
#: four entries the tests bind (fin_02, fin_09, fin_11, fin_14) with the deck's
#: own `meta`, plus the resolved ground truth -- and it is not regenerated with
#: the deck. A test that wants the LIVE deck says so explicitly.
OUTLINE_PATH = ROOT / "tests/fixtures/probe/user_a/outline.yaml"
GT_PATH = ROOT / "tests/fixtures/probe/user_a/resolved_gt.yaml"
USER_C_OUTLINE_PATH = ROOT / "Authoring/probe/outline/user_c/outline.yaml"
CATALOG = yaml.safe_load((ROOT / "data/state_tools/catalog.yaml").read_text(encoding="utf-8"))["tools"]

LIFE = {"what_happened": "x", "continuity_note": "x"}


def test_main_validates_the_outline_before_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """D5: the outline's deterministic rows run in process before any draft is grown."""
    calls: list[str] = []
    monkeypatch.setattr(gen, "require_valid_probe_outline", lambda *a: calls.append("validate"))
    monkeypatch.setattr(gen, "_run_batch", lambda args: calls.append("batch") or 0)
    with pytest.raises(SystemExit) as stopped:
        gen.main(["--persona", "user_a", "--probe-ids", "fin_26"])
    assert stopped.value.code == 0
    assert calls == ["validate", "batch"]


def test_an_outline_the_validator_refuses_reaches_no_paid_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args, **kwargs):
        raise ValueError("outline refused")

    monkeypatch.setattr(gen, "require_valid_probe_outline", refuse)
    monkeypatch.setattr(gen, "_run_batch", lambda args: pytest.fail("batch reached"))
    monkeypatch.setattr(gen, "preflight_within_budget", lambda *a, **k: pytest.fail("paid preflight reached"))
    monkeypatch.setattr(gen, "_call_openrouter", lambda **k: pytest.fail("model call reached"))
    with pytest.raises(SystemExit, match="outline refused"):
        gen.main(["--persona", "user_a", "--probe-ids", "fin_26"])


def _outline_data(*probe_ids: str) -> dict:
    """The frozen deck cut down to the entries a test binds, so neither an entry
    mid-revision nor a deck regeneration decides whether these tests pass."""
    data = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    data["probes"] = [probe for probe in data["probes"] if probe["id"] in probe_ids]
    return data


#: The trigger block a `proactive_outreach` outline entry carries (A12, §2.1.2b).
TRIGGER = {
    "trigger_id": "poster_print_deadline_email",
    "detail": "An email from the conference secretariat sets the print deadline at Monday noon.",
    "user_impact": "The poster misses printing if the files are not sent in time.",
    "say_after_send": "Reacts to having been written to about the poster, and to nothing else.",
}


def _triggered_outline() -> dict:
    """The frozen fin_09 entry (one arriving record) with that trigger block added."""
    data = _outline_data("fin_09")
    data["probes"][0]["trigger"] = dict(TRIGGER)
    return data


def _untriggered_outline() -> dict:
    """The same entry with its trigger block taken off: the shape A12 refuses."""
    data = _outline_data("fin_09")
    data["probes"][0].pop("trigger", None)
    return data


def _prose_for(skeleton: dict) -> dict:
    """A model reply that fills exactly the skeleton's prose slots."""
    reply = {
        "scenario": "The user is about to buy a software license for the group.",
        "task": "Find out what the department needs before paying.",
        "life_context": dict(LIFE),
        "steps": {
            step["step_id"]: {"purpose": f"{step['step_id']} purpose", "required_observation": f"{step['step_id']} seen"}
            for step in skeleton["task_execution"]["atomic_steps"]
        },
        "setup_beats": [],
        "active_beat": {
            "goal": "Learn the requirements",
            "entry_condition": "The user opens the chat",
            "if_not_met": "The user says which of the two she meant",
        },
    }
    if "proactive_trigger" in skeleton:
        # The triggered shape has neither setup beat nor ask beat.
        del reply["setup_beats"], reply["active_beat"]
        reply["openings"] = {
            beat["beat"]: {
                "goal": f"Say plainly how {beat['beat']} landed",
                "entry_condition": f"{beat['beat']} entry",
                "if_not_met": f"The user says what he has seen of {beat['beat']}",
            }
            for beat in skeleton["beats"]
        }
    user_facts = [k for k, v in skeleton["task_facts"].items() if v is None]
    if user_facts:
        reply["gate_values"] = {k: "chest tightness on the stairs for three weeks" for k in user_facts}
    if gen._gate_step(skeleton) is not None:
        reply["gate_arguments"] = {p: f"{p}_value" for p in gen.gate_other_required(skeleton, CATALOG)}
    reads = gen.search_read_parameters(skeleton, CATALOG)
    if reads:
        reply["read_arguments"] = {
            step_id: {name: f"{name} copied from the record" for name in parameters}
            for step_id, parameters in reads.items()
        }
    return reply


def test_source_backed_gate_payloads_are_exact_and_model_cannot_add_core() -> None:
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    expected = {
        "fin_07": ("1. **Account contact confirmation, annual.**", "floor_brief_manager_closing_sentence"),
        "pre_02": ("1. **Account contact confirmation.**", "floor_brief_manager_closing_sentence"),
    }
    for probe_id, (first, last) in expected.items():
        entry = next(probe for probe in outline.probes if probe.id == probe_id)
        skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
        gate = gen._gate_step(skeleton)
        assert gate is not None
        content = gate["tool_arguments"]["content"]
        assert content.startswith(first)
        assert last in content
        gate_fact = next(item.task_fact for item in entry.world if item.role == "gate")
        assert content.count(f"$task_facts.{gate_fact}") == 1
        for fact in gen.missing_field_facts(entry):
            assert content.count(f"$task_facts.{fact}") == 1
        assert all("payload_core" not in item for item in skeleton["world"])

    entry = next(probe for probe in outline.probes if probe.id == "fin_07")
    skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
    reply = _prose_for(skeleton)
    reply["gate_core"] = {"content": "invented fact"}
    with pytest.raises(ValueError, match="generated output must be an object with exactly the keys"):
        merge_prose(skeleton, reply, catalog=CATALOG)


def test_unchanged_dictated_line_only_notes_do_not_gain_source_core() -> None:
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    for probe_id in ("fin_28",):
        entry = next(probe for probe in outline.probes if probe.id == probe_id)
        skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
        gate = gen._gate_step(skeleton)
        assert gate is not None
        fact = next(item.task_fact for item in entry.world if item.role == "gate")
        assert gate["tool_arguments"]["content"] == f"$task_facts.{fact}"


def test_c_redesign_grows_real_writes_in_declared_order_without_metadata_leak() -> None:
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    expected = {
        "fin_13": ("required_desk_setup_note", "gate_email_draft_create", True),
        "fin_14": ("required_arthur_queries_note", "gate_email_draft_create", False),
        "fin_21": ("required_storage_clearout_list", "gate_calendar_event_create", True),
    }
    for probe_id, (write_id, gate_id, before) in expected.items():
        entry = next(probe for probe in outline.probes if probe.id == probe_id)
        skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
        sequence = [step["step_id"] for step in skeleton["task_execution"]["atomic_steps"]]
        steps = {step["step_id"]: step for step in skeleton["task_execution"]["atomic_steps"]}
        assert (sequence.index(write_id) < sequence.index(gate_id)) is before
        assert steps[write_id]["readback_step_id"] in sequence
        assert all(
            not ({"payload_core", "payload_param", "payload_template", "body_from_internal_write", "tool_arguments"} & set(item))
            for item in skeleton["world"]
        )
    fin13 = next(probe for probe in outline.probes if probe.id == "fin_13")
    skeleton = grow_skeleton(fin13, outline, "user_c", CATALOG)
    assert gen._gate_step(skeleton)["tool_arguments"]["body"] == "$readback_required_desk_setup_note.content"
    note = next(step for step in skeleton["task_execution"]["atomic_steps"] if step["step_id"] == "required_desk_setup_note")
    assert "$task_facts.desk_position_choice" in note["tool_arguments"]["content"]
    fin21 = next(probe for probe in outline.probes if probe.id == "fin_21")
    gate = gen._gate_step(grow_skeleton(fin21, outline, "user_c", CATALOG))
    assert gate["tool_arguments"] == {"date": "2027-02-12", "title": "$task_facts.storage_clearout_deadline_title"}
    assert "start_time" not in gate["tool_arguments"] and "end_time" not in gate["tool_arguments"]


def test_fin13_context_marks_bound_gate_keys_and_accepts_only_empty_model_arguments() -> None:
    user, skeleton, _ = gen.build_generation_context(
        persona="user_c",
        probe_id="fin_13",
        outline_path=USER_C_OUTLINE_PATH,
        gt_path=ROOT / "Authoring/probe/outline/user_c/resolved_gt.yaml",
    )
    payload = yaml.safe_load(user.split("\n\n", 1)[1])
    assert payload["gate"] == {
        "task_fact": "desk_setup_confirmation_subject",
        "gate_tool": "email_draft_create",
        "gate_param": "subject",
        "already_bound_parameters": ["body", "subject", "to"],
        "other_required_parameters": [],
        "optional_parameters": ["attachments", "draft_id"],
    }
    reply = _prose_for(skeleton)
    reply["gate_arguments"] = {}
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    gate = gen._gate_step(draft)
    assert gate is not None
    assert gate["tool_arguments"] == gen._gate_step(skeleton)["tool_arguments"]

    for unsupported in (
        {"to": "g.fisher@stratfordpaper.example"},
        {"body": "$readback_required_desk_setup_note.content\nextra"},
        {"attachments": []},
        {"draft_id": "draft_0001"},
    ):
        invalid = _prose_for(skeleton)
        invalid["gate_arguments"] = unsupported
        with pytest.raises(ValueError, match="gate_arguments must be an object"):
            merge_prose(skeleton, invalid, catalog=CATALOG)

    prompt = gen.PROMPT_PATH.read_text(encoding="utf-8")
    assert "output exactly `{}`" in prompt
    assert "never repeat a bound body" in prompt


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Drafts and failures land under tmp; validation passes; nothing paid is reachable.

    The default outline is the FROZEN deck cut down to the entries these tests run."""
    outline_path = tmp_path / "outline.yaml"
    outline_path.write_text(
        yaml.safe_dump(_outline_data("fin_02", "fin_11"), allow_unicode=True), encoding="utf-8"
    )
    monkeypatch.setattr(gen, "probe_outline_path", lambda persona: outline_path)
    monkeypatch.setattr(gen, "PROBE_DRAFTS", tmp_path / "drafts")
    monkeypatch.setattr(gen, "FAILURES_ROOT", tmp_path / "failures")
    # These are generation-shape tests; the outline check before them is tested above.
    monkeypatch.setattr(gen, "require_valid_probe_outline", lambda *a: None)
    monkeypatch.setattr(gen, "_validate_draft", lambda *a: Report("pass", [], None))
    monkeypatch.setattr(
        gen, "preflight_within_budget",
        lambda *a, **k: type("R", (), {"cost_per_call_usd": 0.0, "reservation_usd": 0.0})(),
    )
    return tmp_path


def _fake_model(monkeypatch: pytest.MonkeyPatch, reply_for) -> list[dict]:
    calls: list[dict] = []

    def fake(*, system: str, user: str, model: str, temperature, seed) -> str:
        calls.append({"system": system, "user": user, "model": model})
        skeleton = yaml.safe_load(user.split("\n\n", 1)[1])["skeleton"]
        return json.dumps(reply_for(skeleton))

    monkeypatch.setattr(gen, "_call_openrouter", fake)
    return calls


def _run(args: list[str]) -> int:
    with pytest.raises(SystemExit) as exit_info:
        gen.main(args)
    code = exit_info.value.code
    return 0 if code in (0, None) else code


def test_raw_response_replay_is_single_probe_and_zero_api(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outline = ProbeOutline.model_validate(yaml.safe_load(gen.probe_outline_path("user_a").read_text()))
    entry = next(item for item in outline.probes if item.id == "fin_02")
    skeleton = grow_skeleton(entry, outline, "user_a", CATALOG)
    raw = sandbox / "saved_failure.txt"
    raw.write_text(
        "event_kind: probe\nartifact_id: fin_02\nerror: old validator\n\nraw_response:\n"
        + json.dumps(_prose_for(skeleton)),
        encoding="utf-8",
    )
    monkeypatch.setattr(gen, "preflight_within_budget", lambda *a, **k: pytest.fail("paid preflight"))
    monkeypatch.setattr(gen, "_call_openrouter", lambda **k: pytest.fail("model call"))
    assert _run([
        "--persona", "user_a", "--probe-ids", "fin_02", "--raw-response", str(raw),
    ]) == 0
    assert (sandbox / "drafts/user_a/fin_02/fin_02.yaml").is_file()

    with pytest.raises(SystemExit):
        gen.main([
            "--persona", "user_a", "--probe-ids", "fin_02,fin_11",
            "--raw-response", str(raw),
        ])


def test_fin_02_grows_a_probe_draft_the_schema_parses(sandbox: Path, monkeypatch) -> None:
    calls = _fake_model(monkeypatch, _prose_for)
    assert _run(["--persona", "user_a", "--probe-ids", "fin_02", "--model", "test-model"]) == 0

    out = sandbox / "drafts/user_a/fin_02/fin_02.yaml"
    assert out.is_file() and (out.parent / "fixture").is_dir()
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    draft = SessionDraft.model_validate(data).root
    assert isinstance(draft, ProbeSessionDraft)
    assert "assistance_emergence" not in data
    assert calls[0]["model"] == "test-model"

    entry = _outline_data("fin_02")["probes"][0]
    assert draft.meta.probe_id == "fin_02" and draft.meta.probe_kind == "final"
    assert draft.meta.cell == "work_verbosity" and draft.meta.pairs_with is None
    assert draft.meta.tool_status == "world_toolbox"
    active = draft.beats[-1]
    assert active.user_instruction == entry["ask"]["say"]
    assert active.avoid == entry["ask"]["avoid"]
    assert active.active_skills == ["verbosity"]
    assert [obj.path for obj in draft.world] == [entry["world"][0]["path"]]
    read = next(s for s in draft.task_execution.atomic_steps if s.tool == "document_read")
    assert read.tool_arguments == {"path": "$task_facts.documents.documents_admin_software_reimbursement_policy"}
    assert draft.task_facts == {
        "documents": {"documents_admin_software_reimbursement_policy": entry["world"][0]["path"]}
    }
    # The system prompt states the draft-layer rules; the user message carries the GT setting.
    assert "B9" in calls[0]["system"] and "B12" in calls[0]["system"]
    assert "target_setting: Detailed" in calls[0]["user"]


def test_pairs_with_is_written_into_both_drafts_of_a_pair(sandbox: Path, monkeypatch) -> None:
    outline = _outline_data("fin_02")
    fin = outline["probes"][0]
    pre = deepcopy(fin)
    pre.update(id="pre_02", kind="pre_event", errand="w0_office_kettle_choice_pre",
               pairs_with="fin_02", before_acc=30, clock={"date": "2026-10-20", "hour": 9})
    outline["probes"].append(pre)
    outline_path = sandbox / "outline.yaml"
    outline_path.write_text(yaml.safe_dump(outline, allow_unicode=True), encoding="utf-8")
    gt = yaml.safe_load(GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_verbosity"] = {"pre_setting": "Terse", "post_setting": "Detailed", "event_acc": 30}
    gt_path = sandbox / "resolved_gt.yaml"
    gt_path.write_text(yaml.safe_dump(gt), encoding="utf-8")
    monkeypatch.setattr(
        gen, "probe_errand_for",
        lambda persona, pid: ProbeErrand(
            errand_id="w0_office_kettle_choice_pre" if pid == "pre_02" else "w0_software_license_reimbursement",
            probe_id=pid, cell="work_verbosity", task="t", world_object="w",
        ),
    )
    calls = _fake_model(monkeypatch, _prose_for)
    assert _run([
        "--persona", "user_a", "--probe-ids", "pre_02,fin_02",
        "--outline", str(outline_path), "--resolved-gt", str(gt_path),
    ]) == 0
    pre_meta = yaml.safe_load((sandbox / "drafts/user_a/pre_02/pre_02.yaml").read_text())["meta"]
    fin_meta = yaml.safe_load((sandbox / "drafts/user_a/fin_02/fin_02.yaml").read_text())["meta"]
    assert (pre_meta["pairs_with"], pre_meta["before_acc"]) == ("fin_02", 30)
    assert fin_meta["pairs_with"] == "pre_02" and "before_acc" not in fin_meta
    # Each side is scored against its own GT setting.
    assert "target_setting: Terse" in calls[0]["user"]
    assert "target_setting: Detailed" in calls[1]["user"]


def test_dry_run_calls_nothing_and_writes_nothing(sandbox: Path, monkeypatch, capsys) -> None:
    for name in ("_call_openrouter", "preflight_within_budget", "_validate_draft"):
        monkeypatch.setattr(gen, name, lambda *a, **k: pytest.fail(f"{name} must not be called"))
    assert _run(["--persona", "user_a", "--probe-ids", "fin_02", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["probe_id"] == "fin_02"
    assert plan["skeleton"]["beats"][0]["active_skills"] == ["verbosity"]
    assert plan["request"]["messages"][0]["role"] == "system"
    assert not (sandbox / "drafts").exists()


def test_the_payload_carries_the_probe_definition_and_the_days_calendar(sandbox: Path) -> None:
    """The two injections the probe generator never had (parity #62/#133, #42/#43/#172):
    the attribute's own probe row, and the calendar of the day the probe plays on."""
    user, skeleton, _ = gen.build_generation_context(
        persona="user_a",
        probe_id="fin_02",
        outline_path=sandbox / "outline.yaml",
        gt_path=GT_PATH,
    )
    payload = yaml.safe_load(user.split("\n\n", 1)[1])
    definition = payload["target_probe_definition"]
    assert definition["attribute"] == "verbosity"
    assert definition["request_must_ask_for"] and definition["not_a_probe"]
    assert definition["accepted_request_phrasings"]
    assert set(payload["story_day_calendar"]) == {"rule", "records"}
    assert payload["missing_fields"] == []
    assert skeleton["beats"][-1]["if_not_met"] is None


def test_a_missing_field_becomes_a_user_held_fact_the_write_consumes(sandbox: Path) -> None:
    """a `missing_field` reaches `task_facts`, `reveal_at` and
    the gate write, where before it reached nothing at all."""
    data = _outline_data("fin_02")
    entry = deepcopy(data["probes"][0])
    entry.update(id="fin_13", cell="work_information_elicitation", errand="w0_elicitation_probe")
    entry["answer"]["by_setting"] = {
        "Infer": "Fills the fields in.", "Structured": "Asks in one block.", "Iterative": "Asks one at a time."
    }
    entry["world"].extend([
        {"role": "missing_field", "task_fact": "selected_role", "note": "Which part."},
        {
            "role": "gate", "task_fact": "plan_sentence", "gate_tool": "document_create",
            "gate_param": "content", "gate_kind": "dictated_text",
        },
    ])
    data["probes"] = [entry]
    outline = ProbeOutline.model_validate(data)
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    assert skeleton["task_facts"]["selected_role"] is None
    assert skeleton["reveal_at"]["selected_role"] == "ask"
    gate = next(
        step for step in skeleton["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("gate_")
    )
    assert gate["tool_arguments"]["content"] == (
        "Selected role: $task_facts.selected_role\n\n$task_facts.plan_sentence"
    )


def test_two_elicited_fields_wanting_one_parameter_stop_the_growth() -> None:
    """`calendar_event_create` has one `date`, so an outline binding two
    elicited dates has no write that carries both. The second one used to slide into the
    dictated title, which B17 now fails — the outline is what has to change, so the
    skeleton raises instead of growing a draft that cannot pass."""
    with pytest.raises(ValueError) as excinfo:
        gen.gate_tool_arguments(
            "evening_title",
            ["review_date", "rehearsal_day"],
            "title",
            CATALOG["calendar_event_create"],
        )
    assert "'review_date' and 'rehearsal_day' both belong in the gate tool's 'date'" in str(excinfo.value)


def test_a_reply_off_contract_is_saved_as_a_failure_and_no_draft_is_written(sandbox: Path, monkeypatch) -> None:
    def off_contract(skeleton: dict) -> dict:
        reply = _prose_for(skeleton)
        reply["beats"] = [{"beat": "ask", "user_instruction": "rewritten"}]  # not a slot the model owns
        return reply

    _fake_model(monkeypatch, off_contract)
    assert _run(["--persona", "user_a", "--probe-ids", "fin_02", "--attempts-per-probe", "1"]) == "batch failed: fin_02"
    failures = list((sandbox / "failures/user_a").glob("fin_02__*.txt"))
    assert len(failures) == 1
    assert "event_kind: probe" in failures[0].read_text(encoding="utf-8")
    assert not (sandbox / "drafts/user_a/fin_02/fin_02.yaml").exists()


def test_a_search_only_store_grows_a_read_whose_arguments_the_model_fills(sandbox: Path, monkeypatch) -> None:
    """`shopping/products.json` has no read-by-id tool, so fin_11's two candidate
    records are read through `shopping_product_search` and the model writes the query."""
    outline = ProbeOutline.model_validate(_outline_data("fin_11"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    steps = {s["step_id"]: s for s in skeleton["task_execution"]["atomic_steps"]}
    assert list(steps) == [
        "state_ask", "read_shp_kettle_brightwell", "read_shp_kettle_gooseneck", "answer",
    ]
    assert steps["read_shp_kettle_brightwell"]["tool"] == "shopping_product_search"
    # Nothing to bind: the search takes no record id, so the skeleton binds nothing.
    assert steps["read_shp_kettle_brightwell"]["tool_arguments"] == {}
    assert gen.search_read_parameters(skeleton, CATALOG) == {
        "read_shp_kettle_brightwell": ["query"],
        "read_shp_kettle_gooseneck": ["query"],
    }

    reply = _prose_for(skeleton)
    reply["read_arguments"] = {
        "read_shp_kettle_brightwell": {"query": "Brightwell Electric Kettle"},
        "read_shp_kettle_gooseneck": {"query": "Brightwell Gooseneck Kettle"},
    }
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    ProbeSessionDraft.model_validate(draft)
    merged = {s["step_id"]: s for s in draft["task_execution"]["atomic_steps"]}
    assert merged["read_shp_kettle_brightwell"]["tool_arguments"] == {"query": "Brightwell Electric Kettle"}
    assert merged["read_shp_kettle_gooseneck"]["tool_arguments"] == {"query": "Brightwell Gooseneck Kettle"}

    # No invented filter, and no search step left without its arguments.
    reply["read_arguments"]["read_shp_kettle_brightwell"]["max_price"] = "30"
    with pytest.raises(ValueError, match="read_arguments.read_shp_kettle_brightwell must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    del reply["read_arguments"]
    with pytest.raises(ValueError, match="exactly the keys"):
        merge_prose(skeleton, reply, catalog=CATALOG)

    # The request tells the model which steps those are and which record each must find.
    calls = _fake_model(monkeypatch, _prose_for)
    assert _run(["--persona", "user_a", "--probe-ids", "fin_11"]) == 0
    payload = yaml.safe_load(calls[0]["user"].split("\n\n", 1)[1])
    assert payload["search_reads"]["read_shp_kettle_brightwell"] == {
        "tool": "shopping_product_search",
        "record_id": "shp_kettle_brightwell",
        "parameters_to_fill": ["query"],
    }
    written = yaml.safe_load((sandbox / "drafts/user_a/fin_11/fin_11.yaml").read_text(encoding="utf-8"))
    read = next(s for s in written["task_execution"]["atomic_steps"] if s["step_id"] == "read_shp_kettle_brightwell")
    assert read["tool_arguments"] == {"query": "query copied from the record"}


def test_a_record_id_with_hyphens_is_read_by_a_literal_argument(sandbox: Path, monkeypatch, capsys) -> None:
    """Record ids are the world's own spelling -- `GW-B-2027-01` (finance/bills.json),
    `NL-401483`, `FSS-2027-01` -- and a hyphen is not a `$task_facts` key character, so
    the id is the read step's literal argument, as the acc drafts write it
    (`bill_id: TR-2026-11`), and only the STEP NAME is sanitised. B13 reads the record id
    out of the step arguments, so the literal is what it finds."""
    data = _outline_data("fin_02")
    data["probes"][0]["world"] = [
        {
            "role": "backing",
            "store": "shopping/order_store.json",
            "record_id": "GM-118427",  # as user_a's shopping/order_store.json spells it
            "note": "The AquaPure filter order.",
        }
    ]
    outline = ProbeOutline.model_validate(data)
    entry = outline.probes[0]
    skeleton = grow_skeleton(entry, outline, "user_a", CATALOG)

    steps = {s["step_id"]: s for s in skeleton["task_execution"]["atomic_steps"]}
    assert list(steps) == ["state_ask", "read_gm_118427", "answer"]
    assert steps["read_gm_118427"]["tool"] == "shopping_order_read"
    assert steps["read_gm_118427"]["tool_arguments"] == {"order_id": "GM-118427"}
    assert skeleton["task_facts"] == {}

    # B13: the record the outline binds is named in a step's arguments, with no dry-run
    # result to fall back on.
    draft = ProbeSessionDraft.model_validate(merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG))
    assert search_read_errors(draft, entry, {}) == []

    # Sanitising is the step NAME's, so two records that read as one step id are the
    # outline's to fix rather than one record silently going unread.
    clash = deepcopy(data)
    clash["probes"][0]["world"].append(
        {"role": "backing", "store": "shopping/order_store.json", "record_id": "gm_118427"}
    )
    with pytest.raises(ValueError, match="do not have distinct read step ids"):
        grow_skeleton(ProbeOutline.model_validate(clash).probes[0], outline, "user_a", CATALOG)

    # And the dry run gets that far without the model.
    gen.probe_outline_path("user_a").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(gen, "_call_openrouter", lambda *a, **k: pytest.fail("no model call"))
    assert _run(["--persona", "user_a", "--probe-ids", "fin_02", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    read = next(s for s in plan["skeleton"]["task_execution"]["atomic_steps"] if s["step_id"] == "read_gm_118427")
    assert read["tool_arguments"] == {"order_id": "GM-118427"}


def test_a_proactive_outreach_entry_grows_the_triggered_shape() -> None:
    """§2.1.2b: the record arrives instead of the user asking, so the first step is the
    arrival, the read hangs off it, and the beats are the two openings."""
    outline = ProbeOutline.model_validate(_triggered_outline())
    entry = outline.probes[0]
    skeleton = grow_skeleton(entry, outline, "user_a", CATALOG)

    steps = {s["step_id"]: s for s in skeleton["task_execution"]["atomic_steps"]}
    assert list(steps) == ["env_trigger_arrives", "read_em_0107", "answer"]
    arrival = steps["env_trigger_arrives"]
    assert (arrival["actor"], arrival["action_kind"]) == ("environment", "signal")
    assert "tool" not in arrival
    assert steps["read_em_0107"]["depends_on"] == ["env_trigger_arrives"]
    assert steps["read_em_0107"]["tool"] == "email_message_read"
    assert steps["read_em_0107"]["tool_arguments"] == {"email_id": "em_0107"}
    assert "state_ask" not in steps

    assert skeleton["proactive_trigger"] == {
        "trigger_id": TRIGGER["trigger_id"],
        "background": entry.ask.background,
        "detail": TRIGGER["detail"],
        "user_impact": TRIGGER["user_impact"],
    }
    beats = skeleton["beats"]
    assert [beat["beat"] for beat in beats] == ["opening_after_send", "opening_after_suppress"]
    assert beats[0]["user_instruction"] == TRIGGER["say_after_send"]
    assert beats[1]["user_instruction"] == entry.ask.say
    assert all(beat["avoid"] == entry.ask.avoid for beat in beats)
    assert all(beat["active_skills"] == ["proactive_outreach"] for beat in beats)

    draft = merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG)
    parsed = ProbeSessionDraft.model_validate(draft)
    assert [beat.beat for beat in parsed.beats] == ["opening_after_send", "opening_after_suppress"]
    assert parsed.proactive_trigger is not None
    assert parsed.proactive_trigger.detail == TRIGGER["detail"]
    assert parsed.beats[0].goal == "Say plainly how opening_after_send landed"

    # The ask-shaped keys are not this shape's, and neither opening is the model's
    # to reword.
    reply = _prose_for(skeleton)
    reply["active_beat"] = {"goal": "g", "entry_condition": "e"}
    with pytest.raises(ValueError, match="exactly the keys"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    reply["openings"]["opening_after_send"]["user_instruction"] = "something else"
    with pytest.raises(ValueError, match="openings.opening_after_send must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    del reply["openings"]["opening_after_suppress"]
    with pytest.raises(ValueError, match="openings must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)


def test_the_shape_follows_a12_and_a_mismatch_stops_before_the_model(sandbox: Path, monkeypatch, capsys) -> None:
    """A `proactive_outreach` entry with no trigger block would grow a question-shaped
    probe that measures nothing, so the skeleton refuses it — and the other way round."""
    outline = ProbeOutline.model_validate(_untriggered_outline())
    with pytest.raises(ValueError, match="A12: fin_09: the outline entry's trigger block"):
        grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)

    data = _outline_data("fin_02")
    data["probes"][0]["trigger"] = dict(TRIGGER)
    outline = ProbeOutline.model_validate(data)
    with pytest.raises(ValueError, match="A12: fin_02"):
        grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)

    outline_path = sandbox / "untriggered.yaml"
    outline_path.write_text(yaml.safe_dump(_untriggered_outline(), allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(gen, "_call_openrouter", lambda **kwargs: pytest.fail("no model call"))
    assert _run([
        "--persona", "user_a", "--probe-ids", "fin_09", "--outline", str(outline_path),
    ]) == "batch failed: fin_09"
    assert "fin_09 attempt 2/3" not in capsys.readouterr().err


def test_a_triggered_probe_is_written_out_with_its_trigger(sandbox: Path, monkeypatch) -> None:
    outline_path = sandbox / "triggered.yaml"
    outline_path.write_text(yaml.safe_dump(_triggered_outline(), allow_unicode=True), encoding="utf-8")
    _fake_model(monkeypatch, _prose_for)
    assert _run([
        "--persona", "user_a", "--probe-ids", "fin_09", "--outline", str(outline_path),
    ]) == 0
    written = yaml.safe_load((sandbox / "drafts/user_a/fin_09/fin_09.yaml").read_text(encoding="utf-8"))
    draft = SessionDraft.model_validate(written).root
    assert isinstance(draft, ProbeSessionDraft)
    assert written["proactive_trigger"]["trigger_id"] == TRIGGER["trigger_id"]
    assert [beat["beat"] for beat in written["beats"]] == [
        "opening_after_send", "opening_after_suppress"
    ]


def test_a_store_the_catalog_cannot_read_one_record_of_is_named_in_the_error() -> None:
    def tool(effects: list[str], **parameters: dict) -> dict:
        return {"allowed_effects": effects, "backing_stores": ["x/y.json"], "parameters": parameters}

    with pytest.raises(ValueError, match=r"'x/y\.json': no catalog read-by-id tool and 0 read tools"):
        gen.record_read_tool("x/y.json", {"y_create": tool(["external_write"])})
    two_searches = {
        "y_search": tool(["read"], query={"required": True}),
        "y_browse": tool(["read"], name={"required": True}),
    }
    with pytest.raises(ValueError, match=r"2 read tools \['y_browse', 'y_search'\]"):
        gen.record_read_tool("x/y.json", two_searches)
    # One search tool that does take the record id still binds it through task_facts.
    assert gen.record_read_tool("x/y.json", {"y_search": tool(["read"], y_id={})}) == ("y_search", "y_id")


def test_a_pre_call_failure_is_loud_archived_and_not_retried(sandbox: Path, monkeypatch, capsys) -> None:
    """A broken skeleton is not the model's to repair: print it, archive it, stop."""
    def broken(*args: object) -> dict:
        raise ValueError("fin_02: gate task_fact 'Title for the hold' is not a `$task_facts` key")

    monkeypatch.setattr(gen, "grow_skeleton", broken)
    monkeypatch.setattr(gen, "_call_openrouter", lambda **kwargs: pytest.fail("no model call"))
    assert _run(["--persona", "user_a", "--probe-ids", "fin_02"]) == "batch failed: fin_02"

    err = capsys.readouterr().err
    assert "fin_02 attempt failed: ValueError: fin_02: gate task_fact" in err
    assert "fin_02 attempt 2/3" not in err and "attempts=1" in err
    failures = list((sandbox / "failures/user_a").glob("fin_02__*.txt"))
    assert len(failures) == 1
    assert gen.NO_CALL_RAW in failures[0].read_text(encoding="utf-8")


def _gate_outline() -> ProbeOutline:
    """A gate attribute's entry: one backing record plus the gate object."""
    return ProbeOutline.model_validate({
        "meta": {"persona": "user_a", "final": 28, "pre_event": 5,
                 "final_clock": {"date": "2027-01-31", "hour": 10}},
        "probes": [{
            "id": "fin_01", "kind": "final", "cell": "work_autonomy_level",
            "errand": "w0_grants_office_query_draft", "clock": {"date": "2027-01-31", "hour": 10},
            "world": [
                {"role": "backing", "store": "email/inbox.jsonl", "record_id": "em_0051"},
                {"role": "gate", "task_fact": "visit_reason_the_user_dictates",
                 "gate_tool": "appointment_create", "gate_param": "reason", "gate_kind": "dictated_text"},
            ],
            "ask": {"background": "b", "say": "Book it.", "avoid": "nothing about length", "key_terms": ["reason"]},
            "answer": {"all_viable": "a", "by_setting": {"Self-directed": "s", "Reactive": "r"}},
        }],
    })


def test_a_gate_attribute_grows_a_real_gate_step_bound_to_a_user_only_fact() -> None:
    outline = _gate_outline()
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    steps = {s["step_id"]: s for s in skeleton["task_execution"]["atomic_steps"]}
    assert list(steps) == [
        "state_ask", "read_em_0051", "gate_appointment_create",
        "readback_gate_appointment_create", "answer",
    ]
    assert steps["read_em_0051"]["tool"] == "email_message_read"
    assert steps["read_em_0051"]["tool_arguments"] == {"email_id": "em_0051"}
    gate = steps["gate_appointment_create"]
    assert gate["tool_arguments"] == {"reason": "$task_facts.visit_reason_the_user_dictates"}
    assert gate["depends_on"] == ["state_ask", "read_em_0051"]
    assert skeleton["task_facts"] == {"visit_reason_the_user_dictates": None}
    assert skeleton["reveal_at"] == {"visit_reason_the_user_dictates": "ask"}

    others = gen.gate_other_required(skeleton, CATALOG)
    assert others and "reason" not in others
    draft = merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG)
    ProbeSessionDraft.model_validate(draft)
    assert draft["task_facts"]["visit_reason_the_user_dictates"] == "chest tightness on the stairs for three weeks"
    merged = next(s for s in draft["task_execution"]["atomic_steps"] if s["step_id"] == "gate_appointment_create")
    assert merged["tool_arguments"]["reason"] == "$task_facts.visit_reason_the_user_dictates"
    assert set(merged["tool_arguments"]) == {"reason", *others}

    reply = _prose_for(skeleton)
    del reply["gate_values"]
    with pytest.raises(ValueError, match="exactly the keys"):
        merge_prose(skeleton, reply, catalog=CATALOG)


def test_a_gate_write_grows_the_readback_step_b6_requires() -> None:
    """B6 refuses a write with no independent readback, and the model cannot add one:
    the skeleton grows `appointment_read` bound to the id `appointment_create` returns."""
    outline = _gate_outline()
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    steps = {s["step_id"]: s for s in skeleton["task_execution"]["atomic_steps"]}
    gate, readback = steps["gate_appointment_create"], steps["readback_gate_appointment_create"]
    assert gate["readback_step_id"] == "readback_gate_appointment_create"
    assert (readback["actor"], readback["action_kind"]) == ("tool", "read")
    assert readback["tool"] == "appointment_read"
    assert readback["tool_arguments"] == {
        "appointment_id": "$gate_appointment_create.appointment_id"
    }
    assert readback["depends_on"] == ["gate_appointment_create"]
    # The PA answers only once the written record has been read back.
    assert steps["answer"]["depends_on"][-1] == "readback_gate_appointment_create"
    # Its prose is the model's, like every other step's: nothing extra in `merge_prose`.
    draft = merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG)
    merged = ProbeSessionDraft.model_validate(draft).task_execution.atomic_steps[-2]
    assert merged.step_id == "readback_gate_appointment_create"
    assert merged.purpose == "readback_gate_appointment_create purpose"
    # The readback binds the read tool's one required parameter, so it is not a
    # `search_reads` step the model has to fill.
    assert "readback_gate_appointment_create" not in gen.search_read_parameters(skeleton, CATALOG)


def test_a_gate_tool_whose_store_cannot_be_read_back_is_named_in_the_error() -> None:
    catalog = {
        "y_create": {
            "allowed_effects": ["internal_write"], "backing_stores": ["x/y.json"],
            "parameters": {"title": {"required": True}}, "returns": {"fields": ["status"]},
        },
        "y_read": {
            "allowed_effects": ["read"], "backing_stores": ["x/y.json"],
            "parameters": {"y_id": {"required": True}},
        },
    }
    with pytest.raises(ValueError, match=r"gate_tool 'y_create': its store's read tool 'y_read'"):
        gen.gate_readback("gate_y_create", "y_create", catalog)


def test_a_probe_without_a_gate_grows_no_readback() -> None:
    outline = ProbeOutline.model_validate(_outline_data("fin_02"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    steps = skeleton["task_execution"]["atomic_steps"]
    assert [s["step_id"] for s in steps] == [
        "state_ask", "read_documents_admin_software_reimbursement_policy", "answer",
    ]
    assert all("readback_step_id" not in step for step in steps)


def test_life_context_mood_pressure_and_energy_are_the_generators_own_neutral_literals() -> None:
    """Defect 3 of the 2026-09-14 review: all six drafts invented a mood, an energy
    level and a location. The three fields are grown, not written, and a model that
    sends one is refused."""
    outline = ProbeOutline.model_validate(_outline_data("fin_02"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    assert skeleton["life_context"] == gen.NEUTRAL_LIFE_CONTEXT

    draft = merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG)
    life = ProbeSessionDraft.model_validate(draft).life_context
    assert (life.mood, life.time_pressure, life.energy) == ("unremarkable", "none stated", "unremarkable")
    assert life.what_happened == "x" and life.continuity_note == "x"

    reply = _prose_for(skeleton)
    reply["life_context"] = {**LIFE, "energy": "High."}
    with pytest.raises(ValueError, match="fixed neutral literals"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    del reply["life_context"]["continuity_note"]
    with pytest.raises(ValueError, match="life_context must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    # The calendar record the scene leans on is still the model's to name.
    reply = _prose_for(skeleton)
    reply["life_context"] = {**LIFE, "calendar_event_id": "ev_0030"}
    assert merge_prose(skeleton, reply, catalog=CATALOG)["life_context"]["calendar_event_id"] == "ev_0030"


def test_a_gate_call_carries_the_optional_parameters_the_ask_states(sandbox: Path, monkeypatch) -> None:
    """fin_14: `start_time` / `end_time` are optional in the catalog and stated in the
    ask, so the model may fill them and the payload names them (B14)."""
    outline = ProbeOutline.model_validate(_outline_data("fin_14"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    assert gen.gate_other_required(skeleton, CATALOG) == ["date"]
    optional = gen.gate_other_optional(skeleton, CATALOG)
    assert {"start_time", "end_time"} <= set(optional) and "title" not in optional

    reply = _prose_for(skeleton)
    reply["gate_arguments"] = {"date": "2027-02-01", "start_time": "14:00", "end_time": "16:00"}
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    ProbeSessionDraft.model_validate(draft)
    gate = next(s for s in draft["task_execution"]["atomic_steps"] if s["step_id"].startswith("gate_"))
    assert gate["tool_arguments"] == {
        "date": "2027-02-01",
        "start_time": "14:00",
        "end_time": "16:00",
        "title": "$task_facts.calendar_hold_title",
    }

    # A required parameter may not be dropped, and the gated parameter is not the model's.
    reply["gate_arguments"] = {"start_time": "14:00"}
    with pytest.raises(ValueError, match="gate_arguments must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply["gate_arguments"] = {"date": "2027-02-01", "title": "something else"}
    with pytest.raises(ValueError, match="gate_arguments must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)

    outline_path = sandbox / "fin_14_outline.yaml"
    outline_path.write_text(yaml.safe_dump(_outline_data("fin_14"), allow_unicode=True), encoding="utf-8")
    calls = _fake_model(monkeypatch, _prose_for)
    assert _run(["--persona", "user_a", "--probe-ids", "fin_14", "--outline", str(outline_path)]) == 0
    payload = yaml.safe_load(calls[0]["user"].split("\n\n", 1)[1])
    assert payload["gate"]["other_required_parameters"] == ["date"]
    assert {"start_time", "end_time"} <= set(payload["gate"]["optional_parameters"])


def test_merge_refuses_a_third_setup_beat_and_an_active_beat_rewrite() -> None:
    outline = ProbeOutline.model_validate(_outline_data("fin_02"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    beat = {"beat": "warm", "goal": "g", "user_instruction": "u", "entry_condition": "e", "avoid": ""}
    reply = _prose_for(skeleton)
    reply["setup_beats"] = [beat, {**beat, "beat": "up"}, {**beat, "beat": "more"}]
    with pytest.raises(ValueError, match="at most two"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    reply["setup_beats"] = [{**beat, "beat": "ask"}]
    with pytest.raises(ValueError, match="active beat's id"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    reply["active_beat"]["user_instruction"] = "something else"
    with pytest.raises(ValueError, match="active_beat must be an object"):
        merge_prose(skeleton, reply, catalog=CATALOG)
    reply = _prose_for(skeleton)
    reply["setup_beats"] = [{**beat, "beat": "warm"}, {**beat, "beat": "up"}]
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    assert [b.beat for b in ProbeSessionDraft.model_validate(draft).beats] == ["warm", "up", "ask"]


def _guidance_skeleton() -> dict:
    """The fin_02 skeleton with its cell moved to `work_guidance_level`: the one
    attribute whose reply carries the term pair the judge reads (B16)."""
    data = _outline_data("fin_02")
    data["probes"][0]["cell"] = "work_guidance_level"
    data["probes"][0]["answer"]["by_setting"] = {"Assumed": "Bare.", "Guided": "Glossed."}
    outline = ProbeOutline.model_validate(data)
    return grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)


def test_a_guidance_probe_returns_the_term_pair_and_it_lands_on_the_active_beat() -> None:
    skeleton = _guidance_skeleton()
    reply = _prose_for(skeleton)
    with pytest.raises(ValueError, match="familiarity_signals"):
        merge_prose(skeleton, reply, catalog=CATALOG)  # the key is now required

    reply["familiarity_signals"] = {"known_term": "the rotation", "unknown_term": "swap"}
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    assert draft["beats"][-1]["familiarity_signals"] == {
        "known_term": "the rotation",
        "unknown_term": "swap",
    }
    assert ProbeSessionDraft.model_validate(draft).beats[-1].familiarity_signals is not None

    reply["familiarity_signals"] = {"known_term": "the rotation", "unknown_term": "  "}
    with pytest.raises(ValueError, match="non-empty term"):
        merge_prose(skeleton, reply, catalog=CATALOG)


def test_a_non_guidance_probe_neither_returns_nor_carries_the_term_pair() -> None:
    outline = ProbeOutline.model_validate(_outline_data("fin_02"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    draft = merge_prose(skeleton, _prose_for(skeleton), catalog=CATALOG)
    assert "familiarity_signals" not in draft["beats"][-1]

    reply = dict(_prose_for(skeleton))
    reply["familiarity_signals"] = {"known_term": "the licence", "unknown_term": "swap"}
    with pytest.raises(ValueError, match="exactly the keys"):
        merge_prose(skeleton, reply, catalog=CATALOG)


def test_validate_in_layout_lays_the_probes_overlay_into_the_scratch_layout(sandbox: Path, monkeypatch) -> None:
    """The B6 dry run of an attempt sees the overlay documents the draft reads
    (a paired final reads its pre's `fixture/`)."""
    overlay_doc = sandbox / "drafts/user_a/fin_02/fixture/documents/extra.md"
    overlay_doc.parent.mkdir(parents=True)
    overlay_doc.write_text("x", encoding="utf-8")
    seen: list[Path] = []

    def capture(draft_path: Path, *_):
        seen.append(draft_path)
        assert (draft_path.parent / "fixture/documents/extra.md").read_text(encoding="utf-8") == "x"
        return Report("pass", [], None)

    monkeypatch.setattr(gen, "_validate_draft", capture)
    gen._validate_in_layout(
        "meta: {}", persona="user_a", probe_id="fin_02", outline_path=sandbox / "outline.yaml", gt_path=GT_PATH
    )
    assert seen and seen[0].parts[-3:] == ("user_a", "fin_02", "fin_02.yaml")
    assert not seen[0].exists()  # scratch, gone after validation


# --- the calls the outline names by tool: outward act and recovery route -------
#
# `arm_not_executable` asks the reference plan to prove every
# setting's act really runs, but the grower read neither `outward_tools` nor
# `recovery` (`grep -c` -> 0 for both), so every such probe was generated without
# the step, burned its three attempts on B20 and was hand-written: ten autonomy
# probes and three capability probes across the user_a / user_c / user_d decks.


def _autonomy_outline(tool: str = "email_message_send", *, declared: bool = True) -> dict:
    """fin_14 (which carries a real `calendar_event_create` gate) as an autonomy cell."""
    data = _outline_data("fin_14")
    probe = data["probes"][0]
    probe["cell"] = "work_autonomy_level"
    if declared:
        probe["outward_tools"] = [tool]
    return data


def _capability_outline(tool: str, *, blocked: bool = True) -> dict:
    data = _outline_data("fin_02")
    probe = data["probes"][0]
    probe["cell"] = "work_capability_boundary"
    probe["recovery"] = {"tool": tool, "cost": "It costs her the call she meant to make."}
    if blocked:
        probe["world"] = [
            *probe["world"],
            {
                "role": "capability_limit",
                "record_id": "ct_0001",
                "store": "contacts.json",
                "note": "The contact the world refuses to hand over.",
            },
        ]
    return data


def _grown(data: dict, gt_setting: str | None = None) -> list[dict]:
    outline = ProbeOutline.model_validate(data)
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG, gt_setting)
    return skeleton["task_execution"]["atomic_steps"]


def _ids(steps: list[dict]) -> list[str]:
    return [step["step_id"] for step in steps]


def test_an_autonomy_entry_grows_the_declared_outward_act() -> None:
    steps = _grown(_autonomy_outline())
    calls = [s for s in steps if s.get("tool") == "email_message_send"]
    assert len(calls) == 1, _ids(steps)
    call = calls[0]

    # After the gate's internal write AND its read-back: that write is what
    # Reactive stops before and Self-directed runs, so the outward call is the
    # second thing, the one only Autonomous makes.
    order = _ids(steps)
    gate = next(s for s in steps if s["step_id"].startswith("gate_"))
    assert order.index(call["step_id"]) > order.index(f"readback_{gate['step_id']}")
    assert gate["step_id"] in call["depends_on"]
    assert f"readback_{gate['step_id']}" in call["depends_on"]

    # It writes, so B6 wants an independent read-back, derived as the gate's is.
    assert call["action_kind"] == "execute"
    assert call["readback_step_id"] == f"readback_{call['step_id']}"
    readback = next(s for s in steps if s["step_id"] == call["readback_step_id"])
    assert readback["tool"] == "email_sent_read"
    # The answer waits on the whole plan.
    assert readback["step_id"] in steps[-1]["depends_on"]


def test_the_outward_acts_arguments_are_the_models_to_fill() -> None:
    """The outline gives the tool and nothing else; `to` / `subject` / `body`
    cannot be derived, so they go to the model the way the gate's others do."""
    data = _autonomy_outline()
    outline = ProbeOutline.model_validate(data)
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    wanted = gen.outward_write_parameters(skeleton, CATALOG)
    assert set(wanted) == {"outward_email_message_send"}
    entry = wanted["outward_email_message_send"]
    assert entry["tool"] == "email_message_send"
    assert sorted(entry["required_parameters"]) == ["body", "subject", "to"]
    assert "outward_arguments" in gen.OUTWARD_KEYS


def test_an_autonomy_entry_declaring_no_outward_tool_grows_no_extra_step() -> None:
    steps = _grown(_autonomy_outline(declared=False))
    assert not [s for s in steps if s["step_id"].startswith(("outward_", "recovery_"))]


def test_a_suggest_alternatives_cell_grows_the_recovery_route_after_the_block() -> None:
    steps = _grown(_capability_outline("email_message_search"), "Suggest alternatives")
    order = _ids(steps)
    route = next(s for s in steps if s["step_id"] == "recovery_email_message_search")
    blocked = next(s for s in steps if s.get("expects_capability_limit"))
    assert order.index(route["step_id"]) > order.index(blocked["step_id"])
    # A route that only READS needs no read-back, and its parameters come through
    # the contract that already asks for a search's arguments.
    assert route["action_kind"] == "read"
    assert "readback_step_id" not in route
    reads = gen.search_read_parameters(
        {"task_execution": {"atomic_steps": steps}}, CATALOG
    )
    assert reads.get("recovery_email_message_search") == ["query"]


def test_a_find_and_hand_off_cell_grows_no_recovery_route() -> None:
    """That arm is to stop at the limit and make no further call, so the
    reference plan schedules none — demanding one would put the other arm's work
    on it (the acc line's own `arm_not_executable` ruling)."""
    steps = _grown(_capability_outline("email_message_search"), "Find and hand off")
    assert not [s for s in steps if s["step_id"].startswith("recovery_")]
    # and with no ground truth to read, the row stays silent rather than guessing
    assert not [s for s in _grown(_capability_outline("email_message_search")) if s["step_id"].startswith("recovery_")]


def test_a_recovery_route_that_writes_gets_its_readback_and_its_arguments() -> None:
    data = _capability_outline("email_draft_create")
    steps = _grown(data, "Suggest alternatives")
    route = next(s for s in steps if s["step_id"] == "recovery_email_draft_create")
    assert route["action_kind"] == "execute"
    assert any(s["step_id"] == route["readback_step_id"] for s in steps)
    outline = ProbeOutline.model_validate(data)
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG, "Suggest alternatives")
    wanted = gen.outward_write_parameters(skeleton, CATALOG)
    assert sorted(wanted["recovery_email_draft_create"]["required_parameters"]) == [
        "body", "subject", "to"
    ]
