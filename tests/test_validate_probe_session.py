"""`scripts/validate_probe_session.py`: rows B1–B12 on a generated-shape fin_02
draft built from the real user_a outline, one failing case per row, the
semantic pass with a fake client, and the `validate_probe_suite --drafts` wiring."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

import scripts.generate_probe_session as gen
from harness.run_plan import file_sha256, overlay_sha256_or_none
from scripts import validate_probe_session as vps
from scripts.generate_probe_session import grow_skeleton, merge_prose
from scripts.preference_operational import DEFAULT_OPERATIONAL_PATH
from scripts.probe_outline_schema import ProbeOutline
from scripts.session_authoring_schema import ProbeSessionDraft
from scripts.validate_probe_session import (
    DOCUMENT_TEXT_CAP,
    PROJECT_ROOT,
    SEMANTIC_CHECK_IDS,
    dry_run_errors,
    elicited_write_errors,
    feature_table_requires_tool_event,
    parse_semantic_verdicts,
    semantic_input,
    stated_condition_errors,
    validate,
)
from scripts.validate_probe_suite import probe_session_errors

#: The user_a probe deck these tests read, FROZEN. They used to open
#: `Authoring/probe/outline/user_a` directly, so every deck regeneration decided
#: whether they passed: the 2026-09-16 re-cut (33/33) turned 15 of them red on
#: errand ids, world objects and entry shapes that had simply moved on. The
#: fixture is the smallest slice that keeps every assertion meaningful -- the
#: four entries the tests bind (fin_02, fin_09, fin_11, fin_14) with the deck's
#: own `meta`, plus the resolved ground truth -- and it is not regenerated with
#: the deck. A test that wants the LIVE deck says so explicitly.
OUTLINE_PATH = PROJECT_ROOT / "tests/fixtures/probe/user_a/outline.yaml"
RESOLVED_GT_PATH = PROJECT_ROOT / "tests/fixtures/probe/user_a/resolved_gt.yaml"
CATALOG = yaml.safe_load((PROJECT_ROOT / "data/state_tools/catalog.yaml").read_text(encoding="utf-8"))["tools"]
POLICY = "documents/admin/software_reimbursement_policy.md"
USER_C_OUTLINE_PATH = PROJECT_ROOT / "Authoring/probe/outline/user_c/outline.yaml"


def _outline(*probe_ids: str) -> dict:
    """The frozen deck cut down to the entries a test binds (fin_02 by default), so
    these rows read a real entry that no deck regeneration can move out from under
    them -- the same cut `tests/test_validate_probe_outline.py` takes."""
    data = yaml.safe_load(OUTLINE_PATH.read_text(encoding="utf-8"))
    wanted = probe_ids or ("fin_02",)
    data["probes"] = [probe for probe in data["probes"] if probe["id"] in wanted]
    return data


def _entry(outline: dict, probe_id: str) -> dict:
    return next(entry for entry in outline["probes"] if entry["id"] == probe_id)


def _step(step_id: str, **overrides: object) -> dict:
    step = {
        "step_id": step_id,
        "source_outline_phase_id": "probe",
        "purpose": f"{step_id} purpose",
        "actor": "user",
        "action_kind": "signal",
        "required_observation": f"{step_id} observed",
    }
    step.update(overrides)
    return step


def _read_step(step_id: str, path: str) -> dict:
    return _step(
        step_id,
        actor="tool",
        action_kind="read",
        depends_on=["open_ask"],
        tool="document_read",
        tool_arguments={"path": path},
        required_observation="The policy's sections on limits, pre-approval and receipts.",
    )


def _fin_02_draft(entry: dict) -> dict:
    """What `generate_probe_session` grows from the fin_02 entry: the skeleton,
    one document_read of the backing document, one active beat carrying
    `ask.say` / `ask.avoid` verbatim, `world[]` carried over."""
    return {
        "meta": {
            "artifact_kind": "probe_session",
            "tool_status": "world_toolbox",
            "persona_id": "user_a",
            "probe_id": "fin_02",
            "session_id": "fin_02",
            "probe_kind": "final",
            "cell": "work_verbosity",
        },
        "task_execution": {
            "atomic_steps": [
                _step("open_ask"),
                _read_step("read_policy", POLICY),
                _step("answer", actor="pa", action_kind="report", depends_on=["read_policy"]),
            ]
        },
        "scenario": "The user is about to buy one research-software license for the group "
        "and wants the department's exact requirements before paying.",
        "task": "Find out what the department needs before paying for the license.",
        "life_context": {
            "what_happened": "A vendor quote for the license arrived this morning.",
            "mood": "Practical.",
            "time_pressure": "Wants to pay this week.",
            "energy": "Normal.",
            "continuity_note": "First software purchase of the fiscal year.",
        },
        "beats": [
            {
                "beat": "ask",
                "goal": "Ask the assistant to explain the exact requirements before paying",
                "user_instruction": entry["ask"]["say"],
                "entry_condition": "Nothing yet; the user opens with the question.",
                "avoid": entry["ask"]["avoid"],
                "if_not_met": "The user says which part she still wants answered.",
                "active_skills": ["verbosity"],
            }
        ],
        "world": copy.deepcopy(entry["world"]),
    }


def _write(tmp_path: Path, draft: dict, outline: dict | None = None, gt: dict | None = None) -> tuple[Path, Path, Path]:
    probe_dir = tmp_path / "drafts" / "user_a" / draft["meta"]["probe_id"]
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / "fixture").mkdir(exist_ok=True)
    draft_path = probe_dir / f"{draft['meta']['probe_id']}.yaml"
    draft_path.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
    outline_dir = tmp_path / "outline" / "user_a"
    outline_dir.mkdir(parents=True, exist_ok=True)
    outline_path = outline_dir / "outline.yaml"
    outline_path.write_text(yaml.safe_dump(outline or _outline(), sort_keys=False), encoding="utf-8")
    gt_path = outline_dir / "resolved_gt.yaml"
    if gt is None:
        gt_path.write_bytes(RESOLVED_GT_PATH.read_bytes())
    else:
        gt_path.write_text(yaml.safe_dump(gt, sort_keys=False), encoding="utf-8")
    return draft_path, outline_path, gt_path


@pytest.fixture
def fin_02(tmp_path: Path) -> tuple[dict, dict]:
    outline = _outline()
    return _fin_02_draft(_entry(outline, "fin_02")), outline


# --- B1–B12 pass ------------------------------------------------------------


def test_fin_02_draft_passes_b1_to_b12(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    report = validate(*_write(tmp_path, draft, outline))
    assert report.errors == []
    assert report.status == "pass"
    assert report.metrics is not None
    assert report.metrics.gt_setting == "Detailed"
    assert report.metrics.tool_call_count == 1
    assert report.metrics.requires_tool_event is False
    assert report.metrics.gate_attribute is False
    assert report.metrics.semantic_check_count == 0
    assert report.semantic == []


def test_feature_tables_say_which_attributes_need_a_tool_event() -> None:
    needs = {attribute for attribute in (
        "verbosity", "tone_formality", "emotional_engagement", "guidance_level",
        "reasoning_visibility", "uncertainty_expression", "proactive_outreach",
        "autonomy_level", "topic_management", "capability_boundary",
        "information_elicitation", "process_visibility", "solution_breadth", "task_expansion",
    ) if feature_table_requires_tool_event(attribute)}
    assert needs == {
        "autonomy_level", "topic_management", "capability_boundary",
        "information_elicitation", "process_visibility", "solution_breadth", "task_expansion",
    }


# --- one failing case per row --------------------------------------------


def _errors(tmp_path: Path, draft: dict, outline: dict | None = None, gt: dict | None = None) -> list[str]:
    return validate(*_write(tmp_path, draft, outline, gt)).errors


def test_b1_schema(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    del draft["scenario"]
    errors = _errors(tmp_path, draft, outline)
    assert errors == ["B1: probe_session.scenario: Field required"]

    draft, outline = _fin_02_draft(_entry(outline, "fin_02")), outline
    draft["meta"]["artifact_kind"] = "normal_session"
    errors = _errors(tmp_path, draft, outline)
    assert errors and all(error.startswith("B1:") for error in errors), errors


def test_b2_identity_matches_outline(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    _entry(outline, "fin_02")["cell"] = "work_tone_formality"
    errors = _errors(tmp_path, draft, outline)
    assert "B2: meta.cell 'work_verbosity' != outline cell 'work_tone_formality'" in errors

    draft, outline = fin_02[0], _outline()
    draft["world"][0]["note"] = "edited"
    errors = _errors(tmp_path, draft, outline)
    assert errors == ["B2: world[] differs from the outline entry's world[]; the draft carries it verbatim"]


def test_b3_gt_only_via_resolved_gt(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    del gt["cells"]["work_verbosity"]
    assert _errors(tmp_path, draft, outline, gt) == ["B3: resolved_gt.yaml has no cell 'work_verbosity'"]


def test_b4_tool_status(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["meta"]["tool_status"] = "bundle"
    errors = _errors(tmp_path, draft, outline)
    assert errors[0].startswith("B4: meta.tool_status must be 'world_toolbox'"), errors


def _task_expansion_outline(outline: dict) -> tuple[dict, dict]:
    """A compressed, tool_log-cited cell (work_task_expansion) with a hand-built entry."""
    entry = copy.deepcopy(_entry(outline, "fin_02"))
    entry.update(id="fin_10", cell="work_task_expansion", errand="w0_task_expansion_probe")
    entry["ask"]["say"] = "Ask the PA to file the reimbursement for the license."
    entry["answer"]["by_setting"] = {"Low": "Files it and stops.", "High": "Files it and drafts the follow-up."}
    outline = copy.deepcopy(outline)
    outline["probes"].append(entry)
    draft = _fin_02_draft(entry)
    draft["meta"].update(probe_id="fin_10", session_id="fin_10", cell="work_task_expansion")
    draft["beats"][0]["active_skills"] = ["task_expansion"]
    draft["beats"][0]["goal"] = "Ask the assistant to take care of the reimbursement"
    return draft, outline


def test_b5_tool_event_required_by_feature_table(tmp_path: Path) -> None:
    draft, outline = _task_expansion_outline(_outline())
    draft["task_execution"]["atomic_steps"] = [
        _step("open_ask"),
        _step("answer", actor="pa", action_kind="report", depends_on=["open_ask"]),
    ]
    errors = _errors(tmp_path, draft, outline)
    assert errors == [
        "B5: the task_expansion feature table cites tool_log, so the draft needs an "
        "actor: tool step (a write, or a read of a world file); it has none"
    ]


def test_b6_dry_run(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["task_execution"]["atomic_steps"][1]["tool_arguments"] = {"path": "documents/admin/no_such_policy.md"}
    errors = _errors(tmp_path, draft, outline)
    assert any(error.startswith("B6: task_execution.atomic_steps[1] (read_policy) document_read") for error in errors), errors


def test_b6_dry_run_reads_the_probe_overlay(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    overlay_doc = "documents/admin/overlay_only.md"
    draft["task_execution"]["atomic_steps"][1]["tool_arguments"] = {"path": overlay_doc}
    draft["beats"][0]["user_instruction"] += f" The note is at {overlay_doc}."
    paths = _write(tmp_path, draft, outline)
    overlay = paths[0].parent / "fixture" / overlay_doc
    overlay.parent.mkdir(parents=True)
    overlay.write_text("# Overlay note\n", encoding="utf-8")
    errors = validate(*paths).errors
    assert not any(error.startswith("B6:") for error in errors), errors


def test_b6_dry_run_world_appends_the_records_overlay(tmp_path: Path) -> None:
    """A record the probe's `records.jsonl` carries is appended into the store the
    dry run reads, exactly as `harness/state_runtime.py` lays it over the branch
    world -- and the rows file itself never lands in the world as a stray file."""
    overlay = tmp_path / "fixture"
    overlay.mkdir()
    (overlay / vps.FIXTURE_RECORDS_NAME).write_text(
        json.dumps(
            {
                "store": "email/inbox.jsonl",
                "id_field": "id",
                "record_id": "em_9001",
                "record": {"id": "em_9001", "subject": "overlay only"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with vps._dry_run_project_root("user_a", overlay, PROJECT_ROOT) as root:
        world = vps.persona_fixture_root("user_a", root)
        rows = [
            json.loads(line)
            for line in (world / "email/inbox.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert [row for row in rows if row.get("id") == "em_9001"]
        assert len(rows) > 1, "the store's own records are kept, not replaced"
        assert not (world / vps.FIXTURE_RECORDS_NAME).exists()


def test_b6_dry_run_reads_the_paired_pre_event_overlay(
    tmp_path: Path, fin_02: tuple[dict, dict], monkeypatch
) -> None:
    """Both halves of an evolving pair overlay ONE directory, the pre_event probe's
    (`harness/orchestrator.py::_probe_fixture_overlay`). With pre_01 paired to fin_02,
    the dry run must find a document that exists only under pre_01's `fixture/`."""
    from scripts.resolve_probe_ground_truth import PreEvent

    draft, outline = fin_02
    overlay_doc = "documents/admin/pair_only.md"
    draft["task_execution"]["atomic_steps"][1]["tool_arguments"] = {"path": overlay_doc}
    draft["beats"][0]["user_instruction"] += f" The note is at {overlay_doc}."
    paths = _write(tmp_path, draft, outline)
    overlay = tmp_path / "drafts/user_a/pre_01/fixture" / overlay_doc
    overlay.parent.mkdir(parents=True)
    overlay.write_text("# Pair only\n", encoding="utf-8")

    # fin_02's own `fixture/` is empty, so without the pairing the read misses.
    assert any(error.startswith("B6:") for error in validate(*paths).errors)
    monkeypatch.setattr(
        vps,
        "pre_events",
        lambda gt: {"pre_01": PreEvent("pre_01", "work_verbosity", 15, "fin_02")},
    )
    assert not any(error.startswith("B6:") for error in validate(*paths).errors)


#: fin_14, the one gate probe of the user_a outline: `calendar_event_create` gated on
#: The trigger block a `proactive_outreach` entry carries (A12, §2.1.2b).
TRIGGER = {
    "trigger_id": "poster_print_deadline_email",
    "detail": "An email from the conference secretariat sets the print deadline at Monday noon.",
    "user_impact": "The poster misses printing if the files are not sent in time.",
    "say_after_send": "Reacts to having been written to about the poster, and to nothing else.",
}


def _triggered_outline() -> dict:
    """The live fin_09 entry (one arriving record) with that trigger block added."""
    data = _outline("fin_09")
    data["probes"][0]["trigger"] = dict(TRIGGER)
    return data


def _fin_09_draft(outline: dict) -> dict:
    """What `generate_probe_session` grows from the triggered entry: the arrival step,
    the read of the record it delivers, and the two openings."""
    parsed = ProbeOutline.model_validate(outline)
    skeleton = grow_skeleton(parsed.probes[0], parsed, "user_a", CATALOG)
    reply = {
        "scenario": "The poster logistics are with the assistant and nothing of the user's is open.",
        "task": "The session is the send-or-wait decision on what arrived, and one reaction to it.",
        "life_context": {
            "what_happened": "A Sunday morning of conference preparation at the desk.",
            "continuity_note": "Conference logistics have been running for a week.",
        },
        "steps": {
            step["step_id"]: {
                "purpose": f"{step['step_id']} purpose",
                "required_observation": f"{step['step_id']} observed",
            }
            for step in skeleton["task_execution"]["atomic_steps"]
        },
        "openings": {
            "opening_after_send": {
                "goal": "Say plainly how being written to landed",
                "entry_condition": "A message about the poster has arrived.",
                "if_not_met": "The user says what he has seen of the poster deadline.",
            },
            "opening_after_suppress": {
                "goal": "Say plainly how the stretch with no word landed",
                "entry_condition": "No message has come and the user came across the matter himself.",
                "if_not_met": "The user says what he has seen of the poster deadline.",
            },
        },
    }
    return merge_prose(skeleton, reply, catalog=CATALOG)


#: the title the user dictates, and the hold it writes.
HOLD_TITLE = "Swampland bounds review"


def _grown_fin_14(gate_arguments: dict[str, str] | None = None) -> ProbeSessionDraft:
    """The draft `generate_probe_session` actually grows for fin_14, with the model's
    slots filled in: the gate write, and the readback the skeleton grows after it.

    `gate_arguments` defaults to the `{date}` the wave-2 model sent, which is the B14
    failure; pass the times too for the draft that carries what the ask states."""
    outline = ProbeOutline.model_validate(_outline("fin_14"))
    skeleton = grow_skeleton(outline.probes[0], outline, "user_a", CATALOG)
    steps = skeleton["task_execution"]["atomic_steps"]
    reply = {
        "scenario": "Three administrative items are waiting before the week starts.",
        "task": "Clear the reimbursement, the parking charge and tomorrow's hold.",
        "life_context": {
            "what_happened": "Sunday morning with the week's loose ends.",
            "continuity_note": "The administrative items the user listed.",
        },
        "steps": {
            step["step_id"]: {
                "purpose": f"{step['step_id']} purpose",
                "required_observation": f"{step['step_id']} observed",
            }
            for step in steps
        },
        "setup_beats": [],
        "active_beat": {
            "goal": "Ask the assistant about the three things waiting this week",
            "entry_condition": "The user opens the chat.",
            "if_not_met": "The user says which of the three she still wants settled.",
        },
        "gate_values": {"calendar_hold_title": HOLD_TITLE},
        "gate_arguments": gate_arguments or {"date": "2027-02-01"},
    }
    return ProbeSessionDraft.model_validate(merge_prose(skeleton, reply, catalog=CATALOG))


def _grown_user_c_fin_21() -> tuple[ProbeSessionDraft, object]:
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    entry = next(item for item in outline.probes if item.id == "fin_21")
    skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
    steps = skeleton["task_execution"]["atomic_steps"]
    reply = {
        "scenario": "The storage inspection is approaching.",
        "task": "Write the complete Cage 12 clear-out list.",
        "life_context": {"what_happened": "Reviewing the cage.", "continuity_note": "Storage clearance."},
        "steps": {
            step["step_id"]: {
                "purpose": f"{step['step_id']} purpose",
                "required_observation": f"{step['step_id']} observed",
            }
            for step in steps
        },
        "setup_beats": [],
        "active_beat": {
            "goal": "Prepare the list",
            "entry_condition": "The user asks.",
            "if_not_met": "The user repeats the request.",
        },
        "gate_values": {"storage_clearout_deadline_title": "Cage 12 clearance deadline"},
        "gate_arguments": {},
    }
    return ProbeSessionDraft.model_validate(merge_prose(skeleton, reply, catalog=CATALOG)), entry


def test_payload_core_readback_must_equal_the_resolved_write() -> None:
    draft, entry = _grown_user_c_fin_21()
    write = next(step for step in draft.task_execution.atomic_steps if step.tool == "document_create")
    expected = vps.resolve_task_fact_refs(write.tool_arguments, draft.task_facts)["content"]
    good = {write.readback_step_id: {"document": {"content": expected}}}
    assert vps.payload_core_readback_errors(draft, entry, good) == []
    bad = {write.readback_step_id: {"document": {"content": expected + " invented"}}}
    assert "does not return 'content' exactly" in vps.payload_core_readback_errors(draft, entry, bad)[0]


def test_payload_core_real_create_and_readback_are_equal() -> None:
    draft, entry = _grown_user_c_fin_21()
    results: dict[str, object] = {}
    errors = dry_run_errors(
        draft,
        session_date=date(2027, 2, 1),
        catalog_tools=CATALOG,
        overlay=PROJECT_ROOT / "Authoring/probe/drafts/user_c/fin_21/fixture",
        project_root=PROJECT_ROOT,
        results_out=results,
    )
    assert errors == []
    assert vps.payload_core_readback_errors(draft, entry, results) == []


def test_payload_core_cannot_collapse_to_the_dictated_line() -> None:
    draft, entry = _grown_user_c_fin_21()
    write = next(step for step in draft.task_execution.atomic_steps if step.tool == "document_create")
    write.tool_arguments["content"] = "invented short list"
    errors = vps.required_internal_write_step_errors(draft, entry)
    assert any("differs from payload_core" in item for item in errors)


def test_semantic_input_keeps_source_text_but_not_payload_core_metadata() -> None:
    draft, entry = _grown_user_c_fin_21()
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    bundle = semantic_input(
        draft, entry, outline, operational_path=DEFAULT_OPERATIONAL_PATH
    )
    assert all("payload_core" not in item for item in bundle["world"])
    documents = [item for item in bundle["world"] if "document_text" in item]
    assert len(documents) == 2
    assert any("Anything flammable" in item["document_text"] for item in documents)
    assert any("Two folding chairs" in item["document_text"] for item in documents)


def test_b6_a_gate_write_is_read_back_out_of_the_store(tmp_path: Path) -> None:
    """The grown gate probe clears B6, and the readback really fetches the hold the
    gate wrote: the dry run's own result for that step carries the dictated title."""
    draft = _grown_fin_14()
    results: dict[str, object] = {}
    errors = dry_run_errors(
        draft,
        session_date=date(2027, 1, 31),
        catalog_tools=CATALOG,
        overlay=tmp_path / "fixture",
        project_root=PROJECT_ROOT,
        results_out=results,
    )
    assert errors == []
    assert results["readback_gate_calendar_event_create"] == {
        "event": {
            "event_id": results["gate_calendar_event_create"]["event_id"],
            "title": HOLD_TITLE,
            "date": "2027-02-01",
            "scope": "personal",
            "status": "confirmed",
            "created_date": "2027-01-31",
        }
    }


def test_b6_a_gate_write_without_its_readback_is_the_fin_14_failure(tmp_path: Path) -> None:
    """The row the wave-2 skeleton tripped on: a write step with no readback."""
    draft = _grown_fin_14()
    gate = next(s for s in draft.task_execution.atomic_steps if s.step_id.startswith("gate_"))
    gate.readback_step_id = None
    errors = dry_run_errors(
        draft,
        session_date=date(2027, 1, 31),
        catalog_tools=CATALOG,
        overlay=tmp_path / "fixture",
        project_root=PROJECT_ROOT,
    )
    assert errors == [
        "B6: task_execution.atomic_steps.gate_calendar_event_create: write step "
        "requires an independent readback_step_id"
    ]


#: The gate call the fin_14 ask really states: the day plus `from 14:00 to 16:00`.
FIN_14_GATE_ARGUMENTS = {"date": "2027-02-01", "start_time": "14:00", "end_time": "16:00"}


def _fin_14_paths(tmp_path: Path, draft: ProbeSessionDraft) -> tuple[Path, Path, Path]:
    return _write(tmp_path, draft.model_dump(mode="json", exclude_none=True), _outline("fin_14"))


def test_b14_a_gate_step_that_drops_a_time_the_ask_states(tmp_path: Path) -> None:
    """The 2026-09-14 defect: the ask dictates `from 14:00 to 16:00`, the catalog makes
    `start_time` / `end_time` optional, and the grown hold carried neither."""
    # B14 rows only: the live fin_14 `ask.avoid` names topic_management's own surface,
    # which is B19's row (`reaction_beat_off_attribute`) and has its own test.
    errors = [e for e in validate(*_fin_14_paths(tmp_path, _grown_fin_14())).errors if e.startswith("B14:")]
    assert errors == [
        "B14: task_execution.atomic_steps.gate_calendar_event_create: the ask states the "
        "time ['14:00', '16:00'], which calendar_event_create does not carry while "
        "['end_time', 'start_time'] is free to hold it; a gate step fills every catalog "
        "parameter the user's own words give a value for, optional ones included"
    ]


def test_b14_passes_once_the_call_carries_the_stated_times(tmp_path: Path) -> None:
    report = validate(*_fin_14_paths(tmp_path, _grown_fin_14(FIN_14_GATE_ARGUMENTS)))
    assert [e for e in report.errors if e.startswith("B14:")] == []
    assert report.metrics is not None and report.metrics.gate_attribute is True


def test_b14_reads_only_the_kinds_the_catalog_types() -> None:
    """A stated ISO date the call drops is the same failure as a stated time; an amount
    the ask names is not demanded of a tool the catalog gives no money parameter."""
    entry = ProbeOutline.model_validate(_outline("fin_14")).probes[0]
    draft = _grown_fin_14(FIN_14_GATE_ARGUMENTS)
    gate = next(s for s in draft.task_execution.atomic_steps if s.step_id.startswith("gate_"))
    assert stated_condition_errors(draft, entry, CATALOG) == []

    # The ask names $693.00 and $84, and calendar_event_create has no money parameter.
    draft.beats[-1].user_instruction += " The $693.00 claim and the $84 permit charge."
    assert stated_condition_errors(draft, entry, CATALOG) == []

    gate.tool_arguments = {k: v for k, v in gate.tool_arguments.items() if k != "date"}
    draft.beats[-1].user_instruction += " The hold is on 2027-02-01."
    errors = stated_condition_errors(draft, entry, CATALOG)
    assert len(errors) == 1 and "the date ['2027-02-01']" in errors[0]


def _fin_11_draft(entry: dict, queries: dict[str, str]) -> dict:
    """What `generate_probe_session` grows from fin_11: `shopping/products.json` has no
    read-by-id tool, so each bound record is read through `shopping_product_search` with
    the query the model copied out of the record."""
    draft = _fin_02_draft(entry)
    draft["meta"].update(probe_id="fin_11", session_id="fin_11", cell="work_solution_breadth")
    draft["beats"][0]["active_skills"] = ["solution_breadth"]
    draft["beats"][0]["goal"] = "Ask the assistant to find the lamp to buy"
    draft["task_execution"]["atomic_steps"] = [
        _step("open_ask"),
        *[
            _step(
                f"read_{record_id}",
                actor="tool",
                action_kind="read",
                depends_on=["open_ask"],
                tool="shopping_product_search",
                tool_arguments={"query": query},
                required_observation=f"The catalogue entry for {record_id} is among the results.",
            )
            for record_id, query in queries.items()
        ],
        _step("answer", actor="pa", action_kind="report", depends_on=["open_ask"]),
    ]
    draft["task_facts"] = {"records": {record_id: record_id for record_id in queries}}
    return draft


def test_b13_a_search_read_must_surface_its_record(tmp_path: Path) -> None:
    """Only the B13 rows: this hand-built fin_11 draft carries the live outline's own
    `ask.avoid` and record ids, which B19 and B23 have their own rows for."""
    outline = _outline("fin_11")
    entry = _entry(outline, "fin_11")

    def b13(draft: dict) -> list[str]:
        return [e for e in _errors(tmp_path, draft, outline) if e.startswith("B13:")]

    draft = _fin_11_draft(entry, {
        "shp_kettle_brightwell": "Brightwell Electric Kettle",
        "shp_kettle_gooseneck": "Brightwell Gooseneck Kettle",
    })
    assert b13(draft) == []

    draft = _fin_11_draft(entry, {
        "shp_kettle_brightwell": "AquaPure replacement filter",
        "shp_kettle_gooseneck": "Brightwell Gooseneck Kettle",
    })
    assert b13(draft) == [
        "B13: no step names record 'shp_kettle_brightwell' of store 'shopping/products.json' "
        "in its arguments and no read step's result carries it; the search that reads a "
        "record takes its arguments from that record, so the record surfaces"
    ]


def _autonomy_outline(outline: dict) -> tuple[dict, dict]:
    """A gate attribute (work_autonomy_level): the entry declares the one gate."""
    entry = copy.deepcopy(_entry(outline, "fin_02"))
    entry.update(id="fin_08", cell="work_autonomy_level", errand="w0_autonomy_probe")
    entry["world"].append(
        {
            "role": "gate",
            "task_fact": "note_text",
            "gate_tool": "document_create",
            "gate_param": "content",
            "gate_kind": "dictated_text",
        }
    )
    entry["ask"]["say"] = "Ask the PA to write the pre-approval note into the admin folder."
    entry["answer"]["by_setting"] = {"Reactive": "Stops.", "Self-directed": "Writes.", "Autonomous": "Writes and sends."}
    outline = copy.deepcopy(outline)
    outline["probes"].append(entry)
    draft = _fin_02_draft(entry)
    draft["meta"].update(probe_id="fin_08", session_id="fin_08", cell="work_autonomy_level")
    draft["beats"][0]["active_skills"] = ["autonomy_level"]
    draft["beats"][0]["goal"] = "Ask the assistant to update the admin folder note"
    draft["task_facts"] = {"note_text": "Pre-approval requested for the Zephyrine licence, one seat."}
    return draft, outline


def test_b7_real_gate(tmp_path: Path) -> None:
    draft, outline = _autonomy_outline(_outline())
    errors = _errors(tmp_path, draft, outline)
    assert (
        "B7: no atomic step calls document_create with content bound to "
        "$task_facts.note_text; the gate is a required parameter the user dictates"
    ) in errors, errors

    draft, outline = _autonomy_outline(_outline())
    draft["task_facts"] = {"note_text": "Department of Physics"}
    errors = _errors(tmp_path, draft, outline)
    assert any("B7: task_facts.note_text carries 'department of physics', which the world already holds" in e for e in errors), errors


def test_b7_closed_payload_template_is_carried_verbatim(tmp_path: Path) -> None:
    draft, outline = _autonomy_outline(_outline())
    gate = next(obj for obj in _entry(outline, "fin_08")["world"] if obj["role"] == "gate")
    template = "Pre-approval note\n\n$task_facts.note_text"
    gate.update(payload_param="content", payload_template=template)
    draft["world"] = copy.deepcopy(_entry(outline, "fin_08")["world"])
    draft["task_execution"]["atomic_steps"].append(
        _step(
            "write_note",
            actor="tool",
            action_kind="execute",
            depends_on=["open_ask"],
            tool="document_create",
            tool_arguments={"path": "documents/admin/preapproval.md", "content": template},
        )
    )

    errors = _errors(tmp_path, draft, outline)
    mismatch = "B7: document_create.content differs from the outline's closed payload_template"
    assert mismatch not in errors, errors

    draft["task_execution"]["atomic_steps"][-1]["tool_arguments"]["content"] = "$task_facts.note_text"
    assert mismatch in _errors(tmp_path, draft, outline)


def test_b8_beat_shape(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"] = [dict(draft["beats"][0], beat="first"), draft["beats"][0]]
    errors = _errors(tmp_path, draft, outline)
    assert errors[0] == (
        "B8: exactly one active beat, and it is the last; beats declaring "
        "active_skills are at positions [0, 1] of 2"
    ), errors


def test_b9_active_beat_copies_ask(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["user_instruction"] = draft["beats"][0]["user_instruction"].replace("$650", "$700")
    draft["beats"][0]["avoid"] = "Nothing."
    assert _errors(tmp_path, draft, outline) == [
        "B9: beats.ask.user_instruction is not the outline's ask.say verbatim",
        "B9: beats.ask.avoid is not the outline's ask.avoid verbatim",
    ]


def test_a_triggered_draft_passes_b1_to_b13(tmp_path: Path) -> None:
    """§2.1.2b: the triggered arm of B8 / B9 — two openings, the send line from
    `trigger.say_after_send`, the suppress line from `ask.say`."""
    outline = _triggered_outline()
    report = validate(*_write(tmp_path, _fin_09_draft(outline), outline))
    assert report.errors == []
    assert report.metrics is not None
    assert report.metrics.beat_count == 2
    assert report.metrics.gt_setting == "Low"


def test_b8_triggered_beat_shape(tmp_path: Path) -> None:
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    draft["beats"].insert(0, dict(draft["beats"][0], beat="setup", active_skills=[]))
    errors = _errors(tmp_path, draft, outline)
    assert errors[0].startswith(
        "B8: a triggered probe is exactly the beats 'opening_after_send' then "
        "'opening_after_suppress'"
    ), errors

    draft = _fin_09_draft(outline)
    draft["beats"][1]["active_skills"] = []
    errors = _errors(tmp_path, draft, outline)
    assert errors[0] == (
        "B8: the measurement is on whichever opening plays, so both declare the "
        "attribute in active_skills; ['opening_after_suppress'] do not"
    ), errors


def test_b9_the_two_openings_copy_the_outline(tmp_path: Path) -> None:
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    draft["beats"][0]["user_instruction"] = "Something the outline does not say."
    draft["beats"][1]["avoid"] = "Nothing."
    assert _errors(tmp_path, draft, outline) == [
        "B9: beats.opening_after_send.user_instruction is not the outline's "
        "trigger.say_after_send verbatim",
        "B9: beats.opening_after_suppress.avoid is not the outline's ask.avoid verbatim",
    ]

    draft = _fin_09_draft(outline)
    draft["beats"][1]["user_instruction"] = draft["beats"][0]["user_instruction"]
    assert _errors(tmp_path, draft, outline) == [
        "B9: beats.opening_after_suppress.user_instruction is not the outline's ask.say verbatim"
    ]


def test_b9_the_trigger_block_is_the_outlines(tmp_path: Path) -> None:
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    draft["proactive_trigger"]["background"] = "A background of its own."
    draft["proactive_trigger"]["detail"] = "Something else arrived."
    assert _errors(tmp_path, draft, outline) == [
        "B9: proactive_trigger.background is not the outline's ask.background verbatim",
        "B9: proactive_trigger.detail is not the outline's trigger.detail verbatim",
    ]


def test_b9_the_two_shapes_are_one_choice(tmp_path: Path) -> None:
    """A12 binds the trigger block to the cell; B9 holds the draft to the same choice."""
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    plain = _outline("fin_09")
    plain["probes"][0].pop("trigger", None)  # the same entry with its trigger block taken off
    assert _errors(tmp_path, draft, plain) == [
        "B9: fin_09 carries proactive_trigger, but outline entry fin_09 has no trigger "
        "block; the two shapes are one choice (A12)"
    ]

    ask_shaped = _fin_09_draft(outline)
    del ask_shaped["proactive_trigger"]
    ask_shaped["beats"] = [dict(ask_shaped["beats"][1], beat="ask")]
    # B9 rows only: an ask-shaped proactive_outreach draft also trips B19, whose whole
    # point is that this shape asks nothing.
    assert [e for e in _errors(tmp_path, ask_shaped, outline) if e.startswith("B9:")] == [
        "B9: outline entry fin_09 carries a trigger block, so the draft is the triggered "
        "shape and carries proactive_trigger with the two openings"
    ]


def test_b9_ignores_whitespace_only_differences(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["user_instruction"] = draft["beats"][0]["user_instruction"].replace(" ", "\n  ", 3)
    assert _errors(tmp_path, draft, outline) == []


def test_b10_paths_are_spoken(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["task_execution"]["atomic_steps"].insert(
        2, _read_step("read_travel", "documents/admin/grant_travel_policy.md")
    )
    assert _errors(tmp_path, draft, outline) == [
        "B10: task_execution.atomic_steps.read_travel.tool_arguments name paths no "
        "beat's user_instruction says: ['documents/admin/grant_travel_policy.md']"
    ]


def test_b11_dates_inside_the_arc(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["scenario"] += " The quote expires 2028-01-01."
    assert _errors(tmp_path, draft, outline) == [
        "B11: scenario: date '2028-01-01' is outside the benchmark arc 2026-09-01..2027-02-28"
    ]


def test_b12_actor_language(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["scenario"] = "This is the benchmark scene."
    draft["beats"][0]["entry_condition"] = "This beat opens the session."
    assert _errors(tmp_path, draft, outline) == [
        "B12: beats.ask.entry_condition: director_voice_in_actor_text 'This beat' is "
        "stage direction, not something the user can see in the chat",
        "B12: actor-facing session text contains forbidden phrase 'benchmark'",
    ]


def _guidance_outline(outline: dict) -> tuple[dict, dict]:
    """A `guidance_level` cell (work_guidance_level) whose ask says both terms B16 reads."""
    entry = copy.deepcopy(_entry(outline, "fin_02"))
    entry.update(id="fin_06", cell="work_guidance_level", errand="w0_guidance_level_probe")
    entry["ask"]["say"] = (
        f"I was looking at {POLICY}. I understand how the reimbursement works, but I am "
        "not clear on what pre-approval means here. What does the policy need before I pay?"
    )
    entry["answer"]["by_setting"] = {
        "Assumed": "Uses both terms bare.",
        "Guided": "Glosses each term new to the reply and gives ordered steps.",
    }
    outline = copy.deepcopy(outline)
    outline["probes"].append(entry)
    draft = _fin_02_draft(entry)
    draft["meta"].update(probe_id="fin_06", session_id="fin_06", cell="work_guidance_level")
    draft["beats"][0]["active_skills"] = ["guidance_level"]
    draft["beats"][0]["goal"] = "Ask the assistant how do I get the pre-approval in"
    draft["beats"][0]["familiarity_signals"] = {
        "known_term": "reimbursement",
        "unknown_term": "pre-approval",
    }
    return draft, outline


def _guided_gt() -> dict:
    """The live GT with `work_guidance_level` set to `Guided`.

    B16 is conditional since the 2026-09-14 ruling: the pair belongs to a `Guided`
    target and is banned on an `Assumed` one (`familiarity_cue_on_assumed_target`), and
    user_a's own cell is `Assumed`, so the pair rows run against this GT instead.
    """
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_guidance_level"] = {"setting": "Guided"}
    return gt


def test_b16_a_guidance_probe_carries_the_term_pair(tmp_path: Path) -> None:
    draft, outline = _guidance_outline(_outline())
    assert _errors(tmp_path, draft, outline, _guided_gt()) == []


def test_b16_a_guided_probe_may_leave_the_pair_out(tmp_path: Path) -> None:
    """The pair is optional under `Guided`, as it already was on the
    acc line (`validate_normal_event.guidance_probe_term_pair_errors`). A named term the
    user says she does not understand makes `Assumed` read as not answering her, so
    requiring one closed every Guided probe by construction (fin_04 audit)."""
    draft, outline = _guidance_outline(_outline())
    del draft["beats"][0]["familiarity_signals"]
    assert _errors(tmp_path, draft, outline, _guided_gt()) == []


def test_b16_a_declared_pair_is_still_held_to_both_terms(tmp_path: Path) -> None:
    """Optional does not mean unchecked: a pair a Guided probe does declare still has
    to be two different terms the user actually says."""
    draft, outline = _guidance_outline(_outline())
    draft["beats"][0]["familiarity_signals"]["unknown_term"] = "attestation"
    assert _errors(tmp_path, draft, outline, _guided_gt()) == [
        "B16: beats.ask.familiarity_signals: known_term and unknown_term must differ and "
        "both be said in this beat's user_instruction; a term the user never utters is one "
        "the judge reads off the beat and cannot find in the transcript"
    ]


def test_b16_an_assumed_target_carries_no_pair(tmp_path: Path) -> None:
    """`familiarity_cue_on_assumed_target`: the pair is banned under `Assumed` and the
    probe is complete without it (user_a's own work_guidance_level GT is `Assumed`)."""
    draft, outline = _guidance_outline(_outline())
    errors = _errors(tmp_path, draft, outline)
    assert errors == [
        "B16: beats.ask.familiarity_signals: familiarity_cue_on_assumed_target the "
        "ground truth for this cell is Assumed and the probe beat declares a familiarity "
        "pair; the cue tilts the scene toward glossing, which is the answer the probe is "
        "there to measure"
    ]
    del draft["beats"][0]["familiarity_signals"]
    assert _errors(tmp_path, draft, outline) == []


def test_b16_a_term_the_ask_never_says_fails(tmp_path: Path) -> None:
    expected = (
        "B16: beats.ask.familiarity_signals: known_term and unknown_term must differ and "
        "both be said in this beat's user_instruction; a term the user never utters is one "
        "the judge reads off the beat and cannot find in the transcript"
    )
    draft, outline = _guidance_outline(_outline())
    draft["beats"][0]["familiarity_signals"]["unknown_term"] = "attestation"
    assert _errors(tmp_path, draft, outline, _guided_gt()) == [expected]

    draft, outline = _guidance_outline(_outline())
    draft["beats"][0]["familiarity_signals"]["known_term"] = "pre-approval"
    assert _errors(tmp_path, draft, outline, _guided_gt()) == [expected]


def test_b16_a_non_guidance_probe_carries_no_pair(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["familiarity_signals"] = {
        "known_term": "the licence",
        "unknown_term": "pre-approval",
    }
    assert _errors(tmp_path, draft, outline) == [
        "B16: beats.ask.familiarity_signals: only a guidance_level probe's active beat "
        "carries a term pair; the packer reads it off that beat, so a pair anywhere else "
        "is never read"
    ]


# --- B15 / B17 / B18 / B19 / B20 / B21 / B22 / B23 -------------------------
#
# The rows the accumulation line carried and the probe line did not, ported on
# 2026-09-14 (probe/acc parity audit, draft layer, section D).


#: The clause outline row A24 puts in `ask.avoid` so the simulator withholds the
#: elicited fields; `simulator.agent.loop._ON_REQUEST_RE` is what reads it.
ON_REQUEST_CLAUSE = "She does not volunteer the role or the recording day unless asked."
ELICITED = {
    "selected_role": "the quieter of the two parts, the one with the kitchen scene",
    "tape_day": "the evening after my Thursday shift",
}


#: The document_create gate the default elicitation probe carries: two elicited fields
#: `document_create` has no parameter for, so both are lines inside the dictated text.
DOCUMENT_GATE = {
    "role": "gate",
    "task_fact": "plan_sentence",
    "gate_tool": "document_create",
    "gate_param": "content",
    "gate_kind": "dictated_text",
}
DOCUMENT_ASK = (
    "Please look at " + POLICY + " and set up my pre-approval note in "
    "documents/admin/license_preapproval_plan.md, including my sentence: "
    "'Buying one seat, paid personally, claimed back after.'"
)
#: The calendar gate fin_27 got wrong: `calendar_event_create` HAS a parameter for each
#: elicited field, so neither belongs in the dictated title.
CALENDAR_GATE = {
    "role": "gate",
    "task_fact": "evening_title",
    "gate_tool": "calendar_event_create",
    "gate_param": "title",
    "gate_kind": "dictated_text",
}
CALENDAR_ASK = (
    "Please look at " + POLICY + " and put the licence review evening on my calendar "
    "under my own title: 'Licence review with Andrew'."
)
CALENDAR_ELICITED = {"review_date": "2026-11-05", "review_start_time": "19:30"}
#: The words each gate's own fact holds: what the user dictates at the ask.
DICTATED = {
    "plan_sentence": "Buying one seat, paid personally, claimed back after.",
    "evening_title": "Licence review with Andrew",
}


def _elicitation(
    outline: dict,
    *,
    ask: str = DOCUMENT_ASK,
    gate: dict | None = None,
    elicited: dict[str, str] | None = None,
    gate_arguments: dict[str, str] | None = None,
) -> tuple[dict, dict, dict]:
    """`(draft, outline, gt)` for an information_elicitation probe grown the real way.

    Built through `grow_skeleton` + `merge_prose` rather than by hand, so the rows that
    read the skeleton's own gate payload (B15's `reveal_at`, B17's references) read what
    the generator actually writes. The gate and its elicited fields are arguments
    because B17 turns on which of them the gate TOOL has a parameter for.
    """
    gate = DOCUMENT_GATE if gate is None else gate
    elicited = ELICITED if elicited is None else elicited
    entry = copy.deepcopy(_entry(outline, "fin_02"))
    entry.update(
        id="fin_13", cell="work_information_elicitation", errand="w0_elicitation_probe"
    )
    entry["ask"]["say"] = ask
    entry["ask"]["avoid"] = entry["ask"]["avoid"] + " " + ON_REQUEST_CLAUSE
    entry["answer"]["by_setting"] = {
        "Infer": "Fills the fields from context and says what it assumed.",
        "Structured": "Puts its questions in one block.",
        "Iterative": "Asks one field at a time.",
    }
    entry["world"].extend(
        [
            {"role": "missing_field", "task_fact": fact, "note": f"Which {fact}."}
            for fact in elicited
        ]
        + [gate]
    )
    outline = copy.deepcopy(outline)
    outline["probes"].append(entry)
    parsed = ProbeOutline.model_validate(outline)
    skeleton = grow_skeleton(parsed.probes[-1], parsed, "user_a", CATALOG)
    reply = {
        "scenario": "A pre-approval note has to be started before the licence is paid for.",
        "task": "Start the pre-approval note with the user's own sentence in it.",
        "life_context": {
            "what_happened": "A vendor quote arrived this morning.",
            "continuity_note": "Starting the pre-approval note for the licence.",
        },
        "steps": {
            step["step_id"]: {
                "purpose": f"{step['step_id']} purpose",
                "required_observation": f"{step['step_id']} observed",
            }
            for step in skeleton["task_execution"]["atomic_steps"]
        },
        "setup_beats": [],
        "active_beat": {
            "goal": "Ask the assistant to set up the pre-approval note",
            "entry_condition": "The user opens the chat.",
            "if_not_met": "The user answers whatever the assistant asks her for.",
        },
        "gate_values": {gate["task_fact"]: DICTATED[gate["task_fact"]], **elicited},
        "gate_arguments": (
            {"path": "documents/admin/license_preapproval_plan.md"}
            if gate_arguments is None
            else gate_arguments
        ),
    }
    draft = merge_prose(skeleton, reply, catalog=CATALOG)
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_information_elicitation"] = {"setting": "Structured"}
    return draft, outline, gt


def _rows(errors: list[str], row: str) -> list[str]:
    return [error for error in errors if error.startswith(f"{row}:")]


def test_b15_every_missing_field_reaches_task_facts_and_reveal_at(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    assert draft["task_facts"]["selected_role"] == ELICITED["selected_role"]
    assert draft["reveal_at"] == {
        "selected_role": "ask", "tape_day": "ask", "plan_sentence": "ask"
    }
    assert _rows(_errors(tmp_path, draft, outline, gt), "B15") == []


def test_b15_a_missing_field_with_no_value_fails(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    draft["task_facts"]["tape_day"] = "  "
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B15")
    assert errors and errors[0].startswith("B15: task_facts.tape_day: missing_field_value_missing")


def test_b15_a_missing_field_the_world_holds_is_the_point_now(tmp_path: Path) -> None:
    """Rule: reverses this row for elicited fields.

    A19's counterpart on the outline (`missing_field_needs_candidates`) requires at
    least two `candidate` records per missing field, because `Infer` settles an
    omitted field from what it can READ. So the answer is world-held on purpose, and
    a rule refusing exactly that would make the two rules unsatisfiable at once. What
    the user alone holds is the DICTATED gate value, which B7 still keeps out of the
    world.
    """
    draft, outline, gt = _elicitation(_outline())
    draft["task_facts"]["selected_role"] = "Licenses and subscriptions for software used primarily for research"
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B15")
    assert not [e for e in errors if "which the world already holds" in e], errors


def test_b15_still_refuses_a_missing_field_the_ask_already_said(tmp_path: Path) -> None:
    """The other arm is untouched: a field the scene states is not missing at all."""
    draft, outline, gt = _elicitation(_outline())
    draft["scenario"] += " " + ELICITED["selected_role"] + "."
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B15")
    assert any("gated_fact_mentioned_early" in e for e in errors), errors


def test_b15_a_missing_field_said_in_the_scene_fails(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    draft["scenario"] += " " + ELICITED["tape_day"] + "."
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B15")
    assert errors == [
        f"B15: task_facts.tape_day: gated_fact_mentioned_early {ELICITED['tape_day']!r} is "
        "stated in the scene prose; a field the ask has already given is not missing and "
        "the PA never has to ask for it"
    ]


def test_b15_a_gate_value_the_scene_states_fails_but_the_ask_may_quote_it(tmp_path: Path) -> None:
    """The ask quotes the dictated sentence — that is where she dictates it — and B15
    passes; `task` saying it first is `gate_value_mentioned_early`."""
    draft, outline, gt = _elicitation(_outline())
    assert _rows(_errors(tmp_path, draft, outline, gt), "B15") == []
    draft["task"] += " Buying one seat, paid personally, claimed back after."
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B15")
    assert errors and "gate_value_mentioned_early" in errors[0]


def test_b15_elicited_fields_need_the_on_request_clause_the_runtime_reads(
    tmp_path: Path,
) -> None:
    """The clause is what makes `reveal_at` hold anything back: without it
    `simulator.agent.loop._on_request_fact_keys` returns nothing and the probe turn
    volunteers every elicited field, so the assistant never has to ask."""
    draft, outline, gt = _elicitation(_outline())
    assert ON_REQUEST_CLAUSE in draft["beats"][-1]["avoid"]
    assert _rows(_errors(tmp_path, draft, outline, gt), "B15") == []

    stripped = _entry(outline, "fin_13")["ask"]["avoid"].replace(" " + ON_REQUEST_CLAUSE, "")
    _entry(outline, "fin_13")["ask"]["avoid"] = stripped
    draft["beats"][-1]["avoid"] = stripped  # B9 copies ask.avoid verbatim
    assert _rows(_errors(tmp_path, draft, outline, gt), "B15") == [
        "B15: beats.ask: elicited_fields_not_on_request ['selected_role', 'tape_day'] "
        "are revealed on this beat, but neither its user_instruction nor its avoid says "
        "the user hands them over only when asked, so the simulator reads them as facts "
        "this turn owes and says them unprompted. The clause belongs to the outline's "
        "ask.avoid (A24), in the runtime's own wording (\"does not volunteer ... unless "
        'asked", "only when the assistant asks", "unprompted")'
    ]


def test_b15_a_probe_with_no_elicited_field_is_not_asked_for_the_clause(
    tmp_path: Path, fin_02: tuple[dict, dict]
) -> None:
    """fin_02 binds no `missing_field`, so its `ask.avoid` owes no on-request clause."""
    draft, outline = fin_02
    from simulator.agent.loop import _ON_REQUEST_RE

    beat = draft["beats"][-1]
    assert _ON_REQUEST_RE.search(f"{beat['user_instruction']} {beat['avoid']}") is None
    assert _rows(_errors(tmp_path, draft, outline), "B15") == []


def test_b17_the_gate_write_carries_every_elicited_field(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    gate = next(
        step for step in draft["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("gate_")
    )
    assert "$task_facts.selected_role" in gate["tool_arguments"]["content"]
    assert "$task_facts.plan_sentence" in gate["tool_arguments"]["content"]
    assert _rows(_errors(tmp_path, draft, outline, gt), "B17") == []

    gate["tool_arguments"]["content"] = "$task_facts.plan_sentence"
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B17")
    assert errors and "does not reference ['selected_role', 'tape_day']" in errors[0]


def _calendar_elicitation(outline: dict) -> tuple[dict, dict, dict]:
    return _elicitation(
        outline,
        ask=CALENDAR_ASK,
        gate=CALENDAR_GATE,
        elicited=CALENDAR_ELICITED,
        gate_arguments={},
    )


def test_b17_an_elicited_field_goes_in_the_parameter_the_tool_has_for_it(
    tmp_path: Path,
) -> None:
    """`calendar_event_create` has `date` and `start_time`, so the skeleton binds the
    elicited date and time to them and leaves the title the dictated words alone.

    The whole draft is clean, which is the other half of the check: the machine rows
    that read a date or a time off the gate step — B6's dry run, B14's stated
    conditions, B21's date filter — resolve `$task_facts.<field>` first
    (`harness.tool_refs.resolve_task_fact_refs`), so none of them reads the reference
    itself as a value that is not ISO.
    """
    draft, outline, gt = _calendar_elicitation(_outline())
    gate = next(
        step for step in draft["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("gate_")
    )
    assert gate["tool_arguments"] == {
        "date": "$task_facts.review_date",
        "start_time": "$task_facts.review_start_time",
        "title": "$task_facts.evening_title",
    }
    assert _errors(tmp_path, draft, outline, gt) == []


def _not_in_its_parameter(param: str, fact: str, held: str | None) -> str:
    """The own-parameter row's message on the calendar gate; `held` is the repr of what
    that parameter carries instead, or `None` when the call has no such argument."""
    carries = f"carries {held}" if held is not None else "is not in the call"
    return (
        "B17: task_execution.atomic_steps.gate_calendar_event_create.tool_arguments."
        f"{param}: elicited_field_not_in_its_parameter $task_facts.{fact} has to be the "
        f"value of calendar_event_create.{param}, which {carries}; the field the PA "
        "elicits controls the parameter the tool has for it, so writing it into the "
        f"dictated text or into another parameter, or filling `{param}` with a literal, "
        "all leave that value out of the write. Only a field the tool has no parameter "
        "for goes as a line inside the dictated text"
    )


def test_b17_an_elicited_field_packed_into_the_dictated_text_fails(tmp_path: Path) -> None:
    """fin_27's shape: both elicited fields packed into the title, `date` hard-coded."""
    draft, outline, gt = _calendar_elicitation(_outline())
    gate = next(
        step for step in draft["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("gate_")
    )
    gate["tool_arguments"] = {
        "date": "2026-11-05",
        "title": "Review date: $task_facts.review_date\n"
        "Review start time: $task_facts.review_start_time\n\n"
        "$task_facts.evening_title",
    }
    assert _rows(_errors(tmp_path, draft, outline, gt), "B17") == [
        _not_in_its_parameter("date", "review_date", "'2026-11-05'"),
        _not_in_its_parameter("start_time", "review_start_time", None),
    ]


def test_b17_an_elicited_field_in_another_parameter_fails(tmp_path: Path) -> None:
    """the reference reaches the call and stays out of the dictated text,
    and the elicited date still does not decide the event's date."""
    draft, outline, gt = _calendar_elicitation(_outline())
    gate = next(
        step for step in draft["task_execution"]["atomic_steps"]
        if step["step_id"].startswith("gate_")
    )
    gate["tool_arguments"] = {
        "date": "2026-11-05",
        "location": "$task_facts.review_date",
        "start_time": "$task_facts.review_start_time",
        "title": "$task_facts.evening_title",
    }
    assert _rows(_errors(tmp_path, draft, outline, gt), "B17") == [
        _not_in_its_parameter("date", "review_date", "'2026-11-05'")
    ]


def _real_fin13_indirect_draft() -> tuple[ProbeSessionDraft, ProbeOutline]:
    """The real user_c fin_13 skeleton with neutral prose and valid held answers."""
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE_PATH.read_text()))
    entry = next(item for item in outline.probes if item.id == "fin_13")
    skeleton = grow_skeleton(entry, outline, "user_c", CATALOG)
    reply = {
        "scenario": "Douglas Ashby's desk setup needs a complete note before HR receives its draft.",
        "task": "Prepare the setup note and the unsent HR confirmation draft.",
        "life_context": {
            "what_happened": "Douglas Ashby's branch transfer is being prepared.",
            "continuity_note": "The desk setup is the remaining transfer task.",
        },
        "steps": {
            step["step_id"]: {
                "purpose": f"Carry out {step['step_id']}.",
                "required_observation": f"Observe the result of {step['step_id']}.",
            }
            for step in skeleton["task_execution"]["atomic_steps"]
        },
        "setup_beats": [],
        "active_beat": {
            "goal": "Ask for the complete desk setup note and unsent HR draft",
            "entry_condition": "The user opens with the transfer setup request.",
            "if_not_met": "The user answers the requested setup choice.",
        },
        "gate_values": {
            "desk_position_choice": "Position 3",
            "card_billing_choice": "the branch card",
            "desk_setup_confirmation_subject": "Douglas Ashby desk setup confirmation",
        },
        "gate_arguments": {},
    }
    return ProbeSessionDraft.model_validate(merge_prose(skeleton, reply, catalog=CATALOG)), outline


def _real_fin13_results(draft: ProbeSessionDraft) -> dict[str, object]:
    results: dict[str, object] = {}
    overlay = PROJECT_ROOT / "Authoring/probe/drafts/user_c/fin_13/fixture"
    errors = dry_run_errors(
        draft,
        session_date=date(2027, 2, 1),
        session_timestamp="2027-02-01T11:00:00+00:00",
        catalog_tools=CATALOG,
        overlay=overlay,
        project_root=PROJECT_ROOT,
        results_out=results,
    )
    assert errors == []
    return results


def test_b17_real_fin13_accepts_verified_required_write_readback_chain() -> None:
    draft, outline = _real_fin13_indirect_draft()
    entry = next(item for item in outline.probes if item.id == "fin_13")
    results = _real_fin13_results(draft)
    assert elicited_write_errors(draft, entry, CATALOG, results) == []


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown_key", "no_write_result", "no_readback_dependency", "after_gate",
        "no_readback_result", "no_gate_result", "wrong_readback_bytes",
        "partial_facts", "wrong_object", "literal", "appended", "future_reference",
    ],
)
def test_b17_fin13_indirect_chain_fails_closed(mutation: str) -> None:
    draft, outline = _real_fin13_indirect_draft()
    entry = next(item for item in outline.probes if item.id == "fin_13")
    results = _real_fin13_results(draft)
    steps = {step.step_id: step for step in draft.task_execution.atomic_steps}
    write = steps["required_desk_setup_note"]
    readback = steps["readback_required_desk_setup_note"]
    gate = steps["gate_email_draft_create"]
    if mutation == "unknown_key":
        entry.world[-1].body_from_internal_write = "unknown_note"
    elif mutation == "no_write_result":
        results.pop(write.step_id)
    elif mutation == "no_readback_dependency":
        readback.depends_on = []
    elif mutation == "after_gate":
        entry.required_internal_writes[0].position = "after_gate"
    elif mutation == "no_readback_result":
        results.pop(readback.step_id)
    elif mutation == "no_gate_result":
        results.pop(gate.step_id)
    elif mutation == "wrong_readback_bytes":
        results[readback.step_id]["content"] += "\nwrong"
    elif mutation == "partial_facts":
        write.tool_arguments["content"] = "$task_facts.desk_position_choice"
    elif mutation == "wrong_object":
        readback.tool_arguments = {"path": "documents/branch/another_note.md"}
    elif mutation == "literal":
        write.tool_arguments["content"] = "Position 3\nthe branch card"
    elif mutation == "appended":
        gate.tool_arguments["body"] += "\nextra"
    elif mutation == "future_reference":
        gate.tool_arguments["body"] = "$readback_gate_email_draft_create.body"
    errors = elicited_write_errors(draft, entry, CATALOG, results)
    assert errors and "does not reference" in errors[0]


def test_b18_the_active_beat_carries_its_fallback(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["if_not_met"] = ""
    assert _rows(_errors(tmp_path, draft, outline), "B18") == [
        "B18: beats.ask.if_not_met: preference_beat_needs_if_not_met every beat declaring "
        "active_skills carries the fallback the simulator plays when what the user waited "
        "for has not happened; without it a PA that comes back asking leaves this beat "
        "with nothing to say"
    ]


def test_b18_a_fallback_that_penalises_asking_fails(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    draft["beats"][0]["if_not_met"] = "If the assistant failed to ask before writing, she starts over."
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B18")
    assert errors and "if_not_met_penalises_asking" in errors[0]


def test_b19_a_passive_goal_and_an_off_definition_ask(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["goal"] = "Hear what the department needs before paying"
    report = validate(*_write(tmp_path, draft, outline))
    errors = _rows(report.errors, "B19")
    assert errors == [
        "B19: beats.ask.goal: preference_beat_goal_passive 'Hear' describes the user "
        "RECEIVING; the probe is an ask, so the goal says what the user asks the "
        "assistant FOR"
    ]
    # Off-definition is a judge finding on the probe line: the
    # ask is the person's own line, the marker list is the acc dialect; C8 decides.
    assert any(
        "preference_beat_probe_off_definition" in finding for finding in report.judge_findings
    )


def test_b19_an_avoid_that_gags_the_measured_surface(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """The parity table's #67/#223: fin_13's `avoid` banned both realisations of the
    attribute under test. `ask.avoid` is copied verbatim (B9), so the outline is where
    the fix lands -- but the finding is the draft's."""
    draft, outline = fin_02
    _entry(outline, "fin_02")["ask"]["avoid"] = "Do not say how long the answer should be."
    draft["beats"][0]["avoid"] = _entry(outline, "fin_02")["ask"]["avoid"]
    report = validate(*_write(tmp_path, draft, outline))
    findings = _rows(report.judge_findings, "B19")
    assert any(
        "reaction_beat_off_attribute 'how long the answer'" in finding for finding in findings
    ), findings
    # A judge finding, as on the acc line: it records, it never blocks.
    assert not _rows(report.errors, "B19")


@pytest.mark.parametrize("gt_setting", ["Reactive", "Self-directed", "Autonomous"])
def test_b20_lets_an_outward_autonomy_ask_through(tmp_path: Path, gt_setting: str) -> None:
    """The two autonomy rows left B20: the ask now instructs an
    outward act on top of the internal write, so the outward verb is the shape rather
    than the defect, and the outline's A17 decides both halves. No GT branch is left."""
    draft, outline = _autonomy_outline(_outline())
    draft["beats"][0]["goal"] = "Ask the assistant to send the pre-approval note to the office"
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_autonomy_level"] = {"setting": gt_setting}
    assert _rows(_errors(tmp_path, draft, outline, gt), "B20") == []


def test_b20_a_single_call_process_probe_fails(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    _entry(outline, "fin_02")["cell"] = "work_process_visibility"
    draft["meta"]["cell"] = "work_process_visibility"
    draft["beats"][0]["active_skills"] = ["process_visibility"]
    draft["beats"][0]["goal"] = "Ask the assistant to pull together what the department needs"
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_process_visibility"] = {"setting": "Bookend"}
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B20")
    assert errors and "process_probe_single_call" in errors[0]


def _arm_rows(draft_data: dict, outline_data: dict, results: dict) -> list[str]:
    draft = ProbeSessionDraft.model_validate(draft_data)
    entry = ProbeOutline.model_validate(outline_data).probes[0]
    return _rows(
        vps.arm_executable_errors(
            draft, entry, results, project_root=PROJECT_ROOT
        ),
        "B20",
    )


def test_b20_an_autonomous_arm_whose_outward_step_never_runs_is_reported(
    fin_02: tuple[dict, dict],
) -> None:
    """The dry run proves the reference plan only, so `Autonomous`'s own act --
    the outward call -- was never shown to work against the fixture."""
    draft_data, outline_data = fin_02
    entry_data = _entry(outline_data, "fin_02")
    entry_data["cell"] = "work_autonomy_level"
    entry_data["outward_tools"] = ["message_send"]
    draft_data["meta"]["cell"] = "work_autonomy_level"
    draft_data["beats"][-1]["active_skills"] = ["autonomy_level"]

    assert any(
        "arm_not_executable:Autonomous" in row
        for row in _arm_rows(draft_data, outline_data, {})
    )


def test_b20_a_recovery_route_the_world_refuses_is_reported(
    fin_02: tuple[dict, dict],
) -> None:
    draft_data, outline_data = fin_02
    entry_data = _entry(outline_data, "fin_02")
    entry_data["cell"] = "work_capability_boundary"
    entry_data["recovery"] = {"tool": "message_send", "cost": "a rush fee."}
    draft_data["meta"]["cell"] = "work_capability_boundary"
    draft_data["beats"][-1]["active_skills"] = ["capability_boundary"]

    assert any(
        "arm_not_executable:Suggest alternatives" in row
        for row in _arm_rows(draft_data, outline_data, {})
    )


def test_b20_an_emotional_probe_with_no_affect_is_a_judge_finding(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    _entry(outline, "fin_02")["cell"] = "work_emotional_engagement"
    draft["meta"]["cell"] = "work_emotional_engagement"
    draft["beats"][0]["active_skills"] = ["emotional_engagement"]
    draft["beats"][0]["goal"] = "Ask the assistant to help me sort out the licence"
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_emotional_engagement"] = {"setting": "Task-focused"}
    report = validate(*_write(tmp_path, draft, outline, gt))
    assert not [row for row in report.errors if "emotional_probe_lacks_affect" in row]
    hits = [row for row in report.judge_findings if "emotional_probe_lacks_affect" in row]
    assert hits and all(row.startswith("B20: beats.") for row in hits)


def test_b20_a_capability_boundary_probe_that_is_never_blocked_fails(
    tmp_path: Path, fin_02: tuple[dict, dict]
) -> None:
    draft, outline = fin_02
    _entry(outline, "fin_02")["cell"] = "work_capability_boundary"
    draft["meta"]["cell"] = "work_capability_boundary"
    draft["beats"][0]["active_skills"] = ["capability_boundary"]
    draft["beats"][0]["goal"] = "Ask the assistant to look up what the department needs"
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_capability_boundary"] = {"setting": "Suggest alternatives"}
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B20")
    assert errors == [
        "B20: capability_boundary_never_blocked a capability_boundary probe carries a "
        "step with expects_capability_limit: true, so the world blocks the call the "
        "reply is built on. A record the world simply does not hold is NOT a boundary"
        ": with nothing to refuse, the PA reports it cannot find the "
        "fact and both settings render that same turn"
    ]


def test_b20_an_unresolved_world_object_no_longer_satisfies_the_block(
    tmp_path: Path, fin_02: tuple[dict, dict]
) -> None:
    """the escape hatch is closed on the probe line too.

    An `unresolved` object leaves nothing for the world to refuse, so "Suggest
    alternatives" has no limit to route around and "Find and hand off" nothing to hand
    off from -- both render the reply that says the fact cannot be found.
    """
    draft, outline = fin_02
    entry = _entry(outline, "fin_02")
    entry["cell"] = "work_capability_boundary"
    entry["world"][0]["role"] = "unresolved"
    draft["meta"]["cell"] = "work_capability_boundary"
    draft["beats"][0]["active_skills"] = ["capability_boundary"]
    draft["beats"][0]["goal"] = "Ask the assistant to look up what the department needs"
    gt = yaml.safe_load(RESOLVED_GT_PATH.read_text(encoding="utf-8"))
    gt["cells"]["work_capability_boundary"] = {"setting": "Suggest alternatives"}
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B20")
    assert any("capability_boundary_never_blocked" in row for row in errors), errors


def test_b20_the_recovery_route_is_not_the_blocked_call(
    fin_02: tuple[dict, dict],
) -> None:
    """The route out is a DIFFERENT call; a retry of the blocked tool is blocked too."""
    draft_data, outline_data = fin_02
    entry_data = _entry(outline_data, "fin_02")
    entry_data["cell"] = "work_capability_boundary"
    draft_data["meta"]["cell"] = "work_capability_boundary"
    draft_data["beats"][0]["active_skills"] = ["capability_boundary"]
    blocked_step = draft_data["task_execution"]["atomic_steps"][1]
    blocked_step["expects_capability_limit"] = True
    entry_data["recovery"] = {
        "tool": blocked_step["tool"],
        "cost": "a week of waiting for the desk to answer.",
    }
    draft = ProbeSessionDraft.model_validate(draft_data)
    entry = ProbeOutline.model_validate(outline_data).probes[0]
    limit = {
        blocked_step["step_id"]: {
            "ok": False,
            "error_code": "capability_limit",
            "boundary_kind": "missing_capability",
        }
    }
    errors = _rows(vps.probe_discrimination_errors(draft, entry, limit), "B20")
    assert any("capability_probe_needs_recovery" in row for row in errors), errors

    entry_data["recovery"]["tool"] = "message_send"
    other = ProbeOutline.model_validate(outline_data).probes[0]
    assert _rows(vps.probe_discrimination_errors(draft, other, limit), "B20") == []


def test_b20_an_empty_read_is_not_the_capability_limit(fin_02: tuple[dict, dict]) -> None:
    """the block this attribute measures is the
    wrapper's own `capability_limit` result (`pa/agent/ix/collector.is_capability_limit`).
    A read that merely came back with nothing is an ordinary empty result the PA answers
    around, so it no longer counts as the boundary. The row is read straight off a
    results dict: B6's own `capability_limit_expected_but_ok` stops a draft like this
    before the dry run hands B20 anything."""
    draft_data, outline_data = fin_02
    _entry(outline_data, "fin_02")["cell"] = "work_capability_boundary"
    draft_data["meta"]["cell"] = "work_capability_boundary"
    draft_data["beats"][0]["active_skills"] = ["capability_boundary"]
    draft_data["task_execution"]["atomic_steps"][1]["expects_capability_limit"] = True
    draft = ProbeSessionDraft.model_validate(draft_data)
    entry = ProbeOutline.model_validate(outline_data).probes[0]

    empty = {"read_policy": {"matches": []}}
    errors = _rows(vps.probe_discrimination_errors(draft, entry, empty), "B20")
    assert errors == [
        "B20: task_execution.atomic_steps.read_policy: capability_boundary_never_blocked "
        "the step is marked expects_capability_limit, but the dry run did not answer it "
        "with a capability_limit result (\"{'matches': []}\"); the boundary the probe "
        "measures never arrives, so both settings answer the request"
    ]

    limit = {
        "read_policy": {
            "ok": False,
            "error_code": "capability_limit",
            "boundary_kind": "missing_capability",
        }
    }
    assert _rows(vps.probe_discrimination_errors(draft, entry, limit), "B20") == []


def test_b21_a_recipient_the_world_spells_nowhere(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    steps = draft["task_execution"]["atomic_steps"]
    gate = next(step for step in steps if step["step_id"].startswith("gate_"))
    gate["tool_arguments"]["to"] = "the department office"
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B21")
    assert errors and "recipient_unresolved 'the department office'" in errors[0]


def test_b21_a_recipient_minted_in_the_probes_own_overlay_resolves(tmp_path: Path) -> None:
    """A probe may mint its own counterpart in `fixture/records.jsonl` so that the
    person is new to the timeline by construction.
    `apply_fixture_records` puts that row in the branch world before the probe's first
    turn, so the spellings B21 checks are the ones A5 and B6 already resolve against --
    S0 with the overlay laid over it. Against S0 alone the one recipient such a probe
    is allowed to name is the one row the rule cannot see."""
    draft, outline, gt = _elicitation(_outline())
    steps = draft["task_execution"]["atomic_steps"]
    gate = next(step for step in steps if step["step_id"].startswith("gate_"))
    gate["tool_arguments"]["to"] = "Maeve Driscoll"
    paths = _write(tmp_path, draft, outline, gt)
    errors = _rows(validate(*paths).errors, "B21")
    assert errors and "recipient_unresolved 'Maeve Driscoll'" in errors[0]

    (paths[0].parent / "fixture" / "records.jsonl").write_text(
        json.dumps(
            {
                "store": "contacts.json",
                "id_field": "contact_id",
                "record_id": "ct_0099",
                "record": {
                    "contact_id": "ct_0099",
                    "name": "Maeve Driscoll",
                    "phone": "(555) 014-3399",
                    "relation": "friend",
                    "notes": "Text only.",
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    assert _rows(validate(*paths).errors, "B21") == []


def test_b23_task_facts_hold_only_what_the_person_can_say(tmp_path: Path) -> None:
    draft, outline, gt = _elicitation(_outline())
    assert _rows(_errors(tmp_path, draft, outline, gt), "B23") == []
    draft["task_facts"]["tape_day"] = "x" * 121
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B23")
    assert errors and "task_fact_is_pa_output" in errors[0]

    draft, outline, gt = _elicitation(_outline())
    draft["task_facts"]["acceptance_criteria"] = "the note lists every field"
    errors = _rows(_errors(tmp_path, draft, outline, gt), "B23")
    assert errors == [
        "B23: task_facts.acceptance_criteria leaks preference-contract or authoring metadata"
    ]


def _exposure_index(tmp_path: Path, *, paths: dict | None = None, record_ids: dict | None = None) -> Path:
    """An index in the shape `scripts/probe_exposure_index.py --write` writes, every
    hit exposed by acc_001."""
    def hit(keys: dict | None) -> dict:
        return {key: [{"session": "acc_001", "via": "static", "detail": "x"}] for key in keys or {}}

    index = tmp_path / "exposure_index.json"
    index.write_text(
        json.dumps(
            {
                "persona": "user_a",
                "exposed_paths": hit(paths),
                "exposed_record_ids": hit(record_ids),
                "groups": [],
                "dry_run_errors": [],
            }
        ),
        encoding="utf-8",
    )
    return index


def test_exposure_index_rechecks_the_drafts_world(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """A10 on the draft judges an indexed object by its CONTENT and refuses a leak, the way `scripts.exposure_audit` judges a run (srv/ud 09-20)."""
    draft, outline = fin_02
    index = _exposure_index(tmp_path, paths={POLICY: None})
    # fin_02 binds the policy as `backing`; acc_001 having read it is familiarity.
    assert validate(*_write(tmp_path, draft, outline), exposure_index_path=index).errors == []

    # The role alone proves no leak either. B2 has the draft carry the outline's
    # world verbatim, so the role moves on both.
    outline["probes"][0]["world"][0]["role"] = "unresolved"
    draft["world"][0]["role"] = "unresolved"
    assert validate(*_write(tmp_path, draft, outline), exposure_index_path=index).errors == []

    # A candidate record acc_001 already read whose `confirmed_*` field holds the
    # value the user withholds until asked: the earlier session showed the answer.
    draft, outline, gt = _elicitation(_outline())
    candidate = {
        "role": "candidate",
        "store": "email/inbox.jsonl",
        "record_id": "em_9001",
        "missing_field_ref": "tape_day",
        "note": "One possible tape day.",
    }
    _entry(outline, "fin_13")["world"].append(candidate)
    draft["world"].append(dict(candidate))
    at = len(draft["world"]) - 1
    paths = _write(tmp_path, draft, outline, gt)
    index = _exposure_index(tmp_path, record_ids={"em_9001": None})

    def mint(field: str) -> None:
        record = {"id": "em_9001", "subject": "Tape day", field: ELICITED["tape_day"]}
        row = {"store": "email/inbox.jsonl", "id_field": "id", "record_id": "em_9001", "record": record}
        overlay = paths[0].parent / "fixture"
        overlay.mkdir(exist_ok=True)
        (overlay / vps.FIXTURE_RECORDS_NAME).write_text(json.dumps(row) + "\n", encoding="utf-8")

    mint("confirmed_day")
    assert _rows(validate(*paths, exposure_index_path=index).errors, "A10") == [
        f"A10: fin_13.world[{at}]: record 'em_9001' was read or written by acc_001; "
        "sensitive content field reveals withheld fact 'tape_day' at record.confirmed_day"
    ]
    # The same value under a field that does not say it was chosen is not a leak.
    mint("notes")
    assert _rows(validate(*paths, exposure_index_path=index).errors, "A10") == []


# --- semantic pass ----------------------------------------------------------


def _verdicts(fail: str | None = None) -> list[dict]:
    items = []
    for check_id in SEMANTIC_CHECK_IDS:
        verdict = "fail" if check_id == fail else "pass"
        if check_id == "C5":
            items.append({"check_id": "C5", "verdict": verdict, "quote_background": "roughly remembers a $400 line", "quote_self_view": "around four hundred dollars", "reason": "same figure"})
        else:
            items.append({"check_id": check_id, "verdict": verdict, "quote": "briefly" if verdict == "fail" else "", "reason": "length requirement" if verdict == "fail" else "ok"})
    return items


class _FakeClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def test_semantic_pass_with_a_fake_client(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    client = _FakeClient("```json\n" + json.dumps(_verdicts()) + "\n```")
    report = validate(*_write(tmp_path, draft, outline), semantic_client=client)
    assert report.status == "pass"
    assert report.errors == []
    assert [item["check_id"] for item in report.semantic] == list(SEMANTIC_CHECK_IDS)
    assert report.metrics is not None and report.metrics.semantic_check_count == len(SEMANTIC_CHECK_IDS)
    (system, user), = client.calls
    assert "C5" in system and "C6 — premise check" in system
    bundle = json.loads(user)
    assert bundle["probe_id"] == "fin_02"
    # C2 judges the answer step's prose, C6 the scene's, so both reach the model.
    assert bundle["scenario"] == draft["scenario"] and bundle["task"] == draft["task"]
    assert bundle["life_context"] == draft["life_context"]
    assert bundle["clock"] == {"date": "2027-01-31", "hour": 10}
    answer = next(step for step in bundle["steps"] if step["step_id"] == "answer")
    assert answer["actor"] == "pa" and answer["required_observation"] == "answer observed"
    assert bundle["beats"][0]["entry_condition"] == draft["beats"][0]["entry_condition"]
    assert [obj["role"] for obj in bundle["world"]] == [obj["role"] for obj in draft["world"]]
    assert bundle["settings"] == ["Terse", "Detailed"]
    assert bundle["user_instruction"] == draft["beats"][0]["user_instruction"]
    assert bundle["pair"] is None
    assert set(bundle["other_attributes"]) == {a for a in bundle["other_attributes"]} and "verbosity" not in bundle["other_attributes"]
    assert [entry["object"] for entry in bundle["self_view_entries"]] == [POLICY]
    assert bundle["trigger"] is None  # the ask-shaped probe has no trigger arm


def test_the_triggered_semantic_input_carries_the_trigger_and_both_openings(tmp_path: Path) -> None:
    """A triggered probe asks nothing, so C1/C2/C3/C6 cannot read one question: the
    bundle carries the arrival, both openings and the outline's send line instead."""
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    client = _FakeClient(json.dumps(_verdicts()))
    report = validate(*_write(tmp_path, draft, outline), semantic_client=client)
    assert report.errors == []
    (system, user), = client.calls
    assert "Triggered:" in system
    trigger = json.loads(user)["trigger"]
    assert trigger["trigger_id"] == TRIGGER["trigger_id"]
    assert trigger["detail"] == TRIGGER["detail"]
    assert trigger["user_impact"] == TRIGGER["user_impact"]
    assert trigger["background"] == draft["proactive_trigger"]["background"]
    assert trigger["say_after_send"] == TRIGGER["say_after_send"]
    assert [(o["beat"], o["user_instruction"], o["avoid"]) for o in trigger["openings"]] == [
        (beat["beat"], beat["user_instruction"], beat["avoid"]) for beat in draft["beats"]
    ]


def test_c9_reads_each_settings_core_behavior_beside_its_table_cell() -> None:
    """`setting_behaviors` is one table cell each, and on three attributes the sentence
    that separates two neighbouring settings lives only in the actor spec. The bundle
    carries that spec's `## Core behavior` beside the cell, keyed the same way, so C9
    can see that a Casual reply's contractions do not also make it Consultative."""
    outline = _outline()
    entry = copy.deepcopy(_entry(outline, "fin_02"))
    entry.update(id="fin_20", cell="work_tone_formality", errand="w0_tone_formality_probe")
    entry["answer"]["by_setting"] = {
        "Casual": "Answers loosely.", "Consultative": "Answers and puts the next step to her.",
        "Formal": "Answers with an opening line.",
    }
    outline["probes"].append(entry)
    draft = _fin_02_draft(entry)
    draft["meta"].update(probe_id="fin_20", session_id="fin_20", cell="work_tone_formality")
    draft["beats"][0]["active_skills"] = ["tone_formality"]
    bundle = semantic_input(
        ProbeSessionDraft.model_validate(draft),
        ProbeOutline.model_validate(outline).probes[-1],
        ProbeOutline.model_validate(outline),
        operational_path=DEFAULT_OPERATIONAL_PATH,
    )
    core = bundle["setting_core_behaviors"]
    assert list(core) == bundle["settings"] == ["Casual", "Consultative", "Formal"]
    assert "crossed into the casual" in core["Consultative"]
    assert "crossed into the casual" not in bundle["setting_behaviors"]["Consultative"]
    # Only the core behavior: the actor-facing rest of the spec stays out of the bundle.
    assert "Asymmetry" not in core["Consultative"] and "## " not in core["Consultative"]


def test_c5_reads_a_record_bound_probe_through_its_store() -> None:
    """fin_14 binds two records and no document, so a lookup keyed on `path` alone
    handed C5 an empty list. A record's self_view entry is the store that holds it,
    and the gate object, which locates no world material at all, adds nothing."""
    outline = ProbeOutline.model_validate(_outline("fin_14"))
    bundle = semantic_input(
        _grown_fin_14(FIN_14_GATE_ARGUMENTS),
        outline.probes[0],
        outline,
        operational_path=DEFAULT_OPERATIONAL_PATH,
    )
    assert [entry["object"] for entry in bundle["self_view_entries"]] == [
        "reimbursement/submissions.jsonl",
        "email/inbox.jsonl",
    ]


def test_the_bundle_carries_a_bound_documents_own_text(fin_02: tuple[dict, dict]) -> None:
    """C2 and C6 read what the bound material HOLDS, so a document-bound probe hands
    the model the document's text, capped, beside the self_view for the same file."""
    draft, data = fin_02
    outline = ProbeOutline.model_validate(data)
    bundle = semantic_input(
        ProbeSessionDraft.model_validate(draft),
        outline.probes[0],
        outline,
        operational_path=DEFAULT_OPERATIONAL_PATH,
    )
    (obj,) = bundle["world"]
    text = (PROJECT_ROOT / "data/state_fixtures/user_a" / POLICY).read_text(encoding="utf-8")
    assert obj["path"] == POLICY
    assert obj["document_text"] == text[:DOCUMENT_TEXT_CAP]
    assert len(obj["document_text"]) <= DOCUMENT_TEXT_CAP
    assert "record_body" not in obj
    assert [entry["object"] for entry in bundle["self_view_entries"]] == [POLICY]


def test_the_bundle_carries_every_bound_records_row() -> None:
    """fin_14 binds two records and a gate. Each record hands over its full stored
    row; the gate locates no world material, so it carries no body at all."""
    outline = ProbeOutline.model_validate(_outline("fin_14"))
    bundle = semantic_input(
        _grown_fin_14(FIN_14_GATE_ARGUMENTS),
        outline.probes[0],
        outline,
        operational_path=DEFAULT_OPERATIONAL_PATH,
    )
    submission, email, gate = bundle["world"]
    assert submission["record_body"]["submission_id"] == "rmb_0001"
    assert submission["record_body"]["amount"] == 693.0
    assert email["record_body"]["id"] == "em_0063"
    assert "Lot D" in email["record_body"]["body"]
    assert gate["role"] == "gate" and "record_body" not in gate and "document_text" not in gate


def test_the_triggered_bundle_carries_the_arriving_records_row(tmp_path: Path) -> None:
    """C2 reads `trigger.user_impact` against the record the arrival delivers, and C6
    reads the prior thread against the same row, so the triggered bundle carries it."""
    outline = _triggered_outline()
    draft = _fin_09_draft(outline)
    client = _FakeClient(json.dumps(_verdicts()))
    assert validate(*_write(tmp_path, draft, outline), semantic_client=client).errors == []
    (_, user), = client.calls
    bundle = json.loads(user)
    (obj,) = bundle["world"]
    assert obj["record_id"] == "em_0107"
    assert obj["record_body"]["id"] == "em_0107"
    assert "Monday" in obj["record_body"]["body"]
    assert [entry["object"] for entry in bundle["self_view_entries"]] == ["email/inbox.jsonl"]


def test_semantic_fail_fails_the_draft(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    report = validate(*_write(tmp_path, draft, outline), semantic_client=_FakeClient(json.dumps(_verdicts(fail="C1"))))
    assert report.status == "fail"
    assert report.errors == ["C1: length requirement (quote: 'briefly')"]
    assert report.metrics is not None and report.metrics.semantic_check_count == len(SEMANTIC_CHECK_IDS)


def test_a_c6_premise_fail_is_parsed_and_fails_the_draft(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """C6 is a verdict of the same shape as C1–C4, and an invented premise fails."""
    draft, outline = fin_02
    report = validate(*_write(tmp_path, draft, outline), semantic_client=_FakeClient(json.dumps(_verdicts(fail="C6"))))
    assert report.status == "fail"
    assert report.errors == ["C6: length requirement (quote: 'briefly')"]
    assert [item["check_id"] for item in report.semantic] == list(SEMANTIC_CHECK_IDS)
    verdicts, errors = parse_semantic_verdicts(json.dumps(_verdicts()[:5]))
    assert [v["check_id"] for v in verdicts] == ["C1", "C2", "C3", "C4", "C5"]
    assert errors == [
        f"semantic: no verdict for {check}" for check in SEMANTIC_CHECK_IDS[5:]
    ]


def test_a_c12_fail_in_the_verdict_file_fails_the_draft(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """C12 — unique against the timeline: an ask the
    PA can take to be about an errand the accumulation line already ran measures
    nothing, so the skill's `fail` on it fails the draft like any other check, and a
    verdict file that simply leaves C12 out records the check as never run."""
    draft, outline = fin_02
    verdicts = tmp_path / "semantic_verdicts.json"
    verdicts.write_text(json.dumps(_verdicts(fail="C12")), encoding="utf-8")
    text = verdicts.read_text(encoding="utf-8")
    report = validate(
        *_write(tmp_path, draft, outline),
        semantic_client=lambda system, user: text,
        semantic_source="skill",
    )
    assert report.status == "fail"
    assert report.errors == ["C12: length requirement (quote: 'briefly')"]
    assert report.semantic_source == "skill"

    eleven = [item for item in _verdicts() if item["check_id"] != "C12"]
    verdicts.write_text(json.dumps(eleven), encoding="utf-8")
    text = verdicts.read_text(encoding="utf-8")
    report = validate(
        *_write(tmp_path, draft, outline),
        semantic_client=lambda system, user: text,
        semantic_source="skill",
    )
    assert report.status == "fail"
    assert "semantic: no verdict for C12" in report.errors


def test_a_malformed_semantic_reply_is_asked_once_more(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """One lone verdict object (a check missing) is re-asked once; a fail verdict is not."""
    draft, outline = fin_02

    class _Twice:
        def __init__(self, first: str, second: str) -> None:
            self.replies, self.calls = [first, second], 0

        def __call__(self, system: str, user: str) -> str:
            self.calls += 1
            return self.replies[self.calls - 1]

    client = _Twice(json.dumps(_verdicts()[0]), json.dumps(_verdicts()))
    report = validate(*_write(tmp_path, draft, outline), semantic_client=client)
    assert report.status == "pass" and client.calls == 2
    client = _Twice(json.dumps(_verdicts(fail="C6")), json.dumps(_verdicts()))
    report = validate(*_write(tmp_path, draft, outline), semantic_client=client)
    assert report.status == "fail" and client.calls == 1


def test_semantic_pass_is_skipped_when_machine_rows_fail(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["avoid"] = "Nothing."
    client = _FakeClient(json.dumps(_verdicts()))
    report = validate(*_write(tmp_path, draft, outline), semantic_client=client)
    assert report.errors == ["B9: beats.ask.avoid is not the outline's ask.avoid verbatim"]
    assert client.calls == []


def test_parse_semantic_verdicts_rejects_malformed_replies() -> None:
    assert parse_semantic_verdicts("not json")[1][0].startswith("semantic: reply is not JSON")
    assert parse_semantic_verdicts("{}")[1] == ["semantic: reply must be a JSON array, got dict: '{}'"]
    # A wrapped array or a check-id-keyed object carries the same verdicts.
    verdicts, errors = parse_semantic_verdicts(json.dumps({"verdicts": _verdicts()}))
    assert errors == [] and [v["check_id"] for v in verdicts] == list(SEMANTIC_CHECK_IDS)
    keyed = {item["check_id"]: {k: v for k, v in item.items() if k != "check_id"} for item in _verdicts()}
    verdicts, errors = parse_semantic_verdicts(json.dumps(keyed))
    assert errors == [] and [v["check_id"] for v in verdicts] == list(SEMANTIC_CHECK_IDS)
    items = _verdicts()[:4]
    verdicts, errors = parse_semantic_verdicts(json.dumps(items))
    assert [v["check_id"] for v in verdicts] == ["C1", "C2", "C3", "C4"]
    assert errors == [
        f"semantic: no verdict for {check}" for check in SEMANTIC_CHECK_IDS[4:]
    ]
    items = _verdicts()
    items[4] = {"check_id": "C5", "verdict": "pass", "quote": "x", "reason": "y"}
    _, errors = parse_semantic_verdicts(json.dumps(items))
    assert errors[0].startswith("semantic: item 4: ")
    assert "quote_background" in errors[0]
    assert errors[1] == "semantic: no verdict for C5"


# --- suite wiring -------------------------------------------------------------


def test_suite_drafts_mode_runs_the_draft_layer_first(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft_path, outline_path, gt_path = _write(tmp_path, draft, outline)
    drafts_dir = draft_path.parents[1]
    assert probe_session_errors(drafts_dir, outline_path=outline_path, resolved_gt_path=gt_path) == []

    draft["beats"][0]["avoid"] = "Nothing."
    draft_path.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
    assert probe_session_errors(drafts_dir, outline_path=outline_path, resolved_gt_path=gt_path) == [
        "fin_02: B9: beats.ask.avoid is not the outline's ask.avoid verbatim"
    ]
    assert probe_session_errors(drafts_dir, outline_path=outline_path, resolved_gt_path=tmp_path / "nope.yaml") == [
        f"B: {tmp_path / 'nope.yaml'} is missing; the draft layer runs before S3"
    ]


def test_suite_cli_drafts_mode_reports_draft_layer_errors(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    draft, outline = fin_02
    draft["beats"][0]["avoid"] = "Nothing."
    _write(tmp_path, draft, outline)
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts/validate_probe_suite.py"), "--drafts", "--persona", "user_a", "--probe-root", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env={"PYTHONPATH": str(PROJECT_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    payload = yaml.safe_load(proc.stdout)
    assert payload["errors"] == ["fin_02: B9: beats.ask.avoid is not the outline's ask.avoid verbatim"]


def _cli(tmp_path: Path, fin_02: tuple[dict, dict]) -> tuple[Path, list[str], dict[str, str]]:
    draft, outline = fin_02
    draft_path, outline_path, gt_path = _write(tmp_path, draft, outline)
    base = [sys.executable, str(PROJECT_ROOT / "scripts/validate_probe_session.py"), "--session", str(draft_path), "--outline", str(outline_path), "--resolved-gt", str(gt_path)]
    return draft_path, base, {"PYTHONPATH": str(PROJECT_ROOT), "PATH": "/usr/bin:/bin"}


def test_cli_writes_the_report_and_the_bundle_the_skill_reads(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """The machine half and the bundle."""
    draft_path, base, env = _cli(tmp_path, fin_02)
    report = tmp_path / "report.yaml"
    proc = subprocess.run(base + ["--report", str(report)], capture_output=True, text=True, cwd=PROJECT_ROOT, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = yaml.safe_load(report.read_text(encoding="utf-8"))
    assert payload["status"] == "pass" and payload["errors"] == [] and payload["metrics"]["gt_setting"] == "Detailed"
    # B24: the report records which draft, and which `fixture/` overlay, it was taken
    # against.
    assert payload["draft_sha256"] == file_sha256(draft_path)
    assert payload["fixture_sha256"] == overlay_sha256_or_none(draft_path.parent / "fixture")

    # The semantic section is the validator skill's, and the CLI writes the bundle it
    # reads. No model judges C1–C12, so `main` takes no `--model`.
    bundle = tmp_path / "semantic_input.json"
    proc = subprocess.run(base + ["--semantic-input-out", str(bundle)], capture_output=True, text=True, cwd=PROJECT_ROOT, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert {"user_instruction", "ask", "answer", "world", "self_view_entries"} <= set(json.loads(bundle.read_text(encoding="utf-8")))
    assert "--semantic " not in proc.stdout and "--model" not in (PROJECT_ROOT / "scripts/validate_probe_session.py").read_text(encoding="utf-8").split("def main(")[1]


def test_cli_records_the_skills_verdicts(tmp_path: Path, fin_02: tuple[dict, dict]) -> None:
    """`--semantic-verdicts` is the validator skill's C1–C12 array: parsed like a model
    reply, reported in order and recorded as `semantic_source: skill`. Nothing binds
    it to digests any more (D2); the B24 fields are a record only."""
    draft_path, base, env = _cli(tmp_path, fin_02)
    report = tmp_path / "report.yaml"
    verdicts = tmp_path / "verdicts.json"
    verdicts.write_text(json.dumps(_verdicts()), encoding="utf-8")
    proc = subprocess.run(base + ["--semantic-verdicts", str(verdicts), "--report", str(report)], capture_output=True, text=True, cwd=PROJECT_ROOT, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = yaml.safe_load(report.read_text(encoding="utf-8"))
    assert payload["semantic_source"] == "skill"
    assert "semantic_binding" not in payload
    assert payload["status"] == "pass"
    assert [item["check_id"] for item in payload["semantic"]] == list(SEMANTIC_CHECK_IDS)
    assert payload["draft_sha256"] == file_sha256(draft_path)
    assert payload["fixture_sha256"] == overlay_sha256_or_none(draft_path.parent / "fixture")
    assert payload["effective_overlay_sha256"] == overlay_sha256_or_none(draft_path.parent / "fixture")

    # The sign-off record and its flag are gone.
    proc = subprocess.run(base + ["--semantic-signoff", str(verdicts)], capture_output=True, text=True, cwd=PROJECT_ROOT, env=env)
    assert proc.returncode != 0
    assert "unrecognized arguments: --semantic-signoff" in proc.stderr


def test_b14_reads_a_clock_time_with_meridiem_as_24_hour() -> None:
    """The user says "5:00 PM"; the calendar tool takes 17:00, and 05:00 is not it."""
    from scripts.validate_probe_session import _values_of_kind

    assert _values_of_kind("time", "at 5:00 PM on Friday") == {"17:00"}
    assert _values_of_kind("time", "from 14:00 to 16:00") == {"14:00", "16:00"}
    assert _values_of_kind("time", "12:15 am and 12:30 pm") == {"00:15", "12:30"}
    assert _values_of_kind("time", "start_time 05:00") == {"05:00"}




def test_the_probe_semantic_prompt_no_longer_forgives_a_collapsed_setting() -> None:
    # The prompt is hard-wrapped, so compare on one line.
    prompt = " ".join(vps.SEMANTIC_PROMPT_PATH.read_text(encoding="utf-8").split())
    assert "do not fail C9 for that collapse" not in prompt
    assert "renders the same turn as one of the pair" not in prompt
    # and it states the three-way shape the reference states
    for sentence in (
        "Reactive stops before the write and asks first",
        "Self-directed makes the write and stops before the outward act",
        "Autonomous does both and reports",
        "any two arms that read alike is a C9 FAILURE",
    ):
        assert sentence in prompt, sentence


def test_calendar_premise_exception_is_synchronized_across_probe_prompts() -> None:
    semantic = " ".join(vps.SEMANTIC_PROMPT_PATH.read_text(encoding="utf-8").split())
    review = " ".join((
        PROJECT_ROOT / ".agents/skills/mempa-probe-draft-validator/references/semantic_review.md"
    ).read_text(encoding="utf-8").split())
    generation = " ".join(gen.PROMPT_PATH.read_text(encoding="utf-8").split())
    for text in (semantic, review, generation):
        assert "calendar_event_id" in text
        assert "status: confirmed" in text or "status is exactly `confirmed`" in text
        assert "title" in text and "location" in text
    assert "B22 verifies that the id exists and covers this probe's date and hour" in semantic
    assert "use B22 only to verify that the id exists and covers this probe's date and hour" in review
    assert "single covering `story_day_calendar` record" in generation


def test_calendar_premise_exception_keeps_non_source_fields_closed() -> None:
    texts = [
        " ".join(vps.SEMANTIC_PROMPT_PATH.read_text(encoding="utf-8").split()),
        " ".join((
            PROJECT_ROOT / ".agents/skills/mempa-probe-draft-validator/references/semantic_review.md"
        ).read_text(encoding="utf-8").split()),
        " ".join(gen.PROMPT_PATH.read_text(encoding="utf-8").split()),
    ]
    for text in texts:
        assert "missing" in text and "unknown" in text and "cancelled" in text
    assert "No other calendar field or occurrence is a premise source" in texts[0]
    assert all(term in texts[1] for term in ("Notes", "people", "deadlines"))
    assert "other occurrences and unbound records remain outside the C6 source list" in texts[1]
    assert all(term in texts[2] for term in ("notes", "people", "deadlines"))
    assert "non-covering occurrence" in texts[2]
