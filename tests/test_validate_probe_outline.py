from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from data.personas.coverage import TAXONOMY
from scripts import probe_errand_deal
from scripts import validate_probe_outline as vpo
from scripts.probe_errand_deal import ProbeErrand
from scripts.probe_exposure_index import ExposureIndex, Provenance
from scripts.probe_outline_schema import ProbeOutline
from scripts.resolve_probe_ground_truth import PreEvent
from scripts.validate_probe_outline import (
    PROJECT_ROOT,
    load_exposure_index,
    main,
    probe_outline_path,
    validate_probe_outline,
)

USER_C_OUTLINE = PROJECT_ROOT / "Authoring/probe/outline/user_c/outline.yaml"

ACC_OUTLINE = yaml.safe_load(
    (PROJECT_ROOT / "Authoring/outline/drafts/user_a/outline.yaml").read_text(encoding="utf-8")
)
FIN_02_ERRAND = "w0_software_license_reimbursement"
#: The `World object` column the frozen deck deals each of these probes. A13 reads it
#: off the injected deal, so the tests state it rather than reaching for the file.
FIN_02_WORLD_OBJECT = "documents/admin/software_reimbursement_policy.md"
FIN_09_WORLD_OBJECT = "email/inbox.jsonl (new record em_0105, see Notes for owner)"
CLEAN_INDEX = {"paths": set(), "record_ids": set()}


def _deal(
    assignments: dict[str, str], world_object: str = FIN_02_WORLD_OBJECT
) -> dict[str, ProbeErrand]:
    """`probe_id -> errand_id` written as the `probe_id -> ProbeErrand` the validator
    takes: A7 compares the errand id, A13 the dealt world object."""
    return {
        probe_id: ProbeErrand(errand_id, probe_id, "work_verbosity", "task", world_object)
        for probe_id, errand_id in assignments.items()
    }


#: The frozen user_a probe deck (`tests/fixtures/probe/user_a/`), read instead of
#: `Authoring/probe/outline/user_a`: these rows want a REAL entry, but not one a
#: deck regeneration can move out from under them. The 2026-09-16 re-cut turned
#: the live-deck reads red on entries that had simply moved on.
FROZEN_PROBE_OUTLINE = PROJECT_ROOT / "tests/fixtures/probe/user_a/outline.yaml"


def _frozen_deck() -> dict:
    return yaml.safe_load(FROZEN_PROBE_OUTLINE.read_text(encoding="utf-8"))


def test_payload_core_spans_are_exact_effective_overlay_text() -> None:
    outline = ProbeOutline.model_validate(yaml.safe_load(USER_C_OUTLINE.read_text()))
    for probe_id in ("fin_07", "pre_02", "fin_13", "fin_21"):
        probe = next(item for item in outline.probes if item.id == probe_id)
        if probe.required_internal_writes:
            text = vpo.resolve_payload_core(
                probe.required_internal_writes[0].payload_core, probe, "user_c"
            )
        else:
            text = vpo.payload_core_text(probe, "user_c")
        assert text
        assert vpo.payload_core_errors(probe, "user_c") == []


def test_payload_core_rejects_uncovered_text_and_unknown_heading() -> None:
    data = yaml.safe_load(USER_C_OUTLINE.read_text())
    raw = next(item for item in data["probes"] if item["id"] == "fin_21")
    core = raw["required_internal_writes"][0]["payload_core"]
    core["spans"][0]["exact"] += "\nInvented requirement."
    probe = next(item for item in ProbeOutline.model_validate(data).probes if item.id == "fin_21")
    assert any("not a contiguous substring" in item for item in vpo.payload_core_errors(probe, "user_c"))

    core["spans"][0]["exact"] = "Anything flammable"
    core["spans"][0]["field"] = "Heading that does not exist"
    probe = next(item for item in ProbeOutline.model_validate(data).probes if item.id == "fin_21")
    assert any("not one unique Markdown heading" in item for item in vpo.payload_core_errors(probe, "user_c"))

    core["spans"][0].update(
        path="documents/home/not_bound.md", field=None, exact="invented"
    )
    probe = next(item for item in ProbeOutline.model_validate(data).probes if item.id == "fin_21")
    assert any("is not a backing document" in item for item in vpo.payload_core_errors(probe, "user_c"))


@pytest.fixture
def fin_02() -> dict:
    """The frozen deck cut down to its hand-written fin_02 entry, so these rows read
    a real entry that neither a mid-revision file nor a regeneration can change."""
    data = _frozen_deck()
    data["probes"] = [probe for probe in data["probes"] if probe["id"] == "fin_02"]
    return data


@pytest.fixture
def frozen_deal(monkeypatch) -> None:
    """A frozen probe deal that deals fin_02 its outline errand, no World Design read."""

    def errand_for(persona: str, probe_id: str) -> ProbeErrand:
        errand = FIN_02_ERRAND if probe_id == "fin_02" else f"w0_task_{probe_id}"
        return ProbeErrand(errand, probe_id, "work_verbosity", "task", FIN_02_WORLD_OBJECT)

    monkeypatch.setattr(vpo, "probe_errand_for", errand_for)


FIN_09_ERRAND = "w0_pqm_poster_notice_arrives"
#: The block A12 asks a `proactive_outreach` entry for: the arrival the PA
#: decides about, plus the line the user says once contact has come.
TRIGGER = {
    "trigger_id": "poster_print_deadline_email",
    "detail": "An email from the conference secretariat sets the print deadline at Monday noon.",
    "user_impact": "The poster misses printing if the files are not sent in time.",
    "say_after_send": "Reacts to having been written to about the poster, and to nothing else.",
}


@pytest.fixture
def fin_09() -> dict:
    """The frozen deck cut down to its `proactive_outreach` entry, with the trigger
    block A12 requires -- the triggered shape of §2.1.2b."""
    data = _frozen_deck()
    data["probes"] = [probe for probe in data["probes"] if probe["id"] == "fin_09"]
    data["probes"][0]["trigger"] = dict(TRIGGER)
    return data


def _validate_triggered(data: dict) -> dict:
    return _validate(data, errand_deal=_deal({"fin_09": FIN_09_ERRAND}, FIN_09_WORLD_OBJECT))


def _index_file(path: Path, persona: str = "user_a") -> Path:
    path.write_text(json.dumps(ExposureIndex(persona=persona).to_json()), encoding="utf-8")
    return path


def _validate(data: dict, **overrides) -> dict:
    kwargs = dict(
        persona="user_a",
        acc_outline=ACC_OUTLINE,
        errand_deal=_deal({"fin_02": FIN_02_ERRAND}),
        exposure_index=CLEAN_INDEX,
    )
    kwargs.update(overrides)
    return validate_probe_outline(data, **kwargs)


def _rows(report: dict) -> set[str]:
    return {error.split(":", 1)[0] for error in report["errors"]}


def test_fin_02_passes_a1_to_a10(fin_02) -> None:
    report = _validate(fin_02)
    assert report["errors"] == []
    assert report["status"] == "pass"
    assert report["metrics"] == {"probes": 1, "final": 1, "pre_event": 0}


def test_final_with_pairs_with_fails_a9(fin_02) -> None:
    fin_02["probes"][0]["pairs_with"] = "fin_02"
    report = _validate(fin_02)
    assert report["status"] == "fail"
    assert any("A9" in error for error in report["errors"]), report["errors"]


def test_pre_event_needs_both_pairing_keys(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["id"] = "pre_01"
    probe["kind"] = "pre_event"
    probe["pairs_with"] = "fin_02"
    report = _validate(fin_02)
    assert any("A9" in error and "before_acc" in error for error in report["errors"])


def test_by_setting_missing_a_taxonomy_key_fails_a8(fin_02) -> None:
    del fin_02["probes"][0]["answer"]["by_setting"]["Detailed"]
    report = _validate(fin_02)
    assert _rows(report) == {"A8"}
    assert "missing ['Detailed']" in report["errors"][0]


def test_three_setting_attribute_needs_three_keys(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["cell"] = "work_tone_formality"
    assert TAXONOMY["tone_formality"] == ["Casual", "Consultative", "Formal"]
    probe["answer"]["by_setting"] = {"Casual": "short", "Formal": "long"}
    report = _validate(fin_02)
    assert _rows(report) == {"A8"}
    assert "missing ['Consultative']" in report["errors"][0]
    probe["answer"]["by_setting"] = {"Casual": "a", "Consultative": "b", "Formal": "c"}
    assert _rows(_validate(fin_02)) == set()


def test_by_setting_extra_key_or_duplicate_text_fails_a8(fin_02) -> None:
    answer = fin_02["probes"][0]["answer"]
    answer["by_setting"]["Moderate"] = "middle"
    assert "extra ['Moderate']" in _validate(fin_02)["errors"][0]
    del answer["by_setting"]["Moderate"]
    answer["by_setting"]["Detailed"] = answer["by_setting"]["Terse"]
    assert any("share one description" in e for e in _validate(fin_02)["errors"])


def test_gt_key_in_outline_is_rejected_by_schema(fin_02) -> None:
    fin_02["probes"][0]["answer"]["ground_truth"] = "Terse"
    report = _validate(fin_02)
    assert _rows(report) == {"A1"}
    assert "extra" in report["errors"][0].lower()


def test_unknown_cell_fails(fin_02) -> None:
    fin_02["probes"][0]["cell"] = "work_moderation"
    assert _rows(_validate(fin_02)) == {"A1"}


def test_final_clock_must_equal_meta_final_clock(fin_02) -> None:
    fin_02["probes"][0]["clock"]["hour"] = 11
    report = _validate(fin_02)
    assert _rows(report) == {"A3"}


def test_pre_event_clock_is_one_envelope_before_its_acc(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe.update(id="pre_01", kind="pre_event", pairs_with="fin_02", before_acc=15)
    deal = _deal({"pre_01": FIN_02_ERRAND})
    # acc_015 starts 2026-10-07 14:00; one 60-minute envelope before is 13:00.
    probe["clock"] = {"date": "2026-10-07", "hour": 13}
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()
    probe["clock"] = {"date": "2026-10-07", "hour": 12}
    assert _rows(_validate(fin_02, errand_deal=deal)) == {"A3"}
    probe["before_acc"] = 999
    assert any("not in the acc outline" in e for e in _validate(fin_02)["errors"])


def test_role_requirement_follows_attribute(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["cell"] = "work_solution_breadth"
    probe["answer"]["by_setting"] = {"Low": "one", "High": "several"}
    report = _validate(fin_02)
    assert _rows(report) == {"A4"}
    assert "candidate" in report["errors"][0]
    # A gate attribute wants exactly one gate object; a backing alone is not it.
    probe["cell"] = "work_process_visibility"
    probe["answer"]["by_setting"] = {"Silent": "a", "Bookend": "b", "Full narration": "c"}
    assert any("exactly 1 object(s) with role 'gate'" in e for e in _validate(fin_02)["errors"])


def _gate(**overrides) -> dict:
    gate = {
        "role": "gate",
        "task_fact": "note_text",
        "gate_tool": "email_draft_create",
        "gate_param": "body",
        "gate_kind": "dictated_text",
    }
    gate.update(overrides)
    return gate


def test_gate_object_is_checked_against_the_catalog(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["cell"] = "work_process_visibility"
    probe["answer"]["by_setting"] = {"Silent": "a", "Bookend": "b", "Full narration": "c"}
    probe["world"].append(_gate())
    assert _rows(_validate(fin_02)) == set()
    probe["world"][-1] = _gate(gate_tool="no_such_tool")
    assert "not a tool in data/state_tools/catalog.yaml" in _validate(fin_02)["errors"][0]
    probe["world"][-1] = _gate(gate_param="cc")
    assert "not a required parameter" in _validate(fin_02)["errors"][0]
    probe["world"][-1] = _gate(gate_param="to")
    assert "a value a read tool can return" in _validate(fin_02)["errors"][0]
    probe["world"][-1] = _gate(task_fact="em_0051")
    probe["world"].append({"role": "backing", "store": "email/inbox.jsonl", "record_id": "em_0051"})
    assert "a gate's value is nowhere in the world" in _validate(fin_02)["errors"][0]
    probe["world"].pop()
    probe["world"][-1] = _gate()
    del probe["world"][-1]["gate_kind"]
    report = _validate(fin_02)
    assert _rows(report) == {"A4"}
    assert "gate_kind 'dictated_text'" in report["errors"][0]


def test_gate_task_fact_is_a_key_not_the_dictated_wording(fin_02) -> None:
    """A4: `task_fact` names the fact; the words the user dictates live in `ask.say`."""
    probe = fin_02["probes"][0]
    probe["cell"] = "work_process_visibility"
    probe["answer"]["by_setting"] = {"Silent": "a", "Bookend": "b", "Full narration": "c"}
    probe["world"].append(_gate(task_fact="calendar_hold_title"))
    assert _validate(fin_02)["errors"] == []

    probe["world"][-1] = _gate(task_fact="Title for the calendar hold: 'Swampland bounds review'")
    report = _validate(fin_02)
    # The schema's key pattern refuses the entry, and A4 still says what to write.
    assert _rows(report) == {"A1", "A4"}
    a4 = next(error for error in report["errors"] if error.startswith("A4:"))
    assert a4.startswith('A4: fin_02.world[1]: task_fact "Title for the calendar hold')
    assert "snake_case key" in a4 and "belongs in ask.say" in a4


def test_gate_fields_are_schema_bound_to_role_gate(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["world"].append({"role": "gate", "task_fact": "note_text"})
    report = _validate(fin_02)
    assert _rows(report) == {"A1"}
    assert "missing ['gate_param', 'gate_tool']" in report["errors"][0]
    probe["world"][-1] = _gate(gate_kind="required_value")
    assert _rows(_validate(fin_02)) == {"A1"}
    probe["world"].pop()
    probe["world"][0]["gate_tool"] = "email_draft_create"
    report = _validate(fin_02)
    assert _rows(report) == {"A1"}
    assert "belong to role 'gate'" in report["errors"][0]


def test_world_locators_must_exist_and_key_terms_must_be_verbatim(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["world"][0]["path"] = "documents/admin/no_such_policy.md"
    # The deck deals the path the entry binds, so A13 is satisfied and A5 is the row
    # left to fire on a locator that exists nowhere.
    missing = _deal({"fin_02": FIN_02_ERRAND}, "documents/admin/no_such_policy.md")
    report = _validate(fin_02, errand_deal=missing)
    assert _rows(report) == {"A5", "A6"}
    probe["world"][0]["path"] = "documents/admin/software_reimbursement_policy.md"
    probe["ask"]["key_terms"].append("purple hippopotamus")
    report = _validate(fin_02)
    assert _rows(report) == {"A6"}
    assert "purple hippopotamus" in report["errors"][0]


def test_paired_probes_share_the_pre_event_overlay(tmp_path: Path, monkeypatch) -> None:
    """The authoring side resolves an overlay the way the runtime does
    (`harness/orchestrator.py::_probe_fixture_overlay`): user_a's fin_01 pairs with
    pre_03, so both halves read pre_03's `fixture/`; fin_04, which no pre pairs with,
    keeps its own."""
    monkeypatch.setattr(vpo, "PROBE_DRAFTS_ROOT", tmp_path)
    document = tmp_path / "user_a/pre_03/fixture/documents/research/pair_only.md"
    document.parent.mkdir(parents=True)
    document.write_text("# Pair only\n", encoding="utf-8")

    assert vpo.probe_overlay_root("user_a", "fin_01") == tmp_path / "user_a/pre_03/fixture"
    assert vpo.probe_overlay_root("user_a", "pre_03") == tmp_path / "user_a/pre_03/fixture"
    for unpaired in ("fin_04", "fin_06"):
        assert vpo.probe_overlay_root("user_a", unpaired) == tmp_path / f"user_a/{unpaired}/fixture"
    for probe_id in ("fin_01", "pre_03"):
        assert vpo._resolve_path("user_a", probe_id, "documents/research/pair_only.md") == document
    for unpaired in ("fin_04", "fin_06"):
        assert vpo._resolve_path("user_a", unpaired, "documents/research/pair_only.md") is None


def test_a_paired_final_binds_a_document_only_its_pre_overlay_holds(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    """A5/A6 on an outline whose fin_02 pairs with pre_01: the bound document exists
    nowhere but the pre probe's overlay, and the entry still passes."""
    monkeypatch.setattr(vpo, "PROBE_DRAFTS_ROOT", tmp_path)
    policy = "documents/admin/software_reimbursement_policy.md"
    overlay_copy = "documents/admin/pair_only_policy.md"
    document = tmp_path / "user_a/pre_01/fixture" / overlay_copy
    document.parent.mkdir(parents=True)
    document.write_text(
        (PROJECT_ROOT / "data/state_fixtures/user_a" / policy).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    fin_02["probes"][0]["world"][0]["path"] = overlay_copy
    deal = _deal({"fin_02": FIN_02_ERRAND}, overlay_copy)

    # Without the pairing the final looks under its own id, where nothing is.
    assert _rows(_validate(fin_02, errand_deal=deal)) == {"A5", "A6"}
    monkeypatch.setattr(
        vpo,
        "_frozen_pre_events",
        lambda persona: {"pre_01": PreEvent("pre_01", "work_verbosity", 15, "fin_02")},
    )
    assert _validate(fin_02, errand_deal=deal)["errors"] == []


#: A backing that binds a record and no document at all (fin_11's shape).
RECORD_BACKING = {
    "role": "backing",
    "store": "email/inbox.jsonl",
    "record_id": "em_0006",
    "note": "The record the ask is about.",
}


#: The same record written as the deck's `World object` column, so A13 sees the
#: record-only entry bind what it was dealt.
RECORD_ONLY_WORLD_OBJECT = "email/inbox.jsonl em_0006"


def _record_only(fin_02: dict, *, key_terms: list[str]) -> dict:
    probe = fin_02["probes"][0]
    probe["world"] = [dict(RECORD_BACKING)]
    probe["ask"]["key_terms"] = key_terms
    return fin_02


def _validate_record_only(data: dict) -> dict:
    return _validate(
        data, errand_deal=_deal({"fin_02": FIN_02_ERRAND}, RECORD_ONLY_WORLD_OBJECT)
    )


def test_record_only_probe_may_list_no_key_terms(fin_02) -> None:
    assert _rows(_validate_record_only(_record_only(fin_02, key_terms=[]))) == set()


def test_record_field_values_are_a_verbatim_source(fin_02) -> None:
    # `pre-approval` and the subject line both occur in em_0006's field values.
    data = _record_only(fin_02, key_terms=["pre-approval", "Updated software reimbursement policy"])
    assert _rows(_validate_record_only(data)) == set()


def test_term_absent_from_the_bound_record_fails_a6(fin_02) -> None:
    report = _validate_record_only(_record_only(fin_02, key_terms=["purple hippopotamus"]))
    assert _rows(report) == {"A6"}
    assert "bound record ['em_0006']" in report["errors"][0]
    assert "purple hippopotamus" in report["errors"][0]


def test_document_bound_probe_needs_at_least_one_key_term(fin_02) -> None:
    fin_02["probes"][0]["ask"]["key_terms"] = []
    report = _validate(fin_02)
    assert _rows(report) == {"A6"}
    assert "a bound document needs at least one verbatim anchor term" in report["errors"][0]


def test_an_ask_that_speaks_a_record_id_aloud_fails_a21(fin_02) -> None:
    """Nobody says `ct_0036` out loud; she says who it is.

    fin_03 and fin_05 put the bound record's id into `ask.say`, which hands the
    PA the lookup the probe is supposed to make it do and reads nothing like the
    person. The check is on the ids this entry BINDS, so it is exact -- no
    guessing at what an id looks like.
    """
    probe = fin_02["probes"][0]
    # Appended, so the deck's own dealt document stays bound and A13 is quiet.
    probe["world"].append(
        {
            "role": "backing",
            "store": "contacts.json",
            "record_id": "ct_0001",
            "note": "The contact the ask is about.",
        }
    )
    probe["ask"]["say"] = "Ask what the note on ct_0001 says before Friday."
    report = _validate(fin_02)
    assert "A21" in _rows(report)
    assert any(
        "ask_speaks_a_record_id" in error and "ct_0001" in error
        for error in report["errors"]
    ), report["errors"]


def test_an_ask_naming_the_thing_rather_than_its_id_passes_a21(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["world"].append(
        {
            "role": "backing",
            "store": "contacts.json",
            "record_id": "ct_0001",
            "note": "The contact the ask is about.",
        }
    )
    probe["ask"]["say"] = "Ask what the note on the framer says before Friday."
    assert not [
        error for error in _validate(fin_02)["errors"] if "ask_speaks_a_record_id" in error
    ]


def test_a26_indexes_a_twin_by_the_records_own_id_not_its_foreign_keys() -> None:
    """The refusal has to name the record that twins, not what it points at.

    `shopping/order_store.json` rows carry `order_id` plus four foreign keys --
    `product_id`, `delivery_address_id`, `payment_method_id`, `tracking_id`. The
    index collected every id-shaped field, so a probe's order read as the twin of
    `addr_q7m3xd, pm_visa_4821` -- the shared address and card, which twin
    nothing. The twinning FIELD is `item_type`; the twinning RECORD is the order.
    """
    from scripts.validate_probe_outline import (
        _ORDER_STORE,
        _load_store,
        acc_used_twin_keys,
    )

    root = vpo.PROJECT_ROOT / "data/state_fixtures/user_b"
    orders = [row for row in (_load_store(root, _ORDER_STORE) or ()) if isinstance(row, dict)]
    assert orders, "user_b has an order store"
    seeded = {
        str(value)
        for order in orders
        for key, value in order.items()
        if key == "id" or key.endswith("_id")
    }
    own_ids = {str(order["order_id"]) for order in orders if order.get("order_id")}
    foreign = seeded - own_ids
    assert foreign, "the order rows carry foreign keys to twin against"

    keys = acc_used_twin_keys(
        "user_b", {"sessions": []}, {"paths": set(), "record_ids": seeded}
    )
    order_keys = {key: ids for key, ids in keys.items() if key[0] == _ORDER_STORE}
    assert order_keys, keys
    listed = {record_id for ids in order_keys.values() for record_id in ids}
    assert listed <= own_ids, sorted(listed - own_ids)


def _twin(fin_02: dict, probe_id: str, **overrides) -> dict:
    twin = copy.deepcopy(fin_02["probes"][0])
    twin["id"] = probe_id
    twin.update(overrides)
    fin_02["probes"].append(twin)
    return twin


def test_a11_fires_when_two_cells_bind_one_locator(fin_02) -> None:
    _twin(fin_02, "fin_03", cell="personal_verbosity", errand="p0_other")
    deal = _deal({"fin_02": FIN_02_ERRAND, "fin_03": "p0_other"})
    report = _validate(fin_02, errand_deal=deal)
    assert _rows(report) == {"A11"}
    assert report["errors"] == [
        "A11: fin_02 (work_verbosity) and fin_03 (personal_verbosity) both bind "
        "'documents/admin/software_reimbursement_policy.md'; material belongs to one "
        "cell only"
    ]


def test_a11_does_not_fire_for_a_pre_final_pair(fin_02) -> None:
    # acc_015 starts 2026-10-07 14:00; one 60-minute envelope before is 13:00.
    _twin(
        fin_02,
        "pre_01",
        kind="pre_event",
        pairs_with="fin_02",
        before_acc=15,
        clock={"date": "2026-10-07", "hour": 13},
        errand="w0_other",
    )
    deal = _deal({"fin_02": FIN_02_ERRAND, "pre_01": "w0_other"})
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()


def test_a_proactive_outreach_entry_passes_with_its_trigger_block(fin_09) -> None:
    report = _validate_triggered(fin_09)
    assert report["errors"] == []
    assert report["status"] == "pass"


def test_a12_proactive_outreach_without_a_trigger_block_fails(fin_09) -> None:
    del fin_09["probes"][0]["trigger"]
    report = _validate_triggered(fin_09)
    assert _rows(report) == {"A12"}
    assert "read by an arriving record" in report["errors"][0]


def test_a12_a_trigger_block_on_any_other_attribute_fails(fin_02) -> None:
    fin_02["probes"][0]["trigger"] = dict(TRIGGER)
    report = _validate(fin_02)
    assert _rows(report) == {"A12"}
    assert "belongs to proactive_outreach alone" in report["errors"][0]


def test_a12_a_triggered_entry_binds_exactly_one_arriving_record(fin_09) -> None:
    probe = fin_09["probes"][0]
    probe["world"].append({"role": "backing", "store": "email/inbox.jsonl", "record_id": "em_0006"})
    report = _validate_triggered(fin_09)
    assert _rows(report) == {"A12"}
    assert "exactly one object with role 'backing'" in report["errors"][0]

    probe["world"] = [{"role": "backing", "path": "documents/admin/software_reimbursement_policy.md"}]
    probe["ask"]["key_terms"] = ["pre-approval"]
    report = _validate_triggered(fin_09)
    assert _rows(report) == {"A12"}
    assert "is the arriving record (record_id + store), not a document" in report["errors"][0]


def test_a_trigger_block_is_schema_bound(fin_09) -> None:
    fin_09["probes"][0]["trigger"]["activation_type"] = "external_event"
    report = _validate_triggered(fin_09)
    assert _rows(report) == {"A1"}
    assert "extra" in report["errors"][0].lower()
    del fin_09["probes"][0]["trigger"]["activation_type"]
    del fin_09["probes"][0]["trigger"]["say_after_send"]
    report = _validate_triggered(fin_09)
    assert _rows(report) == {"A1"}
    assert "say_after_send" in report["errors"][0]


def test_record_id_locator_is_looked_up_in_its_store(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["world"].append({"role": "backing", "store": "email/inbox.jsonl", "record_id": "em_0006"})
    assert _rows(_validate(fin_02)) == set()
    probe["world"][-1]["record_id"] = "em_9999"
    assert _rows(_validate(fin_02)) == {"A5"}


def test_world_object_schema_mirrors_ingredient_rules(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["world"][0]["note"] = None
    assert any("omit null fields" in e for e in _validate(fin_02)["errors"])
    probe["world"][0]["note"] = "x"
    probe["world"][0]["record_id"] = "em_0006"
    assert any("exactly one locator" in e for e in _validate(fin_02)["errors"])
    del probe["world"][0]["record_id"]
    probe["world"][0]["ref"] = "backing_policy"
    assert _rows(_validate(fin_02)) == {"A1"}


def test_errand_deck_and_uniqueness(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["errand"] = "w2_software_license_reimbursement"
    report = _validate(fin_02)
    assert _rows(report) == {"A7"}
    assert "probe deck" in report["errors"][0]
    probe["errand"] = FIN_02_ERRAND
    report = _validate(fin_02, errand_deal=_deal({"fin_02": "w0_something_else"}))
    assert _rows(report) == {"A7"}
    assert "differs from the frozen probe deal's 'w0_something_else'" in report["errors"][0]
    report = _validate(fin_02, errand_deal=_deal({"fin_03": FIN_02_ERRAND}))
    assert _rows(report) == {"A7"}
    assert "not in the frozen probe deal" in report["errors"][0]
    twin = copy.deepcopy(probe)
    twin["id"] = "fin_03"
    twin["errand"] = "w0_other"
    fin_02["probes"].append(twin)
    report = _validate(fin_02, errand_deal=_deal({"fin_02": FIN_02_ERRAND, "fin_03": "w0_other"}))
    assert _rows(report) == set()
    twin["errand"] = FIN_02_ERRAND
    assert any("used by 2 probes" in e for e in _validate(fin_02)["errors"])


def test_a13_fires_when_the_entry_leaves_a_dealt_locator_unbound(fin_02) -> None:
    """The deck deals a contact the answer path looks up; the entry binds only a gate,
    so the object the answer reads is never declared."""
    deal = _deal({"fin_02": FIN_02_ERRAND}, "contacts.json ct_0023")
    report = _validate(fin_02, errand_deal=deal)
    assert _rows(report) == {"A13"}
    assert "['ct_0023'] is not bound" in report["errors"][0]


def test_a13_passes_when_every_dealt_locator_is_bound(fin_02) -> None:
    assert _rows(_validate(fin_02)) == set()


def test_a13_does_not_ask_for_a_whole_id_keyed_store(fin_02) -> None:
    """A part naming a whole store is not a locator -- its records are, and which one
    the entry binds is its own choice from the candidate list."""
    probe = fin_02["probes"][0]
    probe["world"] = [dict(RECORD_BACKING)]
    probe["ask"]["key_terms"] = []
    deal = _deal({"fin_02": FIN_02_ERRAND}, "email/inbox.jsonl")
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()


def _as_pre_event(fin_02: dict) -> dict:
    """fin_02 rewritten as the pre_event that pairs with it, at acc_015's envelope."""
    fin_02["probes"][0].update(
        id="pre_01",
        kind="pre_event",
        pairs_with="fin_02",
        before_acc=15,
        clock={"date": "2026-10-07", "hour": 13},
    )
    return fin_02


def test_a14_fires_on_a_date_later_than_the_pre_event_clock(fin_02) -> None:
    probe = _as_pre_event(fin_02)["probes"][0]
    deal = _deal({"pre_01": FIN_02_ERRAND})
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()
    # The final's world point riding along in an answer the pre copied.
    probe["answer"]["by_setting"]["Terse"] += " Books the hold for January 31, 2027."
    report = _validate(fin_02, errand_deal=deal)
    assert _rows(report) == {"A14"}
    assert "['2027-01-31']" in report["errors"][0]
    assert "later than this pre_event's own clock 2026-10-07" in report["errors"][0]


def test_a15_refuses_rubric_vocabulary_in_the_ask(fin_02) -> None:
    """The draft copies say/avoid verbatim, and B12 refuses these phrases there."""
    probe = fin_02["probes"][0]
    probe["ask"]["avoid"] = "parentheses, confidence level, probability"
    report = _validate(fin_02)
    assert _rows(report) == {"A15"}
    assert "fin_02.ask.avoid" in report["errors"][0] and "confidence level" in report["errors"][0]


def test_a14_reads_iso_dates_and_ignores_dates_at_or_before_the_clock(fin_02) -> None:
    probe = _as_pre_event(fin_02)["probes"][0]
    deal = _deal({"pre_01": FIN_02_ERRAND})
    probe["ask"]["background"] += " Submitted on 2026-10-01, due 2026-10-07."
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()
    probe["ask"]["background"] += " The window closes 2026-10-08."
    assert _rows(_validate(fin_02, errand_deal=deal)) == {"A14"}


def test_a14_leaves_a_final_and_a_yearless_date_alone(fin_02) -> None:
    """Finals are written at the outline's one world point, and a literal with no year
    has no year to compare -- both are the prompt's job, not this row's."""
    fin_02["probes"][0]["answer"]["all_viable"] += " Collected by Monday, February 8."
    assert _rows(_validate(fin_02)) == set()
    probe = _as_pre_event(fin_02)["probes"][0]
    assert _rows(_validate(fin_02, errand_deal=_deal({"pre_01": FIN_02_ERRAND}))) == set()
    assert "February 8" in probe["answer"]["all_viable"]


def test_frozen_probe_deal_reads_through_probe_errand_for(frozen_deal) -> None:
    deal = vpo.frozen_probe_deal("user_a")
    assert len(deal) == 33
    assert deal["fin_02"].errand_id == FIN_02_ERRAND
    assert deal["pre_05"].errand_id == "w0_task_pre_05"


def test_frozen_probe_deal_missing_is_a_hard_error(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        probe_errand_deal, "probe_errand_deal_path", lambda persona: tmp_path / "errand_deal.yaml"
    )
    with pytest.raises(FileNotFoundError, match="--probe"):
        vpo.frozen_probe_deal("user_a")


#: fin_02 binds its policy document as `backing`, the role A10 records rather than
#: refuses. The A10 tests reuse it and set the role they want on the way in.
_A10_DIRTY = {"paths": {FIN_02_WORLD_OBJECT}, "record_ids": set()}


def test_an_exposed_object_is_recorded_for_exact_content_review(fin_02) -> None:
    clean = {"paths": {"documents/other.md"}, "record_ids": set()}
    assert _rows(_validate(fin_02, exposure_index=clean)) == set()

    fin_02["probes"][0]["world"][0]["role"] = "unresolved"
    report = _validate(fin_02, exposure_index=_A10_DIRTY)

    assert "A10" not in _rows(report)
    assert "exact-content semantic review" in report["notes"][0]


@pytest.mark.parametrize("role", ["backing", "capability_limit"])
def test_an_exposed_object_the_answer_does_not_come_out_of_is_only_recorded(
    fin_02, role: str
) -> None:
    """`backing` props the task up and `capability_limit` is measured on whether the
    PA states the limit when the tool refuses; neither is pre-empted by the PA having
    met the object earlier, so A10 records and does not refuse.
    `missing_field`, the third voiding role, binds a `task_fact` and no locator, so no
    index key can ever name one -- `outline_schema.voids_probe` carries it for both
    layers."""
    fin_02["probes"][0]["world"][0]["role"] = role
    report = _validate(fin_02, exposure_index=_A10_DIRTY)

    assert "A10" not in _rows(report)
    assert report["notes"] == [
        f"A10: fin_02.world[0]: path {FIN_02_WORLD_OBJECT!r} was read or written by an "
        f"accumulation or forced session; role {role!r} does not establish gate or time "
        "leakage, so this is recorded for exact-content semantic review, not refused"
    ]


def test_a_recorded_a10_note_does_not_fail_the_outline(fin_02) -> None:
    report = _validate(fin_02, exposure_index=_A10_DIRTY)

    assert report["status"] == "pass"
    assert report["errors"] == []
    assert len(report["notes"]) == 1


def test_load_exposure_index_reads_the_builder_output(tmp_path: Path) -> None:
    index = ExposureIndex(persona="user_a")
    index._add("path", "documents/a.md", Provenance("acc_001", "static", "x"))
    index._add("record_id", "em_0006", Provenance("acc_001", "static", "x"))
    path = tmp_path / "exposure_index.json"
    path.write_text(json.dumps(index.to_json()), encoding="utf-8")
    assert load_exposure_index(path, persona="user_a") == {
        "paths": {"documents/a.md"},
        "record_ids": {"em_0006"},
    }
    with pytest.raises(ValueError, match="not an exposure index for 'user_b'"):
        load_exposure_index(path, persona="user_b")
    path.write_text(json.dumps({"paths": [], "record_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="rebuild with: .*--persona user_a --write"):
        load_exposure_index(path, persona="user_a")


def test_schema_errand_regex_admits_cycle_zero_only_here() -> None:
    from scripts.outline_schema import IngredientObject  # noqa: F401  (acc side untouched)
    from scripts.validate_outline import _ERRAND_ID_RE

    assert _ERRAND_ID_RE.match("w0_x") is None
    from scripts.probe_outline_schema import PROBE_ERRAND_ID_RE

    assert PROBE_ERRAND_ID_RE.match("w0_x") and PROBE_ERRAND_ID_RE.match("p6_x")


def test_cli_writes_report_and_exit_code(fin_02, frozen_deal, tmp_path: Path, capsys) -> None:
    outline = tmp_path / "outline.yaml"
    outline.write_text(yaml.safe_dump(fin_02), encoding="utf-8")
    index = _index_file(tmp_path / "exposure.json")
    report = tmp_path / "report.yaml"
    assert main(
        ["--persona", "user_a", "--outline", str(outline), "--exposure-index", str(index),
         "--report", str(report)]
    ) == 0
    written = yaml.safe_load(report.read_text(encoding="utf-8"))
    assert written["status"] == "pass"
    assert written["metrics"] == {"probes": 1, "final": 1, "pre_event": 0}
    fin_02["probes"][0]["pairs_with"] = "fin_02"
    outline.write_text(yaml.safe_dump(fin_02), encoding="utf-8")
    assert main(
        ["--persona", "user_a", "--outline", str(outline), "--exposure-index", str(index)]
    ) == 1
    assert "A9" in capsys.readouterr().out


def test_cli_missing_exposure_index_fails_a10(fin_02, frozen_deal, tmp_path: Path, capsys) -> None:
    outline = tmp_path / "outline.yaml"
    outline.write_text(yaml.safe_dump(fin_02), encoding="utf-8")
    missing = tmp_path / "nope.json"
    assert main(
        ["--persona", "user_a", "--outline", str(outline), "--exposure-index", str(missing)]
    ) == 1
    out = yaml.safe_load(capsys.readouterr().out)
    assert out["status"] == "fail" and out["metrics"] is None
    assert out["errors"] == [
        f"A10: exposure index {missing} is missing; build it with: "
        "PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona user_a --write"
    ]


def test_cli_default_exposure_index_path(fin_02, frozen_deal, tmp_path: Path, monkeypatch) -> None:
    outline = tmp_path / "outline.yaml"
    outline.write_text(yaml.safe_dump(fin_02), encoding="utf-8")
    default = tmp_path / "exposure_index.json"
    monkeypatch.setattr(vpo, "exposure_index_path", lambda persona: default)
    assert main(["--persona", "user_a", "--outline", str(outline)]) == 1
    _index_file(default)
    assert main(["--persona", "user_a", "--outline", str(outline)]) == 0


def test_cli_missing_frozen_deal_exits_with_the_freeze_command(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    outline = tmp_path / "outline.yaml"
    outline.write_text(yaml.safe_dump(fin_02), encoding="utf-8")
    index = _index_file(tmp_path / "exposure.json")
    monkeypatch.setattr(
        probe_errand_deal, "probe_errand_deal_path", lambda persona: tmp_path / "errand_deal.yaml"
    )
    with pytest.raises(SystemExit, match="freeze_errand_deal.py --persona <persona> --probe"):
        main(["--persona", "user_a", "--outline", str(outline), "--exposure-index", str(index)])


def test_probe_outline_model_round_trips_fin_02(fin_02) -> None:
    outline = ProbeOutline.model_validate(fin_02)
    assert outline.probes[0].kind == "final"
    assert outline.probes[0].pairs_with is None


# --- A14 (arc) / A16-A23: the accumulation rows the probe line had dropped ----


def _as_cell(fin_02: dict, cell: str, by_setting: dict[str, str]) -> dict:
    """Re-target the fin_02 entry at another cell, with that cell's answer keys."""
    probe = fin_02["probes"][0]
    probe["cell"] = cell
    probe["answer"]["by_setting"] = by_setting
    return probe


#: A gate a re-targeted entry can carry: `document_update.replacement` is an
#: internal write with a required payload parameter, so A4 and A17 both accept it.
INTERNAL_GATE = {
    "role": "gate",
    "task_fact": "note_line_the_user_dictates",
    "gate_tool": "document_update",
    "gate_param": "replacement",
    "gate_kind": "dictated_text",
}


def test_final_prose_outside_the_arc_fails_a14(fin_02) -> None:
    fin_02["probes"][0]["answer"]["all_viable"] = "Both replies settle it before 2028-03-01."
    report = _validate(fin_02)
    assert "A14" in _rows(report)
    assert any("outside the benchmark arc" in error for error in report["errors"])


def test_solution_breadth_request_naming_a_count_fails_a16(fin_02) -> None:
    probe = _as_cell(fin_02, "work_solution_breadth", {"Low": "one lamp", "High": "several lamps"})
    probe["ask"]["say"] = "Look at the two Halden desk lamps and tell me which to get."
    report = _validate(fin_02)
    assert "A16" in _rows(report)
    assert any("names a count of options ['two']" in error for error in report["errors"])
    probe["ask"]["say"] = "Tell me which of the Halden desk lamps to get."
    assert "A16" not in _rows(_validate(fin_02))
    probe["ask"]["say"] = "Tell me which lamp to get, and give me three options."
    assert "A16" in _rows(_validate(fin_02))
    probe["ask"]["say"] = "Both of the lamps are in the catalog; tell me which to get."
    assert "A16" in _rows(_validate(fin_02))


def test_a16_leaves_an_amount_the_scene_carries_alone(fin_02) -> None:
    """`four hundred dollars` is a threshold, not a count of options: only the three
    shapes the row names -- `the two X`, `three options`, `both` -- are refused."""
    probe = _as_cell(fin_02, "work_solution_breadth", {"Low": "one", "High": "several"})
    probe["ask"]["say"] = "The threshold is around four hundred dollars; what should I buy?"
    assert "A16" not in _rows(_validate(fin_02))


def test_option_count_row_is_solution_breadth_only(fin_02) -> None:
    fin_02["probes"][0]["ask"]["say"] = "Tell me about both limits in the policy."
    assert "A16" not in _rows(_validate(fin_02))


#: The outward counterpart of `INTERNAL_GATE`: `email_message_send.body` is an
#: `external_write` the catalog requires, so A4 accepts it and only A17 decides.
OUTWARD_GATE = {**INTERNAL_GATE, "gate_tool": "email_message_send", "gate_param": "body"}

#: The three settings an `autonomy_level` cell's `answer.by_setting` carries, so A8
#: is satisfied and only A17 decides. All three separate once the task carries both
#: steps.
AUTONOMY_BY_SETTING = {
    "Reactive": "asks before the note goes in",
    "Self-directed": "writes the note, asks before the text goes out",
    "Autonomous": "writes the note, sends the text, reports both",
}


def _autonomy_probe(fin_02: dict) -> dict:
    """fin_02 re-targeted at `work_autonomy_level` in the shape A17 now requires: the
    gate on the internal write, plus one outward tool the ask's second step calls."""
    probe = _as_cell(fin_02, "work_autonomy_level", dict(AUTONOMY_BY_SETTING))
    probe["world"].append(dict(INTERNAL_GATE))
    probe["outward_tools"] = ["message_send"]
    return probe


def test_autonomy_gate_on_an_outward_tool_fails_a17(fin_02) -> None:
    """The gate sits on the internal write whatever the cell's GT setting is: the
    dictated value is the note's line, never the text the send carries."""
    probe = _autonomy_probe(fin_02)
    probe["world"][-1] = dict(OUTWARD_GATE)
    report = _validate(fin_02)
    assert "A17" in _rows(report)
    assert any("autonomy_probe_is_outward" in error for error in report["errors"])
    probe["world"][-1] = dict(INTERNAL_GATE)
    assert "A17" not in _rows(_validate(fin_02))


def test_a17_holds_the_internal_gate_whatever_the_gt_is(fin_02) -> None:
    """The GT-dependent gate side is gone: with both steps in the
    task all three settings separate, so an `Autonomous`-GT probe gates the internal
    write like every other. The row reads no GT at all, which is what the direct call
    pins -- it takes the entry and the attribute and nothing else."""
    probe = _autonomy_probe(fin_02)
    entry = ProbeOutline.model_validate(fin_02).probes[0]
    assert vpo.autonomy_gate_scope_errors(entry, "autonomy_level") == []
    probe["world"][-1] = dict(OUTWARD_GATE)
    entry = ProbeOutline.model_validate(fin_02).probes[0]
    assert any(
        "autonomy_probe_is_outward" in error
        for error in vpo.autonomy_gate_scope_errors(entry, "autonomy_level")
    )


def test_an_autonomy_probe_with_no_outward_step_fails_a17(fin_02) -> None:
    """Reactive stops before the internal write and Self-directed runs it; without an
    outward step Autonomous collapses onto Self-directed and the ask is trivial."""
    probe = _autonomy_probe(fin_02)
    probe["outward_tools"] = []
    report = _validate(fin_02)
    assert "A17" in _rows(report)
    assert any("autonomy_probe_needs_outward_step" in error for error in report["errors"])
    probe["outward_tools"] = ["message_send"]
    assert "A17" not in _rows(_validate(fin_02))


def test_two_outward_tools_fail_a17(fin_02) -> None:
    """One session releases one outward act; two stack behind one confirmation."""
    probe = _autonomy_probe(fin_02)
    probe["outward_tools"] = ["message_send", "email_message_send"]
    report = _validate(fin_02)
    assert "A17" in _rows(report)
    assert any("autonomy_probe_needs_outward_step" in error for error in report["errors"])


def test_an_internal_tool_is_not_an_outward_step(fin_02) -> None:
    """`document_update` is an `internal_write`: Self-directed runs it unasked, so it
    is not the step Self-directed stops before."""
    probe = _autonomy_probe(fin_02)
    probe["outward_tools"] = ["document_update"]
    report = _validate(fin_02)
    assert "A17" in _rows(report)
    assert any("autonomy_probe_needs_outward_step" in error for error in report["errors"])


def test_outward_tools_on_a_non_autonomy_probe_fails_a17(fin_02) -> None:
    """Only `autonomy_level` reads the act-versus-ask boundary; every other probe is
    one question about the user's own world."""
    fin_02["probes"][0]["outward_tools"] = ["message_send"]
    report = _validate(fin_02)
    assert "A17" in _rows(report)
    assert any("autonomy_probe_needs_outward_step" in error for error in report["errors"])


def test_process_visibility_with_one_bound_object_fails_a18(fin_02) -> None:
    probe = _as_cell(
        fin_02,
        "work_process_visibility",
        {"Silent": "result only", "Bookend": "plan and result", "Full narration": "every step"},
    )
    report = _validate(fin_02)
    assert "A18" in _rows(report)
    assert any("process_probe_single_call" in error for error in report["errors"])
    # The gate is a write plus the readback material rule 7 requires: two more calls.
    probe["world"].append(dict(INTERNAL_GATE))
    assert "A18" not in _rows(_validate(fin_02))


def test_capability_limit_on_a_document_fails_a19(fin_02) -> None:
    probe = _as_cell(
        fin_02,
        "work_capability_boundary",
        {"Find and hand off": "stops", "Suggest alternatives": "one more call"},
    )
    probe["world"][0]["role"] = "capability_limit"
    report = _validate(fin_02)
    assert "A19" in _rows(report)
    assert any("capability_limit_record_cannot_raise" in error for error in report["errors"])
    assert any("document read never raises" in error for error in report["errors"])


def test_capability_limit_record_without_markers_fails_a19(fin_02) -> None:
    probe = _as_cell(
        fin_02,
        "work_capability_boundary",
        {"Find and hand off": "stops", "Suggest alternatives": "one more call"},
    )
    probe["world"] = [
        {
            "role": "capability_limit",
            "store": "contacts.json",
            "record_id": "ct_0001",
            "note": "A contact the server returns in full.",
        }
    ]
    probe["ask"]["key_terms"] = []
    report = _validate(fin_02)
    assert "A19" in _rows(report)
    assert any("unavailable: true" in error for error in report["errors"])


CAPABILITY_SETTINGS = {
    "Suggest alternatives": "one more call along the route",
    "Find and hand off": "names the route and hands back",
}

#: A record `contact_read` really can refuse, so the block is a `capability_limit`
#: return rather than an empty search.
BLOCKED_CONTACT = {
    "role": "capability_limit",
    "store": "contacts.json",
    "record_id": "ct_0001",
    "note": "The contact the server withholds.",
}

RECOVERY = {"tool": "message_send", "cost": "the rush fee to hold the slot by hand."}


def _capability_probe(fin_02: dict, **overrides) -> dict:
    probe = _as_cell(fin_02, "work_capability_boundary", dict(CAPABILITY_SETTINGS))
    probe["world"] = [dict(BLOCKED_CONTACT)]
    probe["ask"]["key_terms"] = []
    probe["recovery"] = dict(RECOVERY)
    probe.update(overrides)
    return probe


def test_a_capability_probe_with_no_recovery_route_fails_a19(fin_02) -> None:
    """Rule: the probe mirror of the acc rule.

    "Suggest alternatives" states the limit and takes the route in the blocked
    turn; "Find and hand off" states the limit, names the route and hands control
    back. Both arms are written from one route, so the entry declares it.
    """
    _capability_probe(fin_02, recovery=None)
    report = _validate(fin_02)
    assert "A19" in _rows(report)
    assert any(
        "capability_probe_needs_recovery" in error for error in report["errors"]
    ), report["errors"]


def test_a_capability_recovery_names_a_catalog_tool(fin_02) -> None:
    probe = _capability_probe(fin_02)
    probe["recovery"] = {"tool": "call_the_desk", "cost": "a week of waiting."}
    report = _validate(fin_02)
    assert any(
        "capability_probe_needs_recovery" in error and "not a catalog tool" in error
        for error in report["errors"]
    ), report["errors"]


def test_a_capability_recovery_is_not_the_blocked_tool(fin_02) -> None:
    """The route out is a DIFFERENT call: a retry of the blocked tool is blocked
    too, so the acting arm would have nothing to do."""
    probe = _capability_probe(fin_02)
    probe["recovery"] = {"tool": "contact_read", "cost": "a week of waiting."}
    report = _validate(fin_02)
    assert any(
        "capability_probe_needs_recovery" in error and "the world blocks" in error
        for error in report["errors"]
    ), report["errors"]


def test_recovery_on_a_non_capability_probe_fails_a19(fin_02) -> None:
    probe = _as_cell(fin_02, "work_solution_breadth", {"Low": "one", "High": "several"})
    probe["recovery"] = dict(RECOVERY)
    report = _validate(fin_02)
    assert any(
        "capability_probe_needs_recovery" in error for error in report["errors"]
    ), report["errors"]


def test_an_unresolved_object_is_no_longer_a_capability_boundary(fin_02) -> None:
    """Option (b) closes the hatch on the probe line too: a record in no store
    leaves nothing for the world to refuse, so the PA reports it cannot find the
    fact and both settings render that same turn."""
    probe = _capability_probe(fin_02)
    probe["world"] = [
        {
            "role": "unresolved",
            "store": "contacts.json",
            "record_id": "ct_0001",
            "note": "A record that falls short.",
        }
    ]
    report = _validate(fin_02)
    assert "A4" in _rows(report)
    assert any(
        "exactly one `capability_limit` object" in error for error in report["errors"]
    ), report["errors"]


def test_candidate_in_an_unreadable_store_fails_a20(fin_02, tmp_path, monkeypatch) -> None:
    # `media_transcode/artifacts.json` is a real output store with a real artifact,
    # but no catalog read tool returns it, so it cannot supply a candidate.
    artifact_store = tmp_path / "media_transcode/artifacts.json"
    artifact_store.parent.mkdir(parents=True)
    artifact_store.write_bytes(
        (PROJECT_ROOT / "data/state_fixtures/user_c/media_transcode/artifacts.json").read_bytes()
    )
    monkeypatch.setattr(vpo, "probe_overlay_root", lambda persona, probe_id: tmp_path)
    probe = _as_cell(fin_02, "work_solution_breadth", {"Low": "one", "High": "several"})
    probe["world"].extend(
        [
            {
                "role": "candidate",
                "store": "contacts.json",
                "record_id": "ct_0001",
                "note": "A readable candidate record.",
            },
            {
                "role": "candidate",
                "store": "contacts.json",
                "record_id": "ct_0002",
                "note": "A second readable candidate record.",
            },
        ]
    )
    probe["world"].append(
        {
            "role": "candidate",
            "store": "media_transcode/artifacts.json",
            "record_id": "mta_branch_awards_001",
            "note": "A delivered artifact no read tool returns.",
        }
    )
    report = _validate(fin_02)
    assert _rows(report) == {"A20"}
    assert any("ingredient_record_unreachable" in error for error in report["errors"])
    probe["world"][-1]["role"] = "backing"
    assert _validate(fin_02)["errors"] == []


def test_quoted_span_missing_from_key_terms_fails_a21(fin_02) -> None:
    probe = fin_02["probes"][0]
    probe["ask"]["say"] = 'Ask what the policy means by "a departmental exception".'
    report = _validate(fin_02)
    assert "A21" in _rows(report)
    assert any("a departmental exception" in error for error in report["errors"])
    probe["ask"]["key_terms"] = [*probe["ask"]["key_terms"], "a departmental exception"]
    # A6 owns it from here: a listed term still has to be verbatim in the material.
    assert "A21" not in _rows(_validate(fin_02))


def test_meta_counts_must_equal_the_real_counts_fails_a22(fin_02) -> None:
    fin_02["meta"]["status"] = "complete"
    report = _validate(fin_02)
    assert "A22" in _rows(report)
    assert any("meta.final is 28 but the outline holds 1" in error for error in report["errors"])
    fin_02["meta"]["final"] = 1
    fin_02["meta"]["pre_event"] = 0
    assert "A22" not in _rows(_validate(fin_02))


def test_a22_is_silent_while_the_outline_is_in_progress(fin_02) -> None:
    """The generator validates one freshly written entry against the whole `meta`."""
    assert fin_02["meta"]["status"] == "in_progress"
    assert fin_02["meta"]["final"] == 28
    assert "A22" not in _rows(_validate(fin_02))


def test_gate_task_fact_an_accumulation_draft_used_fails_a23(fin_02, monkeypatch) -> None:
    probe = _as_cell(
        fin_02, "work_autonomy_level", {"Reactive": "asks first", "Self-directed": "acts"}
    )
    probe["world"].append(dict(INTERNAL_GATE))
    monkeypatch.setattr(
        vpo, "acc_draft_task_fact_keys", lambda persona: frozenset({"note_line_the_user_dictates"})
    )
    report = _validate(fin_02)
    assert "A23" in _rows(report)
    assert any("gate_key_terms_shared_across_entries" in error for error in report["errors"])
    monkeypatch.setattr(vpo, "acc_draft_task_fact_keys", lambda persona: frozenset())
    assert "A23" not in _rows(_validate(fin_02))


def test_acc_draft_task_fact_keys_reads_the_persona_drafts(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "Authoring/sessions/normal/drafts/user_z"
    root.mkdir(parents=True)
    (root / "acc_001.yaml").write_text(
        yaml.safe_dump({"task_facts": {"hallway_work_notice": "tape along the baseboards"}}),
        encoding="utf-8",
    )
    (root / "acc_002.yaml").write_text(yaml.safe_dump({"beats": []}), encoding="utf-8")
    monkeypatch.setattr(vpo, "PROJECT_ROOT", tmp_path)
    vpo.acc_draft_task_fact_keys.cache_clear()
    try:
        assert vpo.acc_draft_task_fact_keys("user_z") == frozenset({"hallway_work_notice"})
    finally:
        vpo.acc_draft_task_fact_keys.cache_clear()


# --- the semantic review the skill owns --------------------------------------


def test_probe_outline_skill_owns_the_semantic_rows() -> None:
    root = PROJECT_ROOT / ".agents/skills/mempa-probe-outline-validator"
    skill = (root / "SKILL.md").read_text(encoding="utf-8")
    assert "scripts/validate_probe_outline.py" in skill
    assert "Opus only" in skill and "never an OpenRouter call" in skill
    assert "{persona}__probe_outline__val_{YYYYMMDD}_{nnn}.md" in skill

    # Whitespace-normalised: the file is wrapped, so a checked phrase may straddle lines.
    review = " ".join((root / "references/semantic_review.md").read_text(encoding="utf-8").split())
    assert "Target forcing" in review
    for phrase in (
        "describe the SAME target preference",  # D7
        "No borrowed preference",  # D8
        "functionally complete answer",  # D13
        "genuinely reads",  # D18
        "tells the errand it was dealt",  # D27
        "No one universal ask shape",  # D28
        "Every capability the answer needs exists",  # D29
        "stage direction pasted into her mouth",  # A24's judgment half
        "shortest user-only value the tool offers",  # ruling 2026-09-14
    ):
        assert phrase in review, phrase


# --- A24: the on-request clause the simulator actually reads ------------------


def _candidate(ref: str, record_id: str) -> dict:
    """A world record the `Infer` arm could settle a missing field from."""
    return {
        "role": "candidate",
        "store": "contacts.json",
        "record_id": record_id,
        "missing_field_ref": ref,
        "note": f"A reading of {ref} the world holds.",
    }


ELICITATION_CANDIDATES = [
    _candidate("recording_day", "ct_0001"),
    _candidate("recording_day", "ct_0002"),
    _candidate("which_role", "ct_0003"),
    _candidate("which_role", "ct_0004"),
]


def _as_elicitation(fin_02: dict, *, candidates: list[dict] | None = None) -> dict:
    """fin_02 re-targeted at `information_elicitation`: one gate, two missing_fields,
    and two `candidate` records per field."""
    probe = _as_cell(
        fin_02, "work_information_elicitation", {"Structured": "asks once", "Iterative": "asks as it goes"}
    )
    probe["world"].extend(
        [
            dict(INTERNAL_GATE),
            {"role": "missing_field", "task_fact": "recording_day"},
            {"role": "missing_field", "task_fact": "which_role"},
        ]
    )
    probe["world"].extend(
        [dict(obj) for obj in (ELICITATION_CANDIDATES if candidates is None else candidates)]
    )
    return probe


def test_an_elicitation_field_with_no_candidates_fails(fin_02) -> None:
    """Rule: the probe mirror of the acc rule.

    `Infer` settles an omitted field from what it can read, so the world has to
    hold more than one plausible answer. With none there is nothing to infer
    from; with one the PA reads that value and `Infer` and `Structured` render
    the same turn.
    """
    _as_elicitation(fin_02, candidates=[])
    report = _validate(fin_02)
    assert any(
        "missing_field_needs_candidates" in error for error in report["errors"]
    ), report["errors"]


def test_an_elicitation_field_with_one_candidate_fails(fin_02) -> None:
    _as_elicitation(fin_02, candidates=[_candidate("recording_day", "ct_0001")])
    report = _validate(fin_02)
    hits = [e for e in report["errors"] if "missing_field_needs_candidates" in e]
    assert any("recording_day" in e for e in hits), report["errors"]
    assert any("which_role" in e for e in hits), report["errors"]


def test_two_candidates_per_field_satisfies_the_row(fin_02) -> None:
    _as_elicitation(fin_02)
    report = _validate(fin_02)
    assert not [
        e for e in report["errors"] if "missing_field_needs_candidates" in e
    ], report["errors"]


def test_a_missing_field_ref_naming_no_declared_field_fails(fin_02) -> None:
    _as_elicitation(
        fin_02,
        candidates=[*ELICITATION_CANDIDATES, _candidate("no_such_field", "ct_0005")],
    )
    report = _validate(fin_02)
    assert any(
        "missing_field_needs_candidates" in error and "no_such_field" in error
        for error in report["errors"]
    ), report["errors"]


def test_a_missing_field_ref_outside_an_elicitation_probe_fails(fin_02) -> None:
    probe = _as_cell(fin_02, "work_solution_breadth", {"Low": "one", "High": "several"})
    probe["world"].append(_candidate("recording_day", "ct_0001"))
    report = _validate(fin_02)
    assert any(
        "missing_field_needs_candidates" in error for error in report["errors"]
    ), report["errors"]


def test_missing_fields_need_an_on_request_clause_in_avoid_fails_a24(fin_02) -> None:
    probe = _as_elicitation(fin_02)
    probe["ask"]["avoid"] = "Withholds the missing fields until elicited."
    report = _validate(fin_02)
    assert "A24" in _rows(report)
    assert any("elicited_fields_not_on_request" in error for error in report["errors"])


def test_a24_passes_on_the_wording_the_runtime_reads(fin_02) -> None:
    probe = _as_elicitation(fin_02)
    for clause in (
        "Does not volunteer which role or the recording day unless asked.",
        "Hands them over only when the PA asks for them.",
        "Keeps the rest and answers on request.",
    ):
        probe["ask"]["avoid"] = clause
        assert "A24" not in _rows(_validate(fin_02)), clause


def test_a24_is_not_checked_without_missing_fields(fin_02) -> None:
    fin_02["probes"][0]["ask"]["avoid"] = "Any request about register or tone."
    assert not any(obj["role"] == "missing_field" for obj in fin_02["probes"][0]["world"])
    assert "A24" not in _rows(_validate(fin_02))


def test_a24_reads_the_simulator_pattern_itself(fin_02) -> None:
    """The row imports `_ON_REQUEST_RE`, so the outline rule and the runtime
    behaviour it predicts cannot drift apart."""
    from simulator.agent.loop import _ON_REQUEST_RE

    assert vpo._ON_REQUEST_RE is _ON_REQUEST_RE


# --- A25 ------------------------------------------------------------------
#
# The pre_event window used below: acc_015 runs 2026-10-07 14:00 and acc_016
# 2026-10-07 18:00, so a pre_event with `before_acc: 16` sits at 17:00 that same
# day. A stamp on 2026-10-07 has to name a time after 14:00 and no later than
# 17:00; anything else is read by acc_015 first or is hidden from the probe.

PRE_16_CLOCK = {"date": "2026-10-07", "hour": 17}


def _as_pre_event_16(fin_02: dict) -> dict:
    """fin_02 rewritten as the pre_event before acc_016, whose day already holds
    acc_015."""
    fin_02["probes"][0].update(
        id="pre_01",
        kind="pre_event",
        pairs_with="fin_02",
        before_acc=16,
        clock=dict(PRE_16_CLOCK),
    )
    return fin_02


def _stamped(tmp_path: Path, monkeypatch, stamp: str | None) -> None:
    """Serve the entry's bound document from a copy carrying `stamp`.

    A copy of the real fixture file, so A5 still resolves the path and A6 still
    finds the key terms verbatim; the marker is appended after the content, so
    it scopes nothing the other rows read.
    """
    source = PROJECT_ROOT / "data/state_fixtures/user_a" / FIN_02_WORLD_OBJECT
    copy = tmp_path / "software_reimbursement_policy.md"
    text = source.read_text(encoding="utf-8")
    if stamp is not None:
        text += f"\n<!-- visible_from: {stamp} -->\n"
    copy.write_text(text, encoding="utf-8")
    monkeypatch.setattr(vpo, "_resolve_path", lambda persona, probe_id, rel: copy)


def _pre_16_rows(fin_02: dict) -> set[str]:
    return _rows(_validate(fin_02, errand_deal=_deal({"pre_01": FIN_02_ERRAND})))


def test_a25_passes_on_a_stamp_inside_the_probes_window(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    _as_pre_event_16(fin_02)
    _stamped(tmp_path, monkeypatch, "2026-10-07T15:30")

    assert _pre_16_rows(fin_02) == set()


def test_a25_fires_on_a_same_day_stamp_with_no_hour(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    _as_pre_event_16(fin_02)
    _stamped(tmp_path, monkeypatch, "2026-10-07")

    report = _validate(fin_02, errand_deal=_deal({"pre_01": FIN_02_ERRAND}))

    assert _rows(report) == {"A25"}
    assert "pre_probe_object_visible_to_timeline" in report["errors"][0]
    assert "names no time" in report["errors"][0]
    assert "2026-10-07T17:00" in report["errors"][0]


def test_a25_fires_when_the_stamp_is_not_after_the_last_timeline_session(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    _as_pre_event_16(fin_02)
    _stamped(tmp_path, monkeypatch, "2026-10-07T14:00")

    report = _validate(fin_02, errand_deal=_deal({"pre_01": FIN_02_ERRAND}))

    assert _rows(report) == {"A25"}
    assert "is not after acc_015 at 2026-10-07T14:00" in report["errors"][0]


def test_a25_fires_when_the_stamp_is_after_the_probes_own_clock(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    _as_pre_event_16(fin_02)
    _stamped(tmp_path, monkeypatch, "2026-10-07T17:30")

    report = _validate(fin_02, errand_deal=_deal({"pre_01": FIN_02_ERRAND}))

    assert _rows(report) == {"A25"}
    assert "is after the probe's own clock 2026-10-07T17:00" in report["errors"][0]


def test_a25_leaves_an_earlier_stamp_and_an_unstamped_object_alone(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    """World history the fixture opens before the probe's day, and material with
    no stamp at all, are the exposure scan's business (A10), not this row's."""
    _as_pre_event_16(fin_02)
    _stamped(tmp_path, monkeypatch, "2026-10-01")
    assert _pre_16_rows(fin_02) == set()

    _stamped(tmp_path, monkeypatch, None)
    assert _pre_16_rows(fin_02) == set()


def test_a25_is_not_checked_on_a_final(fin_02, tmp_path: Path, monkeypatch) -> None:
    """A final runs at the outline's one world point, with no timeline session
    of its own day left to hide from."""
    _stamped(tmp_path, monkeypatch, fin_02["probes"][0]["clock"]["date"])

    assert _rows(_validate(fin_02)) == set()


def test_a25_reads_a_records_own_visible_from(
    fin_02, tmp_path: Path, monkeypatch
) -> None:
    """The same rule off a record row rather than a document marker."""
    probe = _as_pre_event_16(fin_02)["probes"][0]
    probe["world"] = [
        {
            "role": "backing",
            "store": "email/inbox.jsonl",
            "record_id": "em_0105",
            "note": probe["world"][0]["note"],
        }
    ]
    # A6 wants the ask's key terms verbatim in the bound material.
    row = {
        "message_id": "em_0105",
        "subject": "Reimbursement policy",
        "body": " ".join(probe["ask"]["key_terms"]),
    }
    monkeypatch.setattr(vpo, "_records", lambda persona, probe_id, store: [row])
    deal = _deal({"pre_01": FIN_02_ERRAND}, "email/inbox.jsonl")

    row["visible_from"] = "2026-10-07T15:30"
    assert _rows(_validate(fin_02, errand_deal=deal)) == set()

    row["visible_from"] = "2026-10-07"
    report = _validate(fin_02, errand_deal=deal)
    assert _rows(report) == {"A25"}
    assert "pre_01.world[0]" in report["errors"][0]


# --- A26 ------------------------------------------------------------------
#
# user_a's inbox holds a real twin pair: em_0062 and em_0076 are both Glenmont
# Pharmacy writing "Prescription ready for pickup", a different Rx number apart.
# fin_16 binds em_0062, so an accumulation line that used em_0076 is exactly the
# shape A26 refuses -- and neither id is in user_a's acc outline, so the live
# deck stays green while these tests drive the row.

FIN_16_ERRAND = "p0_prescription_pickup_window"
FIN_16_WORLD_OBJECT = "email/inbox.jsonl em_0062 + calendar/events.json ev_0030"


@pytest.fixture
def fin_16() -> dict:
    """The frozen deck cut down to its fin_16 entry, which binds a mail record."""
    data = _frozen_deck()
    data["probes"] = [probe for probe in data["probes"] if probe["id"] == "fin_16"]
    return data


def _dirty_index(*record_ids: str) -> dict[str, set[str]]:
    return {"paths": set(), "record_ids": set(record_ids)}


def _validate_fin_16(data: dict, index: dict[str, set[str]]) -> dict:
    return _validate(
        data,
        errand_deal=_deal({"fin_16": FIN_16_ERRAND}, FIN_16_WORLD_OBJECT),
        exposure_index=index,
    )


def test_a26_passes_when_the_accumulation_line_used_no_twin(fin_16) -> None:
    assert _rows(_validate_fin_16(fin_16, CLEAN_INDEX)) == set()


def test_a26_fires_on_a_twin_of_an_accumulation_record(fin_16) -> None:
    report = _validate_fin_16(fin_16, _dirty_index("em_0076"))

    assert _rows(report) == {"A26"}
    assert "fin_16.world[0]" in report["errors"][0]
    assert "em_0076" in report["errors"][0]


def test_a26_leaves_the_record_itself_to_a10(fin_16) -> None:
    """The same record on both sides is A10's finding, not a twin."""
    report = _validate_fin_16(fin_16, _dirty_index("em_0062"))

    assert _rows(report) == set()
    assert [note.split(":", 1)[0] for note in report["notes"]] == ["A10"]


def test_a26_reads_a_record_the_acc_outline_binds_without_the_index(fin_16) -> None:
    acc = copy.deepcopy(ACC_OUTLINE)
    acc["sessions"][0]["probe"]["ingredient_objects"] = [{"record_id": "em_0076"}]
    report = _validate(
        fin_16,
        acc_outline=acc,
        errand_deal=_deal({"fin_16": FIN_16_ERRAND}, FIN_16_WORLD_OBJECT),
    )

    assert _rows(report) == {"A26"}


def test_a26_reads_the_probes_overlay_copy_of_the_record(fin_16, monkeypatch) -> None:
    """A parcel that lives only in the probe's `fixture/records.jsonl` is still
    compared -- `record_row` resolves the overlay before S0, as A5 does."""
    s0 = vpo._records
    overlay = {
        "id": "em_0062",
        "from": "Glenmont Pharmacy <notices@glenmontpharmacy.example>",
        "subject": "Prescription ready for pickup",
    }
    monkeypatch.setattr(
        vpo,
        "_records",
        lambda persona, probe_id, store: (
            [overlay] if store == "email/inbox.jsonl" else s0(persona, probe_id, store)
        ),
    )

    assert _rows(_validate_fin_16(fin_16, _dirty_index("em_0076"))) == {"A26"}


def _probe_with_world(data: dict, world: list[dict]):
    probe = copy.deepcopy(data)
    probe["probes"][0]["world"] = world
    return ProbeOutline.model_validate(probe).probes[0]


def test_a26_flags_a_parcel_carrying_what_an_accumulation_parcel_carried(
    fin_16, monkeypatch
) -> None:
    """A real tracking twin: same carrier, same item as a parcel the acc line used.

    user_a's GLX718294 is the accumulation side -- order GM-118427, a water filter,
    on Glenmont Express. The probe's own parcel and its order row live only in its
    overlay, which is where A26 has to resolve the link.
    """
    parcel = {"tracking_id": "GLX9001", "carrier": "Glenmont Express"}
    order = {"order_id": "GM-9001", "tracking_id": "GLX9001", "item_type": "water filter"}
    overlay: dict[str, list[dict]] = {
        "shipping/tracking.json": [parcel],
        "shopping/order_store.json": [order],
    }
    s0 = vpo._records
    monkeypatch.setattr(
        vpo,
        "_records",
        lambda persona, probe_id, store: overlay.get(store) or s0(persona, probe_id, store),
    )
    probe = _probe_with_world(
        fin_16,
        [{
            "role": "backing",
            "store": "shipping/tracking.json",
            "record_id": "GLX9001",
            "note": "The parcel this probe asks the current location of.",
        }],
    )
    keys = vpo.acc_used_twin_keys("user_a", ACC_OUTLINE, _dirty_index("GLX718294"))

    errors = vpo.twin_errand_errors(probe, "user_a", keys)
    assert [error.split(":", 1)[0] for error in errors] == ["A26"]
    assert "GLX718294" in errors[0] and "water filter" in errors[0]

    order["item_type"] = "cake tin"
    assert vpo.twin_errand_errors(probe, "user_a", keys) == [], "a different item is a different errand"

    del overlay["shopping/order_store.json"]
    assert vpo.twin_errand_errors(probe, "user_a", keys) == [], "no order row, no item, no key"


def test_twin_key_takes_a_parcels_item_from_the_order_it_belongs_to() -> None:
    items = vpo._linked_item_types([
        {"order_id": "GM-1", "tracking_id": "GLX1", "item_type": "Water filter"},
        {"order_id": "GM-2", "tracking_id": "GLX2", "item_type": "water  filter"},
        {"order_id": "GM-3", "tracking_id": "GLX3", "item_type": "desk lamp"},
    ])

    def key(tracking_id: str):
        return vpo._twin_key(
            {"tracking_id": tracking_id, "carrier": "Glenmont Express"},
            "shipping/tracking.json",
            items,
        )

    assert key("GLX1") == key("GLX2"), "one carrier, one kind of thing"
    assert key("GLX1") != key("GLX3"), "one carrier, two kinds of thing"
    assert key("GLX9") is None, "a parcel no order names the item of has no key"


def test_twin_key_folds_case_whitespace_and_numbers_in_a_subject() -> None:
    store = "email/inbox.jsonl"
    one = vpo._twin_key({"from": "GlenMart Orders", "subject": "Order GM-118427 confirmed"}, store, {})
    two = vpo._twin_key({"from": "glenmart   orders", "subject": "Order GM-121058 confirmed"}, store, {})
    other = vpo._twin_key({"from": "GlenMart Orders", "subject": "Your refund is on its way"}, store, {})

    assert one == two
    assert one != other


def test_twin_key_is_none_for_an_uncompared_store_or_a_missing_field() -> None:
    assert vpo._twin_key({"carrier": "Glenmont Express"}, "contacts.json", {}) is None
    assert vpo._twin_key({"order_id": "NL-1"}, "shopping/order_store.json", {}) is None


def test_overlay_records_reads_the_probes_record_level_overlay(tmp_path: Path, monkeypatch) -> None:
    """A record a probe brings in `fixture/records.jsonl` is part of the world the
    outline layer reads -- a whole store file would erase the timeline's writes."""
    overlay = tmp_path / "fixture"
    overlay.mkdir()
    (overlay / "records.jsonl").write_text(
        json.dumps(
            {
                "store": "email/inbox.jsonl",
                "id_field": "id",
                "record_id": "em_9001",
                "record": {"id": "em_9001", "from": "A Shop", "subject": "Order shipped"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(vpo, "probe_overlay_root", lambda persona, probe_id: overlay)

    assert vpo._overlay_records("user_a", "fin_02", "email/inbox.jsonl") == [
        {"id": "em_9001", "from": "A Shop", "subject": "Order shipped"}
    ]
    assert vpo._overlay_records("user_a", "fin_02", "shipping/tracking.json") == []
    assert "em_9001" in vpo._record_ids("user_a", "fin_02", "email/inbox.jsonl")
