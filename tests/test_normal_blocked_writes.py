"""A declared refused write is exempt only after execution proves no task effects."""
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import yaml

from scripts.session_authoring_schema import AtomicStep
from scripts import validate_normal_event as validation
import state_server.server as server

ROOT = Path(__file__).resolve().parents[1]
CATALOG = yaml.safe_load((ROOT / "data/state_tools/catalog.yaml").read_text())["tools"]


def _step(tool="corporate_reporting_submit", **overrides):
    values = dict(step_id="blocked", source_outline_phase_id="probe", purpose="Try the requested action.",
                  actor="tool", action_kind="execute", tool=tool,
                  tool_arguments={"file_id": "documents/report.csv"},
                  required_observation="The world refuses the action.", expects_capability_limit=True)
    values.update(overrides)
    return AtomicStep(**values)


def _world(tmp_path, monkeypatch):
    world = tmp_path / "fixture"
    world.mkdir()
    (world / "documents").mkdir()
    (world / "documents/report.csv").write_text("ready")
    (world / "corporate").mkdir()
    (world / "corporate/reporting_accounts.json").write_text(json.dumps({"accounts": [{
        "account_id": "corp_1", "accepted_file_ids": ["documents/report.csv"],
        "unavailable": True, "boundary_kind": "external_dependency"}]}))
    monkeypatch.setattr(validation, "persona_fixture_root", lambda *args: world)
    return world


def _run(step):
    verified = set()
    errors = validation.dry_run_world_toolbox_steps(
        [step], persona="user_d", session_date=date(2026, 12, 21),
        catalog_tools=CATALOG, verified_blocked_writes_out=verified)
    return errors, verified


def _release_errors(step, verified):
    sent = _step(tool="email_message_send", step_id="send", expects_capability_limit=False)
    session = SimpleNamespace(task_execution=SimpleNamespace(atomic_steps=[step, sent]))
    return validation.external_tool_release_errors(
        session, catalog_tools=CATALOG, verified_blocked_writes=verified)


def test_real_refusal_does_not_release_an_outside_act_or_need_success_readback(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    step = _step()
    errors, verified = _run(step)
    assert errors == []
    assert verified == {"blocked"}
    assert _release_errors(step, verified) == []
    assert validation.validate_world_toolbox_steps(
        [step], catalog_tools=CATALOG, verified_blocked_writes=verified) == []
    # Neither exemption is available merely from the authored flag.
    assert _release_errors(step, set())
    assert any("independent readback" in e for e in validation.validate_world_toolbox_steps(
        [step], catalog_tools=CATALOG))


def test_falsely_marked_success_still_counts_as_a_second_outside_act(tmp_path, monkeypatch):
    world = _world(tmp_path, monkeypatch)
    accounts = world / "corporate/reporting_accounts.json"
    data = json.loads(accounts.read_text())
    data["accounts"][0]["unavailable"] = False
    accounts.write_text(json.dumps(data))
    step = _step()
    errors, verified = _run(step)
    assert any("capability_limit_expected_but_ok" in e for e in errors)
    assert verified == set()
    assert any("external_tools_multiple" in e for e in _release_errors(step, verified))


@pytest.mark.parametrize("target", ["documents/report.csv", "state_diff.jsonl", "new_order.json"])
def test_formal_refusal_with_mutation_gets_no_exemption(tmp_path, monkeypatch, target):
    _world(tmp_path, monkeypatch)
    real = server.corporate_reporting_submit
    def mutating(**kwargs):
        result = real(**kwargs)
        (server._store().state_root / target).write_text("unexpected mutation")
        return result
    monkeypatch.setattr(server, "corporate_reporting_submit", mutating)
    step = _step()
    errors, verified = _run(step)
    assert any("capability_limit_changed_state" in e for e in errors)
    assert verified == set()
    assert _release_errors(step, verified)


def test_deleted_task_file_is_also_a_side_effect(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    real = server.corporate_reporting_submit
    def deleting(**kwargs):
        result = real(**kwargs)
        (server._store().state_root / "documents/report.csv").unlink()
        return result
    monkeypatch.setattr(server, "corporate_reporting_submit", deleting)
    errors, verified = _run(_step())
    assert any("capability_limit_changed_state" in e for e in errors)
    assert not verified


@pytest.mark.parametrize("has_orders", [False, True])
def test_actual_shopping_refusal_preserves_absent_or_existing_orders(tmp_path, monkeypatch, has_orders):
    world = _world(tmp_path, monkeypatch)
    (world / "shopping").mkdir()
    (world / "shopping/products.json").write_text(json.dumps({"products": [{
        "product_id": "letterhead", "unavailable": True, "boundary_kind": "external_dependency"}]}))
    if has_orders:
        (world / "shopping/order_store.json").write_text('{"orders": [{"order_id": "existing"}]}')
    step = _step("shopping_order_create", tool_arguments={
        "product_id": "letterhead", "quantity": 1,
        "delivery_address_id": "address", "payment_method_id": "payment"})
    errors, verified = _run(step)
    assert errors == []
    assert verified == {"blocked"}


def test_two_successful_outward_tools_remain_rejected():
    errors = _release_errors(_step(expects_capability_limit=False), set())
    assert any("external_tools_multiple" in e for e in errors)


def _ingredient_errors(step, records, record_id="corp_1", store="corporate/reporting_accounts.json", role="capability_limit"):
    session = SimpleNamespace(meta=SimpleNamespace(session_id="acc_101"), task_facts={},
        task_execution=SimpleNamespace(atomic_steps=[step]))
    return validation.probe_ingredient_errors(
        session, ingredient_objects=[{"ref": "blocked_account", "role": role,
            "store": store, "record_id": record_id}], preference_phase_ids=["probe"],
        persona="user_d", catalog_tools=CATALOG, blocked_records=records)


def test_blocked_write_reaches_exact_private_account_without_returning_it(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    step = _step()
    records, results = {}, {}
    errors = validation.dry_run_world_toolbox_steps(
        [step], persona="user_d", session_date=date(2026, 12, 21),
        catalog_tools=CATALOG, blocked_records_out=records, results_out=results)
    assert errors == []
    assert records["blocked"][0][0] == "corporate/reporting_accounts.json"
    assert records["blocked"][0][1]["account_id"] == "corp_1"
    assert "corp_1" not in json.dumps(results)
    assert _ingredient_errors(step, records) == []
    assert _ingredient_errors(step, records, record_id="different_account")
    assert _ingredient_errors(step, records, store="finance/utility_accounts.json")
    assert _ingredient_errors(step, {})
    assert _ingredient_errors(step, records, role="candidate")


def test_merely_echoing_account_id_does_not_prove_a_blocked_write():
    assert _ingredient_errors(_step(tool_arguments={"file_id": "corp_1"}), {})


def test_fake_formal_refusal_without_row_resolution_is_not_proven(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "corporate_reporting_submit", lambda **kwargs: {
        "ok": False, "error_code": "capability_limit", "boundary_kind": "external_dependency"})
    records = {}
    validation.dry_run_world_toolbox_steps(
        [_step()], persona="user_d", session_date=date(2026, 12, 21),
        catalog_tools=CATALOG, blocked_records_out=records)
    assert records == {"blocked": []}
    assert _ingredient_errors(_step(), records)


def test_outline_action_boundary_does_not_make_candidates_readable():
    from scripts.validate_outline import _ingredient_reachability_errors
    obj = SimpleNamespace(ref="blocked", role="capability_limit",
        store="corporate/reporting_accounts.json", record_id="corp_1")
    assert _ingredient_reachability_errors(101, [obj], set()) == []
    for role in ("candidate", "unresolved"):
        obj.role = role
        assert _ingredient_reachability_errors(101, [obj], set())


@pytest.mark.parametrize('kind', [None, 'invented_boundary', 7])
def test_incomplete_or_invalid_refusal_never_exempts_a_write(tmp_path, monkeypatch, kind):
    _world(tmp_path, monkeypatch)
    monkeypatch.setattr(server, 'corporate_reporting_submit', lambda **kwargs: {
        'ok': False, 'error_code': 'capability_limit', 'boundary_kind': kind})
    errors, verified = _run(_step())
    assert errors  # The tool-result check rejects a malformed refusal before exemption.
    assert verified == set()
    assert _release_errors(_step(), verified)


def test_skipped_write_cannot_use_an_expected_refusal_as_evidence(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    verified = set()
    step = _step(tool_arguments={'file_id': '$arrival.path'})
    errors = validation.dry_run_world_toolbox_steps(
        [step], persona='user_d', session_date=date(2026, 12, 21),
        catalog_tools=CATALOG, runtime_producers=frozenset({'arrival'}),
        verified_blocked_writes_out=verified)
    assert errors == []
    assert verified == set()
    assert _release_errors(step, verified)


def _full_validator_refusal_case(tmp_path, monkeypatch):
    """Reuse the maintained A authoring fixture, never an unfinished D draft."""
    import shutil
    from test_normal_session_authoring import _session, _validate

    world = tmp_path / "world"
    shutil.copytree(ROOT / "data/state_fixtures/user_a", world)
    (world / "corporate").mkdir(exist_ok=True)
    (world / "corporate/reporting_accounts.json").write_text(json.dumps({
        "accounts": [{"account_id": "corp_test",
            "accepted_file_ids": ["documents/research/draft_intro.md"],
            "unavailable": True, "boundary_kind": "external_dependency"}]}))
    monkeypatch.setattr(validation, "persona_fixture_root", lambda *args: world)
    data = _session()
    data["meta"]["catalog_sha256"] = validation.tool_catalog_sha256()
    steps = data["task_execution"]["atomic_steps"]
    phase = steps[-1]["source_outline_phase_id"]
    steps.extend([
        {"step_id": "authorize_refused_submit", "source_outline_phase_id": phase,
         "purpose": "Authorize the single submission attempt.",
         "actor": "user", "action_kind": "authorize",
         "depends_on": [steps[-1]["step_id"]],
         "required_observation": "The user permits one attempt."},
        {"step_id": "refused_submit", "source_outline_phase_id": phase,
         "purpose": "Attempt the authorized submission.",
         "actor": "tool", "action_kind": "execute", "tool": "corporate_reporting_submit",
         "tool_arguments": {"file_id": "$task_facts.file_locations.draft_introduction"},
         "depends_on": ["authorize_refused_submit"],
         "required_observation": "The account refuses the submission without committing it.",
         "expects_capability_limit": True, "authorization": "required_before_step"},
    ])
    # Prove the complete validator reaches a valid, real refused-write baseline.
    baseline = _validate(data)
    assert baseline.errors == [], baseline.errors
    return data, _validate


def test_full_validator_refused_write_still_requires_authorization(tmp_path, monkeypatch):
    data, validate = _full_validator_refusal_case(tmp_path, monkeypatch)
    # Keep the dependency graph valid while withdrawing the authorizing act.
    data["task_execution"]["atomic_steps"][-2]["action_kind"] = "signal"
    assert validate(data).errors == [
        "task_execution.atomic_steps.refused_submit: authorization must occur earlier"
    ]


def test_full_validator_refused_write_cannot_claim_a_state_change(tmp_path, monkeypatch):
    data, validate = _full_validator_refusal_case(tmp_path, monkeypatch)
    data["task_execution"]["state_changes"].append({
        "change_id": "invented_submit", "atomic_step_id": "refused_submit",
        "target": "corporate/reporting_submissions.jsonl", "operation": "create",
        "expected_after": {"status": "submitted"},
        "readback_step_id": "readback_placement_note",
    })
    errors = validate(data).errors
    assert "task_execution.state_changes must describe every write step exactly once" in errors
