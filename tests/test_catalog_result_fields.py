from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import generate_catalog_result_fields as catalog_fields
from scripts.generate_catalog_result_fields import (
    _hand_chains,
    _stamp_lines,
    all_personas,
    check_catalog,
    field_paths,
    grow_fields,
    is_stripped_path,
    persona_domains,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_field_paths_flattens_nested_structures() -> None:
    result = {
        "query": "quantum",
        "matches": [{"id": "em_001", "meta": {"from": "dale"}}],
        "empty": [],
        "count": 2,
    }
    assert field_paths(result) == {
        "query",
        "matches[].id",
        "matches[].meta.from",
        "empty[]",
        "count",
    }


def test_field_paths_collapses_free_form_dict_nodes() -> None:
    result = {
        "submission": {
            "course": "PHYS 731",
            "roster": {"Amara Diallo": {"grade": "A"}, "Ben Kowalczyk": "B+"},
            "meta": {"term": "fall"},
        }
    }
    assert field_paths(result, free_form=("submission.roster",)) == {
        "submission.course",
        "submission.roster.*",
        "submission.meta.term",
    }


_MINI_CATALOG = """\
schema_version: 2
scope: project
# preserved comment
tools:
  email_message_search:
    domain: email
    returns:
      description: Matching email identifiers.
  email_message_read:
    domain: email
    returns:
      description: Full email metadata and body.
"""


def test_stamp_lines_inserts_fields_and_bumps_version() -> None:
    fields = {
        "email_message_search": {"matches[]", "matches[].id", "query"},
        "email_message_read": {"body", "id"},
    }
    stamped = _stamp_lines(_MINI_CATALOG, fields)
    assert "schema_version: 3" in stamped
    assert "# preserved comment" in stamped
    search_block = stamped.split("email_message_search:")[1].split(
        "email_message_read:"
    )[0]
    assert "      fields:\n      - matches[]\n      - matches[].id\n      - query" in (
        search_block
    )
    assert "      - body\n      - id" in stamped.split("email_message_read:")[1]


def test_stamp_lines_is_idempotent() -> None:
    fields = {"email_message_search": {"query"}, "email_message_read": {"id"}}
    once = _stamp_lines(_MINI_CATALOG, fields)
    assert _stamp_lines(once, fields) == once


def test_stamp_lines_replaces_stale_fields() -> None:
    fields = {"email_message_search": {"stale", "query"}}
    once = _stamp_lines(_MINI_CATALOG, fields)
    refreshed = _stamp_lines(once, {"email_message_search": {"query"}})
    assert "      - stale" not in refreshed
    assert "      - query" in refreshed


def test_check_catalog_flags_unstamped_implemented_tool() -> None:
    catalog = {
        "tools": {
            "new_tool": {"status": "implemented", "returns": {"description": "x"}},
            "legacy_tool": {"status": "legacy_until_cutover", "returns": {}},
        }
    }
    mismatches = check_catalog(catalog, fields={})
    assert len(mismatches) == 1
    assert mismatches[0].startswith("new_tool: returns.fields missing")


def test_check_catalog_flags_probe_drift_and_accepts_match() -> None:
    catalog = {
        "tools": {
            "email_message_read": {
                "status": "implemented",
                "returns": {"fields": ["body", "id"]},
            }
        }
    }
    assert check_catalog(catalog, {"email_message_read": {"id", "body"}}) == []
    drifted = check_catalog(catalog, {"email_message_read": {"id", "subject"}})
    assert len(drifted) == 1
    assert drifted[0].startswith("email_message_read: observed but not stamped=")


def test_check_catalog_accepts_a_thinner_world() -> None:
    """The stamp is a union over every persona's world, so a persona that does
    not produce a stamped field (no `organization` on its contacts) is not a
    mismatch: only observed-but-unstamped is."""
    catalog = {
        "tools": {
            "contact_read": {
                "status": "implemented",
                "returns": {
                    "fields": ["contact.name", "contact.organization", "contact.phone"]
                },
            }
        }
    }
    assert check_catalog(catalog, {"contact_read": {"contact.name"}}) == []


def test_new_field_fails_check_then_passes_after_grow() -> None:
    catalog = {
        "tools": {
            "flight_read": {
                "status": "implemented",
                "returns": {"fields": ["flight.date", "flight.flight_id"]},
            }
        }
    }
    observed = {"flight_read": {"flight.date", "flight.published_date"}}
    mismatches = check_catalog(catalog, observed)
    assert len(mismatches) == 1
    assert "flight.published_date" in mismatches[0]

    grown = grow_fields(catalog, observed)
    # Grow is a union: the stamped field this run did not observe survives.
    assert grown["flight_read"] == {
        "flight.date",
        "flight.flight_id",
        "flight.published_date",
    }
    catalog["tools"]["flight_read"]["returns"]["fields"] = sorted(grown["flight_read"])
    assert check_catalog(catalog, observed) == []


def test_grow_drops_run_identity_everywhere_and_leaves_other_unsampled_tools_alone() -> None:
    """Bookkeeping is wrong in the stamp whether or not this run sampled the
    tool -- the runtime strip removes it unconditionally, so no probe will ever
    observe it away. An unsampled tool with a clean stamp is still untouched."""
    catalog = {
        "tools": {
            "hotel_booking_read": {
                "returns": {"fields": ["booking.run_id", "booking.session_id", "x"]}
            },
            "never_sampled": {"returns": {"fields": ["y.run_id", "y.nights"]}},
            "clean_unsampled": {"returns": {"fields": ["z.name"]}},
        }
    }
    grown = grow_fields(catalog, {"hotel_booking_read": {"x", "z"}})
    assert grown == {
        "hotel_booking_read": {"x", "z"},
        "never_sampled": {"y.nights"},
    }


def test_hand_chains_skip_floors_the_persona_lacks() -> None:
    """user_d has no cinema, comic shop or household, and its world has no
    store for them: the chains that need one are skipped, not crashed on."""
    world = REPO_ROOT / "data/state_fixtures/user_d"
    assert not (world / "household").exists()
    domains = persona_domains("user_d")
    assert domains is not None and "cinema" not in domains
    tools = {
        tool
        for chain in _hand_chains(world, domains)
        for _step_id, tool, _arguments in chain
    }
    assert not tools & {
        "household_inventory_search",
        "cinema_showtime_search",
        "comic_store_inventory_read",
    }
    # A floor it does have is still probed.
    assert "flight_read" in tools

    rich = {
        tool
        for chain in _hand_chains(REPO_ROOT / "data/state_fixtures/user_a", None)
        for _step_id, tool, _arguments in chain
    }
    assert {
        "household_inventory_search",
        "cinema_showtime_search",
        "comic_store_inventory_read",
    } <= rich


def test_hand_chains_exercise_published_appointment_booking_routes(tmp_path: Path) -> None:
    # Published-route support must not depend on the current persona story.
    world = tmp_path / "world"
    shutil.copytree(REPO_ROOT / "data/state_fixtures/user_c", world)
    availability = world / "appointment/availability.json"
    data = json.loads(availability.read_text())
    for provider in data["providers"]:
        provider.pop("booking_routes", None)
    provider = data["providers"][-1]
    provider["booking_routes"] = [
        {"contact_id": "ct_test_route", "role": "direct", "channel": "email"}
    ]
    availability.write_text(json.dumps(data))
    chains = _hand_chains(world, None)
    appointment_chain = next(
        chain for chain in chains if any(step[1] == "appointment_create" for step in chain)
    )
    create = next(step for step in appointment_chain if step[1] == "appointment_create")

    assert create[2]["provider_id"] == provider["provider_id"]
    assert create[2]["booking_contact_id"] == "ct_test_route"
    assert any(step[1] == "appointment_read" for step in appointment_chain)


def test_hand_chains_exercise_real_optional_result_fields() -> None:
    chains = _hand_chains(REPO_ROOT / "data/state_fixtures/user_c", None)

    document_chain = next(
        chain for chain in chains if any(step[1] == "document_update" for step in chain)
    )
    update = next(step for step in document_chain if step[1] == "document_update")
    assert update[2]["anchor"] == "Alpha Beta"
    assert update[2]["path"] == "$c.path"

    payment_chain = next(
        chain for chain in chains if any(step[1] == "bill_payment_read" for step in chain)
    )
    read = next(step for step in payment_chain if step[1] == "bill_payment_read")
    assert read[2] == {"payment_id": "pay_0001"}


def test_sandbox_probe_observes_real_optional_result_fields() -> None:
    fields, _uncovered = catalog_fields.harvest("user_c")

    assert "note" in fields["document_update"]
    assert {
        "payment.currency",
        "payment.date",
        "payment.kind",
        "payment.merchant",
        "payment.method_id",
        "payment.notes",
    } <= fields["bill_payment_read"]


@pytest.mark.parametrize("persona", ["user_a", "user_b", "user_c", "user_d"])
def test_catalog_fields_cover_sandbox_probe(persona: str) -> None:
    """Gatekeeper: everything a persona's live sandbox probe returns must be in
    the committed catalog's returns.fields. Fails when a handler's result shape
    changed without rerunning scripts/generate_catalog_result_fields.py.

    A persona with no corpus gets the opposite assertion, not a free pass: the
    corpus is half of what the probe samples, so `check ok` without one is a
    verdict the run has not earned. The branch follows the drafts on disk, so
    when a persona's corpus lands this starts requiring rc 0 of it with no edit
    here."""
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/generate_catalog_result_fields.py",
            "--persona",
            persona,
            "--check",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    drafts = sorted(
        (REPO_ROOT / "Authoring/sessions/normal/drafts" / persona).glob("acc_*.yaml")
    )
    if drafts:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    else:
        assert proc.returncode != 0, proc.stdout + proc.stderr
        assert "no normal drafts under" in proc.stderr
        assert "check ok" not in proc.stdout


def test_check_refuses_a_persona_with_no_corpus(tmp_path, monkeypatch) -> None:
    """Nothing to replay is not a pass -- an empty or missing drafts dir is a
    hard error, the same ruling check_cross_acc_state.load_persona makes."""
    monkeypatch.setattr(catalog_fields, "PROJECT_ROOT", tmp_path)
    drafts_root = tmp_path / "Authoring/sessions/normal/drafts"
    (drafts_root / "user_empty").mkdir(parents=True)
    for persona in ("user_empty", "user_missing"):
        with pytest.raises(SystemExit) as caught:
            catalog_fields.require_corpus(persona)
        assert "no normal drafts under" in str(caught.value)
        assert persona in str(caught.value)

    populated = drafts_root / "user_full"
    populated.mkdir()
    (populated / "acc_001.yaml").write_text("{}", encoding="utf-8")
    assert catalog_fields.require_corpus("user_full") == [populated / "acc_001.yaml"]


def test_field_paths_unions_every_element_of_a_list() -> None:
    """A list's rows are not the same shape. Reading `value[0]` stamped only
    whichever row sorted first: the plain chair, never the assembled one that
    adds `assembly` and `lead_time_weeks`."""
    result = {
        "matches": [
            {"product_id": "p_001", "name": "Oak chair", "price": 129.0},
            {
                "product_id": "p_002",
                "name": "Oak chair, assembled",
                "price": 189.0,
                "assembly": "included",
                "lead_time_weeks": 3,
            },
        ],
        "nested": [[{"a": 1}, {"b": 2}]],
    }
    assert field_paths(result) == {
        "matches[].product_id",
        "matches[].name",
        "matches[].price",
        "matches[].assembly",
        "matches[].lead_time_weeks",
        "nested[][].a",
        "nested[][].b",
    }


def test_a_stale_stamped_field_fails_check_only_when_every_persona_was_probed() -> None:
    """A handler stopped returning `flight.gate`. One persona cannot tell that
    from a field its thinner world merely lacks, so only the all-personas run
    reports it -- and only that run drops it."""
    catalog = {
        "tools": {
            "flight_read": {
                "status": "implemented",
                "returns": {"fields": ["flight.gate", "flight.flight_id", "flight.date"]},
            }
        }
    }
    observed = {"flight_read": {"flight.flight_id", "flight.date"}}

    assert check_catalog(catalog, observed) == []

    mismatches = check_catalog(catalog, observed, complete=True)
    assert len(mismatches) == 1
    assert "stamped but no persona returns it" in mismatches[0]
    assert "flight.gate" in mismatches[0]

    # A partial run keeps it; the complete run writes exactly the union.
    assert "flight.gate" in grow_fields(catalog, observed)["flight_read"]
    grown = grow_fields(catalog, observed, complete=True)
    assert grown["flight_read"] == {"flight.flight_id", "flight.date"}
    catalog["tools"]["flight_read"]["returns"]["fields"] = sorted(grown["flight_read"])
    assert check_catalog(catalog, observed, complete=True) == []


def test_stamped_run_bookkeeping_fails_check_whatever_was_probed() -> None:
    """`payment.run_id` and `ticket.user_id` were stamped from before the
    runtime strip existed, on tools no persona's corpus calls. No probe can
    grow them away, so the stamp is wrong on the strip's own rule instead."""
    catalog = {
        "tools": {
            "bill_payment_create": {
                "status": "implemented",
                "returns": {"fields": ["payment.run_id", "payment_id", "status"]},
            }
        }
    }
    mismatches = check_catalog(catalog, {})
    assert len(mismatches) == 1
    assert "the runtime strip removes it" in mismatches[0]
    assert "payment.run_id" in mismatches[0]

    grown = grow_fields(catalog, {})
    assert grown == {"bill_payment_create": {"payment_id", "status"}}


def test_a_stripped_name_deeper_than_a_record_is_data_and_stays_stamped() -> None:
    """`is_stripped_path` mirrors the strip's positions, not just its names:
    a record-level `run_id` goes, a field of a record's sub-object stays."""
    assert is_stripped_path("payment.run_id")
    assert is_stripped_path("matches[].visible_from")
    assert is_stripped_path("run_id")
    assert not is_stripped_path("forecast.notes.visible_from")
    assert not is_stripped_path("payment.method")


def test_a_partial_run_still_only_grows_the_stamp() -> None:
    """Without every persona, a stamped field the probed world does not
    produce survives -- that is what makes a thinner world safe to probe."""
    catalog = {
        "tools": {
            "contact_read": {
                "status": "implemented",
                "returns": {"fields": ["contact.name", "contact.organization"]},
            }
        }
    }
    grown = grow_fields(catalog, {"contact_read": {"contact.name", "contact.tags[]"}})
    assert grown["contact_read"] == {
        "contact.name",
        "contact.organization",
        "contact.tags[]",
    }


def test_all_personas_reads_the_fixture_worlds() -> None:
    personas = all_personas()
    assert personas == ["user_a", "user_b", "user_c", "user_d"]
    assert all((REPO_ROOT / "data/state_fixtures" / p).is_dir() for p in personas)
