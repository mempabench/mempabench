"""The add-only patcher that writes a probe's declared `fixture_additions`.

Everything is validated before anything is written, ids are minted from
`state_server.store.ID_PREFIXES` so collisions are impossible by construction,
provenance goes to a sidecar manifest rather than onto the record, and
`outline.yaml` is never touched -- its SHA-256 is the accepted-Outline
fingerprint.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from scripts import apply_fixture_additions as patcher
from scripts.outline_schema import CompactOutline

REAL_FIXTURE = (
    Path(__file__).resolve().parents[1] / "data" / "state_fixtures" / "user_a"
)
SESSION_DATE = "2026-10-08"

BOOKING_RECORD = {
    "room_id": "A101",
    "room_name": "Seminar Room A101",
    "date": SESSION_DATE,
    "time": "14:00",
    "end_time": "16:00",
    "purpose": "Reading group session",
    "status": "confirmed",
    "created_at": "2026-10-02T12:00:00+00:00",
}
EVENT_RECORD = {
    "title": "Group meeting (relocated)",
    "date": "2026-10-09",
    "scope": "personal",
    "status": "confirmed",
    "created_date": "2026-10-02",
}


def _world(tmp_path: Path) -> Path:
    root = tmp_path / "user_a"
    shutil.copytree(REAL_FIXTURE, root)
    return root


def _outline_data(additions: list[dict], *, attribute: str = "solution_breadth") -> dict:
    return {
        "meta": {
            "persona": "user_a",
            "range": "acc_001-001",
            "model": "test",
            "temperature": 0.0,
            "seed": None,
            "active_session_count": 1,
        },
        "evolving_map": {},
        "sessions": [
            {
                "identity": {
                    "acc_num": 1,
                    "session_type": "stable",
                    "timeline_slot": "slot_01",
                    "target_cell": f"work_{attribute}",
                },
                "story": {
                    "domain": "room",
                    "story_id": "room_clash",
                    "errand_id": "w1_room_clash",
                    "time_position": "early_oct",
                    "date": SESSION_DATE,
                    "hour": 9,
                },
                "task": {
                    "user_goal": "Book a room the group can actually use.",
                    "completion_condition": "The group has a room.",
                    "background": "The usual room is gone this week.",
                    "coarse_task_phases": [
                        {"phase_id": "gather", "purpose": "What is free comes together."},
                        {"phase_id": "settle", "purpose": "The room is settled."},
                    ],
                    "expected_domains": ["room"],
                },
                "probe": {
                    "contract_class": "output_realization",
                    "why_both_viable": "Either reading leaves the room booked.",
                    "preference_phase_ids": ["gather"],
                    "branches": {
                        "correct": {"behavior": "Names every room that fits."},
                        "wrong": {"behavior": "Names the first room that fits."},
                    },
                    "viable_option_count": 2,
                    "ingredient_objects": [
                        {
                            "ref": addition["ref"],
                            "role": "candidate",
                            "store": addition["store"],
                            "record_id": "pending",
                        }
                        for addition in additions
                    ],
                    "fixture_additions": additions,
                },
                "operational_source": {
                    "attribute": attribute,
                    "settings": ["Broad"],
                    "contract_class": "output_realization",
                    "operational_heading": "Solution Breadth",
                },
            }
        ],
    }


def _outline(tmp_path: Path, additions: list[dict]) -> tuple[CompactOutline, Path]:
    path = tmp_path / "outline.yaml"
    path.write_text(
        yaml.safe_dump(_outline_data(additions), sort_keys=False), encoding="utf-8"
    )
    return patcher._load_outline(path), path


def _records(root: Path, store: str) -> list[dict]:
    path = root / store
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    document = json.loads(path.read_text(encoding="utf-8"))
    return document[next(key for key, value in document.items() if isinstance(value, list))]


def _manifest_lines(root: Path) -> list[dict]:
    path = root / patcher.MANIFEST_REL
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


TWO_ADDITIONS = [
    {
        "ref": "cand_2",
        "store": "room/bookings.jsonl",
        "record": BOOKING_RECORD,
        "visible_from": "2026-10-02",
    },
    {
        "ref": "cand_3",
        "store": "calendar/events.json",
        "record": EVENT_RECORD,
    },
]


def test_dry_run_validates_and_writes_nothing(tmp_path: Path, capsys):
    root = _world(tmp_path)
    outline, outline_path = _outline(tmp_path, TWO_ADDITIONS)
    before = {
        store: (root / store).read_bytes()
        for store in ("room/bookings.jsonl", "calendar/events.json")
    }

    assert patcher.apply_additions(root, outline, outline_path, dry_run=True) == 0

    assert "wrote nothing" in capsys.readouterr().out
    assert {
        store: (root / store).read_bytes() for store in before
    } == before
    assert _manifest_lines(root) == []


def test_a_declared_addition_is_minted_written_and_recorded(tmp_path: Path):
    root = _world(tmp_path)
    outline, outline_path = _outline(tmp_path, TWO_ADDITIONS)
    outline_bytes = outline_path.read_bytes()

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    # The next id in each store's own family, not a second family.
    bookings = _records(root, "room/bookings.jsonl")
    assert [booking["booking_id"] for booking in bookings][-1] == "rb_0002"
    assert bookings[-1]["purpose"] == BOOKING_RECORD["purpose"]
    assert bookings[-1]["visible_from"] == "2026-10-02"
    events = _records(root, "calendar/events.json")
    assert events[-1]["event_id"] == "ev_0066"

    # Nothing existing moved.
    assert [booking["booking_id"] for booking in bookings[:-1]] == ["rb_0001"]

    lines = _manifest_lines(root)
    assert [line["record_id"] for line in lines] == ["rb_0002", "ev_0066"]
    assert lines[0]["store"] == "room/bookings.jsonl"
    assert lines[0]["id_field"] == "booking_id"
    assert lines[0]["visible_from"] == "2026-10-02"
    assert lines[1]["visible_from"] is None
    assert lines[0]["record"]["booking_id"] == "rb_0002"
    assert len(lines[0]["outline_sha256"]) == 64

    # The accepted-Outline fingerprint is untouched.
    assert outline_path.read_bytes() == outline_bytes


def test_a_second_run_adds_nothing(tmp_path: Path, capsys):
    root = _world(tmp_path)
    outline, outline_path = _outline(tmp_path, TWO_ADDITIONS)
    patcher.apply_additions(root, outline, outline_path, dry_run=False)
    capsys.readouterr()
    bookings_before = (root / "room" / "bookings.jsonl").read_bytes()

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    out = capsys.readouterr().out
    assert "already applied as rb_0002" in out
    assert (root / "room" / "bookings.jsonl").read_bytes() == bookings_before
    assert len(_manifest_lines(root)) == 2


@pytest.mark.parametrize(
    "addition, needle",
    [
        (
            {
                "ref": "cand_2",
                "store": "room/bookings.jsonl",
                "record": {**BOOKING_RECORD, "visible_from": "Oct 2"},
            },
            "fixture_addition_invalid_record",
        ),
        (
            {
                "ref": "cand_2",
                "store": "calendar/events.json",
                "record": {**EVENT_RECORD, "status": "tentative"},
            },
            "fixture_addition_invalid_record",
        ),
        (
            {
                "ref": "cand_2",
                "store": "room/bookings.jsonl",
                "record": BOOKING_RECORD,
                "visible_from": "2026-11-20",
            },
            "fixture_addition_not_visible",
        ),
        (
            {"ref": "cand_2", "store": "places/nearby.json", "record": {"name": "x"}},
            "fixture_addition_unknown_store",
        ),
        (
            {"ref": "cand_2", "store": "room/lecture_halls.json", "record": {"name": "x"}},
            "fixture_addition_unknown_store",
        ),
    ],
)
def test_a_rejected_addition_writes_nothing(
    tmp_path: Path, capsys, addition: dict, needle: str
):
    root = _world(tmp_path)
    outline, outline_path = _outline(tmp_path, [addition])
    before = {
        store: (root / store).read_bytes()
        for store in ("room/bookings.jsonl", "calendar/events.json")
    }

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 1

    assert needle in capsys.readouterr().out
    assert {store: (root / store).read_bytes() for store in before} == before
    assert _manifest_lines(root) == []


def test_one_bad_addition_blocks_its_valid_neighbour(tmp_path: Path):
    """All additions are validated first, then written in one pass."""
    root = _world(tmp_path)
    bad = {
        "ref": "cand_3",
        "store": "calendar/events.json",
        "record": {**EVENT_RECORD, "date": "2026/10/09"},
    }
    outline, outline_path = _outline(tmp_path, [TWO_ADDITIONS[0], bad])
    before = (root / "room" / "bookings.jsonl").read_bytes()

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 1

    assert (root / "room" / "bookings.jsonl").read_bytes() == before
    assert _manifest_lines(root) == []


def test_revert_removes_the_records_and_appends_revert_lines(tmp_path: Path, capsys):
    root = _world(tmp_path)
    outline, outline_path = _outline(tmp_path, TWO_ADDITIONS)
    patcher.apply_additions(root, outline, outline_path, dry_run=False)
    capsys.readouterr()

    assert patcher.revert_additions(root, 1, dry_run=False) == 0

    assert [
        booking["booking_id"] for booking in _records(root, "room/bookings.jsonl")
    ] == ["rb_0001"]
    assert "ev_0066" not in {
        event["event_id"] for event in _records(root, "calendar/events.json")
    }
    lines = _manifest_lines(root)
    # Append-only: the applied lines stay, the revert lines land after them.
    assert len(lines) == 4
    assert [line.get("reverted") for line in lines] == [None, None, True, True]

    # A reverted ref is unresolved again, so the next run re-applies it.
    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0
    assert [
        booking["booking_id"] for booking in _records(root, "room/bookings.jsonl")
    ][-1] == "rb_0002"


def test_revert_with_nothing_applied_is_a_no_op(tmp_path: Path, capsys):
    root = _world(tmp_path)

    assert patcher.revert_additions(root, 1, dry_run=False) == 0

    assert "nothing applied to revert" in capsys.readouterr().out
    assert _manifest_lines(root) == []


def test_an_order_addition_is_minted_in_the_persona_merchant_code(tmp_path: Path):
    root = _world(tmp_path)
    store_path = root / "shopping" / "order_store.json"
    document = json.loads(store_path.read_text(encoding="utf-8"))
    document["merchant"] = {"name": "Harbor Mart", "code": "HM"}
    store_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    order = {k: v for k, v in document["orders"][0].items() if k != "order_id"}
    order["placed_at"] = "2026-10-02T10:00:00+00:00"
    order.pop("visible_from", None)
    outline, outline_path = _outline(
        tmp_path, [{"ref": "cand_2", "store": "shopping/order_store.json", "record": order}]
    )

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    orders = json.loads(store_path.read_text(encoding="utf-8"))["orders"]
    assert orders[-1]["order_id"] == "HM-000001"
    assert [o["order_id"] for o in orders[:-1]] == [o["order_id"] for o in document["orders"]]


# --- the shared record-shape validation (`validate_additions`) ---
#
# Three shapes the stores refuse that `check_record_formats` alone let through
# until the generator and `validate_outline.py` started running the patcher's
# own validation: a T-datetime in a `DATE_FIELDS` field, a thread object where
# `message/threads.jsonl` holds flat rows, and a record seeded into a store the
# canon's must-NOT list keeps empty.

GOOD_MESSAGE = {
    "with": "Reyes",
    "direction": "incoming",
    "body": "The stale section is still in the packet.",
    "date": SESSION_DATE,
}


def _addition(store: str, record: dict, **extra) -> list[dict]:
    return [{"ref": "cand_2", "store": store, "record": record, **extra}]


def test_a_well_formed_addition_validates(tmp_path: Path):
    root = _world(tmp_path)
    outline, _ = _outline(tmp_path, _addition("message/threads.jsonl", GOOD_MESSAGE))

    assert patcher.validate_additions(root, outline) == []


def test_a_t_datetime_in_a_date_field_is_rejected(tmp_path: Path):
    root = _world(tmp_path)
    record = dict(GOOD_MESSAGE, date=f"{SESSION_DATE}T09:30:00+00:00")
    outline, _ = _outline(tmp_path, _addition("message/threads.jsonl", record))

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 1
    assert "date" in errors[0]
    assert "fixture_addition_invalid_record" in errors[0]


def test_visible_from_may_carry_an_hour(tmp_path: Path):
    """`visible_from` is the one stamp that may. It is how a
    pre-event probe's material stays hidden from the accumulation sessions that
    share its day; `date` and the rest of `DATE_FIELDS` stay day-granular, as
    the test above still proves."""
    root = _world(tmp_path)
    outline, _ = _outline(
        tmp_path,
        _addition(
            "message/threads.jsonl",
            GOOD_MESSAGE,
            visible_from=f"{SESSION_DATE}T09:30",
        ),
    )

    assert patcher.validate_additions(root, outline) == []


def test_a_visible_from_that_is_neither_shape_is_rejected(tmp_path: Path):
    root = _world(tmp_path)
    outline, _ = _outline(
        tmp_path, _addition("message/threads.jsonl", GOOD_MESSAGE, visible_from="soon")
    )

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 1
    assert "visible_from" in errors[0]


def test_a_thread_object_where_the_store_holds_flat_rows_is_rejected(tmp_path: Path):
    root = _world(tmp_path)
    # Passes `check_record_formats` field by field and is dead for
    # `message_search` and `message_read`, which project `with`/`direction`/
    # `body`/`date` off one flat row.
    record = {"participants": ["Reyes", "user"], "messages": [dict(GOOD_MESSAGE)]}
    outline, _ = _outline(tmp_path, _addition("message/threads.jsonl", record))

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 2
    assert any("['messages']" in error for error in errors)
    assert any("'body', 'date', 'direction', 'with'" in error for error in errors)


def test_an_addition_to_a_store_the_canon_keeps_empty_is_rejected(tmp_path: Path):
    root = _world(tmp_path)
    assert "email/sent.jsonl" in patcher.canon_empty_stores(root)
    record = {
        "to": "reyes@example",
        "subject": "Packet",
        "body": "Sending the corrected section.",
        "sent_at": "2026-10-02T10:00:00+00:00",
    }
    outline, _ = _outline(tmp_path, _addition("email/sent.jsonl", record))

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 1
    assert "must-NOT" in errors[0]
    assert "email/sent.jsonl" in errors[0]


def test_validate_additions_scopes_to_the_asked_acc_numbers(tmp_path: Path):
    root = _world(tmp_path)
    record = dict(GOOD_MESSAGE, date=f"{SESSION_DATE}T09:30:00+00:00")
    outline, _ = _outline(tmp_path, _addition("message/threads.jsonl", record))

    assert patcher.validate_additions(root, outline, [1]) != []
    assert patcher.validate_additions(root, outline, [2]) == []


# --- the value half: what `validate_l0_world` demands of a record *after* it
# lands. An order with no `payment_method_id` passed `validate_additions` and
# then failed `validate_l0_world` with "unknown payment method None"
# (user_d acc_082), so both halves are checked in the one place.

USER_D_FIXTURE = (
    Path(__file__).resolve().parents[1] / "data" / "state_fixtures" / "user_d"
)


def _user_d_order(tmp_path: Path, **changes) -> tuple[Path, CompactOutline]:
    root = tmp_path / "user_d"
    shutil.copytree(USER_D_FIXTURE, root)
    document = json.loads((root / "shopping" / "order_store.json").read_text("utf-8"))
    order = {k: v for k, v in document["orders"][0].items() if k != "order_id"}
    order.update(changes)
    for key, value in list(order.items()):
        if value is None:
            del order[key]
    outline, _ = _outline(
        tmp_path, _addition("shopping/order_store.json", order)
    )
    return root, outline


def test_an_order_without_a_payment_method_is_refused(tmp_path: Path):
    root, outline = _user_d_order(tmp_path, payment_method_id=None)

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 1
    assert "payment_method_id" in errors[0]


def test_an_order_with_an_unknown_payment_method_is_refused(tmp_path: Path):
    root, outline = _user_d_order(tmp_path, payment_method_id="pm_nope_0000")

    errors = patcher.validate_additions(root, outline)

    assert len(errors) == 1
    assert "unknown payment method 'pm_nope_0000'" in errors[0]


def test_an_order_on_a_real_payment_method_validates(tmp_path: Path):
    root, outline = _user_d_order(tmp_path, payment_method_id="pm_visa_3390")

    assert patcher.validate_additions(root, outline) == []


def _overlay(tmp_path: Path, probe_id: str, rows: list[dict]) -> Path:
    """A probe `fixture/` overlay under a stand-in project root, S0's own layout."""
    project_root = tmp_path / "project"
    overlay = project_root / "Authoring/probe/drafts/user_a" / probe_id / "fixture"
    overlay.mkdir(parents=True)
    (overlay / "records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return project_root


ONE_BOOKING = [TWO_ADDITIONS[0]]


def test_minting_skips_an_id_a_probe_overlay_already_holds(
    tmp_path: Path, monkeypatch
):
    """S0's highest id is not the whole picture: a probe's `fixture/` overlay is
    laid over S0 at run time, and a row whose id S0 holds under a different
    record is refused outright (`store.apply_fixture_records`). So the id one
    past S0's highest can already be spoken for."""
    root = _world(tmp_path)
    project_root = _overlay(
        tmp_path,
        "fin_01",
        [
            {
                "store": "room/bookings.jsonl",
                "id_field": "booking_id",
                "record_id": "rb_0002",
                "record": {**BOOKING_RECORD, "booking_id": "rb_0002"},
            }
        ],
    )
    monkeypatch.setattr(patcher, "PROJECT_ROOT", project_root)
    outline, outline_path = _outline(tmp_path, ONE_BOOKING)

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    bookings = _records(root, "room/bookings.jsonl")
    assert [booking["booking_id"] for booking in bookings] == ["rb_0001", "rb_0003"]
    assert [line["record_id"] for line in _manifest_lines(root)] == ["rb_0003"]


def test_an_overlay_in_another_store_does_not_move_the_id(
    tmp_path: Path, monkeypatch
):
    root = _world(tmp_path)
    project_root = _overlay(
        tmp_path,
        "fin_01",
        [
            {
                "store": "calendar/events.json",
                "id_field": "event_id",
                "record_id": "ev_0066",
                "record": {**EVENT_RECORD, "event_id": "ev_0066"},
            }
        ],
    )
    monkeypatch.setattr(patcher, "PROJECT_ROOT", project_root)
    outline, outline_path = _outline(tmp_path, ONE_BOOKING)

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    assert _records(root, "room/bookings.jsonl")[-1]["booking_id"] == "rb_0002"


def test_an_already_applied_addition_is_still_skipped_over_an_overlay(
    tmp_path: Path, monkeypatch, capsys
):
    root = _world(tmp_path)
    project_root = _overlay(
        tmp_path,
        "fin_01",
        [
            {
                "store": "room/bookings.jsonl",
                "id_field": "booking_id",
                "record_id": "rb_0002",
                "record": {**BOOKING_RECORD, "booking_id": "rb_0002"},
            }
        ],
    )
    monkeypatch.setattr(patcher, "PROJECT_ROOT", project_root)
    outline, outline_path = _outline(tmp_path, ONE_BOOKING)
    patcher.apply_additions(root, outline, outline_path, dry_run=False)
    capsys.readouterr()
    before = (root / "room" / "bookings.jsonl").read_bytes()

    assert patcher.apply_additions(root, outline, outline_path, dry_run=False) == 0

    assert "already applied as rb_0003" in capsys.readouterr().out
    assert (root / "room" / "bookings.jsonl").read_bytes() == before
