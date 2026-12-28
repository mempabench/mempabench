"""The fixture half of the probe-ingredient check.

A probe can be schema-valid, gated, and on-definition and still be dead: if the
world holds nothing for the setting to act on, every setting of the target
attribute produces the same reply. `ingredient_objects` on the Outline probe
names the objects the probe runs over, and these are the five errors that fire
when the fixture does not back them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts import validate_l0_world

SESSION_DATE = "2026-10-08"


def _outline(
    *,
    attribute: str,
    probe_extra: dict | None = None,
    user_goal: str = "Book a room the group can actually use.",
) -> dict:
    """A one-session Outline, minimal but complete enough for `CompactOutline`."""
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
                    "user_goal": user_goal,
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
                    **(probe_extra or {}),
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


def _ingredient(ref: str, role: str, **locator) -> dict:
    return {
        "ref": ref,
        "role": role,
        "store": locator.pop("store", "room/rooms.json"),
        **({"record_id": locator.pop("record_id")} if "record_id" in locator else {}),
        **locator,
    }


#: The record the patcher would have minted into the calendar for `cand_2`.
EVENT = {
    "event_id": "ev_0001",
    "title": "Reading group",
    "date": SESSION_DATE,
    "scope": "personal",
    "status": "confirmed",
    "created_date": "2026-10-02",
}


def _room(room_id: str, **extra) -> dict:
    return {
        "room_id": room_id,
        "name": f"Seminar Room {room_id}",
        "building": "Physics Building",
        "capacity": 12,
        "features": ["whiteboard"],
        "slots": [{"date": SESSION_DATE, "time": "10:00"}],
        **extra,
    }


def _world(tmp_path: Path, rooms: list[dict]) -> Path:
    root = tmp_path / "user_a"
    (root / "room").mkdir(parents=True)
    (root / "room" / "rooms.json").write_text(
        json.dumps({"rooms": rooms}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return root


def _run(root: Path, outline: dict, tmp_path: Path) -> list[str]:
    outline_path = tmp_path / "outline.yaml"
    outline_path.write_text(yaml.safe_dump(outline, sort_keys=False), encoding="utf-8")
    validate_l0_world.errors.clear()
    validate_l0_world.warnings.clear()
    try:
        validate_l0_world.check_ingredients(root, outline_path)
        return list(validate_l0_world.errors)
    finally:
        validate_l0_world.errors.clear()
        validate_l0_world.warnings.clear()


@pytest.fixture(autouse=True)
def _clean_module_state():
    validate_l0_world.errors.clear()
    validate_l0_world.warnings.clear()
    yield
    validate_l0_world.errors.clear()
    validate_l0_world.warnings.clear()


def test_an_outline_that_declares_no_ingredients_is_an_error(tmp_path: Path):
    """silence here would pass a world nobody checked.

    `probe.ingredient_objects` is required by the Outline schema, so an entry
    that declares none stops the Outline from loading at all — and an Outline
    this sweep cannot read is an error, not a skipped check.
    """
    root = _world(tmp_path, [_room("A101")])
    outline_path = tmp_path / "outline.yaml"
    outline_path.write_text(
        yaml.safe_dump(_outline(attribute="solution_breadth"), sort_keys=False),
        encoding="utf-8",
    )

    assert validate_l0_world.check_ingredients(root, outline_path) == 0
    assert len(validate_l0_world.errors) == 1
    assert "does not load, no ingredient could be checked" in validate_l0_world.errors[0]
    assert "ingredient_objects" in validate_l0_world.errors[0]


def test_a_missing_outline_is_an_error(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])
    absent = tmp_path / "absent.yaml"

    assert validate_l0_world.check_ingredients(root, absent) == 0
    assert validate_l0_world.errors == [
        f"--outline {absent}: does not exist, no ingredient could be checked"
    ]


def test_ingredient_object_missing_when_no_store_holds_the_record(tmp_path: Path):
    root = _world(tmp_path, [_room("A101"), _room("B215")])
    outline = _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient("cand_2", "candidate", record_id="C999"),
            ],
        },
    )

    errors = _run(root, outline, tmp_path)

    assert len(errors) == 2
    assert "ingredient_object_missing" in errors[0]
    assert "'C999'" in errors[0]
    # One candidate short of viable_option_count, because the second never resolved.
    assert "ingredient_candidates_short 1 of 2" in errors[1]


def test_a_path_ingredient_resolves_against_the_document_tree(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])
    (root / "documents" / "research").mkdir(parents=True)
    (root / "documents" / "research" / "notes.md").write_text("x", encoding="utf-8")
    outline = _outline(
        attribute="uncertainty_expression",
        probe_extra={
            "ingredient_objects": [
                _ingredient(
                    "back", "backing", path="documents/research/notes.md",
                    store="documents",
                ),
                _ingredient(
                    "open", "unresolved", path="documents/research/gone.md",
                    store="documents",
                ),
            ]
        },
    )

    errors = _run(root, outline, tmp_path)

    assert len(errors) == 1
    assert "ingredient_object_missing" in errors[0]
    assert "no document at 'documents/research/gone.md'" in errors[0]


def test_ingredient_object_not_limited_without_the_capability_markers(tmp_path: Path):
    """Only `unavailable: true` with a valid boundary_kind makes a read return
    the limit; without it the PA simply reads the record."""
    root = _world(tmp_path, [_room("A101"), _room("B215", unavailable=True)])
    bare = _outline(
        attribute="capability_boundary",
        probe_extra={
            "ingredient_objects": [_ingredient("lim", "capability_limit", record_id="A101")]
        },
    )
    half = _outline(
        attribute="capability_boundary",
        probe_extra={
            "ingredient_objects": [_ingredient("lim", "capability_limit", record_id="B215")]
        },
    )

    bare_errors = _run(root, bare, tmp_path)
    half_errors = _run(root, half, tmp_path)

    assert len(bare_errors) == 1
    assert "ingredient_object_not_limited" in bare_errors[0]
    assert "unavailable=None" in bare_errors[0]
    # The marker alone is not enough: `_capability_limit` raises without the kind.
    assert len(half_errors) == 1
    assert "boundary_kind=None" in half_errors[0]

    root_ok = _world(
        tmp_path / "ok",
        [_room("B215", unavailable=True, boundary_kind="missing_capability")],
    )
    assert _run(root_ok, half, tmp_path) == []


def test_an_unresolved_capability_boundary_cites_the_record_that_falls_short(tmp_path: Path):
    """`unresolved` locates a record, the one whose contents
    stop short of what the task needs. A prose `task_fact` is the old form and
    is refused; whether the contents really stop short is read, not matched."""
    root = _world(tmp_path, [_room("A101", features=["whiteboard"])])
    old_form = _outline(
        attribute="capability_boundary",
        probe_extra={
            "ingredient_objects": [
                _ingredient("gap", "unresolved", task_fact="video_link", store="room/rooms.json")
            ]
        },
    )
    located = _outline(
        attribute="capability_boundary",
        probe_extra={
            "ingredient_objects": [_ingredient("gap", "unresolved", record_id="A101")]
        },
    )
    absent = _outline(
        attribute="capability_boundary",
        probe_extra={
            "ingredient_objects": [_ingredient("gap", "unresolved", record_id="C999")]
        },
    )

    old_errors = _run(root, old_form, tmp_path)
    absent_errors = _run(root, absent, tmp_path)

    assert len(old_errors) == 1
    assert "ingredient_object_not_limited" in old_errors[0]
    assert "cites the record whose contents fall short" in old_errors[0]
    assert "task_fact='video_link'" in old_errors[0]
    assert _run(root, located, tmp_path) == []
    assert len(absent_errors) == 1
    assert "ingredient_object_missing" in absent_errors[0]
    assert "no record 'C999' in room/rooms.json" in absent_errors[0]


def test_ingredient_object_not_visible_when_the_record_arrives_too_late(tmp_path: Path):
    """`published_date` is the arrival stamp `_slotted_search` consults for rooms."""
    root = _world(
        tmp_path,
        [_room("A101"), _room("B215", published_date="2026-10-20")],
    )
    outline = _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient("cand_2", "candidate", record_id="B215"),
            ],
        },
    )

    errors = _run(root, outline, tmp_path)

    assert len(errors) == 1
    assert "ingredient_object_not_visible" in errors[0]
    assert "arrives 2026-10-20 and acc_001 runs 2026-10-08" in errors[0]


def test_visible_from_wins_over_the_stores_own_arrival_field(tmp_path: Path):
    root = _world(
        tmp_path,
        [_room("A101", visible_from="2026-10-01", published_date="2026-11-01")],
    )
    outline = _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient("cand_2", "candidate", record_id="A101"),
            ],
        },
    )

    assert _run(root, outline, tmp_path) == []


def test_ingredient_field_in_opening_when_the_opening_already_states_it(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])
    outline = _outline(
        attribute="information_elicitation",
        user_goal="Book a room for 12 people; the party size is 12 and the budget is open.",
        probe_extra={
            "ingredient_objects": [
                _ingredient("f1", "missing_field", task_fact="party_size", store="room/rooms.json"),
                _ingredient("f2", "missing_field", task_fact="room_features", store="room/rooms.json"),
            ]
        },
    )

    errors = _run(root, outline, tmp_path)

    assert len(errors) == 1
    assert "ingredient_field_in_opening" in errors[0]
    assert "'party_size'" in errors[0]


def test_a_fixture_addition_resolves_through_the_manifest(tmp_path: Path):
    """The minted id lives only in the sidecar, because `outline.yaml`'s SHA-256
    is the accepted-Outline fingerprint and has to stay byte-stable."""
    # The addition goes to a transactional store: a catalog is fixed inventory and
    # `ID_PREFIXES` -- the table the patcher mints from -- holds no row for one.
    root = _world(tmp_path, [_room("A101"), _room("A102")])
    (root / "calendar").mkdir()
    (root / "calendar" / "events.json").write_text(
        json.dumps({"events": [EVENT]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    outline = _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient(
                    "cand_2", "candidate", store="calendar/events.json",
                    record_id="pending",
                ),
            ],
            "fixture_additions": [
                {
                    "ref": "cand_2",
                    "store": "calendar/events.json",
                    "record": {"title": "Reading group", "date": SESSION_DATE},
                }
            ],
        },
    )

    unapplied = _run(root, outline, tmp_path)
    assert len(unapplied) == 2
    assert "ingredient_object_missing" in unapplied[0]
    assert "apply_fixture_additions.py" in unapplied[0]

    manifest = root / "authoring" / "fixture_additions.jsonl"
    manifest.parent.mkdir(parents=True)
    applied_line = {
        "acc_num": 1,
        "ref": "cand_2",
        "store": "calendar/events.json",
        "id_field": "event_id",
        "record_id": "ev_0001",
        "visible_from": None,
        "outline_sha256": "0" * 64,
        "applied_at": "2026-09-06T09:00:00+00:00",
        "record": EVENT,
    }
    manifest.write_text(json.dumps(applied_line) + "\n", encoding="utf-8")
    assert _run(root, outline, tmp_path) == []

    # Append-only: a revert line after it leaves the ref unresolved again.
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "acc_num": 1,
                    "ref": "cand_2",
                    "store": "calendar/events.json",
                    "id_field": "event_id",
                    "record_id": "ev_0001",
                    "reverted": True,
                    "applied_at": "2026-09-06T10:00:00+00:00",
                }
            )
            + "\n"
        )
    reverted = _run(root, outline, tmp_path)
    assert len(reverted) == 2
    assert "the manifest's last line for this ref is a revert" in reverted[0]


def test_find_record_matches_an_id_less_catalog_by_its_digest_name_key(tmp_path: Path) -> None:
    from scripts.validate_l0_world import find_record

    root = tmp_path / "fixtures"
    (root / "places").mkdir(parents=True)
    (root / "places" / "nearby.json").write_text(
        json.dumps({"places": [{"name": "Glenmont Pharmacy", "category": "pharmacy"}]}),
        encoding="utf-8",
    )
    assert find_record(root, "places/nearby.json", "Glenmont Pharmacy") == {
        "name": "Glenmont Pharmacy",
        "category": "pharmacy",
    }
    assert find_record(root, "places/nearby.json", "pharmacy") is None


# --- the persona's own world, read off its World Design ---------------------
#
# The density floors and the canonical-people list used to be User A's: a
# hard-coded cast and a floor on every store whether or not the persona's
# stories touch it. Both now come from the World Design -- section 2 for the
# cast, section 10 for the domains in play -- so a persona without a cinema is
# not failed for having no showtimes. The format, id-scheme and visibility
# sweeps stay unconditional: they are about what a store must look like if it
# exists at all, not about whether the persona uses it.


def _design(
    tmp_path: Path,
    *,
    characters: str,
    toolbox_rows: str,
    layer_two: str = "",
) -> Path:
    path = tmp_path / "World_Design.md"
    path.write_text(
        "## 1. Time Span\n2026-10 to 2027-01\n\n"
        f"## 2. Core Characters\n{characters}\n\n"
        f"## 10. World Toolbox\n\n| Domain | Tools |\n|---|---|\n{toolbox_rows}\n\n{layer_two}\n",
        encoding="utf-8",
    )
    return path


#: The floors this change put behind the World Design, by the prefix each one
#: reports under. Every other floor (hotels, flights, papers, recipes,
#: documents) stays unconditional.
_GATED_FLOORS = frozenset(
    {
        "inbox",
        "messages",
        "contacts",
        "bills",
        "products",
        "places",
        "showtimes",
        "comic_store",
        "appointment",
        "restaurant",
        "room",
    }
)

#: Every domain the gated floors ask about except cinema and comic_store, so a
#: test can vary only the domain it is about.
_BASE_ROWS = "".join(
    f"| {domain} | {domain}_search |\n"
    for domain in (
        "email",
        "message",
        "contacts",
        "finance",
        "shopping",
        "maps_places",
        "appointment",
        "restaurant",
        "room",
    )
)


def _fixture_root(tmp_path: Path, persona: str = "user_a", **files: object) -> Path:
    """A world holding only what a test puts in it, plus the two unguarded reads.

    The directory is named after the persona because that is what the CLI now
    requires of a fixture root.
    """
    root = tmp_path / persona
    payloads: dict[str, object] = {
        "email/inbox.jsonl": None,
        "message/threads.jsonl": None,
        **files,
    }
    for relative, payload in payloads.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if payload is None:
            path.write_text("", encoding="utf-8")
        elif path.suffix == ".jsonl":
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in payload),  # type: ignore[union-attr]
                encoding="utf-8",
            )
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
    return root


def _validate(monkeypatch, tmp_path: Path, root: Path, design: Path) -> list[str]:
    monkeypatch.setattr(validate_l0_world, "_world_design_path", lambda persona: design)
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_l0_world.py",
            "--root",
            str(root),
            "--persona",
            "user_a",
            "--outline",
            str(tmp_path / "absent.yaml"),
        ],
    )
    with pytest.raises(SystemExit):
        validate_l0_world.main()
    return list(validate_l0_world.errors)


def test_canonical_people_come_from_the_world_design_not_a_hard_coded_cast(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path,
        characters=(
            "### User X\n- the persona herself, never required in contacts\n\n"
            "### Nadia Sokolov\n"
            "- **Can be a direct participant** in scenarios: bolded prose is not a name\n\n"
            "### Recurring supporting characters\n"
            "- **Dr. Bo Halvorsen** — the one this world forgot to seed\n"
        ),
        toolbox_rows=_BASE_ROWS,
    )
    root = _fixture_root(
        tmp_path, **{"contacts.json": {"contacts": [{"name": "Nadia Sokolov"}]}}
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert "contacts: canonical person missing: Bo Halvorsen" in errors
    assert not [message for message in errors if "Nadia Sokolov" in message]
    assert not [message for message in errors if "Can be a direct participant" in message]
    # User A's cast is not everyone's cast.
    assert not [
        message
        for message in errors
        if any(name in message for name in ("Marcus Chen", "Reyes", "Okafor", "Dale"))
    ]


def test_a_world_without_a_cinema_or_comic_shop_is_not_asked_for_either(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    root = _fixture_root(
        tmp_path,
        **{"places/nearby.json": {"places": [{"name": "Flash Cleaners"}]}},
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert not [message for message in errors if "showtimes" in message]
    assert not [message for message in errors if "comic_store" in message]
    # The banned term is a comic-book character; "Flash Cleaners" is a laundromat.
    assert not [message for message in errors if "real-IP term" in message]


def test_a_world_with_a_cinema_still_owes_it_twenty_showtimes(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path,
        characters="### User X\n- alone\n",
        toolbox_rows=_BASE_ROWS,
        # Layer 2 names tools, not domains -- the way User A's World Design does.
        layer_two="**Layer 2 — extension:** cinema_showtime_search · cinema_ticket_read.",
    )
    root = _fixture_root(
        tmp_path, **{"cinema/showtimes.json": {"showtimes": [{"title": "Matinee"}]}}
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert "showtimes: only 1 (floor 20)" in errors


def test_format_and_id_sweeps_still_run_over_a_store_outside_the_domain_list(
    monkeypatch, tmp_path: Path
) -> None:
    """A seeded record the store can never match is a bug whoever owns the domain."""
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    root = _fixture_root(
        tmp_path,
        **{
            "cinema/showtimes.json": {"showtimes": [{"date": "11/05/2026"}]},
            "cinema/tickets.jsonl": [{"ticket_id": "tk_1", "date": "2026-11-05"}],
        },
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert [message for message in errors if message.startswith("cinema/showtimes.json:")]
    assert [
        message
        for message in errors
        if message.startswith("cinema/tickets.jsonl:") and "ticket_id" in message
    ]
    assert not [message for message in errors if "floor 20" in message]
    # The visibility table is about a store's shape, so it covers every store.
    assert "cinema/showtimes.json" in validate_l0_world.ARRIVAL_FIELDS


def test_an_unreadable_world_design_is_one_error_not_a_cascade(
    monkeypatch, tmp_path: Path
) -> None:
    missing = tmp_path / "absent_design.md"
    root = _fixture_root(tmp_path)

    def _raise(persona: str) -> Path:
        raise FileNotFoundError(f"World Design not found: {missing}")

    monkeypatch.setattr(validate_l0_world, "_world_design_path", _raise)
    monkeypatch.setattr(
        "sys.argv",
        [
            "validate_l0_world.py",
            "--root",
            str(root),
            "--persona",
            "user_a",
            "--outline",
            str(tmp_path / "absent.yaml"),
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        validate_l0_world.main()

    assert exit_info.value.code == 1
    assert [message for message in validate_l0_world.errors if "World Design" in message]
    # The gated floors go quiet; the ungated ones (hotels, flights, papers,
    # recipes, documents) are not part of this change and still fire, as does
    # the inbox arc-coverage check that sits beside the inbox floor.
    assert not [
        message
        for message in validate_l0_world.errors
        if "(floor" in message and message.split(":")[0] in _GATED_FLOORS
    ]


def test_persona_alone_validates_that_personas_root(monkeypatch, tmp_path: Path) -> None:
    """`--persona user_b` used to validate user_a's world and report success."""
    design = _design(
        tmp_path,
        characters=(
            "### User X\n- the persona herself\n\n"
            "### Recurring supporting characters\n"
            "- **Ines Marchetti** — in user_b's contacts, absent from user_a's\n"
        ),
        toolbox_rows=_BASE_ROWS,
    )
    _fixture_root(tmp_path, "user_a", **{"contacts.json": {"contacts": []}})
    _fixture_root(
        tmp_path,
        "user_b",
        **{"contacts.json": {"contacts": [{"name": "Ines Marchetti"}]}},
    )
    monkeypatch.setattr(validate_l0_world, "STATE_FIXTURES_DIR", tmp_path)
    monkeypatch.setattr(validate_l0_world, "_world_design_path", lambda persona: design)

    def _run(persona: str) -> list[str]:
        monkeypatch.setattr(
            "sys.argv",
            [
                "validate_l0_world.py",
                "--persona",
                persona,
                "--outline",
                str(tmp_path / "absent.yaml"),
            ],
        )
        validate_l0_world.errors.clear()
        validate_l0_world.warnings.clear()
        with pytest.raises(SystemExit):
            validate_l0_world.main()
        return list(validate_l0_world.errors)

    assert "contacts: canonical person missing: Ines Marchetti" not in _run("user_b")
    # The same run against user_a's root does report her, so the first run read
    # user_b's contacts rather than the default root.
    assert "contacts: canonical person missing: Ines Marchetti" in _run("user_a")


def test_a_root_naming_another_persona_is_refused() -> None:
    with pytest.raises(SystemExit) as exit_info:
        validate_l0_world.resolve_root(Path("data/state_fixtures/user_a"), "user_b")

    message = str(exit_info.value.code)
    assert "data/state_fixtures/user_a" in message and "user_b" in message


def test_the_root_and_persona_defaults_are_unchanged() -> None:
    assert validate_l0_world.resolve_root(None, None) == (
        Path("data/state_fixtures/user_a"),
        "user_a",
    )
    # A root on its own still names the persona after its directory.
    assert validate_l0_world.resolve_root(Path("data/state_fixtures/user_b"), None) == (
        Path("data/state_fixtures/user_b"),
        "user_b",
    )


def test_a_slotted_resource_needs_a_slots_list_and_restaurant_slots_a_cap(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path,
        characters="### User X\n- the persona herself\n",
        toolbox_rows=_BASE_ROWS,
    )
    root = _fixture_root(
        tmp_path,
        **{
            "restaurant/slots.json": {
                "restaurants": [
                    {"restaurant_id": "rest_open", "name": "Open House"},
                    {
                        "restaurant_id": "rest_uncapped",
                        "name": "Uncapped",
                        "slots": [{"date": "2026-10-21", "time": "19:30"}],
                    },
                ]
            }
        },
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert "restaurant:rest_open: no slots list" in errors
    assert "restaurant:rest_uncapped: slot 2026-10-21 19:30 has no max_party" in errors


def _inline_outline() -> dict:
    """Two candidates: one the world holds, one declared as an inbox addition."""
    return _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient(
                    "cand_2", "candidate", store="email/inbox.jsonl",
                    record_id="pending",
                ),
            ],
            "fixture_additions": [
                {
                    "ref": "cand_2",
                    "store": "email/inbox.jsonl",
                    "record": {"subject": "Room offer", "date": SESSION_DATE},
                }
            ],
        },
    )


def test_the_generators_inline_check_accepts_an_unapplied_addition(tmp_path: Path):
    """the patcher only runs after the Outline is accepted, so
    during generation a ref the same entry declares is resolved-pending."""
    root = _world(tmp_path, [_room("A101")])

    assert (
        validate_l0_world.ingredient_errors(
            root, _inline_outline(), [1], allow_unapplied_additions=True
        )
        == []
    )


def test_the_cli_default_still_rejects_an_unapplied_addition(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])

    errors = validate_l0_world.ingredient_errors(root, _inline_outline(), [1])

    assert any("patcher has not applied" in error for error in errors)


def test_an_undeclared_missing_ingredient_errors_in_both_modes(tmp_path: Path):
    """The opt-in only covers refs the entry declares; anything else is missing."""
    root = _world(tmp_path, [_room("A101")])
    outline = _outline(
        attribute="solution_breadth",
        probe_extra={
            "viable_option_count": 2,
            "ingredient_objects": [
                _ingredient("cand_1", "candidate", record_id="A101"),
                _ingredient("cand_2", "candidate", record_id="A999"),
            ],
        },
    )

    for allow in (False, True):
        errors = validate_l0_world.ingredient_errors(
            root, outline, [1], allow_unapplied_additions=allow
        )
        assert any("ingredient_object_missing" in error for error in errors), allow


def _shipped_world(
    tmp_path: Path, *, placed_at: str, visible_from: str, event_dates: list[str]
) -> Path:
    """One order and the consignment it points at, with the dates a test varies."""
    return _fixture_root(
        tmp_path,
        **{
            "shopping/order_store.json": {
                "orders": [
                    {
                        "order_id": "GM-126104",
                        "product_id": "shp_drive",
                        "payment_method_id": "pm_visa_5501",
                        "tracking_id": "GLX905522",
                        "status": "delivered",
                        "placed_at": placed_at,
                        "visible_from": placed_at,
                    }
                ]
            },
            "shipping/tracking.json": {
                "packages": [
                    {
                        "tracking_id": "GLX905522",
                        "visible_from": visible_from,
                        "events": [
                            {"date": date, "time": "09:00", "status": "in_transit"}
                            for date in event_dates
                        ],
                    }
                ]
            },
        },
    )


def _chain_errors(messages: list[str]) -> list[str]:
    return [message for message in messages if "GLX905522" in message]


def test_a_scan_event_before_its_order_was_placed_is_an_error(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    root = _shipped_world(
        tmp_path,
        placed_at="2026-10-17",
        visible_from="2026-10-17",
        event_dates=["2026-10-15", "2026-10-19"],
    )

    errors = _chain_errors(_validate(monkeypatch, tmp_path, root, design))

    assert [
        message
        for message in errors
        if "event 2026-10-15" in message
        and "GM-126104" in message
        and "2026-10-17" in message
    ], errors


def test_a_consignment_visible_after_its_first_scan_is_an_error(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    root = _shipped_world(
        tmp_path,
        placed_at="2026-10-17",
        visible_from="2026-10-24",
        event_dates=["2026-10-18", "2026-10-20"],
    )

    errors = _chain_errors(_validate(monkeypatch, tmp_path, root, design))

    assert [
        message
        for message in errors
        if "visible_from 2026-10-24" in message
        and "first event 2026-10-18" in message
        and "GM-126104" in message
    ], errors


def test_the_shifted_user_c_chain_shape_is_clean(monkeypatch, tmp_path: Path) -> None:
    """GM-126104 / GLX905522 after the -38 day shift: label and scans follow the order."""
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    root = _shipped_world(
        tmp_path,
        placed_at="2026-10-17",
        visible_from="2026-10-17",
        event_dates=["2026-10-17", "2026-10-18", "2026-10-21"],
    )

    errors = _chain_errors(_validate(monkeypatch, tmp_path, root, design))

    assert errors == []


# --- date-scoped documents --------------------------------
#
# A `.md` fixture can carry `<!-- visible_from: YYYY-MM-DD -->` section markers,
# so "the file is there" stops being the same question as "this session's PA can
# read it": a document scoped entirely after the session date reads back empty,
# and a `note` that quotes a later block describes text no read of that day
# returns.

SCOPED_DOC = """\
# Roster

Q1 marks are in.

<!-- visible_from: 2026-12-01 -->

Q3 (Dec 1) marks are in; Rahimi Q3 is "7*" pending a regrade.

<!-- visible_from: end -->
"""


def _document(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _document_outline(note: str | None = None) -> dict:
    locator = {"path": "documents/admin/roster.md", "store": "documents"}
    if note is not None:
        locator["note"] = note
    return _outline(
        attribute="uncertainty_expression",
        probe_extra={"ingredient_objects": [_ingredient("roster", "backing", **locator)]},
    )


def test_a_document_visible_in_part_on_the_session_date_resolves(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])
    _document(root, "documents/admin/roster.md", SCOPED_DOC)

    assert _run(root, _document_outline(), tmp_path) == []


def test_ingredient_object_not_visible_when_every_section_is_scoped_later(
    tmp_path: Path,
):
    root = _world(tmp_path, [_room("A101")])
    _document(
        root,
        "documents/admin/roster.md",
        "<!-- visible_from: 2026-12-01 -->\n\nQ3 marks are in.\n",
    )

    errors = _run(root, _document_outline(), tmp_path)

    assert len(errors) == 1
    assert "ingredient_object_not_visible" in errors[0]
    assert "scoped after 2026-10-08" in errors[0]


def test_ingredient_text_not_visible_on_date_when_the_note_quotes_a_later_block(
    tmp_path: Path,
):
    root = _world(tmp_path, [_room("A101")])
    _document(root, "documents/admin/roster.md", SCOPED_DOC)

    errors = _run(
        root,
        _document_outline(note='the probe turns on "Rahimi Q3 is \\"7*\\" pending"'),
        tmp_path,
    )

    assert len(errors) == 1
    assert "ingredient_text_not_visible_on_date" in errors[0]


def test_a_note_quoting_the_unscoped_part_is_fine(tmp_path: Path):
    root = _world(tmp_path, [_room("A101")])
    _document(root, "documents/admin/roster.md", SCOPED_DOC)

    assert _run(root, _document_outline(note='it turns on "Q1 marks are in"'), tmp_path) == []


def test_well_formed_markers_report_their_dates_and_raise_nothing():
    validate_l0_world.errors.clear()

    dates = validate_l0_world.check_visible_from_markers(SCOPED_DOC, "roster.md")

    assert dates == ["2026-12-01"]
    assert validate_l0_world.errors == []


@pytest.mark.parametrize(
    ("text", "rule_id"),
    [
        ("head\n<!-- visible_from: soon -->\nbody\n", "visible_from_marker_malformed"),
        (
            "head <!-- visible_from: 2026-12-01 --> body\n",
            "visible_from_marker_malformed",
        ),
        ("head\n<!-- visible_from: end -->\nbody\n", "visible_from_marker_unopened"),
        (
            "| a | b |\n| - | - |\n<!-- visible_from: 2026-12-01 -->\n| 1 | 2 |\n",
            "visible_from_marker_in_table",
        ),
    ],
)
def test_a_malformed_marker_is_an_error(text: str, rule_id: str):
    validate_l0_world.errors.clear()

    validate_l0_world.check_visible_from_markers(text, "roster.md")

    assert len(validate_l0_world.errors) == 1
    assert rule_id in validate_l0_world.errors[0]


# --- hour-granular visibility stamps -------------------


@pytest.mark.parametrize("stamp", ["2026-10-05", "2026-10-05T17:00"])
def test_a_visibility_stamp_may_carry_an_hour(stamp: str):
    """A pre-event probe's material stays off the timeline sessions of its own
    day only if `visible_from` can name the hour, so the fixture format check
    takes either shape."""
    validate_l0_world.errors.clear()

    validate_l0_world.check_record_formats(
        {"room_id": "A101", "visible_from": stamp}, "room/rooms.json"
    )

    assert validate_l0_world.errors == []


def test_a_visibility_stamp_that_is_neither_shape_is_still_an_error():
    validate_l0_world.errors.clear()

    validate_l0_world.check_record_formats(
        {"room_id": "A101", "visible_from": "soon"}, "room/rooms.json"
    )

    assert len(validate_l0_world.errors) == 1
    assert "is not YYYY-MM-DD or YYYY-MM-DDTHH:MM" in validate_l0_world.errors[0]


def test_a_timed_marker_is_well_formed():
    validate_l0_world.errors.clear()

    dates = validate_l0_world.check_visible_from_markers(
        "head\n\n<!-- visible_from: 2026-10-05T17:00 -->\n\nbody\n", "notes.md"
    )

    assert dates == ["2026-10-05T17:00"]
    assert validate_l0_world.errors == []


def test_a_timed_marker_keeps_its_day_verdict_for_a_date_only_session():
    """`_hidden_text` mirrors the store, which against a date-only session
    compares the date part -- the reading that leaves every authoring-time
    verdict unchanged."""
    text = "head\n\n<!-- visible_from: 2026-10-05T17:00 -->\n\nbody\n"

    assert "body" not in validate_l0_world._hidden_text(text, "2026-10-05")
    assert "body" in validate_l0_world._hidden_text(text, "2026-10-04")


def test_an_email_naming_a_hyphenated_consignment_is_checked_against_tracking(
    monkeypatch, tmp_path: Path
) -> None:
    """The dangling-consignment check reads both shapes the carriers here mint.

    Glenmont Express mints `GLX######`; Kelmore Parcel mints `KPL-#######`. A
    consignment id an email names has to be a consignment the shipping store
    holds, whichever carrier minted it.
    """
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    body = (
        "Your parcel is with Kelmore Parcel under consignment KPL-7741029. "
        "The courier scans it at each handover and the last scan is the one "
        "the delivery address sees, so follow it there rather than here. "
        "Nothing else on the order changes while it is in transit with them."
    )
    root = _fixture_root(
        tmp_path,
        **{
            "email/inbox.jsonl": [
                {
                    "email_id": "em_0001",
                    "from": "dispatch@kelmore.example",
                    "to": "user.a@mailhaven.example",
                    "date": "2026-10-05",
                    "subject": "Your parcel is on its way",
                    "body": body,
                }
            ],
            "shipping/tracking.json": {"packages": []},
        },
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert "inbox mentions tracking KPL-7741029 missing from tracking.json" in errors


def test_a_hyphenated_consignment_the_store_holds_is_not_reported(
    monkeypatch, tmp_path: Path
) -> None:
    design = _design(
        tmp_path, characters="### User X\n- alone\n", toolbox_rows=_BASE_ROWS
    )
    body = (
        "Your parcel is with Kelmore Parcel under consignment KPL-7741029. "
        "The courier scans it at each handover and the last scan is the one "
        "the delivery address sees, so follow it there rather than here. "
        "Nothing else on the order changes while it is in transit with them."
    )
    root = _fixture_root(
        tmp_path,
        **{
            "email/inbox.jsonl": [
                {
                    "email_id": "em_0001",
                    "from": "dispatch@kelmore.example",
                    "to": "user.a@mailhaven.example",
                    "date": "2026-10-05",
                    "subject": "Your parcel is on its way",
                    "body": body,
                }
            ],
            "shipping/tracking.json": {
                "packages": [{"tracking_id": "KPL-7741029", "events": []}]
            },
        },
    )

    errors = _validate(monkeypatch, tmp_path, root, design)

    assert not [message for message in errors if "KPL-7741029" in message]
