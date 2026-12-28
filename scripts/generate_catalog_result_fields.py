#!/usr/bin/env python3
"""Stamp each tool's real return field paths into the catalog's `returns.fields`.

The source of truth is the handlers in state_server/store.py; this script is only
a projector: it really executes each tool once against a sandbox copy of the
world and records the result's field paths into the catalog. Sample calls are
harvested from the validated corpus (Authoring/sessions/normal/drafts) first —
those arguments have all been validated by the world; tools the corpus does not
cover are filled in by hand-written chains that read their values from fixtures.

The stamp is a UNION over every persona's world. A partial run GROWS it: fields
a run observes are merged into what is already recorded and nothing is dropped
(except the bookkeeping leftovers `strip_run_identity` removes from every
model-facing result). Pass `--persona` more than once to harvest several worlds
into one union in a single run.

`--all-personas` probes them all, which is the only run that sees the whole
union -- so it is the only run that can tell a field no world produces from a
field this world happens to lack. It therefore writes exactly the observed
union, and stale fields drop. Because the probe calls through `_PublicStore`,
the union is taken after the runtime strip, so run bookkeeping can never enter
the stamp in the first place.

Write-back is line surgery (the fields list is inserted only at the end of each
tool's `returns:` block); the rest of the catalog is left untouched. `--check`
only compares and never writes, for use by the gatekeeper test: it turns red
when a tool implementation changed and this script was not rerun. Because the
stamp is a union, `--check` against one persona asks for containment, not
equality: every field the persona's sandbox observed must be present in the
stamp (observed ⊆ stamp). A stamped field a thinner world does not produce — no
`organization` on user_c's contacts, no cinema at all on user_d — is not a
mismatch. Under `--all-personas` it also fails the other direction (stamp ⊆
observed union) and names the stale fields.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Callable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from harness.tool_refs import ToolRefError, resolve_refs  # noqa: E402
from state_server.store import _STRIPPED_RESULT_KEYS  # noqa: E402
from scripts.session_authoring_schema import NormalSessionDraft  # noqa: E402
from scripts.validate_l0_world import toolbox_domains  # noqa: E402
from scripts.validate_outline import _world_design_path  # noqa: E402

CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"
# Per persona: a draft's arguments were validated against *its own* world, so
# replaying user_a's drafts on user_c would record whatever a lookup that finds
# nothing happens to return.
SESSIONS_GLOB = "Authoring/sessions/normal/drafts/{persona}/acc_*.yaml"
FIXTURES_ROOT = PROJECT_ROOT / "data/state_fixtures"
# Late arc date: the visibility filter hides nothing that ever appears.
SAMPLE_DATE = date(2027, 2, 28)


# Result nodes that are free-form dicts: their keys are caller-supplied payload
# (e.g. the student names a draft passed in), not schema. Flattening them would
# stamp one corpus's data into the catalog as if it were a field list, so they
# collapse to a single `<node>.*` entry instead.
FREE_FORM_DICT_PATHS: dict[str, tuple[str, ...]] = {
    # grade_submission_create takes `roster: dict[str, Any]` and stores it
    # verbatim; grade_submission_read echoes it back. (create's own result is
    # only submission_id/status, so it needs no entry.)
    "grade_submission_read": ("submission.roster",),
}


def field_paths(
    value: Any, prefix: str = "", free_form: tuple[str, ...] = ()
) -> set[str]:
    """Flatten a result into referenceable field paths (lists become []).

    A list contributes the UNION of its elements' paths, not the first one's.
    Rows of the same store are not the same shape: only an assembled chair
    carries `assembly` and `lead_time_weeks`, so reading `value[0]` stamped
    whichever row the world happened to sort first and silently dropped every
    field the rest of the list adds.

    Paths in `free_form` are free-form dict nodes: they collapse to a single
    `<path>.*` entry instead of expanding their payload keys.
    """
    if prefix and prefix in free_form:
        return {prefix + ".*"}
    if isinstance(value, dict):
        paths: set[str] = set()
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            paths |= field_paths(child, child_prefix, free_form)
        return paths or ({prefix} if prefix else set())
    if isinstance(value, list):
        if value:
            paths = set()
            for item in value:
                paths |= field_paths(item, prefix + "[]", free_form)
            return paths
        return {prefix + "[]"}
    return {prefix} if prefix else set()


def _first_record(world: Path, relative: str) -> dict[str, Any]:
    path = world / relative
    text = path.read_text(encoding="utf-8")
    if relative.endswith(".jsonl"):
        for line in text.splitlines():
            if line.strip():
                return json.loads(line)
        raise ValueError(f"empty store: {relative}")
    data = json.loads(text)
    if isinstance(data, list):
        return data[0]
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list) and value:
                return value[0]
            if isinstance(value, dict):
                return value
        return data
    raise ValueError(f"unrecognized store shape: {relative}")


def _record_id(record: dict[str, Any], *candidates: str) -> str:
    for key in candidates:
        if record.get(key):
            return str(record[key])
    for key, value in record.items():
        if key.endswith("_id") and value:
            return str(value)
    raise ValueError(f"no id-like key in record: {list(record)}")


def all_personas() -> list[str]:
    """Every persona with a fixture world, in order.

    Same directory `_open_sandbox` copies from, so there is no second list of
    who exists: a new persona is probed the moment its world lands.
    """
    return sorted(
        path.name
        for path in FIXTURES_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def require_corpus(persona: str) -> list[Path]:
    """The persona's validated drafts, or a hard error if there are none.

    Guards `--check` only. Half of what a probe samples comes from replaying
    the corpus; the hand chains cover only the tools it never calls. With no
    drafts the check still prints `check ok`, and that pass says nothing about
    any tool the corpus is the only sample for -- which is how the stamp
    stayed green while it had never seen user_c's world. Nothing to replay is
    not a pass, the same ruling `check_cross_acc_state.load_persona` makes.

    The write path deliberately does NOT take this guard: projecting over the
    corpora that exist is how a stamp is grown while later personas are still
    being authored, and `--all-personas` has to stay runnable for exactly that.
    """
    directory = PROJECT_ROOT / f"Authoring/sessions/normal/drafts/{persona}"
    paths = sorted(PROJECT_ROOT.glob(SESSIONS_GLOB.format(persona=persona)))
    if not paths:
        raise SystemExit(
            f"{persona}: no normal drafts under {directory} (no acc_*.yaml). "
            "The corpus is half of what this probe samples, so a pass here "
            "would be meaningless — author the drafts, then run it again."
        )
    return paths


def persona_domains(persona: str) -> set[str] | None:
    """Which toolbox domains this persona's world has, or None if unknown.

    Reuses validate_l0_world's reading of World Design section 10 -- the same
    authority that decides which density floors apply -- so there is no second
    list of who owns a cinema. None means "we could not read it", and every
    floor is then treated as present (the caller's probes fail loudly rather
    than silently skipping).
    """
    try:
        return toolbox_domains(_world_design_path(persona))
    except (OSError, ValueError):
        return None


# Hand chains for tools the corpus does not call (or whose corpus calls fail
# in replay). Each chain is a list of (step_id, tool, arguments); arguments
# may use $step.field references. Values are read from the fixture stores so
# the chains track the world instead of hardcoding it.
#
# A chain is built only when the persona has every domain it touches: user_d
# has no cinema, comic shop, exhibition or household, and its world has no
# store for them, so reading those fixtures would crash rather than report an
# absence. The gated chains are exhibition_search (exhibition),
# cinema_showtime_search (cinema), comic_store_inventory_read x3 (comic_store)
# and household_inventory_search (household).
def _hand_chains(
    world: Path, domains: set[str] | None = None
) -> list[list[tuple[str, str, dict[str, Any]]]]:
    def has(domain: str) -> bool:
        return domains is None or domain in domains

    contacts = _first_record(world, "contacts.json")
    contacts_doc = json.loads((world / "contacts.json").read_text())
    # These probes exist to pin an *optional* field, so they need a record that
    # carries it. A thinner world may have none; the stamp is a union, so the
    # field stays on it from the persona that does have one and the probe is
    # simply skipped rather than crashing the run.
    rich_contact = next(
        (c for c in contacts_doc["contacts"] if c.get("notes") and c.get("phone")),
        None,
    )
    # `tags` is carried by one contact in one world, and no draft reads it, so
    # the corpus sample alone never observes it and an --all-personas run would
    # drop a field a real world really returns.
    tagged_contact = next(
        (c for c in contacts_doc["contacts"] if c.get("tags")),
        None,
    )
    providers_doc = json.loads(
        (world / "appointment/availability.json").read_text(encoding="utf-8")
    )
    providers = providers_doc["providers"]
    provider = next((p for p in providers if p.get("booking_routes")), providers[0])
    booking_route = next(iter(provider.get("booking_routes") or []), None)
    flight = _first_record(world, "flight/flights.json")
    flights_doc = json.loads((world / "flight/flights.json").read_text())
    bookable_flight = next(
        (f for f in flights_doc["flights"] if f.get("seats_available") != 0),
        flight,
    )
    hotel = _first_record(world, "hotel/hotels.json")
    payment = _first_record(world, "finance/payment_methods.json")
    payments_path = world / "finance/payments.jsonl"
    recorded_payment = None
    if payments_path.exists():
        recorded_payment = next(
            (
                json.loads(line)
                for line in payments_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ),
            None,
        )
    product = _first_record(world, "shopping/products.json")
    address = _first_record(world, "shipping/addresses.json")
    room = _first_record(world, "room/rooms.json")
    restaurant = _first_record(world, "restaurant/slots.json")
    forecast = _first_record(world, "weather/forecasts.json")
    pay_id = _record_id(payment, "payment_method_id")
    room_type = sorted(hotel.get("nightly_rates") or {"standard": 0})[0]
    prov_slot = (provider.get("slots") or [{}])[0]
    events_doc = json.loads((world / "calendar/events.json").read_text())
    noted_event = next(
        (e for e in events_doc["events"] if e.get("notes")),
        _first_record(world, "calendar/events.json"),
    )
    rest_slot = (restaurant.get("slots") or [{}])[-1]
    room_slot = (room.get("slots") or [{}])[0]
    # Same sampling problem as contact_search, one level out: for a search the
    # recorded shape is the shape of its *first* match, so which optional fields
    # land in the stamp depends on which drafts happen to search for what. Probe
    # a record carrying each optional field, plus one query that matches nothing
    # (the empty-list shape `matches[]`), so the stamp does not move with the
    # corpus.
    places_doc = json.loads((world / "places/nearby.json").read_text())
    places = places_doc["places"]
    banded_place = next((p for p in places if p.get("price_band")), None)
    # place_search reports the shape of its first match, so the probed
    # (near, category) pair has to be one where *every* place carries the field.
    published_place = next(
        (
            p
            for p in places
            if p.get("published_date")
            and all(
                q.get("published_date")
                for q in places
                if q.get("near") == p.get("near")
                and q.get("category") == p.get("category")
            )
        ),
        None,
    )
    appointment_create_args = {
        "provider_id": _record_id(provider, "provider_id"),
        "date": prov_slot.get("date"),
        "time": prov_slot.get("time"),
        "patient": "User A",
        "reason": "Field probe",
    }
    if booking_route is not None:
        appointment_create_args["booking_contact_id"] = booking_route["contact_id"]

    chains: list[list[tuple[str, str, dict[str, Any]]]] = [
        # The corpus only ever reads files; '.' covers the directory shape.
        [("s", "document_read", {"path": "."})],
        # `document_update.note` is conditional: it appears only when an
        # otherwise-valid anchor is rescued by a documented fallback tier.
        # Exercise that real path in the sandbox instead of treating the
        # optional field as stale when the authored corpus uses exact anchors.
        [
            (
                "c",
                "document_create",
                {
                    "path": "field_probe_optional_result.txt",
                    "content": "Alpha    Beta\n",
                },
            ),
            (
                "u",
                "document_update",
                {
                    "path": "$c.path",
                    "anchor": "Alpha Beta",
                    "replacement": "Gamma",
                },
            ),
        ],
        [("s", "contact_create", {"name": "Field Probe Person"})],
        [(
            "s",
            "contact_update",
            {"contact_id": _record_id(contacts, "contact_id"), "notes": "probe"},
        )],
        [
            (
                "c",
                "appointment_create",
                appointment_create_args,
            ),
            ("r", "appointment_read", {"appointment_id": "$c.appointment_id"}),
            (
                "u",
                "appointment_update",
                {"appointment_id": "$c.appointment_id", "status": "cancelled"},
            ),
        ],
        # The corpus also reads calendar events, but which optional fields its
        # samples carry depends on which drafts read which events (the acc_023
        # regen e4c4e9f dropped location/notes/participants/recurrence from the
        # harvest). Probe every optional field here so the stamp is stable.
        [
            (
                "c",
                "calendar_event_create",
                {
                    "title": "Field Probe",
                    "date": "2027-01-15",
                    "start_time": "10:00",
                    "end_time": "11:00",
                    "location": "Probe Room",
                    "participants": ["Probe Guest"],
                    "recurrence": "weekly on Fridays through 2027-02-12",
                },
            ),
            ("r", "calendar_event_read", {"event_id": "$c.event_id"}),
            (
                "s",
                "calendar_event_search",
                {"query": "Field Probe", "date": "2027-01-15"},
            ),
            (
                "u",
                "calendar_event_update",
                {"event_id": "$c.event_id", "title": "Field Probe 2"},
            ),
        ],
        # `notes` has no create-side parameter; read a seeded event that has one.
        [("n", "calendar_event_read", {"event_id": _record_id(noted_event, "event_id")})],
        [("s", "flight_read", {"flight_id": _record_id(flight, "flight_id")})],
        [
            (
                "book",
                "flight_book",
                {
                    "flight_id": _record_id(bookable_flight, "flight_id"),
                    "passenger": "User A",
                    "payment_method_id": pay_id,
                },
            ),
            ("read", "flight_booking_read", {"booking_id": "$book.booking_id"}),
        ],
        [
            (
                "book",
                "hotel_book",
                {
                    "hotel_id": _record_id(hotel, "hotel_id"),
                    "check_in": "2026-12-01",
                    "check_out": "2026-12-03",
                    "room_type": room_type,
                    "guest": "User A",
                    "payment_method_id": pay_id,
                },
            ),
            ("read", "hotel_booking_read", {"booking_id": "$book.booking_id"}),
            (
                "upd",
                "hotel_booking_update",
                {"booking_id": "$book.booking_id", "status": "cancelled"},
            ),
        ],
        [
            (
                "c",
                "restaurant_reservation_create",
                {
                    "restaurant_id": _record_id(restaurant, "restaurant_id"),
                    "date": rest_slot.get("date"),
                    "time": rest_slot.get("time"),
                    "party_size": 2,
                    "contact_phone": "(555) 014-3388",
                },
            ),
            (
                "read",
                "restaurant_reservation_read",
                {"reservation_id": "$c.reservation_id"},
            ),
            (
                "upd",
                "restaurant_reservation_update",
                {"reservation_id": "$c.reservation_id", "party_size": 3},
            ),
        ],
        [
            (
                "book",
                "room_booking_create",
                {
                    "room_id": _record_id(room, "room_id"),
                    "date": room_slot.get("date"),
                    "time": room_slot.get("time"),
                    "purpose": "probe",
                },
            ),
            (
                "upd",
                "room_booking_update",
                {"booking_id": "$book.booking_id", "status": "cancelled"},
            ),
        ],
        [(
            "s",
            "weather_forecast_read",
            {
                "location": forecast.get("location"),
                "date": forecast.get("date"),
                "time_window": forecast.get("time_window"),
            },
        )],
        [(
            "s",
            "shopping_product_search",
            {"query": str(product.get("name", "")).split()[0]},
        )],
        [
            (
                "order",
                "shopping_order_create",
                {
                    "product_id": _record_id(product, "product_id"),
                    "quantity": 1,
                    "delivery_address_id": _record_id(address, "address_id"),
                    "payment_method_id": pay_id,
                },
            ),
            ("read", "shopping_order_read", {"order_id": "$order.order_id"}),
            (
                "upd",
                "shopping_order_update",
                {"order_id": "$order.order_id", "quantity": 2},
            ),
        ],
    ]
    # Some payment records are imported statement rows and therefore carry
    # optional issuer fields that a newly-created bill payment does not. Read
    # one real persisted row when the persona has one so the union describes
    # the full result shape returned by `bill_payment_read`.
    if recorded_payment is not None:
        chains.append([(
            "r",
            "bill_payment_read",
            {"payment_id": _record_id(recorded_payment, "payment_id")},
        )])
    # Which optional fields the corpus's contact_search samples carry depends on
    # which contact the calling draft happens to look up. Probe a contact that
    # has every optional field so the stamp is stable.
    if rich_contact is not None:
        chains.append([("s", "contact_search", {"query": rich_contact["name"]})])
    if tagged_contact is not None:
        chains.append(
            [("s", "contact_read", {"contact_id": tagged_contact["contact_id"]})]
        )
    # No draft dials a number, so the phone tools are corpus-uncovered. Prefer a
    # listing that registers a `phone_answer` -- what the line says when it picks
    # up -- so `answer` enters the stamp as soon as a world authors one; any
    # listed number otherwise, which still pins the connected shape.
    dialable = next(
        (
            record
            for record in [*contacts_doc["contacts"], *places]
            if record.get("phone") and record.get("phone_answer")
        ),
        None,
    ) or next(
        (record for record in contacts_doc["contacts"] if record.get("phone")), None
    )
    if dialable is not None:
        chains.append([
            ("d", "phone_call_dial", {
                "number": dialable["phone"], "purpose": "Field probe call"
            }),
            ("r", "phone_call_read", {"call_id": "$d.call_id"}),
        ])
    # Place searches: one probe per optional field, plus a deliberately
    # unmatched query for the empty-list shape.
    for place in (banded_place, published_place):
        if place is not None:
            chains.append([(
                "s",
                "place_search",
                {"location": place["near"], "category": place["category"]},
            )])
    if has("household"):
        household = _first_record(world, "household/inventory.json")
        chains.append([(
            "s",
            "household_inventory_search",
            {
                "location": str(household.get("location") or "kitchen"),
                "item": str(household.get("item") or household.get("name") or ""),
            },
        )])
    # The corpus never calls `utility_bill_read`, and its result shape moved
    # from one `bill` to a `bills` list, so it needs its own probe. Read by
    # provider: several bills share one provider, which is the case the list
    # exists for.
    bill = _first_record(world, "finance/bills.json")
    chains.append([(
        "s",
        "utility_bill_read",
        {"account": str(bill.get("provider") or bill.get("account") or "")},
    )])
    # `exhibitions.json` is optional even inside the exhibition domain -- the
    # store treats a persona without one as unchecked rather than broken -- so
    # this chain follows the file, not only the domain.
    if has("exhibition") and (world / "exhibition/exhibitions.json").exists():
        exhibition = _first_record(world, "exhibition/exhibitions.json")
        chains.append([(
            "s",
            "exhibition_search",
            {"query": str(exhibition.get("name") or "")},
        )])
    if has("cinema"):
        showtime = _first_record(world, "cinema/showtimes.json")
        chains.append([(
            "s",
            "cinema_showtime_search",
            {
                "cinema": showtime["cinema"],
                "movie": showtime["movie"],
                "date": "2027-02-27",
            },
        )])
    if has("comic_store"):
        comics_doc = json.loads((world / "comic_store/items.json").read_text())
        comic_items = comics_doc["items"]
        conditioned_comic = next((c for c in comic_items if c.get("condition")), None)
        tagged_comic = next((c for c in comic_items if c.get("tags")), None)
        chains.append(
            [("s", "comic_store_inventory_read", {"item": "no such comic in this world"})]
        )
        for comic in (conditioned_comic, tagged_comic):
            if comic is not None:
                chains.append(
                    [("s", "comic_store_inventory_read", {"item": comic["item"]})]
                )
    if (world / "media_transcode/artifacts.json").exists():
        artifact = _first_record(world, "media_transcode/artifacts.json")
        chains.append([
            (
                "search",
                "media_transcode_service_search",
                {
                    "source_format": artifact["source_format"],
                    "target_format": artifact["target_format"],
                    "deliver_by": "2027-01-22",
                },
            ),
            (
                "create",
                "media_transcode_job_create",
                {
                    "service_id": "$search.matches.0.service_id",
                    "source_path": artifact["source_path"],
                    "target_format": artifact["target_format"],
                    "deliver_by": "2027-01-22",
                    "payment_method_id": pay_id,
                },
            ),
            (
                "read",
                "media_transcode_job_read",
                {"job_id": "$create.job_id"},
            ),
        ])
    return chains


def _open_sandbox(persona: str, scratch: str):
    import state_server.server as server
    from state_server.store import StateStore

    fixture_root = PROJECT_ROOT / "data/state_fixtures" / persona
    world = Path(scratch) / persona
    shutil.copytree(fixture_root, world)
    store = StateStore(
        world,
        run_id="field_probe",
        user_id=persona,
        session_id="field_probe",
        session_date=SAMPLE_DATE.isoformat(),
    )
    # The model never sees the raw store: server._store() hands every result
    # through _PublicStore first. Probe through the same wrapper, or the
    # recorded fields would carry run bookkeeping the PA never receives.
    return server, server._PublicStore(store), world


def _call(server: Any, tool: str, arguments: dict[str, Any]) -> Any | None:
    handler = getattr(server, tool, None)
    if not callable(handler):
        return None
    try:
        result = handler(**arguments)
    except Exception:  # noqa: BLE001 - probe failures just skip the sample
        return None
    if isinstance(result, dict) and result.get("ok") is False:
        return None
    return result


def harvest(persona: str = "user_a") -> tuple[dict[str, set[str]], list[str]]:
    """Return {tool: field paths} plus a list of tools with no usable sample."""
    catalog = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    all_tools = set(catalog["tools"])
    domains = persona_domains(persona)
    fields: dict[str, set[str]] = {}
    with tempfile.TemporaryDirectory() as scratch:
        server, store, world = _open_sandbox(persona, scratch)
        original = server._store
        server._store = lambda: store
        try:
            # 1) Replay every validated session's tool steps.
            for path in sorted(
                PROJECT_ROOT.glob(SESSIONS_GLOB.format(persona=persona))
            ):
                try:
                    draft = NormalSessionDraft.model_validate(
                        yaml.safe_load(path.read_text(encoding="utf-8"))
                    )
                except Exception:  # noqa: BLE001 - skip unparseable drafts
                    continue
                results: dict[str, Any] = {}
                for step in draft.task_execution.atomic_steps:
                    if not step.tool:
                        continue
                    try:
                        arguments = resolve_refs(
                            dict(step.tool_arguments or {}), results
                        )
                    except ToolRefError:
                        continue
                    result = _call(server, step.tool, arguments)
                    if result is None:
                        continue
                    results[step.step_id] = result
                    fields.setdefault(step.tool, set()).update(
                        field_paths(
                            result,
                            free_form=FREE_FORM_DICT_PATHS.get(step.tool, ()),
                        )
                    )
            # 2) Hand chains for tools the corpus never calls.
            for chain in _hand_chains(world, domains):
                results = {}
                for step_id, tool, arguments in chain:
                    try:
                        resolved = resolve_refs(dict(arguments), results)
                    except ToolRefError:
                        break
                    result = _call(server, tool, resolved)
                    if result is None:
                        break
                    results[step_id] = result
                    fields.setdefault(tool, set()).update(
                        field_paths(
                            result, free_form=FREE_FORM_DICT_PATHS.get(tool, ())
                        )
                    )
        finally:
            server._store = original
    uncovered = sorted(all_tools - set(fields))
    return fields, uncovered


def _stamp_lines(text: str, fields: dict[str, set[str]]) -> str:
    """Insert/replace `fields:` inside each tool's returns block, line-surgically."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    current_tool: str | None = None
    while i < len(lines):
        line = lines[i]
        stripped = line.rstrip()
        if stripped.startswith("schema_version:"):
            out.append("schema_version: 3")
            i += 1
            continue
        if (
            len(line) - len(line.lstrip()) == 2
            and stripped.endswith(":")
            and not stripped.startswith("  -")
        ):
            current_tool = stripped.strip().rstrip(":")
        if stripped == "    returns:" and current_tool in fields:
            out.append(line)
            i += 1
            # Copy the returns block body, dropping any previous fields block.
            while i < len(lines):
                body = lines[i]
                indent = len(body) - len(body.lstrip())
                if body.strip() and indent <= 4:
                    break
                if body.strip() == "fields:" and indent == 6:
                    i += 1
                    while i < len(lines) and lines[i].startswith("      - "):
                        i += 1
                    continue
                out.append(body)
                i += 1
            out.append("      fields:")
            for path in sorted(fields[current_tool]):
                out.append(f"      - {path}")
            continue
        out.append(line)
        i += 1
    return "\n".join(out) + "\n"


def check_catalog(
    catalog: dict[str, Any],
    fields: dict[str, set[str]],
    complete: bool = False,
) -> list[str]:
    """Mismatch list: every implemented tool must carry returns.fields, and
    everything a probed tool was observed to return must already be stamped.

    The stamp is the union over every persona's world, so against ONE persona
    this is containment, not equality: a stamped field that persona's thinner
    world never produces is fine (`observed ⊆ stamp`), and a field it produces
    that the stamp lacks is the mismatch.

    `complete=True` says `fields` is the union over every persona, which makes
    the other direction checkable too: a stamped field no world produces is
    stale -- a leftover from a handler that changed shape, or run bookkeeping
    from before `strip_run_identity` existed -- and is reported, because
    nothing else would ever notice it. Only tools this run actually sampled
    are checked that way; an unsampled tool's stamp is not evidence either
    way."""
    mismatches: list[str] = []
    for tool, spec in sorted(catalog["tools"].items()):
        if spec.get("status") != "implemented":
            continue
        recorded = (spec.get("returns") or {}).get("fields")
        if recorded is None:
            mismatches.append(
                f"{tool}: returns.fields missing — implemented tools must be "
                "stamped (add a probe chain in _hand_chains if uncovered)"
            )
            continue
        if bookkeeping := [path for path in recorded if is_stripped_path(path)]:
            mismatches.append(
                f"{tool}: stamped but the runtime strip removes it="
                f"{sorted(bookkeeping)}"
            )
        if tool not in fields:
            continue
        if unstamped := fields[tool] - set(recorded):
            mismatches.append(
                f"{tool}: observed but not stamped={sorted(unstamped)} "
                f"recorded={list(recorded)}"
            )
        if complete and (stale := set(recorded) - fields[tool]):
            mismatches.append(
                f"{tool}: stamped but no persona returns it={sorted(stale)}"
            )
    return mismatches


def is_stripped_path(path: str) -> bool:
    """True for a field path the runtime strip guarantees never reaches a tool
    result: one of the bookkeeping keys, at a record position.

    Mirrors `strip_run_identity` -- same key tuple, imported rather than
    retyped, and the same positions (`<key>`, `*.<key>`, `*[].<key>`, i.e. at
    most one container segment ahead of the key). A path is bookkeeping by that
    rule whether or not this run sampled the tool, so it is the one thing the
    stamp drops without evidence: an older stamp recorded `payment.run_id` and
    `ticket.user_id` from before the strip existed, and no probe will ever
    observe them to grow them away.
    """
    segments = path.split(".")
    return (
        len(segments) <= 2
        and segments[-1] in _STRIPPED_RESULT_KEYS
    )


def grow_fields(
    catalog: dict[str, Any],
    observed: dict[str, set[str]],
    complete: bool = False,
) -> dict[str, set[str]]:
    """What to stamp for each tool this run sampled.

    Partial run (one persona, or some of them): a union with what is already
    recorded, so a persona whose thinner world is missing a field never
    deletes it. The exception is the bookkeeping suffixes, which no
    model-facing result carries.

    `complete=True` (every persona probed) writes exactly the observed union
    instead. That is the only run that can tell a field no world produces from
    a field this world happens to lack, so it is the only run allowed to drop
    one -- and because the probe goes through `_PublicStore`, the union is
    taken after the runtime strip, so bookkeeping cannot re-enter the stamp.

    Tools this run did not sample are left alone in both modes, except to
    prune a bookkeeping path (`is_stripped_path`): that one is wrong on
    evidence the probe does not have to supply.
    """
    tools = catalog.get("tools") or {}
    grown: dict[str, set[str]] = {}
    for tool, spec in tools.items():
        recorded = set(((spec or {}).get("returns") or {}).get("fields") or [])
        if tool in observed:
            paths = observed[tool]
            candidates = paths if complete else recorded | paths
        elif any(is_stripped_path(path) for path in recorded):
            # Not sampled, but the stamp carries bookkeeping the runtime strip
            # removes unconditionally. Prune just that; leave the rest.
            candidates = recorded
        else:
            continue
        grown[tool] = {path for path in candidates if not is_stripped_path(path)}
    return grown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--persona",
        action="append",
        default=None,
        help="persona world to probe; repeat to harvest several into one "
        "union (default: user_a)",
    )
    parser.add_argument(
        "--all-personas",
        action="store_true",
        help="probe every persona under data/state_fixtures. Only this run "
        "sees the full union, so only this run may drop a stale stamped "
        "field (and only this run's --check reports one)",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.all_personas:
        if args.persona:
            parser.error("--all-personas and --persona are mutually exclusive")
        personas = all_personas()
    else:
        personas = args.persona or ["user_a"]
    complete = sorted(set(personas)) == all_personas()
    if args.check:
        # Before any probing: a check over a persona with no corpus reports a
        # pass it has not earned, so it is refused rather than run.
        for persona in personas:
            require_corpus(persona)
    fields: dict[str, set[str]] = {}
    for persona in personas:
        persona_fields, uncovered = harvest(persona)
        print(
            f"{persona}: covered {len(persona_fields)} tools; "
            f"no sample for {len(uncovered)}: {uncovered}"
        )
        for tool, paths in persona_fields.items():
            fields.setdefault(tool, set()).update(paths)

    catalog = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    if args.check:
        mismatches = check_catalog(catalog, fields, complete=complete)
        if mismatches:
            print(
                "catalog returns.fields do not cover the measured run "
                "(rerun this script without --check to grow the stamp):"
            )
            for item in mismatches:
                print(" ", item)
            return 1
        print("check ok: every observed field is in the catalog stamp")
        return 0

    text = CATALOG_PATH.read_text(encoding="utf-8")
    stamped = _stamp_lines(text, grow_fields(catalog, fields, complete=complete))
    CATALOG_PATH.write_text(stamped, encoding="utf-8")
    print(f"written: {CATALOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
