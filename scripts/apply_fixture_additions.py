"""Write the `fixture_additions` an Outline declares into a persona's world.

A probe is measured over world objects. When the world holds none, the probe
contract carries the records to add, and this adds them -- add only, never a
rewrite or a delete of an existing record.

It is a standalone step rather than a stage inside `generate_outline.py`, which
retries a rejected batch and checkpoints partial state: an irreversible fixture
write inside that loop would mutate the world for a batch that is then
discarded. The order is `generate_outline.py` (shape only) ->
`apply_fixture_additions.py` -> `validate_l0_world.py` -> the draft validators.

Two things it deliberately does not do. It never touches `outline.yaml`: that
file's SHA-256 is the accepted-Outline fingerprint
`generate_event_corpus._require_accepted_outline` checks, so the minted id goes
into the sidecar manifest only, and `validate_l0_world` reads the ingredient's
record back from there. And it never writes provenance onto a record:
`StateStore.strip_run_identity` strips only the run keys and `_public_record`
only the capability markers, so an extra field would travel back to the model.

Usage:
    python scripts/apply_fixture_additions.py --persona user_a [--dry-run]
    python scripts/apply_fixture_additions.py --persona user_a --revert acc_042
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from scripts import validate_l0_world  # noqa: E402
from scripts.authoring_paths import PROJECT_ROOT  # noqa: E402
from scripts.authoring_paths import outline_path as outline_draft_path  # noqa: E402
from scripts.outline_schema import CompactOutline  # noqa: E402
from scripts.validate_l0_world import (  # noqa: E402
    MANIFEST_REL,
    SEEDED_STATUSES,
    arrival_stamp,
    check_record_formats,
    read_manifest,
)
from scripts.validate_normal_event import session_date_from_outline  # noqa: E402
from state_server.store import (  # noqa: E402
    ID_PREFIXES,
    IdScheme,
    fixture_record_rows,
    list_record_key,
    order_merchant,
)

ORDER_STORE = "shopping/order_store.json"

FIXTURE_ROOT = PROJECT_ROOT / "data" / "state_fixtures"

CANON_REL = "authoring/world_canon_L0.md"

#: Keys a record must carry for the store's own reads to project it -- read off
#: the record literal each store's writer in `state_server/store.py` appends,
#: minus the id it mints, minus the run-identity keys `strip_run_identity`
#: strips, and minus the keys that writer itself leaves conditional (a seeded
#: record is allowed to be as sparse as a run-written one). This is the half
#: `check_record_formats` cannot see: a record in another shape -- a
#: `message/threads.jsonl` row written as a thread object with `participants`
#: and a nested `messages` list -- is well-formed field by field and still dead
#: for `message_search` and `message_read`, which project the flat row only.
REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "calendar/events.json": ("title", "date", "scope", "status", "created_date"),
    "contacts.json": ("name",),
    "email/inbox.jsonl": ("from", "to", "date", "subject", "body"),
    "email/drafts.jsonl": ("to", "subject", "body"),
    "email/sent.jsonl": ("to", "subject", "body"),
    "message/threads.jsonl": ("with", "direction", "body", "date"),
    "appointment/appointments.jsonl": (
        "provider_id", "provider_name", "location", "date", "time", "status",
    ),
    "restaurant/reservations.jsonl": (
        "restaurant_id", "restaurant_name", "date", "time", "party_size", "status",
    ),
    "room/bookings.jsonl": (
        "room_id", "room_name", "date", "time", "end_time", "purpose", "status",
    ),
    "hotel/bookings.jsonl": (
        "hotel_id", "hotel_name", "check_in", "check_out", "guest", "status",
    ),
    "flight/bookings.jsonl": (
        "flight_id", "carrier", "origin", "destination", "date", "depart_time",
        "passenger", "status",
    ),
    "reimbursement/submissions.jsonl": ("purpose", "amount", "status"),
    "conference_registration/registrations.jsonl": (
        "conference", "fee", "attendee", "status",
    ),
    "grade_submission/submissions.jsonl": ("course", "term", "roster", "status"),
    "finance/payments.jsonl": ("amount", "method_id", "date"),
    "cinema/tickets.jsonl": ("cinema", "movie", "date", "time", "quantity"),
    "exhibition/tickets.jsonl": ("venue", "exhibit", "date", "quantity"),
    ORDER_STORE: (
        "product_id", "product_name", "quantity", "unit_price", "status",
        "payment_method_id",
    ),
}

#: Text fields `validate_l0_world` runs its weekday check over, per store -- the
#: `check_weekdays` call sites, restricted to the stores an addition can write.
WEEKDAY_TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "email/inbox.jsonl": ("subject", "body"),
    "message/threads.jsonl": ("body",),
    "calendar/events.json": ("title", "notes"),
}


def canon_empty_stores(root: Path) -> set[str]:
    """Stores this persona's canon keeps empty, read off `world_canon_L0.md`.

    The must-NOT section is where the world's author records that a store holds
    nothing because every record in it is a session outcome. Nothing read it
    until now, so an addition could seed the one store the canon promises is
    bare. A store path on a line of that section that says "empty" is a store
    that stays empty -- no exemption field, and a canon that means to allow a
    seed says so by not calling the store empty.
    """
    path = root / CANON_REL
    if not path.exists():
        return set()
    empty: set[str] = set()
    in_section = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_section = "must-NOT" in line
            continue
        if not in_section or "empty" not in line.casefold():
            continue
        empty.update(store for store in ID_PREFIXES if store in line)
    return empty


def _shape_errors(
    root: Path, store: str, record: dict[str, Any], source: str
) -> list[str]:
    """The store-shape half: required keys, a flat row, and the canon's empties."""
    found: list[str] = []
    if store in canon_empty_stores(root):
        found.append(
            f"{source}: the canon's must-NOT list keeps {store} empty; a probe "
            "measured over a record seeded there contradicts the world"
        )
    missing = [key for key in REQUIRED_KEYS.get(store, ()) if record.get(key) in (None, "")]
    if missing:
        found.append(
            f"{source}: {store} records carry {sorted(missing)}; without them the "
            "store's own reads cannot project this record"
        )
    nested = sorted(
        key
        for key, value in record.items()
        if isinstance(value, list) and any(isinstance(item, dict) for item in value)
    )
    if nested:
        found.append(
            f"{source}: {store} holds one flat record per line, not a container; "
            f"{nested} nests records inside this one, which every read skips"
        )
    return found


def _catalog_ids(root: Path, store: str, key: str, id_field: str) -> set[Any]:
    """The ids a world catalog holds, for a record that must point into it."""
    document = validate_l0_world.load_json(root / store) or {}
    return {record.get(id_field) for record in document.get(key, [])}


def _order_errors(root: Path, record: dict[str, Any], source: str) -> list[str]:
    """The three order checks `validate_l0_world` makes after the record lands.

    Its fourth, a `product_id` missing from `products.json`, is a warning there
    and stays one here.
    """
    found: list[str] = []
    method = record.get("payment_method_id")
    if method is not None:
        methods = _catalog_ids(
            root, "finance/payment_methods.json", "payment_methods", "method_id"
        )
        if method not in methods:
            found.append(
                f"{source}: unknown payment method {method!r}; "
                f"finance/payment_methods.json holds {sorted(map(str, methods))}"
            )
    tracking = record.get("tracking_id")
    if tracking:
        known = _catalog_ids(root, "shipping/tracking.json", "packages", "tracking_id")
        if tracking not in known:
            found.append(
                f"{source}: tracking {tracking!r} is missing from shipping/tracking.json"
            )
    unit, quantity = record.get("unit_price"), record.get("quantity")
    tax, total = record.get("tax"), record.get("total")
    if None not in (unit, quantity, tax, total):
        expected = round(float(unit) * int(quantity) + float(tax), 2)
        if abs(expected - float(total)) > 0.005:
            found.append(f"{source}: unit*qty+tax={expected} != total {total}")
    return found


def _world_errors(
    root: Path, store: str, record: dict[str, Any], source: str
) -> list[str]:
    """What `validate_l0_world` would say about this record's *values*.

    `REQUIRED_KEYS` says a field is there; this says the value is one the world
    can resolve. Both halves have to be here, or an addition passes
    `validate_additions` and fails `validate_l0_world` minutes later -- which is
    how an order with no `payment_method_id` reached user_d's world.
    """
    mark = len(validate_l0_world.errors)
    for field in WEEKDAY_TEXT_FIELDS.get(store, ()):
        validate_l0_world.check_weekdays(str(record.get(field) or ""), source)
    found = validate_l0_world.errors[mark:]
    del validate_l0_world.errors[mark:]
    # A field that is absent is `REQUIRED_KEYS`' to report, so every value check
    # here runs only on a value that is there -- one missing field, one error.
    direction = record.get("direction")
    if store == "message/threads.jsonl" and direction is not None:
        if direction not in ("incoming", "outgoing"):
            found.append(
                f"{source}: direction={direction!r} is neither 'incoming' nor "
                "'outgoing'"
            )
    if store == ORDER_STORE:
        found.extend(_order_errors(root, record, source))
    return found


@dataclass(frozen=True)
class PlannedAddition:
    """One validated record, waiting for its id."""

    acc_num: int
    ref: str
    store: str
    record: dict[str, Any]


def _load_outline(path: Path) -> CompactOutline:
    return CompactOutline.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _record_errors(store: str, record: dict[str, Any], source: str) -> list[str]:
    """The same checks a hand-written fixture record faces.

    `check_record_formats` reports through `validate_l0_world`'s module-global
    `errors` list, so the call is bracketed: take what it appended and put the
    list back the way it was.
    """
    mark = len(validate_l0_world.errors)
    check_record_formats(record, source)
    found = validate_l0_world.errors[mark:]
    del validate_l0_world.errors[mark:]
    allowed = SEEDED_STATUSES.get(store)
    status = record.get("status")
    if allowed and status is not None and status not in allowed:
        found.append(
            f"{source}: status={status!r} is not one of: " + ", ".join(sorted(allowed))
        )
    return found


def _overlay_reserved_ids(persona: str, store: str) -> set[str]:
    """Record ids this persona's probe overlays already spoke for in `store`.

    S0's own highest id is not the whole picture. A probe's `fixture/` is a
    second world root laid over S0 at run time
    (`state_server.store.apply_fixture_records`), and a row whose id S0 holds
    under a *different* record is refused outright (`_record_already_there`) --
    so an id S0 has not reached yet can already be taken, and minting it makes
    that probe unrunnable. The overlays are enumerated the way
    `extract_self_view.probe_overlay_documents` enumerates their document half
    (every `*/fixture` under the persona's probe drafts) and the rows are read
    with the runtime's own reader, so there is one source for both.
    """
    root = PROJECT_ROOT / "Authoring/probe/drafts" / persona
    return {
        str(row.get("record_id"))
        for overlay in sorted(root.glob("*/fixture"))
        for row in fixture_record_rows(overlay)
        if str(row.get("store")) == store
    }


def _next_id(
    records: list[dict[str, Any]],
    id_field: str,
    scheme: IdScheme,
    code: str | None = None,
    reserved: set[str] | None = None,
) -> str:
    """One past the highest number this store already uses for the scheme's code,
    skipping any id `reserved` says is spoken for.

    Not `StateStore._next_jsonl_index`: that reads a jsonl file, and half the
    stores an ingredient lives in are JSON documents. `code` is the persona's
    own code where the store is not the one choosing it (an order carries its
    merchant's code).
    """
    pattern = scheme.number_re(code)
    highest = 0
    for record in records:
        match = pattern.match(str(record.get(id_field, "")))
        if match:
            highest = max(highest, int(match.group(1)))
    number = highest + 1
    while scheme.mint(number, code) in (reserved or set()):
        number += 1
    return scheme.mint(number, code)


def _jsonl_lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _plan(
    root: Path, outline: CompactOutline, manifest: dict[tuple[int, str], dict]
) -> tuple[list[PlannedAddition], list[str], list[str]]:
    """`(planned, skipped, errors)` -- every addition validated before anything is written."""
    planned: list[PlannedAddition] = []
    skipped: list[str] = []
    errors: list[str] = []
    for entry in outline.sessions:
        additions = entry.probe.fixture_additions or []
        if not additions:
            continue
        acc = entry.acc_num
        try:
            session_date = session_date_from_outline(outline, acc).isoformat()
        except (KeyError, ValueError) as exc:
            errors.append(f"acc_{acc:03d}: no frozen session date ({exc})")
            continue
        for addition in additions:
            label = f"acc_{acc:03d}.probe.fixture_additions[{addition.ref}]"
            applied = manifest.get((acc, addition.ref))
            if applied is not None and not applied.get("reverted"):
                skipped.append(
                    f"{label}: already applied as {applied['record_id']} in "
                    f"{applied['store']}"
                )
                continue
            if addition.store not in ID_PREFIXES:
                errors.append(
                    f"{label}: fixture_addition_unknown_store {addition.store!r} mints "
                    "no ids; the patcher adds records to the stores in "
                    "state_server.store.ID_PREFIXES, and a new store or a new id "
                    "family is the fixture-builder skill's design phase"
                )
                continue
            if not (root / addition.store).exists():
                errors.append(
                    f"{label}: fixture_addition_unknown_store no {addition.store} under "
                    f"{root}; the patcher does not create stores"
                )
                continue
            record = dict(addition.record)
            if addition.visible_from is not None:
                record["visible_from"] = addition.visible_from
            found = (
                _record_errors(addition.store, record, label)
                + _shape_errors(root, addition.store, record, label)
                + _world_errors(root, addition.store, record, label)
            )
            if found:
                errors.extend(
                    f"{message} (fixture_addition_invalid_record)" for message in found
                )
                continue
            stamp = arrival_stamp(addition.store, record)
            if stamp is not None and stamp > session_date:
                errors.append(
                    f"{label}: fixture_addition_not_visible the record arrives {stamp} "
                    f"and acc_{acc:03d} runs {session_date}; the store would hide it "
                    "from every read the probe makes"
                )
                continue
            planned.append(PlannedAddition(acc, addition.ref, addition.store, record))
    return planned, skipped, errors


def validate_additions(
    root: Path, outline: dict[str, Any] | CompactOutline, acc_nums: list[int] | None = None
) -> list[str]:
    """Every `fixture_additions` error the patcher would report, writing nothing.

    The one entry point both the CLI's `--dry-run` and the callers that must
    reject a malformed addition *before* it lands share: `generate_outline.py`
    over a batch it is about to accept, and `validate_outline.py` over an
    Outline already on disk. It is `_plan`'s own error list, so a rule cannot be
    stated twice and drift -- a rule added here is enforced in all three places.
    """
    if not isinstance(outline, CompactOutline):
        try:
            outline = CompactOutline.model_validate(outline)
        except Exception:  # noqa: BLE001 - the Outline validator owns the diagnosis
            return []
    _, _, errors = _plan(root, outline, read_manifest(root))
    if acc_nums is None:
        return errors
    wanted = {f"acc_{acc:03d}" for acc in acc_nums}
    return [error for error in errors if any(acc in error for acc in wanted)]


def _write_addition(
    root: Path, item: PlannedAddition
) -> tuple[str, str, dict[str, Any]]:
    """Mint the id, add the record, return `(id_field, record_id, record)`."""
    id_field, scheme = ID_PREFIXES[item.store]
    path = root / item.store
    record = dict(item.record)
    reserved = _overlay_reserved_ids(root.name, item.store)
    if path.suffix == ".jsonl":
        existing = [json.loads(line) for line in _jsonl_lines(path)]
        record[id_field] = _next_id(existing, id_field, scheme, reserved=reserved)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        document = json.loads(path.read_text(encoding="utf-8"))
        key = list_record_key(document, id_field)
        code = order_merchant(document)[1] if item.store == ORDER_STORE else None
        record[id_field] = _next_id(document[key], id_field, scheme, code, reserved)
        document[key].append(record)
        # The store's own write for a JSON document (`StateStore` calendar,
        # contacts, orders, bills), so a patched file and a run-written file
        # come out in one shape.
        path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return id_field, str(record[id_field]), record


def _remove_record(root: Path, store: str, id_field: str, record_id: str) -> bool:
    path = root / store
    if not path.exists():
        return False
    if path.suffix == ".jsonl":
        lines = _jsonl_lines(path)
        kept = [line for line in lines if json.loads(line).get(id_field) != record_id]
        if len(kept) == len(lines):
            return False
        path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        return True
    document = json.loads(path.read_text(encoding="utf-8"))
    key = list_record_key(document, id_field)
    kept = [record for record in document[key] if record.get(id_field) != record_id]
    if len(kept) == len(document[key]):
        return False
    document[key] = kept
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return True


def _append_manifest(path: Path, line: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def apply_additions(
    root: Path, outline: CompactOutline, outline_path: Path, *, dry_run: bool
) -> int:
    manifest_path = root / MANIFEST_REL
    manifest = read_manifest(root)
    planned, skipped, errors = _plan(root, outline, manifest)

    for message in skipped:
        print(f"  skip   {message}")
    for message in errors:
        print(f"  ERROR  {message}")
    if errors:
        print(f"{len(errors)} error(s); nothing written.")
        return 1
    if not planned:
        print("Nothing to add.")
        return 0
    if dry_run:
        for item in planned:
            print(
                f"  would  acc_{item.acc_num:03d}/{item.ref} -> {item.store} "
                f"({ID_PREFIXES[item.store][0]} minted at write time)"
            )
        print(f"{len(planned)} addition(s) validated; --dry-run wrote nothing.")
        return 0

    outline_sha = hashlib.sha256(outline_path.read_bytes()).hexdigest()
    applied_at = datetime.now(timezone.utc).isoformat()
    for item in planned:
        id_field, record_id, record = _write_addition(root, item)
        _append_manifest(
            manifest_path,
            {
                "acc_num": item.acc_num,
                "ref": item.ref,
                "store": item.store,
                "id_field": id_field,
                "record_id": record_id,
                "visible_from": record.get("visible_from"),
                "outline_sha256": outline_sha,
                "applied_at": applied_at,
                "record": record,
            },
        )
        print(f"  add    acc_{item.acc_num:03d}/{item.ref} -> {item.store} {record_id}")
    print(f"{len(planned)} record(s) added; manifest {manifest_path}.")
    return 0


def revert_additions(root: Path, acc_num: int, *, dry_run: bool) -> int:
    manifest_path = root / MANIFEST_REL
    live = [
        line
        for (acc, _ref), line in sorted(read_manifest(root).items())
        if acc == acc_num and not line.get("reverted")
    ]
    if not live:
        print(f"acc_{acc_num:03d}: nothing applied to revert.")
        return 0
    if dry_run:
        for line in live:
            print(f"  would  remove {line['record_id']} from {line['store']}")
        print(f"{len(live)} record(s) matched; --dry-run wrote nothing.")
        return 0
    applied_at = datetime.now(timezone.utc).isoformat()
    for line in live:
        removed = _remove_record(
            root, str(line["store"]), str(line["id_field"]), str(line["record_id"])
        )
        _append_manifest(
            manifest_path,
            {
                "acc_num": acc_num,
                "ref": line["ref"],
                "store": line["store"],
                "id_field": line["id_field"],
                "record_id": line["record_id"],
                "reverted": True,
                "applied_at": applied_at,
            },
        )
        state = "removed" if removed else "already absent"
        print(f"  revert acc_{acc_num:03d}/{line['ref']} {line['record_id']} ({state})")
    print(f"{len(live)} record(s) reverted; manifest {manifest_path}.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", required=True, help="e.g. user_a")
    parser.add_argument(
        "--outline",
        type=Path,
        default=None,
        help="default: Authoring/outline/drafts/<persona>/outline.yaml",
    )
    parser.add_argument(
        "--revert",
        default=None,
        metavar="acc_NNN",
        help="remove the records one session added and append revert lines",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = FIXTURE_ROOT / args.persona
    if not root.is_dir():
        raise SystemExit(f"no fixture root at {root}")

    if args.revert is not None:
        acc_num = int(str(args.revert).removeprefix("acc_"))
        raise SystemExit(revert_additions(root, acc_num, dry_run=args.dry_run))

    outline_path = args.outline or outline_draft_path(args.persona)
    if not outline_path.exists():
        raise SystemExit(f"no Outline at {outline_path}")
    raise SystemExit(
        apply_additions(
            root, _load_outline(outline_path), outline_path, dry_run=args.dry_run
        )
    )


if __name__ == "__main__":
    main()
