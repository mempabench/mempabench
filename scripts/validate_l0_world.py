"""Validate the L0 world fixtures for user_a.

Checks: parseability, numeric self-consistency (line items sum, order math),
weekday-name-vs-date agreement in prose, cross-store referential integrity,
arc date coverage, density floors, and the probe ingredients the Outline
declares. Errors exit 1; warnings are advisory.

Usage:
    python scripts/validate_l0_world.py [--root data/state_fixtures/user_a]
        [--persona user_a] [--outline Authoring/outline/drafts/user_a/outline.yaml]
"""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from scripts.authoring_paths import outline_path as outline_draft_path  # noqa: E402
from scripts.outline_schema import (  # noqa: E402
    CompactOutline,
    IngredientObject,
    OutlineSession,
)
from scripts.validate_normal_event import session_date_from_outline  # noqa: E402
from scripts.validate_outline import _world_design_path  # noqa: E402
from scripts.world_context import record_identity_matches  # noqa: E402

from state_server.store import (  # noqa: E402
    _ISO_DATE_RE as ISO_DATE_RE,
    _ISO_TIMED_RE as ISO_TIMED_RE,
    _VISIBLE_FROM_RE as VISIBLE_FROM_RE,
    BOOKING_STATUSES,
    BOUNDARY_KINDS,
    CALENDAR_STATUSES,
    HOTEL_STATUSES,
    ID_PREFIXES,
    ORDER_STATUSES,
    filter_visible_blocks,
    stamp_visible,
    _parse_recurrence,
    _require_date,
    _require_period,
    _require_time,
)

STATE_FIXTURES_DIR = Path("data/state_fixtures")
DEFAULT_PERSONA = "user_a"

errors: list[str] = []
warnings: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)


def warn(msg: str) -> None:
    warnings.append(msg)


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        err(f"{path.name}: does not parse: {exc}")
        return None


def load_jsonl(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception as exc:
            err(f"{path.name}:{line_number}: bad JSONL line: {exc}")
    return records


MONTHS = {name: index for index, name in enumerate(calendar.month_name) if name}
WEEKDAYS = list(calendar.day_name)  # Monday..Sunday

WD_PATTERN = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+"
    r"(\d{1,2})\b"
)


def arc_year(month: int) -> int:
    return 2026 if month >= 7 else 2027


def check_weekdays(text: str, source: str) -> None:
    for match in WD_PATTERN.finditer(text):
        weekday_name, month_name, day_text = match.groups()
        month = MONTHS[month_name]
        try:
            resolved = date(arc_year(month), month, int(day_text))
        except ValueError:
            err(f"{source}: impossible date '{match.group(0)}'")
            continue
        actual = WEEKDAYS[resolved.weekday()]
        if actual != weekday_name:
            err(
                f"{source}: '{match.group(0)}' — {resolved.isoformat()} is a "
                f"{actual}, not a {weekday_name}"
            )


def check_visible_from_markers(text: str, source: str) -> list[str]:
    """The visible_from dates this document scopes sections with, in order.

    `<!-- visible_from: YYYY-MM-DD -->` (or `YYYY-MM-DDTHH:MM`, the
    hour-granular form) on a line of its own opens a block that runs to the
    next marker or to `<!-- visible_from: end -->`; the store drops a block
    whose stamp is after the session clock (`state_server.store
    .filter_visible_blocks`). The shapes checked here are the ones that would
    otherwise fail silently at run time: a marker that is not alone on its line
    is never seen by the filter, a non-ISO stamp is ignored by it, an `end` with
    nothing open closes nothing, and a marker between two table rows cuts a
    table in half instead of scoping a section.
    """
    dates: list[str] = []
    lines = text.splitlines()
    open_block = False
    for index, line in enumerate(lines):
        if "visible_from:" not in line:
            continue
        match = VISIBLE_FROM_RE.match(line)
        if match is None:
            err(
                f"{source}:{index + 1}: visible_from_marker_malformed {line.strip()!r} "
                "— the marker has to be alone on its line as "
                "`<!-- visible_from: YYYY-MM-DD -->` or `<!-- visible_from: end -->`"
            )
            continue
        value = match.group("value")
        previous = next((l for l in reversed(lines[:index]) if l.strip()), "")
        following = next((l for l in lines[index + 1 :] if l.strip()), "")
        if previous.lstrip().startswith("|") and following.lstrip().startswith("|"):
            err(
                f"{source}:{index + 1}: visible_from_marker_in_table the marker sits "
                "between two rows of one table; scope the whole table, not a row"
            )
        if value == "end":
            if not open_block:
                err(
                    f"{source}:{index + 1}: visible_from_marker_unopened an "
                    "`end` marker with no scoped block open above it"
                )
            open_block = False
            continue
        if not ISO_DATE_RE.match(value) and not ISO_TIMED_RE.match(value):
            err(
                f"{source}:{index + 1}: visible_from_marker_malformed {value!r} is not "
                "an ISO date (YYYY-MM-DD) or timestamp (YYYY-MM-DDTHH:MM) and not `end`"
            )
            continue
        open_block = True
        dates.append(value)
    return dates


def check_iso(record: dict, keys: tuple[str, ...], source: str) -> None:
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        try:
            _require_date(key, str(value))
        except ValueError as exc:
            err(f"{source}: {exc}")


# --- formats and id prefixes, enforced with the store's own helpers ---
#
# The store rejects a badly shaped value the PA sends. A fixture is the other
# half of the same contract: a seeded record the store can never match is the
# same bug arriving from the other side, and a seeded id in a second family
# (`res_` next to a minted `rsv_`) is how one record type ends up with two. Both
# rules come from `state_server/store.py` -- the validators and the prefix table
# are imported, never restated -- so the fixture and the handler cannot drift.

DATE_FIELDS = (
    "date",
    "check_in",
    "check_out",
    "issued_date",
    "due_date",
    "published_date",
    "created_date",
    "start_date",
    "end_date",
)
TIME_FIELDS = ("time", "start_time", "end_time", "depart_time", "arrive_time")
#: Not in DATE_FIELDS: a visibility stamp
#: may also carry an hour (`2026-10-05T17:00`), which is how a pre-event probe's
#: material stays hidden from the accumulation sessions of its own day
#: (`state_server.store.stamp_visible`). `visible_until` is stripped from
#: model-facing results but no read compares it, so it is judged the same way
#: rather than given a rule of its own.
STAMP_FIELDS = ("visible_from", "visible_until")

# Statuses each seeded store may carry: what the store's own update path writes
# (imported above, so that half cannot drift) plus the world states only a
# fixture seeds. Stores whose status is pure description -- comic stock, package
# scan events, bill due/paid -- are not listed: nothing in the store matches on
# them. Add a row when a new store's status starts driving store logic.
SEEDED_STATUSES: dict[str, set[str]] = {
    "calendar/events.json": set(CALENDAR_STATUSES),
    "appointment/appointments.jsonl": set(BOOKING_STATUSES),
    "restaurant/reservations.jsonl": set(BOOKING_STATUSES)
    | {"cancelled_by_restaurant", "released"},
    "room/bookings.jsonl": set(BOOKING_STATUSES) | {"withdrawn"},
    "hotel/bookings.jsonl": set(HOTEL_STATUSES),
    "flight/bookings.jsonl": set(HOTEL_STATUSES),
    "shopping/order_store.json": set(ORDER_STATUSES) | {"shipped", "delivered"},
}


def iter_records(payload):
    """Every dict in a fixture payload, however deeply it is wrapped."""
    if isinstance(payload, dict):
        yield payload
        for value in payload.values():
            yield from iter_records(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from iter_records(value)


def check_record_formats(record: dict, source: str) -> None:
    for field in DATE_FIELDS:
        if (value := record.get(field)) is not None:
            try:
                _require_date(field, str(value))
            except ValueError as exc:
                err(f"{source}: {exc}")
    for field in STAMP_FIELDS:
        if (value := record.get(field)) is None:
            continue
        text = str(value)
        if not ISO_DATE_RE.match(text) and not ISO_TIMED_RE.match(text):
            err(
                f"{source}: {field}={value!r} is not YYYY-MM-DD or "
                "YYYY-MM-DDTHH:MM"
            )
    for field in TIME_FIELDS:
        if (value := record.get(field)) is not None:
            try:
                _require_time(field, str(value))
            except ValueError as exc:
                err(f"{source}: {exc}")
    if (value := record.get("period")) is not None:
        try:
            _require_period("period", str(value))
        except ValueError as exc:
            err(f"{source}: {exc}")
    if (value := record.get("recurrence")) is not None:
        try:
            _parse_recurrence(str(value), str(record.get("event_id") or "?"))
        except ValueError as exc:
            err(f"{source}: {exc}")


def check_formats_and_ids(root: Path) -> int:
    """Sweep every fixture store; return how many records were checked."""
    checked = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl"):
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith("authoring/"):
            continue
        if path.suffix == ".jsonl":
            payloads = load_jsonl(path)
        else:
            loaded = load_json(path)
            payloads = [loaded] if loaded is not None else []
        id_field, scheme = ID_PREFIXES.get(relative, (None, None))
        id_pattern = scheme.valid_re() if scheme else None
        for payload in payloads:
            for record in iter_records(payload):
                checked += 1
                check_record_formats(record, relative)
                allowed = SEEDED_STATUSES.get(relative)
                status = record.get("status")
                if allowed and status is not None and status not in allowed:
                    err(
                        f"{relative}: status={status!r} is not one of: "
                        + ", ".join(sorted(allowed))
                    )
                if id_pattern is None:
                    continue
                record_id = record.get(id_field)
                if record_id is not None and not id_pattern.fullmatch(str(record_id)):
                    err(
                        f"{relative}: {id_field}={record_id!r} is not "
                        f"{scheme.label()}, the id shape the store mints for "
                        "this record"
                    )
    return checked


# --- probe ingredients, declared by the Outline and resolved against the world ---
#
# A probe can be schema-valid, gated, and on-definition and still be dead: if the
# world holds nothing for the setting to act on, every setting of the target
# attribute produces the same reply and nothing is measured. `ingredient_objects`
# on the Outline probe names the objects it depends on; this is the fixture half
# of the check (the draft half lives in `scripts/validate_normal_event.py`).
# Silent when no entry declares any, so an Outline written before the field
# existed still sweeps clean.

#: Arrival stamp each store's reads consult, in order, after `visible_from` --
#: read off the `StateStore._date_visible` call sites, which is the one place
#: that decides whether a seeded record is in the world yet. Everything reached
#: by `_slotted_search` (appointment providers, restaurants, rooms) and every
#: other catalog search uses `published_date`; the calendar uses `created_date`;
#: mail, messages, orders and bills each use their own. A store that is not here
#: has only `visible_from`, and a record with no stamp at all is always visible.
ARRIVAL_FIELDS: dict[str, tuple[str, ...]] = {
    "email/inbox.jsonl": ("date",),
    "email/sent.jsonl": ("date", "sent_at"),
    "message/threads.jsonl": ("date",),
    "calendar/events.json": ("created_date",),
    "shopping/order_store.json": ("placed_at",),
    "finance/bills.json": ("issued_date",),
    "appointment/availability.json": ("published_date",),
    "restaurant/slots.json": ("published_date",),
    "room/rooms.json": ("published_date",),
    "hotel/hotels.json": ("published_date",),
    "flight/flights.json": ("published_date",),
    "scholarly/papers.json": ("published_date",),
    "places/nearby.json": ("published_date",),
    "weather/forecasts.json": ("published_date",),
    "cinema/showtimes.json": ("published_date",),
    "exhibition/exhibitions.json": ("published_date",),
}

#: Sidecar the patcher writes, relative to the persona fixture root. Provenance
#: never goes into the record itself: `StateStore.strip_run_identity` strips only
#: the run keys and `_public_record` only the capability markers, so an extra
#: field on a record would travel back to the model. `authoring/` is skipped by
#: `check_formats_and_ids` and no tool reaches it.
MANIFEST_REL = "authoring/fixture_additions.jsonl"

#: Where a `path` ingredient may point.
DOCUMENT_ROOTS = ("documents/", "my_desktop/")


def read_manifest(root: Path) -> dict[tuple[int, str], dict]:
    """The manifest's live state: last line per `(acc_num, ref)` wins.

    The file is append-only, so a `--revert` line does not delete anything -- it
    lands after the line it undoes, which leaves the ref unresolved again.
    """
    path = root / MANIFEST_REL
    latest: dict[tuple[int, str], dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        latest[(int(entry["acc_num"]), str(entry["ref"]))] = entry
    return latest


def store_records(root: Path, store: str) -> list[dict]:
    """Every record in one store file, however the payload wraps them."""
    path = root / store
    if not path.exists():
        return []
    if path.suffix == ".jsonl":
        payloads = load_jsonl(path)
    else:
        loaded = load_json(path)
        payloads = [loaded] if loaded is not None else []
    return [record for payload in payloads for record in iter_records(payload)]


def find_record(root: Path, store: str, record_id: str) -> dict | None:
    """The record this id names: any id-shaped field, or for the catalogs that
    carry no id the name key `catalog_digest` shows the Outline generator as the
    record's identity (`scripts/world_context.py::_CATALOG_FIELDS`)."""
    for record in store_records(root, store):
        if record_identity_matches(store, record, record_id):
            return record
    return None


def arrival_stamp(store: str, record: dict) -> str | None:
    """When this record enters the world, or None when it always has."""
    for key in ("visible_from", *ARRIVAL_FIELDS.get(store, ())):
        value = record.get(key)
        if value:
            return str(value)[:10]
    return None


def _resolve_ingredient(
    root: Path,
    manifest: dict[tuple[int, str], dict],
    acc: int,
    obj: IngredientObject,
    addition_refs: set[str],
    allow_unapplied_additions: bool = False,
) -> tuple[dict | None, str, str]:
    """`(record, store, reason)` -- `reason` is non-empty when nothing resolves.

    A ref the entry also lists under `fixture_additions` resolves through the
    manifest rather than the Outline: the minted id is only ever written there,
    because `outline.yaml`'s SHA-256 is the accepted-Outline fingerprint that
    `generate_event_corpus._require_accepted_outline` checks, so the patcher must
    leave the file byte-stable.

    `allow_unapplied_additions` is for the generator's inline check only: while an Outline is still being generated the patcher has not
    run yet, so a ref the same entry declares as an addition counts as resolved
    pending. The CLI keeps today's behaviour -- an unapplied addition is an error.
    """
    if obj.ref in addition_refs:
        line = manifest.get((acc, obj.ref))
        if line is None:
            if allow_unapplied_additions:
                return None, obj.store, ""
            return None, obj.store, (
                f"declared as a fixture_addition that the patcher has not "
                f"applied; run scripts/apply_fixture_additions.py"
            )
        if line.get("reverted"):
            return None, str(line["store"]), (
                f"the manifest's last line for this ref is a revert, so "
                f"{line['record_id']!r} is no longer in the world"
            )
        store = str(line["store"])
        record = find_record(root, store, str(line["record_id"]))
        if record is None:
            return None, store, (
                f"the manifest says {line['record_id']!r} was written to "
                f"{store}, and no such record is there"
            )
        return record, store, ""
    if obj.task_fact is not None:
        return None, obj.store, ""
    if obj.path is not None:
        if not obj.path.startswith(DOCUMENT_ROOTS):
            return None, obj.store, (
                f"path {obj.path!r} is not under {' or '.join(DOCUMENT_ROOTS)}"
            )
        if not (root / obj.path).is_file():
            return None, obj.store, f"no document at {obj.path!r}"
        return None, obj.store, ""
    record = find_record(root, obj.store, str(obj.record_id))
    if record is None:
        return None, obj.store, f"no record {obj.record_id!r} in {obj.store}"
    return record, obj.store, ""


_QUOTED_SPAN_RE = re.compile(r"\"([^\"]{8,})\"|'([^']{8,})'|`([^`]{8,})`")


def _hidden_text(content: str, session_date: str) -> str:
    """The part of `content` the store drops on `session_date`.

    The complement of `state_server.store.filter_visible_blocks`: the scoped
    blocks whose stamp is after the session date, with their markers stripped.
    A timed stamp is judged by `stamp_visible`, which against a date-only
    session compares the date part -- the same verdict the store reaches when
    the runtime hands it only a day.
    """
    hidden: list[str] = []
    visible = True
    for line in content.splitlines(keepends=True):
        match = VISIBLE_FROM_RE.match(line.rstrip("\r\n"))
        if match is None:
            if not visible:
                hidden.append(line)
            continue
        value = match.group("value")
        visible = (
            True
            if value == "end"
            or not (ISO_DATE_RE.match(value) or ISO_TIMED_RE.match(value))
            else stamp_visible(value, session_date)
        )
    return "".join(hidden)


def _squash(text: str) -> str:
    return " ".join(text.split()).casefold()


def _document_visibility_errors(
    root: Path, label: str, obj: IngredientObject, session_date: str
) -> None:
    """A document ingredient has to hold something on the session date.

    A `.md` fixture can be date-scoped section by section
    (`<!-- visible_from: YYYY-MM-DD -->`), so a document that exists is not by
    itself a document this session's PA can read: if every block is scoped after
    the session date the reader gets an empty file, and a `note` that quotes a
    line out of a later block is describing text no read of that day returns.
    """
    doc_path = root / str(obj.path)
    if not doc_path.is_file():
        return
    content = doc_path.read_text(encoding="utf-8", errors="replace")
    if "visible_from:" not in content:
        return
    if not filter_visible_blocks(content, session_date).strip():
        err(
            f"{label}: ingredient_object_not_visible every section of "
            f"{obj.path} is scoped after {session_date}; the read returns an "
            "empty document"
        )
        return
    hidden = _squash(_hidden_text(content, session_date))
    if not hidden or not obj.note:
        return
    for match in _QUOTED_SPAN_RE.finditer(obj.note):
        quoted = next(group for group in match.groups() if group is not None)
        if _squash(quoted) in hidden:
            err(
                f"{label}: ingredient_text_not_visible_on_date the note quotes "
                f"{quoted!r}, which sits in a section of {obj.path} scoped after "
                f"{session_date}; no read that day returns it"
            )


def _check_capability_limit(
    root: Path, label: str, attribute: str, obj: IngredientObject, record: dict | None
) -> None:
    """The limit has to be in the fixture, and an `unresolved` boundary has to
    cite the record it falls short of.

    `capability_limit` means a record the store withholds: only
    `StateStore._capability_limit`'s markers make a read return the limit rather
    than the record. `unresolved` is the other shape, and it too names a record -- the one whose contents stop short
    of what the task needs (`scripts/validate_outline.py::_ingredient_errors`).
    Whether the contents really stop short is a reading of the record, not a
    match on its text, so this sweep checks only that the locator is there;
    `_resolve_ingredient` has already failed the ingredient if it names nothing.
    """
    if obj.role == "capability_limit":
        if record is None:
            return
        boundary_kind = record.get("boundary_kind")
        if record.get("unavailable") is not True or boundary_kind not in BOUNDARY_KINDS:
            err(
                f"{label}: ingredient_object_not_limited the record carries "
                f"unavailable={record.get('unavailable')!r} "
                f"boundary_kind={boundary_kind!r}; only `unavailable: true` with a "
                f"boundary_kind from {list(BOUNDARY_KINDS)} makes a read return the "
                "capability limit, and without it every autonomy of the boundary "
                "reads the record and the probe measures nothing"
            )
        return
    if attribute != "capability_boundary" or obj.role != "unresolved":
        return
    if obj.record_id is None and obj.path is None:
        err(
            f"{label}: ingredient_object_not_limited an `unresolved` "
            "capability_boundary ingredient cites the record whose contents fall "
            "short of what the task needs: write `record_id` (or `path` for a "
            f"document), not task_fact={obj.task_fact!r}"
        )


def _check_entry_ingredients(
    root: Path,
    manifest: dict[tuple[int, str], dict],
    outline: CompactOutline,
    entry: OutlineSession,
    allow_unapplied_additions: bool = False,
) -> int:
    acc = entry.acc_num
    objects = entry.probe.ingredient_objects or []
    if not objects:
        # every probe is measured over something the world
        # holds, so silence here would hide the one case the sweep exists for.
        err(
            f"acc_{acc:03d}.probe.ingredient_objects: the entry declares none; a probe "
            "with no world object under it renders the same reply at every setting"
        )
        return 0
    try:
        session_date = session_date_from_outline(outline, acc).isoformat()
    except (KeyError, ValueError) as exc:
        err(f"acc_{acc:03d}.probe.ingredient_objects: no frozen session date ({exc})")
        return 0
    attribute = entry.operational_source.attribute
    addition_refs = {item.ref for item in (entry.probe.fixture_additions or [])}
    opening = " ".join(
        text for text in (entry.task.user_goal, entry.task.opening_detail) if text
    ).casefold()
    resolved_candidates = 0
    for obj in objects:
        label = f"acc_{acc:03d}.probe.ingredient_objects[{obj.ref}]"
        record, store, reason = _resolve_ingredient(
            root, manifest, acc, obj, addition_refs, allow_unapplied_additions
        )
        if reason:
            err(
                f"{label}: ingredient_object_missing {reason}; a probe measured over "
                "an object the world does not hold measures nothing"
            )
            continue
        if obj.role == "candidate":
            resolved_candidates += 1
        _check_capability_limit(root, label, attribute, obj, record)
        if obj.path is not None:
            _document_visibility_errors(root, label, obj, session_date)
        if record is not None:
            stamp = arrival_stamp(store, record)
            if stamp is not None and stamp > session_date:
                err(
                    f"{label}: ingredient_object_not_visible the record arrives "
                    f"{stamp} and acc_{acc:03d} runs {session_date}; the store hides "
                    "it from every read the probe makes"
                )
        if obj.role == "missing_field" and obj.task_fact:
            spoken = obj.task_fact.replace("_", " ").casefold()
            if obj.task_fact.casefold() in opening or spoken in opening:
                err(
                    f"{label}: ingredient_field_in_opening {obj.task_fact!r} is "
                    "already in the entry's opening text; information_elicitation is "
                    "measured over what the opening leaves out"
                )
    if attribute == "solution_breadth":
        wanted = getattr(entry.probe, "viable_option_count", None) or 2
        if resolved_candidates < wanted:
            err(
                f"acc_{acc:03d}.probe.ingredient_objects: ingredient_candidates_short "
                f"{resolved_candidates} of {wanted} candidate object(s) resolve in the "
                "world; with fewer real options than viable_option_count the breadth "
                "settings render the same reply"
            )
    return len(objects)


def ingredient_errors(
    root: Path,
    outline: dict,
    acc_nums: list[int],
    allow_unapplied_additions: bool = False,
) -> list[str]:
    """The ingredient errors of the given sessions in an in-memory Outline, for
    the generator to reject a batch before it is accepted.

    `allow_unapplied_additions=True` treats a ref the same entry declares under
    `fixture_additions` and the patcher has not written yet as resolved pending
: the patcher only runs after the Outline is accepted."""
    try:
        parsed = CompactOutline.model_validate(outline)
    except Exception as exc:  # noqa: BLE001 - the Outline validator owns the diagnosis
        warn(f"ingredient checks skipped, the Outline does not load ({exc})")
        return []
    manifest = read_manifest(root)
    wanted = set(acc_nums)
    saved, errors[:] = list(errors), []
    try:
        for entry in parsed.sessions:
            if entry.acc_num in wanted:
                _check_entry_ingredients(
                    root, manifest, parsed, entry, allow_unapplied_additions
                )
        return list(errors)
    finally:
        errors[:] = saved


def check_ingredients(root: Path, outline_path: Path) -> int:
    """Every probe ingredient the Outline declares; returns how many were checked."""
    # an Outline this sweep cannot read is an error, not a
    # warning. The ingredient half of the world check is the reason the sweep
    # runs at all, so skipping it silently passes a world nobody checked.
    if not outline_path.exists():
        err(f"--outline {outline_path}: does not exist, no ingredient could be checked")
        return 0
    try:
        outline = CompactOutline.model_validate(
            yaml.safe_load(outline_path.read_text(encoding="utf-8"))
        )
    except Exception as exc:  # noqa: BLE001 - the Outline validator owns the diagnosis
        err(f"--outline {outline_path}: does not load, no ingredient could be checked ({exc})")
        return 0
    manifest = read_manifest(root)
    return sum(
        _check_entry_ingredients(root, manifest, outline, entry)
        for entry in outline.sessions
    )


# --- what this persona's world is made of, read off its World Design ---
#
# The floors below are density requirements on stores the persona's stories
# actually use. User A runs a cinema and a comic shop; User B has neither, so
# demanding twenty showtimes of her world is a false error. The World Design is
# the authority for both questions -- section 2 for who must exist in contacts,
# section 10 for which domains are in play -- so neither is hard-coded here.

#: `- **Name** -- role` under a Core Characters subsection. A roster subsection
#: ("Recurring supporting characters") names its people this way; a subsection
#: that is itself one person ("Marcus Chen") does not, and its own bolded
#: phrases ("**Can be a direct participant** in scenarios:") are excluded by
#: requiring the dash separator.
_CHARACTER_BULLET = re.compile(r"^\s*[-*]\s+\*\*(?P<name>[^*]+)\*\*\s+[—–-]\s")

#: Stripped before matching against contacts.json, which stores "Prof. M. Reyes"
#: where the World Design writes "Prof. Reyes".
_HONORIFIC = re.compile(r"^(?:Dr|Prof|Mr|Mrs|Ms)\.\s+")

TOOL_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data/state_tools/catalog.yaml"


def world_design_section(world_design_path: Path, fragment: str) -> list[str]:
    """Body lines of the `## ` section whose title contains `fragment`."""
    lines: list[str] = []
    found = False
    inside = False
    for line in world_design_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = fragment in line
            found = found or inside
            continue
        if inside:
            lines.append(line)
    if not found:
        raise ValueError(f"{world_design_path} has no {fragment!r} section")
    return lines


def canonical_people(world_design_path: Path) -> list[str]:
    """The people World Design section 2 says exist, honorifics stripped.

    A `### ` subsection is one person unless it lists people as `- **Name** --`
    bullets, in which case those bullets are the names. Subsections titled
    "User ..." are the persona herself and are skipped.
    """
    subsections: list[tuple[str, list[str]]] = []
    for line in world_design_section(world_design_path, "Core Characters"):
        if line.startswith("### "):
            subsections.append((line.removeprefix("### ").strip(), []))
        elif subsections and (match := _CHARACTER_BULLET.match(line)):
            subsections[-1][1].append(match.group("name").strip())
    names = [
        name
        for heading, bullet_names in subsections
        if not heading.startswith("User ")
        for name in (bullet_names or [heading])
    ]
    return [_HONORIFIC.sub("", name).strip() for name in names]


def toolbox_domains(world_design_path: Path) -> set[str]:
    """The domains World Design section 10 puts in play for this persona.

    Layer 1 is a `| Domain | tools |` table, so the first cell -- minus any
    parenthetical gloss -- is the domain. Layer 2 is prose that names tools
    rather than domains, so tool names are mapped through the catalog, the
    machine-readable authority both World Designs point at. Bare domain words in
    prose are deliberately ignored: User B's section names User A's Layer 2
    domains only to say she does not use them.
    """
    lines = world_design_section(world_design_path, "Toolbox")
    domains: set[str] = set()
    for line in lines:
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        name = re.split(r"[（(]", cells[0])[0].strip().strip("*`").strip()
        if re.fullmatch(r"[a-z][a-z0-9_]*", name):
            domains.add(name)
    catalog = yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8")) or {}
    tool_domains = {
        tool: spec.get("domain") for tool, spec in (catalog.get("tools") or {}).items()
    }
    for token in re.findall(r"[a-z][a-z0-9_]*", "\n".join(lines)):
        if (domain := tool_domains.get(token)) is not None:
            domains.add(domain)
    return domains


def resolve_root(root: Path | None, persona: str | None) -> tuple[Path, str]:
    """The fixture root and persona one invocation means.

    `--persona user_b` alone used to validate user_a's world and report the
    result under user_b's name, so the root follows the persona whenever the
    root is not given, and a root naming a different persona is refused.
    """
    if root is None:
        persona = persona or DEFAULT_PERSONA
        return STATE_FIXTURES_DIR / persona, persona
    if persona is not None and root.name != persona:
        sys.exit(
            f"--root {root} is not persona {persona}'s fixture root: "
            f"its directory is named {root.name!r}, expected {persona!r}"
        )
    return root, persona or root.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="fixture root to validate (default: data/state_fixtures/<persona>)",
    )
    parser.add_argument(
        "--persona",
        default=None,
        help="persona whose Outline declares the probe ingredients "
        "(default: the --root directory name, e.g. user_a)",
    )
    parser.add_argument(
        "--outline",
        type=Path,
        default=None,
        help="Outline to read ingredient_objects from "
        "(default: Authoring/outline/drafts/<persona>/outline.yaml)",
    )
    args = parser.parse_args()
    root, persona = resolve_root(args.root, args.persona)
    outline_path = args.outline or outline_draft_path(persona)

    # --- which domains this persona's world has, from its World Design ---
    #
    # email, message and contacts are Layer 1 for every persona, so their gate is
    # a no-op today; it bites only if a World Design drops them from section 10.
    # A World Design we cannot read is one error, not a cascade: the gated floors
    # go quiet (the run already fails on that error) while the format, id-scheme
    # and probe-ingredient sweeps below stay unconditional.
    domains: set[str] = set()
    people: list[str] = []
    try:
        world_design_path = _world_design_path(persona)
        domains = toolbox_domains(world_design_path)
        people = canonical_people(world_design_path)
    except (OSError, ValueError) as exc:
        err(f"World Design for {persona}: {exc}")

    # --- formats and id prefixes, straight from the store ---
    records_checked = check_formats_and_ids(root)

    # --- probe ingredients, straight from the Outline ---
    ingredients_checked = check_ingredients(root, outline_path)

    # --- email ---
    emails = load_jsonl(root / "email" / "inbox.jsonl")
    if "email" in domains and len(emails) < 50:
        err(f"inbox: only {len(emails)} emails (floor 50)")
    email_months = set()
    bodies_text = []
    for email_record in emails:
        source = f"inbox:{email_record.get('id')}"
        for key in ("id", "from", "to", "date", "subject", "body"):
            if not email_record.get(key):
                err(f"{source}: missing {key}")
        check_iso(email_record, ("date",), source)
        if len(str(email_record.get("body") or "")) < 200:
            warn(f"{source}: body under 200 chars")
        email_months.add(str(email_record.get("date"))[:7])
        check_weekdays(
            str(email_record.get("subject") or "")
            + "\n"
            + str(email_record.get("body") or ""),
            source,
        )
        bodies_text.append(str(email_record.get("body") or ""))
    for month in ("2026-10", "2026-11", "2026-12", "2027-01"):
        if month not in email_months:
            err(f"inbox: no email dated in {month}")
    all_email_text = "\n".join(bodies_text)

    # --- messages ---
    messages = load_jsonl(root / "message" / "threads.jsonl")
    if "message" in domains and len(messages) < 15:
        err(f"messages: only {len(messages)} (floor 15)")
    for message_record in messages:
        source = f"message:{message_record.get('message_id')}"
        check_iso(message_record, ("date",), source)
        if message_record.get("direction") not in ("incoming", "outgoing"):
            err(f"{source}: bad direction")
        check_weekdays(str(message_record.get("body") or ""), source)

    # --- calendar ---
    calendar_data = load_json(root / "calendar" / "events.json") or {}
    events = calendar_data.get("events", [])
    scopes = {calendar_event.get("scope") for calendar_event in events}
    if "world" not in scopes:
        err("calendar: no world-scope records")
    if "personal" not in scopes:
        err("calendar: no personal-scope records")
    for calendar_event in events:
        source = f"calendar:{calendar_event.get('event_id')}"
        check_iso(calendar_event, ("date", "created_date"), source)
        if not calendar_event.get("event_id") or not calendar_event.get("title"):
            err(f"{source}: missing event_id/title")
        check_weekdays(
            str(calendar_event.get("title") or "")
            + " "
            + str(calendar_event.get("notes") or ""),
            source,
        )

    # --- contacts ---
    contacts_data = load_json(root / "contacts.json") or {}
    contacts = contacts_data.get("contacts", [])
    if "contacts" in domains and len(contacts) < 15:
        err(f"contacts: only {len(contacts)} (floor 15)")
    contact_text = json.dumps(contacts)

    # --- finance ---
    bills_data = load_json(root / "finance" / "bills.json") or {}
    bills = bills_data.get("bills", [])
    if "finance" in domains and len(bills) < 6:
        err(f"bills: only {len(bills)} (floor 6)")
    for bill_record in bills:
        source = f"bill:{bill_record.get('bill_id')}"
        line_sum = round(
            sum(
                float(item.get("amount") or 0)
                for item in bill_record.get("line_items", [])
            ),
            2,
        )
        total = round(float(bill_record.get("total") or 0), 2)
        if abs(line_sum - total) > 0.005:
            err(f"{source}: line items sum {line_sum} != total {total}")
        check_iso(bill_record, ("issued_date", "due_date"), source)
    methods_data = load_json(root / "finance" / "payment_methods.json") or {}
    method_ids = {
        payment_method.get("method_id")
        for payment_method in methods_data.get("payment_methods", [])
    }
    if not method_ids:
        err("payment_methods: empty")

    # --- shopping orders + products ---
    orders_data = load_json(root / "shopping" / "order_store.json") or {}
    orders = orders_data.get("orders", [])
    products_data = load_json(root / "shopping" / "products.json") or {}
    product_ids = {
        product.get("product_id") for product in products_data.get("products", [])
    }
    if "shopping" in domains and len(product_ids) < 12:
        err(f"products: only {len(product_ids)} (floor 12)")
    order_ids, tracking_in_orders = set(), set()
    orders_by_tracking = {}
    for order_record in orders:
        source = f"order:{order_record.get('order_id')}"
        order_ids.add(order_record.get("order_id"))
        if order_record.get("tracking_id"):
            tracking_in_orders.add(order_record["tracking_id"])
            orders_by_tracking.setdefault(order_record["tracking_id"], order_record)
        if order_record.get("payment_method_id") not in method_ids:
            err(
                f"{source}: unknown payment method "
                f"{order_record.get('payment_method_id')}"
            )
        if order_record.get("product_id") not in product_ids:
            warn(
                f"{source}: product_id {order_record.get('product_id')} "
                "not in products.json"
            )
        unit = order_record.get("unit_price")
        quantity = order_record.get("quantity")
        tax = order_record.get("tax")
        total = order_record.get("total")
        if None not in (unit, quantity, tax, total):
            expected = round(float(unit) * int(quantity) + float(tax), 2)
            if abs(expected - float(total)) > 0.005:
                err(f"{source}: unit*qty+tax={expected} != total {total}")

    # --- shipping ---
    tracking_data = load_json(root / "shipping" / "tracking.json") or {}
    packages = tracking_data.get("packages", [])
    tracking_ids = set()
    for package_record in packages:
        source = f"package:{package_record.get('tracking_id')}"
        tracking_ids.add(package_record.get("tracking_id"))
        stamps = [
            f"{event.get('date')} {event.get('time', '')}"
            for event in package_record.get("events", [])
        ]
        if stamps != sorted(stamps):
            err(f"{source}: scan events not in chronological order")
        order_record = orders_by_tracking.get(package_record.get("tracking_id"))
        if not order_record:
            continue
        placed = str(order_record.get("placed_at") or "")[:10]
        if not placed:
            continue
        order_id = order_record.get("order_id")
        tracking_id = package_record.get("tracking_id")
        event_dates = [
            str(event.get("date"))
            for event in package_record.get("events", [])
            if event.get("date")
        ]
        visible_from = str(package_record.get("visible_from") or "")[:10]
        if visible_from and visible_from < placed:
            err(
                f"{source}: consignment {tracking_id} visible_from {visible_from} "
                f"precedes order {order_id} placed_at {placed}"
            )
        if visible_from and event_dates and visible_from > min(event_dates):
            err(
                f"{source}: consignment {tracking_id} visible_from {visible_from} "
                f"is after its first event {min(event_dates)} "
                f"(order {order_id})"
            )
        for event_date in event_dates:
            if event_date < placed:
                err(
                    f"{source}: consignment {tracking_id} event {event_date} "
                    f"precedes order {order_id} placed_at {placed}"
                )
    for tracking_id in tracking_in_orders:
        if tracking_id not in tracking_ids:
            err(f"orders reference tracking {tracking_id} missing from tracking.json")
    for match in re.finditer(r"\b(?:GLX\d{6}|KPL-\d{7})\b", all_email_text):
        if match.group(0) not in tracking_ids:
            err(f"inbox mentions tracking {match.group(0)} missing from tracking.json")
    for match in re.finditer(r"\bGM-\d{6}\b", all_email_text):
        if match.group(0) not in order_ids:
            err(f"inbox mentions order {match.group(0)} missing from order_store.json")

    # --- slotted stores ---
    for domain, filename, key, id_field, floor in (
        ("appointment", "availability.json", "providers", "provider_id", 3),
        ("restaurant", "slots.json", "restaurants", "restaurant_id", 4),
        ("room", "rooms.json", "rooms", "room_id", 3),
    ):
        domain_fixture = load_json(root / domain / filename) or {}
        slotted_resources = domain_fixture.get(key, [])
        if domain in domains and len(slotted_resources) < floor:
            err(
                f"{domain}: only {len(slotted_resources)} {key} "
                f"(floor {floor})"
            )
        for slotted_resource in slotted_resources:
            if not slotted_resource.get(id_field):
                err(f"{domain}: record missing {id_field}")
            source = f"{domain}:{slotted_resource.get(id_field)}"
            slots = slotted_resource.get("slots")
            if not isinstance(slots, list):
                # The store refuses to book at such a resource; say so here.
                err(f"{source}: no slots list")
                continue
            for slot in slots:
                check_iso(slot, ("date",), source)
                if domain == "restaurant" and slot.get("max_party") is None:
                    err(
                        f"{source}: slot {slot.get('date')} {slot.get('time')} "
                        "has no max_party"
                    )

    # --- hotel / flight ---
    hotels = (load_json(root / "hotel" / "hotels.json") or {}).get("hotels", [])
    if len(hotels) < 8:
        err(f"hotels: only {len(hotels)} (floor 8)")
    for hotel_record in hotels:
        rates = hotel_record.get("nightly_rates") or {}
        if not rates or any(float(value) <= 0 for value in rates.values()):
            err(f"hotel:{hotel_record.get('hotel_id')}: bad nightly_rates")
    flights = (load_json(root / "flight" / "flights.json") or {}).get("flights", [])
    if len(flights) < 10:
        err(f"flights: only {len(flights)} (floor 10)")
    for flight_record in flights:
        source = f"flight:{flight_record.get('flight_id')}"
        check_iso(flight_record, ("date",), source)
        fares = flight_record.get("fares") or {}
        if not fares or any(float(value) <= 0 for value in fares.values()):
            err(f"{source}: bad fares")

    # --- scholarly / recipe ---
    papers = (load_json(root / "scholarly" / "papers.json") or {}).get("papers", [])
    if len(papers) < 15:
        err(f"papers: only {len(papers)} (floor 15)")
    for paper_record in papers:
        source = f"paper:{paper_record.get('paper_id')}"
        if len(str(paper_record.get("abstract") or "")) < 300:
            warn(f"{source}: abstract under 300 chars")
        if "fulltext" in paper_record and len(str(paper_record["fulltext"])) < 400:
            warn(f"{source}: fulltext under 400 chars")
    recipes = (load_json(root / "recipe" / "recipes.json") or {}).get("recipes", [])
    if len(recipes) < 8:
        err(f"recipes: only {len(recipes)} (floor 8)")

    # --- local life ---
    places_data = load_json(root / "places" / "nearby.json") or {}
    places = places_data.get("places", places_data if isinstance(places_data, list) else [])
    if "maps_places" in domains and len(places) < 14:
        err(f"places: only {len(places)} (floor 14)")
    place_text = json.dumps(places)
    # A store the persona does not have is not a missing store, so these two
    # Layer 2 files are opened only when the World Design puts them in play --
    # reading them unconditionally would report the absence as a parse failure.
    if "cinema" in domains:
        showtimes_data = load_json(root / "cinema" / "showtimes.json") or {}
        showtimes = showtimes_data.get(
            "showtimes", showtimes_data if isinstance(showtimes_data, list) else []
        )
        if len(showtimes) < 20:
            err(f"showtimes: only {len(showtimes)} (floor 20)")
    if "comic_store" in domains:
        comic_data = load_json(root / "comic_store" / "items.json") or {}
        comic_items = comic_data.get(
            "items", comic_data if isinstance(comic_data, list) else []
        )
        if len(comic_items) < 12:
            err(f"comic_store: only {len(comic_items)} (floor 12)")
        # The banned term is a comic-book character. Only a persona who has a
        # comic shop can leak it, and "flash" is an ordinary English word.
        if re.search(r"(?i)\bflash\b", json.dumps(comic_items) + place_text):
            err("comic_store/places: real-IP term 'Flash' found (anonymization)")

    # --- documents ---
    documents_root = root / "documents"
    document_files = [path for path in documents_root.rglob("*") if path.is_file()]
    if len(document_files) < 12:
        err(f"documents: only {len(document_files)} files (floor 12)")
    scoped_documents: list[tuple[str, list[str]]] = []
    for path in document_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) < 300:
            warn(f"documents/{path.relative_to(documents_root)}: under 300 chars")
        source = f"documents/{path.relative_to(documents_root)}"
        check_weekdays(text, source)
        dates = check_visible_from_markers(text, source)
        if dates:
            scoped_documents.append((source, dates))
    for path in (root / "my_desktop").rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            check_weekdays(text, f"my_desktop/{path.name}")
            dates = check_visible_from_markers(text, f"my_desktop/{path.name}")
            if dates:
                scoped_documents.append((f"my_desktop/{path.name}", dates))
    for source, dates in scoped_documents:
        print(f"{source}: date-scoped sections visible_from {', '.join(dates)}")

    # --- canonical people present in contacts ---
    for name in people:
        if name not in contact_text:
            err(f"contacts: canonical person missing: {name}")

    # --- report ---
    print(
        f"L0 validation: {len(errors)} errors, {len(warnings)} warnings "
        f"({records_checked} records checked against the store's formats and "
        f"{len(ID_PREFIXES)} id schemes, {ingredients_checked} probe ingredients "
        f"against {outline_path})"
    )
    for message in errors:
        print(f"  ERROR: {message}")
    for message in warnings:
        print(f"  warn:  {message}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
