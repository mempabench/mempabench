"""World context handed to the draft generators.

The live pilot showed that a model writing a session draft without seeing the
world invents ids, dates, and names. So every generation prompt now carries:

- ``session_clock``: the frozen in-world date (with weekday) and start hour;
- ``world_records``: the records of every store behind the session's expected
  domains, filtered to what exists on the session date, compacted;
- ``documents``: the document tree plus full text of the files the story names.

Everything is plain data; the generator copies from it instead of guessing.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOL_CATALOG_PATH = PROJECT_ROOT / "data/state_tools/catalog.yaml"

# Stores whose ``date`` is the moment the record arrived (visibility date).
_ARRIVAL_DATED = {"email/inbox.jsonl", "email/sent.jsonl", "message/threads.jsonl"}
_VISIBILITY_FIELDS = ("visible_from", "created_date", "arrival_date", "published_date")
_LONG_TEXT_LIMIT = 220
_LIST_HEAD = 8
_DOC_PATH_RE = re.compile(r"\b(?:documents|my_desktop)/[A-Za-z0-9_./-]+\.(?:md|txt|csv|json)\b")


_DOC_FOLDERS = ("documents", "my_desktop")
_SCHOLARLY_STORE = "scholarly/papers.json"
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
_DIGEST_LINE_LIMIT = 200
_DIGEST_LINES_PER_HEADING = 2


def document_paths(persona: str, *, project_root: Path = PROJECT_ROOT) -> list[str]:
    """Fixture-relative paths of every user document file, sorted."""
    root = project_root / "data/state_fixtures" / persona
    return sorted(
        path.relative_to(root).as_posix()
        for folder in _DOC_FOLDERS
        if (root / folder).is_dir()
        for path in (root / folder).rglob("*")
        if path.is_file()
    )


def _document_sections(text: str) -> list[dict[str, Any]]:
    """Every heading of one document with the first lines of prose under it.

    A file with no headings (a .txt note) still yields one opening section, so the
    digest never renders a document as an empty entry.
    """
    sections: list[dict[str, Any]] = [{"heading": "(opening)", "lines": []}]
    for line in text.splitlines():
        heading = _HEADING_RE.match(line)
        if heading is not None:
            sections.append({"heading": heading.group(1)[:_DIGEST_LINE_LIMIT], "lines": []})
            continue
        stripped = line.strip()
        if not stripped or len(sections[-1]["lines"]) >= _DIGEST_LINES_PER_HEADING:
            continue
        sections[-1]["lines"].append(stripped[:_DIGEST_LINE_LIMIT])
    if not sections[0]["lines"] and len(sections) > 1:
        sections.pop(0)
    return sections


def fixture_digest(persona: str, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Every document heading and every scholarly record, small enough for one prompt.

    The Outline generator only ever saw fixture file *paths*, so a story could name a
    document without knowing a word of what is inside it. The digest is the world text
    the outline is allowed to quote: headings with their opening lines, plus one line
    per paper.
    """
    root = project_root / "data/state_fixtures" / persona
    documents = {
        path: _document_sections((root / path).read_text(encoding="utf-8"))
        for path in document_paths(persona, project_root=project_root)
    }
    records: list[str] = []
    papers_path = root / _SCHOLARLY_STORE
    if papers_path.is_file():
        data = json.loads(papers_path.read_text(encoding="utf-8"))
        for paper in data.get("papers", []) if isinstance(data, dict) else data:
            records.append(
                " | ".join(
                    str(paper.get(field, ""))
                    for field in ("paper_id", "title", "venue", "arxiv_id")
                )
                + " | "
                + str(paper.get("abstract", ""))[:_DIGEST_LINE_LIMIT]
            )
    return {
        "rule": (
            "The only world text you may quote. Headings show what each file covers; "
            "the lines under them are its own wording. Not a story template."
        ),
        "documents": documents,
        "scholarly_records": records,
    }


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def fixture_terms(persona: str, *, project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Fixture path -> whitespace-normalised casefolded body, for verbatim term checks.

    Scholarly papers are one pseudo-entry keyed by their store path.
    """
    root = project_root / "data/state_fixtures" / persona
    texts = {
        path: _normalise((root / path).read_text(encoding="utf-8"))
        for path in document_paths(persona, project_root=project_root)
    }
    papers_path = root / _SCHOLARLY_STORE
    if papers_path.is_file():
        texts[_SCHOLARLY_STORE] = _normalise(papers_path.read_text(encoding="utf-8"))
    return texts


def term_is_verbatim(term: str, *, texts: dict[str, str], documents: list[str]) -> bool:
    """True when `term` occurs in one of the bound documents or in a scholarly record."""
    needle = _normalise(term)
    if not needle:
        return False
    sources = [texts[path] for path in documents if path in texts]
    if _SCHOLARLY_STORE in texts:
        sources.append(texts[_SCHOLARLY_STORE])
    return any(needle in source for source in sources)


def stores_for_domains(domains: list[str]) -> list[str]:
    catalog = yaml.safe_load(TOOL_CATALOG_PATH.read_text(encoding="utf-8"))["tools"]
    stores: list[str] = []
    for tool in catalog.values():
        if tool.get("domain") in domains:
            for store in tool.get("backing_stores", []):
                if store not in stores:
                    stores.append(store)
    return stores


def _visible(store: str, record: dict[str, Any], session_date: date) -> bool:
    if store in _ARRIVAL_DATED:
        stamp = str(record.get("date") or "")
        return not stamp or stamp[:10] <= session_date.isoformat()
    for field in _VISIBILITY_FIELDS:
        stamp = record.get(field)
        if stamp:
            return str(stamp)[:10] <= session_date.isoformat()
    return True


def _stamp(store: str, record: dict[str, Any]) -> str | None:
    if store in _ARRIVAL_DATED:
        return record.get("date")
    for field in _VISIBILITY_FIELDS:
        if record.get(field):
            return record.get(field)
    return record.get("date")


def _proximity(store: str, record: dict[str, Any], session_date: date) -> tuple[int, int]:
    """Sort key: records dated nearest the session first, undated ones last.

    Like an inbox, the newest arrivals sit at the top; for future-dated stores
    (showtimes, flights) the entries closest to the session date come first, so
    the budget cut drops the farthest records, never the ones the session needs.
    """
    stamp = _stamp(store, record)
    if not stamp:
        return (1, 0)
    try:
        stamped = date.fromisoformat(str(stamp)[:10])
    except ValueError:
        return (1, 0)
    return (0, abs((stamped - session_date).days))


def _compact(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= _LONG_TEXT_LIMIT else value[:_LONG_TEXT_LIMIT] + " …"
    if isinstance(value, dict):
        return {key: _compact(child) for key, child in value.items()}
    if isinstance(value, list):
        head = [_compact(child) for child in value[:_LIST_HEAD]]
        if len(value) > _LIST_HEAD:
            head.append(f"… {len(value) - _LIST_HEAD} more")
        return head
    return value


def _load_store(root: Path, store: str) -> list[dict[str, Any]] | None:
    path = root / store
    if not path.is_file():
        return None
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        lists = [value for value in data.values() if isinstance(value, list)]
        if len(lists) == 1:
            return lists[0]
        return [data]
    return None


#: The resource catalogs, each as `(the key its records are named by, the fields
#: that tell one record from another)`. The first ten are keyed by an id; the
#: rest carry none, so the digest names their records by the closest thing they
#: have to a title and the outline copies that string instead.
_CATALOG_FIELDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "appointment/availability.json": (
        "provider_id", ("name", "specialty", "location", "slots")
    ),
    "restaurant/slots.json": ("restaurant_id", ("name", "cuisine", "slots")),
    "room/rooms.json": ("room_id", ("name", "building", "capacity", "slots")),
    "hotel/hotels.json": ("hotel_id", ("name", "city", "address", "nightly_rates")),
    "flight/flights.json": ("flight_id", ("carrier", "origin", "destination", "date")),
    "shopping/products.json": (
        "product_id", ("name", "item_type", "price", "in_stock")
    ),
    "shipping/addresses.json": ("address_id", ("label", "recipient", "street", "city")),
    "finance/payment_methods.json": ("method_id", ("kind", "label", "masked")),
    "finance/bills.json": ("bill_id", ("provider", "period", "due_date", "total")),
    "shipping/tracking.json": ("tracking_id", ("carrier", "reference", "visible_from")),
    "places/nearby.json": ("name", ("category", "address", "price_band", "tags", "published_date")),
    "cinema/showtimes.json": ("movie", ("cinema", "date", "time", "format")),
    "exhibition/exhibitions.json": ("name", ("venue", "published_date", "note")),
    "maps/route_options.json": ("destination", ("origin", "stop")),
    "weather/forecasts.json": ("location", ("date", "time_window", "forecast")),
    "recipe/recipes.json": ("name", ("total_minutes", "tags")),
    "household/inventory.json": ("item", ("location", "quantity", "usable")),
    "comic_store/items.json": ("item", ("series", "status", "price", "visible_from")),
}


def record_identity_matches(store: str, row: Any, record_id: str) -> bool:
    """Is this row the record `record_id` names, by THIS store's own identity?

    A store's identity is an id-shaped key (`id`, `*_id`) or, for the catalogs
    that carry no id at all, the label field `_CATALOG_FIELDS` gives as the
    record's identity -- `places/nearby.json` is keyed by `name`, so a places
    record is only ever reachable by its name. One helper, so a reachability
    check and a validator row resolve the same record: a resolver that knows
    only id-shaped keys can never find a places row, whatever it is given
    (`validate_l0_world.find_record` was already right; the arm rule was not).
    """
    if not isinstance(row, dict):
        return False
    name_key = _CATALOG_FIELDS.get(store, (None, ()))[0]
    return any(
        value == record_id
        for key, value in row.items()
        if key == "id" or key.endswith("_id") or (name_key and key == name_key)
    )


def _digest_field(value: Any) -> str:
    """One record field as a short string; a list of slots becomes its dates."""
    if isinstance(value, list):
        dates = [
            str(item["date"])
            for item in value
            if isinstance(item, dict) and item.get("date")
        ]
        if dates:
            return "dates " + ",".join(dict.fromkeys(dates))
        return ", ".join(str(item) for item in value if not isinstance(item, dict))
    if isinstance(value, dict):
        return ", ".join(f"{key} {child}" for key, child in value.items())
    return "" if value is None else str(value)


#: Transactional stores a probe may still point at as backing / unresolved
#: evidence. They are not inventory (the patcher can add to them), but their ids
#: are equally invisible to the generator without a digest.
_REFERENCE_FIELDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "contacts.json": ("contact_id", ("name", "relationship", "role", "organization", "notes")),
    "calendar/events.json": (
        "event_id", ("title", "date", "start_time", "end_time", "recurrence", "status", "created_date")
    ),
}


def reference_digest(persona: str, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """One line per contact and calendar event, so a probe's backing or unresolved
    record in those stores can be named by its real id."""
    root = project_root / "data/state_fixtures" / persona
    records: list[str] = []
    for store, (label_field, fields) in _REFERENCE_FIELDS.items():
        for record in _load_store(root, store) or ():
            if not isinstance(record, dict):
                continue
            rendered = [_digest_field(record.get(field)) for field in fields]
            line = " | ".join(
                [store, _digest_field(record.get(label_field))]
                + [text for text in rendered if text]
            )
            records.append(line[:_DIGEST_LINE_LIMIT])
    return {
        "rule": (
            "Contacts and calendar events, one line per record: store | id | the "
            "fields that tell it apart. A backing or unresolved ingredient in these "
            "stores cites one of these ids verbatim; a calendar record whose "
            "created_date is after the session date is not in the world yet."
        ),
        "records": records,
    }


def catalog_digest(persona: str, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """One line per record of every resource catalog the world offers.

    `fixture_digest` carries the persona's written material, so a probe measured over
    a restaurant, a room, a flight or a product had no honest way to name one: the
    generator saw store file names and invented the ids. This is the inventory those
    ids come from, compact enough to sit in the batch prompt beside it.
    """
    root = project_root / "data/state_fixtures" / persona
    records: list[str] = []
    for store, (label_field, fields) in _CATALOG_FIELDS.items():
        for record in _load_store(root, store) or ():
            if not isinstance(record, dict):
                continue
            rendered = [_digest_field(record.get(field)) for field in fields]
            line = " | ".join(
                [store, _digest_field(record.get(label_field))]
                + [text for text in rendered if text]
            )
            records.append(line[:_DIGEST_LINE_LIMIT])
    return {
        "rule": (
            "The world's fixed inventory, one line per record: store | the id the "
            "record is named by (or its name, for the catalogs that carry no id) | "
            "the fields that tell it apart. Copy a name from here; never invent one. "
            "Nothing is ever added to these stores."
        ),
        "records": records,
    }


def world_context(
    persona: str,
    *,
    domains: list[str],
    session_date: date,
    hour: int,
    story_text: str = "",
    named_paths: list[str] | None = None,
    budget_chars: int = 24_000,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root / "data/state_fixtures" / persona
    context: dict[str, Any] = {
        "session_clock": {
            "date": session_date.isoformat(),
            "weekday": session_date.strftime("%A"),
            "hour": hour,
            "rule": (
                "This is 'today' for the whole draft. Any date the draft uses is "
                "either this date or a date that appears in world_records."
            ),
        },
        "world_records": {},
        "documents": {},
    }
    used = 0
    for store in stores_for_domains(domains):
        if store.endswith("/"):
            continue
        records = _load_store(root, store)
        if records is None:
            continue
        visible_records = sorted(
            (
                record
                for record in records
                if isinstance(record, dict) and _visible(store, record, session_date)
            ),
            key=lambda record: _proximity(store, record, session_date),
        )
        visible = [_compact(record) for record in visible_records]
        rendered = json.dumps(visible, ensure_ascii=False)
        if used + len(rendered) > budget_chars and visible:
            keep = max(3, len(visible) * max(budget_chars - used, 0) // max(len(rendered), 1))
            visible = visible[:keep] + [
                f"… {len(visible_records) - keep} more records not shown (farther from the session date)"
            ]
            rendered = json.dumps(visible, ensure_ascii=False)
        context["world_records"][store] = visible
        used += len(rendered)

    # The outline binds its documents explicitly (story.documents); the regex scan
    # stays as a second line for stories that spell a path out in prose.
    bound = set(named_paths or ()) | set(_DOC_PATH_RE.findall(story_text))
    if "documents" in domains or bound:
        context["documents"]["available_paths"] = document_paths(
            persona, project_root=project_root
        )
        for named in sorted(bound):
            path = root / named
            if path.is_file() and used < budget_chars:
                text = path.read_text(encoding="utf-8")
                context["documents"][named] = text[: min(len(text), budget_chars - used)]
                used += len(context["documents"][named])
    return context
