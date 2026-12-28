"""Exposure index: every world path and record id the PA read or wrote in a persona's
accumulation (normal) and forced sessions.

The probe outline generator picks material from outside this index, and
`validate_probe_outline` A10 rejects a `world[]` backing that is inside it.
Four faces, and only
these four:

(a) static: literal paths / record ids in each draft's
    `task_execution.atomic_steps[].tool_arguments` (write payloads included) and
    `task_facts`;
(b) dynamic: every tool step replayed on the S0 fixture through
    `dry_run_world_toolbox_steps`; the paths / record ids in each read step's real
    result, plus every `$step.field` / `$task_facts.key` argument resolved by that
    same replay;
(c) siblings: `Authoring/probe/outline/<persona>/content_siblings.yaml` groups; one
    member exposed exposes the whole group.

(d) search: every world record *name* the drafts hand the PA, run back through the
    store's own search tools. A draft reaches a counterpart by name and nothing
    else — acc_096's `message_send {"to": "Sarah Bennett"}` names no contact id
    anywhere — and the live PA types that name into `contact_search` and is handed
    the whole `ct_0012` row. Face (a) sees no id and face (b) replays no search
    step, so without this face such a record is invisible to A10 on every persona
.

Not exposure: anything under `state_server.store._ACTOR_HIDDEN_ROOTS`, and the file
names a directory listing returns (the PA saw a name, not content — a listed file
enters the index only when a later step reads it).

Usage:
    PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona user_a --write
    PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona user_a --out tmp/exposure.json
    PYTHONPATH=$(pwd) python scripts/probe_exposure_index.py --persona user_a --check documents/admin/software_reimbursement_policy.md
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harness.tool_refs import ToolRefError, resolve_refs, resolve_task_fact_refs
from scripts.outline_schema import GATE_PAYLOAD_PARAMS, CompactOutline
from scripts.session_authoring_schema import ForcedEventDraft, NormalSessionDraft
from scripts.validate_normal_event import (
    DEFAULT_TOOL_CATALOG_PATH,
    _load_yaml,
    _step_effect,
    dry_run_world_toolbox_steps,
    persona_fixture_root,
    session_date_from_outline,
    session_timestamp_from_outline,
)
from state_server.store import _ACTOR_HIDDEN_ROOTS, StateStore, _names_a_record

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_STORE_SUFFIXES = {".json", ".jsonl"}

#: The store's search tools a bare name can drive: their only required parameter
#: is a free-text query, which is all the PA has when the timeline handed it a
#: name. Face (d) calls every one of them with every such name, and the store's
#: own matching decides what comes back.
QUERY_SEARCH_TOOLS = frozenset(
    {
        "calendar_event_search",
        "contact_search",
        "email_message_search",
        "exhibition_search",
        "message_search",
        "place_search",
        "recipe_search",
        "restaurant_reservation_search",
        "room_booking_search",
        "scholarly_paper_search",
        "shopping_product_search",
    }
)

#: The store's other search tools. A name alone cannot drive one of these: they
#: want a city and two dates, an origin and a destination, a service and a day.
#: A draft that needs one writes the call out with those arguments, and face (b)
#: replays it, so nothing here is missed -- it is reached the other way.
STRUCTURED_SEARCH_TOOLS = frozenset(
    {
        "appointment_search",
        "cinema_showtime_search",
        "flight_search",
        "hotel_search",
        "household_inventory_search",
        "map_route_search",
        "media_transcode_service_search",
    }
)


def check_search_tool_coverage(catalog_tools: dict[str, Any]) -> None:
    """Every catalog search tool is classified, and every query-driven one still
    takes only its query.

    The two sets above are this file's reading of `state_server/store.py`, and a
    store that grows a search tool, or gives one of these a second required
    argument, has outgrown that reading. Refusing here is the point: a silent
    skip would drop a whole store out of face (d) and A10 would go on passing
    probes bound to records the timeline had handed over.
    """
    named = QUERY_SEARCH_TOOLS | STRUCTURED_SEARCH_TOOLS
    unclassified = sorted(
        name for name in catalog_tools if name.endswith("_search") and name not in named
    )
    if unclassified:
        raise ValueError(
            f"{', '.join(unclassified)}: search tool(s) the exposure index does not "
            "classify; add each to QUERY_SEARCH_TOOLS (a free-text query is all it "
            "needs) or to STRUCTURED_SEARCH_TOOLS (it wants more than a name)"
        )
    for name in sorted(QUERY_SEARCH_TOOLS & set(catalog_tools)):
        parameters = catalog_tools[name].get("parameters") or {}
        required = {
            parameter
            for parameter, spec in parameters.items()
            if isinstance(spec, dict) and spec.get("required")
        }
        if not required <= {"query"}:
            raise ValueError(
                f"{name}: a query-driven search tool now requires "
                f"{sorted(required - {'query'})}, so a name alone no longer drives "
                "it; move it to STRUCTURED_SEARCH_TOOLS"
            )


def normal_drafts_dir(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    return project_root / "Authoring/sessions/normal/drafts" / persona


def forced_drafts_dir(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    return project_root / "Authoring/sessions/forced/drafts" / persona


def acc_outline_path(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    return project_root / "Authoring/outline/drafts" / persona / "outline.yaml"


def content_siblings_path(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    return project_root / "Authoring/probe/outline" / persona / "content_siblings.yaml"


def exposure_index_path(persona: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Where `--write` puts the index and `validate_probe_outline` A10 reads it."""
    return project_root / "Authoring/probe/outline" / persona / "exposure_index.json"


@dataclass(frozen=True)
class Provenance:
    #: `acc_NNN` or `evolv_NN`; for a sibling entry, the session that exposed the
    #: member this one is grouped with.
    session: str
    #: `static` (literal in the draft), `dynamic` (dry-run result or resolved
    #: argument), `search` (the store's own search for a name the draft handed
    #: the PA), `sibling` (content_siblings.yaml group expansion).
    via: str
    #: The tool, the argument or result position, and for a `search` entry the
    #: query and the step that handed the name over.
    detail: str


@dataclass
class ExposureIndex:
    persona: str
    exposed_paths: dict[str, list[Provenance]] = field(default_factory=dict)
    exposed_record_ids: dict[str, list[Provenance]] = field(default_factory=dict)
    groups: list[dict[str, Any]] = field(default_factory=list)
    #: session id -> what `dry_run_world_toolbox_steps` refused; a refused step
    #: contributes no dynamic face, so a non-empty list means face (b) is partial.
    dry_run_errors: dict[str, list[str]] = field(default_factory=dict)

    def check(self, key: str, world: _World) -> dict[str, Any]:
        classified = world.classify(key)
        if classified is None:
            return {"key": key, "kind": "unknown", "status": "unknown", "provenance": []}
        kind, norm = classified
        table = self.exposed_paths if kind == "path" else self.exposed_record_ids
        provenance = table.get(norm, [])
        return {
            "key": norm,
            "kind": kind,
            "status": "exposed" if provenance else "clean",
            "provenance": [asdict(item) for item in provenance],
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "persona": self.persona,
            "exposed_paths": {
                key: [asdict(item) for item in items]
                for key, items in sorted(self.exposed_paths.items())
            },
            "exposed_record_ids": {
                key: [asdict(item) for item in items]
                for key, items in sorted(self.exposed_record_ids.items())
            },
            "groups": self.groups,
            "dry_run_errors": dict(sorted(self.dry_run_errors.items())),
        }

    def _add(self, kind: str, key: str, provenance: Provenance) -> None:
        table = self.exposed_paths if kind == "path" else self.exposed_record_ids
        items = table.setdefault(key, [])
        if provenance not in items:
            items.append(provenance)


class _World:
    """The PA-visible S0 fixture as two membership sets: paths and record ids."""

    def __init__(self, fixture_root: Path) -> None:
        if not fixture_root.is_dir():
            raise ValueError(f"persona fixture root missing: {fixture_root}")
        self.root = fixture_root
        self.paths: set[str] = set()
        self.record_ids: set[str] = set()
        for path in fixture_root.rglob("*"):
            relative = path.relative_to(fixture_root)
            if relative.parts[0] in _ACTOR_HIDDEN_ROOTS:
                continue
            self.paths.add(relative.as_posix())
            if path.is_file() and path.suffix in _STORE_SUFFIXES:
                self.record_ids |= _record_ids_in(_load_store_file(path))

    def classify(self, value: Any) -> tuple[str, str] | None:
        if not isinstance(value, str):
            return None
        text = value.strip()
        if text in self.record_ids:
            return ("record_id", text)
        # Same predicate as the validator's path-like arguments: a bare store
        # folder name (`restaurant`) is a domain word, not a path.
        norm = text.rstrip("/")
        if "/" in norm and norm in self.paths:
            return ("path", norm)
        return None


def _load_store_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _record_ids_in(value: Any) -> set[str]:
    """Every string under a key named `id` or ending in `_id`, at any depth."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, str) and (key == "id" or key.endswith("_id")):
                found.add(child)
            else:
                found |= _record_ids_in(child)
    elif isinstance(value, list):
        for child in value:
            found |= _record_ids_in(child)
    return found


def _scan(value: Any, world: _World, label: str) -> list[tuple[str, str, str]]:
    """(kind, key, detail) for every string scalar in `value` the world knows.

    A `document_read` directory listing is the one shape whose strings are not
    exposure: `files[]` are names the PA saw, not content it read.
    """
    if isinstance(value, dict):
        skip = {"files"} if value.get("type") == "directory" else set()
        return [
            item
            for key, child in value.items()
            if key not in skip
            for item in _scan(child, world, f"{label}.{key}")
        ]
    if isinstance(value, list):
        return [
            item
            for index, child in enumerate(value)
            for item in _scan(child, world, f"{label}[{index}]")
        ]
    classified = world.classify(value)
    if classified is None:
        return []
    kind, key = classified
    return [(kind, key, label)]


def _world_record_names(store: StateStore) -> list[str]:
    """Every name this world calls its own records by, as the store lists them.

    `_location_kind_names` is the store's own answer to "what does this world
    call its things" -- the contacts, the bookable restaurants and hotels, the
    products, the listed places -- and it is the vocabulary the store itself
    checks a name-shaped argument against. Nothing here is guessed from field
    names, and nothing is a name of this file's own invention.
    """
    return sorted(
        {
            str(name).strip()
            for names in store._location_kind_names().values()
            for name in names
            if str(name).strip()
        }
    )


#: Parameters carrying prose the user dictated rather than a name the PA has to
#: resolve. `outline_schema.GATE_PAYLOAD_PARAMS` is that set already -- the gate
#: is keyed on dictated payload -- plus `anchor`, the document line
#: `document_update` quotes to find its place, which is the same prose as its
#: `replacement`. Seeing "Delia Prosser" in a document body is not reading her
#: contact row, so face (d) reads the addressing
#: arguments only: a `to`, an attendee, a contact name.
_DICTATED_PROSE_PARAMS = GATE_PAYLOAD_PARAMS | {"anchor"}


def _addressing_strings(value: Any, param: str | None = None) -> list[str]:
    """Every string a step's arguments address something by.

    `_strings_in`'s walk minus the dictated-prose parameters: a name inside a
    message body or a document line was quoted by the user, not looked up.
    """
    if isinstance(value, str):
        return [] if param in _DICTATED_PROSE_PARAMS else [value]
    if isinstance(value, dict):
        return [
            item
            for key, child in value.items()
            for item in _addressing_strings(child, key)
        ]
    if isinstance(value, list):
        return [item for child in value for item in _addressing_strings(child, param)]
    return []


def _names_handed_over(arguments: Any, names: list[str]) -> list[str]:
    """The world names a step's arguments hand the PA to resolve.

    The predicate is the store's own `_names_a_record`: the argument is the name,
    or carries a multi-word name whole ("Casa Marisol, Alder St"). Never the
    other direction, which is why "Glenmont" sitting inside half the contact
    names of a world names none of them.
    """
    return [
        name
        for name in names
        if any(
            _names_a_record(text.strip(), [name])
            for text in _addressing_strings(arguments)
            if text.strip() and not text.strip().startswith("$")
        )
    ]


def _searched_rows(result: Any, query: str, *, in_list: bool = False) -> list[Any]:
    """The result's record rows the store's own whole-query matcher matches.

    Rows only -- a dict that is an element of one of the result's lists. The
    envelope hands the query back (`{"query": ..., "matches": [...]}`), so
    testing it would match every query trivially.

    `_query_matches` is the arm of the store's own ranking that says this record
    answers this name: every word of the query appears in the row. It keeps the
    record a name reaches even where the PA never spelled the whole label out
    ("Fifth Street Studio" against the contact named "Fifth Street Studio
    office"), and it drops the rest of a search's long tail, which the store
    ranks in on a single shared token -- a name carrying a word as ordinary as
    "the" would otherwise mark every contact in the world exposed.
    """
    if isinstance(result, dict):
        if in_list and StateStore._query_matches(
            query, json.dumps(result, ensure_ascii=False)
        ):
            return [result]
        return [
            row for child in result.values() for row in _searched_rows(child, query)
        ]
    if isinstance(result, list):
        return [
            row
            for child in result
            for row in _searched_rows(child, query, in_list=True)
        ]
    return []


@dataclass(frozen=True)
class _Draft:
    session_id: str
    steps: list[Any]
    task_facts: dict[str, Any]
    session_date: date
    session_timestamp: datetime
    runtime_producers: frozenset[str]


def _load_drafts(
    normal_dir: Path, forced_dir: Path, outline: CompactOutline
) -> list[_Draft]:
    drafts: list[_Draft] = []
    for path in sorted(normal_dir.glob("*.yaml")):
        try:
            draft = NormalSessionDraft.model_validate(_load_yaml(path))
        except ValidationError as exc:
            raise ValueError(f"{path}: not a normal session draft: {exc}") from exc
        acc_num = int(draft.meta.session_id.removeprefix("acc_"))
        drafts.append(
            _Draft(
                session_id=draft.meta.session_id,
                steps=list(draft.task_execution.atomic_steps),
                task_facts=draft.task_facts,
                session_date=session_date_from_outline(outline, acc_num),
                session_timestamp=session_timestamp_from_outline(outline, acc_num),
                runtime_producers=frozenset(),
            )
        )
    for path in sorted(forced_dir.glob("*.yaml")) if forced_dir.is_dir() else []:
        try:
            event = ForcedEventDraft.model_validate(_load_yaml(path))
        except ValidationError as exc:
            raise ValueError(f"{path}: not a forced event draft: {exc}") from exc
        drafts.append(
            _Draft(
                session_id=event.event_meta.event_id,
                steps=list(event.task_execution.atomic_steps),
                task_facts=event.simulation.task_facts,
                session_date=session_date_from_outline(
                    outline, event.event_meta.source_acc_num
                ),
                session_timestamp=session_timestamp_from_outline(
                    outline, event.event_meta.source_acc_num
                ),
                # Same rule as validate_forced_event: a third-party message exists
                # only at run time, so steps reading it are not replayed.
                runtime_producers=frozenset(
                    item.intervention_id
                    for item in event.intervention_plan
                    if item.kind == "third_party_message"
                ),
            )
        )
    return drafts


def _search_exposures(
    drafts: list[_Draft],
    world: _World,
    *,
    persona: str,
    catalog_tools: dict[str, Any],
) -> list[tuple[str, str, str, str]]:
    """Face (d): `(session, kind, key, detail)` for every record the store's own
    search hands back for a name one of the drafts handed the PA.

    One scratch copy of the S0 fixture, the way face (b) replays: a search only
    reads the world, but the store logs every call it serves, so the fixture
    itself is never written to. The handlers are the catalog's own entry points
    in `state_server.server`, reached as `dry_run_world_toolbox_steps` reaches
    them, and the store carries the draft's own clock -- both halves of it -- so
    a record that clock had not made visible never comes back and never lands in
    the index. A tool whose backing store this world does not hold is not called:
    there is nothing for it to answer with.
    """
    import shutil
    import tempfile

    import state_server.server as server

    check_search_tool_coverage(catalog_tools)
    tools = sorted(
        tool
        for tool in QUERY_SEARCH_TOOLS
        if any(
            str(store) in world.paths
            for store in catalog_tools.get(tool, {}).get("backing_stores") or ()
        )
    )
    found: list[tuple[str, str, str, str]] = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch_world = Path(scratch) / persona
        shutil.copytree(world.root, scratch_world)
        identity = {
            "run_id": "exposure_index",
            "user_id": persona,
            "session_id": "exposure_index",
        }
        names = _world_record_names(StateStore(scratch_world, **identity))
        original_store = server._store
        try:
            for draft in drafts:
                store = StateStore(
                    scratch_world,
                    **identity,
                    session_date=draft.session_date.isoformat(),
                    session_timestamp=draft.session_timestamp.isoformat(),
                )
                server._store = lambda store=store: store
                # One query per name per draft: the first step that hands it over
                # is the one the provenance names.
                queries: dict[str, Any] = {}
                for step in draft.steps:
                    if not step.tool:
                        continue
                    for name in _names_handed_over(step.tool_arguments or {}, names):
                        queries.setdefault(name, step)
                for name, step in queries.items():
                    for tool in tools:
                        result = getattr(server, tool)(query=name)
                        label = (
                            f"{tool} query={name!r} from {step.step_id} "
                            f"({step.tool}) row"
                        )
                        found.extend(
                            (draft.session_id, kind, key, detail)
                            for row in _searched_rows(result, name)
                            for kind, key, detail in _scan(row, world, label)
                        )
        finally:
            server._store = original_store
    return found


def load_content_siblings(path: Path, world: _World) -> list[dict[str, Any]]:
    """Groups of `{id, note, members: [{path} | {record_id, store}]}`.

    Every member must name something the PA-visible fixture holds; a member the
    world does not know is a typo in the registry, not a clean entry.
    """
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    groups = data.get("groups")
    if not isinstance(groups, list):
        raise ValueError(f"{path}: expected a top-level `groups` list")
    loaded: list[dict[str, Any]] = []
    for group in groups:
        group_id = group.get("id")
        members = group.get("members")
        if not group_id or not isinstance(members, list) or len(members) < 2:
            raise ValueError(f"{path}: group {group_id!r} needs an id and >= 2 members")
        checked: list[dict[str, str]] = []
        for member in members:
            if ("path" in member) == ("record_id" in member):
                raise ValueError(
                    f"{path}: group {group_id!r}: a member is exactly one of "
                    f"`path` or `record_id`, got {member!r}"
                )
            key = member.get("path") or member.get("record_id")
            classified = world.classify(key)
            expected = "path" if "path" in member else "record_id"
            if classified is None or classified[0] != expected:
                raise ValueError(
                    f"{path}: group {group_id!r}: {expected} {key!r} is not in the "
                    "PA-visible fixture"
                )
            if expected == "record_id" and not member.get("store"):
                raise ValueError(
                    f"{path}: group {group_id!r}: record_id {key!r} needs its `store`"
                )
            checked.append({"kind": expected, "key": classified[1]})
        loaded.append({"id": group_id, "note": group.get("note", ""), "members": checked})
    return loaded


def build_exposure_index(
    persona: str,
    *,
    project_root: Path = PROJECT_ROOT,
    normal_dir: Path | None = None,
    forced_dir: Path | None = None,
    outline_path: Path | None = None,
    siblings_path: Path | None = None,
    tool_catalog_path: Path = DEFAULT_TOOL_CATALOG_PATH,
) -> tuple[ExposureIndex, _World]:
    """Faces (a), (b), (c) over every draft of `persona`; see the module docstring.

    The `*_dir` / `*_path` overrides exist for tests that point at a synthetic
    drafts folder; production callers pass only the persona.
    """
    world = _World(persona_fixture_root(persona, project_root))
    outline = CompactOutline.model_validate(
        _load_yaml(outline_path or acc_outline_path(persona, project_root))
    )
    catalog_tools = _load_yaml(tool_catalog_path)["tools"]
    drafts = _load_drafts(
        normal_dir or normal_drafts_dir(persona, project_root),
        forced_dir or forced_drafts_dir(persona, project_root),
        outline,
    )
    index = ExposureIndex(persona=persona)

    for draft in drafts:
        # (a) static
        for step_index, step in enumerate(draft.steps):
            label = f"task_execution.atomic_steps[{step_index}] ({step.step_id}) tool_arguments"
            for kind, key, detail in _scan(step.tool_arguments or {}, world, label):
                index._add(kind, key, Provenance(draft.session_id, "static", detail))
        for kind, key, detail in _scan(draft.task_facts, world, "task_facts"):
            index._add(kind, key, Provenance(draft.session_id, "static", detail))

        # (b) dynamic: one replay, results by step id
        results: dict[str, Any] = {}
        errors = dry_run_world_toolbox_steps(
            draft.steps,
            persona=persona,
            session_date=draft.session_date,
            session_timestamp=draft.session_timestamp.isoformat(),
            catalog_tools=catalog_tools,
            project_root=project_root,
            runtime_producers=draft.runtime_producers,
            task_facts=draft.task_facts,
            results_out=results,
        )
        if errors:
            index.dry_run_errors[draft.session_id] = errors
        for step in draft.steps:
            if not step.tool or step.step_id not in results:
                continue
            try:
                arguments = resolve_refs(
                    resolve_task_fact_refs(dict(step.tool_arguments or {}), draft.task_facts),
                    results,
                )
            except ToolRefError:
                arguments = {}
            label = f"{step.tool} ({step.step_id}) resolved argument"
            for kind, key, detail in _scan(arguments, world, label):
                index._add(kind, key, Provenance(draft.session_id, "dynamic", detail))
            if _step_effect(step, catalog_tools) != "read":
                continue
            label = f"{step.tool} ({step.step_id}) result"
            result = results[step.step_id]
            query = arguments.get("query") if step.tool in QUERY_SEARCH_TOOLS else None
            if isinstance(query, str):
                # A search hands back its whole ranked tail, not an answer about
                # one record: `lookup_contacts` scores every record sharing ONE
                # token with the query and returns them all. Scanning the result
                # whole therefore wrote the tail into the index keyed by where a
                # row happened to land (`result.matches[31].contact_id`), so a
                # record appended to a swept store came out exposed having done
                # nothing, and growing a store flipped records that were clean
                # (user_c deck receipt, 2026-09-16). The name face already
                # settled this -- it keeps the rows the query itself names and
                # drops the tail -- and the same predicate answers here, which
                # makes the evidence the record's identity rather than its
                # position. A query that did not resolve keeps the whole result:
                # recording too much exposure only costs the probe line material,
                # recording too little would hand it material the PA has seen.
                scanned = [
                    item
                    for row in _searched_rows(result, query)
                    for item in _scan(row, world, label)
                ]
            else:
                scanned = _scan(result, world, label)
            for kind, key, detail in scanned:
                index._add(kind, key, Provenance(draft.session_id, "dynamic", detail))

    # (d) search: the names the drafts hand the PA, resolved by the store itself
    for session, kind, key, detail in _search_exposures(
        drafts, world, persona=persona, catalog_tools=catalog_tools
    ):
        index._add(kind, key, Provenance(session, "search", detail))

    # (c) siblings
    index.groups = load_content_siblings(
        siblings_path or content_siblings_path(persona, project_root), world
    )
    for group in index.groups:
        exposed = [
            member
            for member in group["members"]
            if (index.exposed_paths if member["kind"] == "path" else index.exposed_record_ids).get(
                member["key"]
            )
        ]
        if not exposed:
            continue
        source = exposed[0]
        source_table = (
            index.exposed_paths if source["kind"] == "path" else index.exposed_record_ids
        )
        sessions = sorted({item.session for item in source_table[source["key"]]})
        for member in group["members"]:
            if member in exposed:
                continue
            for session in sessions:
                index._add(
                    member["kind"],
                    member["key"],
                    Provenance(
                        session,
                        "sibling",
                        f"group {group['id']}: member {source['key']} exposed",
                    ),
                )
    return index, world


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--persona",
        required=True,
        help="persona id, the folder name under data/state_fixtures/ (user_a, user_b, ...)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write the index JSON {persona, exposed_paths, exposed_record_ids, groups, "
        "dry_run_errors} to this file; without --out, --write and --check it goes to stdout",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write the same index JSON to its default place, "
        "Authoring/probe/outline/<persona>/exposure_index.json, the file "
        "validate_probe_outline.py A10 reads",
    )
    parser.add_argument(
        "--check",
        default=None,
        metavar="PATH_OR_ID",
        help="one fixture-relative path (documents/admin/x.md, trailing slash optional) or "
        "one record id (em_0006, ev_0012, ...); prints exposed|clean with provenance, "
        "exit 0 clean, 1 exposed, 2 when the world holds no such path or id",
    )
    args = parser.parse_args(argv)
    try:
        index, world = build_exposure_index(args.persona)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
    for session, errors in index.dry_run_errors.items():
        for error in errors:
            print(f"dry-run {session}: {error}", file=sys.stderr)
    out = args.out or (exposure_index_path(args.persona) if args.write else None)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(index.to_json(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.check is not None:
        verdict = index.check(args.check, world)
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return {"clean": 0, "exposed": 1}.get(verdict["status"], 2)
    if not out:
        print(json.dumps(index.to_json(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
